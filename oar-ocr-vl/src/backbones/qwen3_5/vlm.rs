//! Image-to-text generation for `Qwen3_5ForConditionalGeneration` checkpoints.
//!
//! [`Qwen35Vlm`] owns what every such checkpoint shares: the checkpoint layout, image preprocessing, the
//! no-thinking chat framing, interleaved multimodal positions and greedy decoding over the
//! [`Qwen35TextModel`] and the Qwen3-VL vision tower. Model modules own their prompts, page sizes and
//! post-processing.

use super::text::{Qwen35TextConfig, Qwen35TextModel};
use super::vlm_config::{Qwen35VlConfig, Qwen35VlProcessorConfig};
use super::vlm_processing::{
    Qwen35VlImageInputs, Qwen35VlPipeline, Qwen35VlResize, preprocess_validated,
};
use crate::backbones::qwen3_vl::Qwen3VlVisionModel;
use crate::backbones::qwen3_vl::vision::Qwen3VlVisionConfig;
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::{ArgmaxFirstBf16, ArgmaxFirstF32};
use crate::runtime::errors::{candle_to_ocr_inference, candle_to_ocr_processing};
use crate::runtime::image::torchvision_normalization;
use crate::runtime::trace::top3;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

/// The fields needed by the generator after checkpoint-specific validation.
pub(crate) trait CheckpointConfig {
    fn text(&self) -> &Qwen35TextConfig;
    fn vision(&self) -> Qwen3VlVisionConfig;
    fn vision_token_ids(&self) -> [u32; 3];
    fn instruction(text: &str) -> &str {
        text
    }
    fn eos(&self) -> Option<u32> {
        None
    }
}

impl CheckpointConfig for Qwen35VlConfig {
    fn text(&self) -> &Qwen35TextConfig {
        &self.text_config
    }
    fn vision(&self) -> Qwen3VlVisionConfig {
        self.vision_config.to_qwen3_vl()
    }
    fn vision_token_ids(&self) -> [u32; 3] {
        [
            self.image_token_id,
            self.vision_start_token_id,
            self.vision_end_token_id,
        ]
    }
    fn eos(&self) -> Option<u32> {
        self.eos_token_id
    }
}

/// A loaded `Qwen3_5ForConditionalGeneration` checkpoint.
pub(crate) struct Qwen35Vlm<C = Qwen35VlConfig> {
    model_name: &'static str,
    device: Device,
    dtype: DType,
    cfg: C,
    processor_cfg: Qwen35VlProcessorConfig,
    resize: Qwen35VlResize,
    tokenizer: Tokenizer,
    text: Qwen35TextModel,
    vision: Qwen3VlVisionModel,
    lm_head: Linear,
    stop_token_ids: Vec<u32>,
    image_token_id: u32,
    // Must stay the last field: the captured decode graph's input bundle
    // holds a clone of the tied LM head owned here, so this guard drops
    // last and drains CUDA errors the head's free may stash (see
    // CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: crate::runtime::decoder_graph::CudaGraphDrainGuard,
}

struct TextCacheGuard<'a>(&'a Qwen35TextModel);

impl Drop for TextCacheGuard<'_> {
    fn drop(&mut self) {
        self.0.clear_cache();
    }
}

impl Qwen35Vlm {
    /// Load a Hugging Face model directory: `config.json`, `processor_config.json`, `tokenizer.json`
    /// and the safetensors weights. `pipeline` selects the Transformers image pipeline to reproduce.
    pub(crate) fn load(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
        model_name: &'static str,
        pipeline: Qwen35VlPipeline,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        let cfg = Qwen35VlConfig::load(model_dir.join("config.json"), model_name)?;
        let processor_path = model_dir.join("processor_config.json");
        let processor_cfg = Qwen35VlProcessorConfig::load(&processor_path, model_name)?;
        processor_cfg.validate_vision_compatibility_for(&cfg.vision_config, model_name)?;
        let resize = match pipeline {
            Qwen35VlPipeline::Pillow => Qwen35VlResize::Pillow,
            Qwen35VlPipeline::Torchvision => {
                let (mean, std) = fused_normalization(&processor_path, model_name)?;
                Qwen35VlResize::Torchvision { mean, std }
            }
            Qwen35VlPipeline::Prescaled => {
                let (mean, std) = fused_normalization(&processor_path, model_name)?;
                Qwen35VlResize::Prescaled { mean, std }
            }
        };
        Self::from_config(model_dir, runtime, model_name, cfg, processor_cfg, resize)
    }
}

impl<C: CheckpointConfig> Qwen35Vlm<C> {
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        self.text.set_cuda_graphs(enabled);
    }

    pub(crate) fn from_config(
        model_dir: &Path,
        runtime: crate::RuntimeConfig,
        model_name: &'static str,
        cfg: C,
        processor_cfg: Qwen35VlProcessorConfig,
        resize: Qwen35VlResize,
    ) -> Result<Self, Error> {
        let (device, dtype) = runtime.resolve();
        let [image_token_id, vision_start, vision_end] = cfg.vision_token_ids();
        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("failed to load {model_name} tokenizer.json: {e}"),
            })?;
        let token = |token, expected| require_token_id(&tokenizer, token, expected, model_name);
        token("<|image_pad|>", Some(image_token_id))?;
        token("<|vision_start|>", Some(vision_start))?;
        token("<|vision_end|>", Some(vision_end))?;
        token("<|im_start|>", None)?;
        let tokenizer_eos = token("<|im_end|>", None)?;

        let weight_files = crate::runtime::checkpoint::collect_safetensors(model_dir, model_name)?;
        // SAFETY: The model files must remain unchanged while their mmap is in use.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&weight_files, dtype, &device)
                .map_err(|e| candle_to_ocr_inference(model_name, "load safetensors", e))?
        };
        let text =
            Qwen35TextModel::load(cfg.text(), model_name, vb.pp("model").pp("language_model"))?;
        let vision = Qwen3VlVisionModel::load(&cfg.vision(), vb.pp("model").pp("visual"))?;
        // The checkpoints tie the language-model output projection to token
        // embeddings (some additionally carry unused MTP weights that this
        // inference path never reads).
        let lm_head = Linear::new(text.token_embedding_weight(), None);

        // Stop on both the text tower's EOS (`<|endoftext|>`), the top-level
        // model-config EOS (`<|im_end|>`), and the tokenizer's EOS token.
        let stop_token_ids =
            build_stop_token_ids(cfg.text().eos_token_id, cfg.eos(), tokenizer_eos);
        #[cfg(feature = "cuda")]
        let drain_guard = crate::runtime::decoder_graph::CudaGraphDrainGuard::new(&device);
        Ok(Self {
            model_name,
            device,
            dtype,
            cfg,
            processor_cfg,
            resize,
            tokenizer,
            text,
            vision,
            lm_head,
            stop_token_ids,
            image_token_id,
            #[cfg(feature = "cuda")]
            _drain_guard: drain_guard,
        })
    }

    /// Greedy generation for one image under a chat request: an optional
    /// system message, then a user turn holding the image and `instruction`
    /// (which may be empty).
    pub(crate) fn generate_request(
        &self,
        image: &RgbImage,
        system: Option<&str>,
        instruction: &str,
        max_new_tokens: usize,
        step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.generate_images(
            std::slice::from_ref(image),
            system,
            instruction,
            max_new_tokens,
            step_top,
        )
    }

    pub(crate) fn generate_images(
        &self,
        images: &[RgbImage],
        system: Option<&str>,
        instruction: &str,
        max_new_tokens: usize,
        mut step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        if images.is_empty() {
            return Err(Error::invalid_input(
                "OvisOCR needs at least one image per request",
            ));
        }
        self.text.clear_cache();
        let _cache_guard = TextCacheGuard(&self.text);
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        if max_new_tokens > self.cfg.text().max_position_embeddings {
            return Err(Error::InvalidInput {
                message: format!(
                    "{} max_new_tokens {max_new_tokens} exceeds context limit {}",
                    self.model_name,
                    self.cfg.text().max_position_embeddings
                ),
            });
        }
        let image_inputs = images
            .iter()
            .map(|image| {
                preprocess_validated(
                    image,
                    &self.processor_cfg,
                    self.resize,
                    self.model_name,
                    &self.device,
                    self.dtype,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let prompt = build_prompt::<C>(
            system,
            instruction,
            image_inputs.iter().map(|input| input.num_image_tokens),
        );
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Error::InvalidInput {
                message: format!("{}: tokenizer encode failed: {e}", self.model_name),
            })?;
        let input_ids = encoding.get_ids().to_vec();
        if input_ids.is_empty() {
            return Err(Error::InvalidInput {
                message: format!(
                    "{}: prompt tokenization produced no tokens",
                    self.model_name
                ),
            });
        }
        validate_generation_length(
            input_ids.len(),
            max_new_tokens,
            self.cfg.text().max_position_embeddings,
            self.model_name,
        )?;

        let inputs_embeds = self.prepare_inputs(&input_ids, &image_inputs)?;
        let (position_ids, rope_delta) = build_position_ids(
            &input_ids,
            &image_inputs
                .iter()
                .map(|image| image.grid_thw)
                .collect::<Vec<_>>(),
            self.processor_cfg.image_processor.merge_size,
            self.image_token_id,
            self.model_name,
            &self.device,
        )?;
        let hidden = self.text.forward(&inputs_embeds, &position_ids)?;
        let prompt_len = input_ids.len();
        let last_hidden = hidden
            .i((0, prompt_len - 1, ..))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "select prompt hidden", e))?;
        let mut logits = self.logits_from_hidden(&last_hidden)?;
        let mut generated = Vec::new();
        generated
            .try_reserve_exact(max_new_tokens)
            .map_err(|e| Error::InvalidInput {
                message: format!(
                    "{} cannot reserve output for {max_new_tokens} tokens: {e}",
                    self.model_name
                ),
            })?;

        // Record the decode bucket once the prefill has populated the KV
        // and linear-attention states; the capture itself is lazy and runs
        // at the first decode step, so a page whose first token is a stop
        // token never pays for it. A no-op off CUDA or when ineligible.
        self.text.prepare_decode_graph(prompt_len, max_new_tokens)?;

        for step in 0..max_new_tokens {
            if let Some(step_top) = step_top.as_deref_mut() {
                step_top
                    .push(top3(&logits).map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "trace logits", e)
                    })?);
            }
            let token = select_greedy_token(&logits, self.model_name)?;
            if self.stop_token_ids.contains(&token) {
                break;
            }
            generated.push(token);
            if step + 1 == max_new_tokens {
                break;
            }

            let token_ids = Tensor::from_vec(vec![token], (1, 1), &self.device).map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!("{}: create decode token", self.model_name),
                    e,
                )
            })?;
            let token_embed = self.text.embed(&token_ids)?;
            let position = prompt_len as i64 + step as i64 + rope_delta;
            let position_ids = text_position_ids(position, self.model_name, &self.device)?;
            logits =
                match self
                    .text
                    .decode_step_graph(&token_embed, &position_ids, &self.lm_head)?
                {
                    Some(logits) => logits,
                    None => {
                        let hidden = self.text.forward(&token_embed, &position_ids)?;
                        self.logits_from_hidden(&hidden.i((0, 0, ..)).map_err(|e| {
                            candle_to_ocr_inference(self.model_name, "select decode hidden", e)
                        })?)?
                    }
                };
        }
        Ok(generated)
    }

    fn prepare_inputs(
        &self,
        input_ids: &[u32],
        images: &[Qwen35VlImageInputs],
    ) -> Result<Tensor, Error> {
        let spans = image_spans(input_ids, self.image_token_id);
        if spans.len() != images.len() {
            return Err(Error::invalid_input(
                "prompt image groups do not match supplied images",
            ));
        }
        let token_ids = Tensor::from_vec(input_ids.to_vec(), (1, input_ids.len()), &self.device)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "prompt ids", e))?;
        let embeds = self.text.embed(&token_ids)?;
        let mut parts = Vec::new();
        let mut cursor = 0;
        for ((start, len), image) in spans.into_iter().zip(images) {
            validate_patch_count(self.model_name, &image.pixel_values, image.grid_thw)?;
            let visual = self
                .vision
                .forward(&image.pixel_values, &[image.grid_thw])?
                .0
                .to_dtype(self.dtype)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| candle_to_ocr_inference(self.model_name, "image embeddings", e))?;
            if visual
                .dim(1)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "image token count", e))?
                != len
            {
                return Err(Error::invalid_input(
                    "visual token count does not match prompt",
                ));
            }
            if start > cursor {
                parts.push(
                    embeds
                        .narrow(1, cursor, start - cursor)
                        .map_err(|e| candle_to_ocr_inference(self.model_name, "prompt text", e))?,
                );
            }
            parts.push(visual);
            cursor = start + len;
        }
        if cursor < input_ids.len() {
            parts.push(
                embeds
                    .narrow(1, cursor, input_ids.len() - cursor)
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "prompt suffix", e))?,
            );
        }
        Tensor::cat(&parts, 1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "multimodal embeddings", e))
    }

    fn logits_from_hidden(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        self.lm_head
            .forward(
                &hidden
                    .unsqueeze(0)
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "LM head input", e))?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "language model head", e))
    }

    /// Decode token ids without any post-processing.
    pub(crate) fn decode_tokens_raw(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer
            .decode(tokens, true)
            .map(|text| text.trim().to_string())
            .map_err(|e| Error::InvalidInput {
                message: format!("{}: tokenizer decode failed: {e}", self.model_name),
            })
    }

    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(crate) fn config(&self) -> &C {
        &self.cfg
    }

    pub(crate) fn processor_config(&self) -> &Qwen35VlProcessorConfig {
        &self.processor_cfg
    }
}

fn require_token_id(
    tokenizer: &Tokenizer,
    token: &str,
    expected: Option<u32>,
    model: &str,
) -> Result<u32, Error> {
    let token_id = tokenizer.token_to_id(token).ok_or_else(|| Error::Config {
        message: format!("{model} tokenizer is missing required token {token:?}"),
    })?;
    if let Some(expected) = expected
        && token_id != expected
    {
        return Err(Error::Config {
            message: format!(
                "{model} token {token:?} id mismatch: tokenizer {token_id} != config {expected}"
            ),
        });
    }
    Ok(token_id)
}

pub(crate) fn build_stop_token_ids(
    text_config_eos: u32,
    top_level_eos: Option<u32>,
    tokenizer_eos: u32,
) -> Vec<u32> {
    let mut token_ids = [Some(text_config_eos), top_level_eos, Some(tokenizer_eos)]
        .into_iter()
        .flatten()
        .collect::<Vec<u32>>();
    token_ids.sort_unstable();
    token_ids.dedup();
    token_ids
}

pub(crate) fn validate_generation_length(
    prompt_len: usize,
    max_new_tokens: usize,
    context_limit: usize,
    model: &str,
) -> Result<(), Error> {
    let requested = prompt_len
        .checked_add(max_new_tokens)
        .ok_or_else(|| Error::InvalidInput {
            message: format!("{model} requested sequence length overflows usize"),
        })?;
    if requested > context_limit {
        return Err(Error::InvalidInput {
            message: format!(
                "{model} prompt ({prompt_len}) plus max_new_tokens ({max_new_tokens}) exceeds context limit {context_limit}"
            ),
        });
    }
    Ok(())
}

/// Frame a request the way the official chat template does with thinking
/// off: the system message when there is one, an image span per page, the instruction
/// text, and the empty think block before the assistant turn.
pub(crate) fn build_prompt<C: CheckpointConfig>(
    system: Option<&str>,
    instruction: &str,
    image_counts: impl IntoIterator<Item = usize>,
) -> String {
    let mut prompt = String::new();
    if let Some(system) = system {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(system.trim());
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>user\n");
    for count in image_counts {
        prompt.push_str("<|vision_start|>");
        for _ in 0..count {
            prompt.push_str("<|image_pad|>");
        }
        prompt.push_str("<|vision_end|>");
    }
    prompt.push_str(C::instruction(instruction));
    prompt.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    prompt
}

pub(crate) fn validate_patch_count(
    model: &str,
    pixel_values: &Tensor,
    grid_thw: (usize, usize, usize),
) -> Result<(), Error> {
    let (grid_t, grid_h, grid_w) = grid_thw;
    let num_patches = grid_t
        .checked_mul(grid_h)
        .and_then(|value| value.checked_mul(grid_w))
        .ok_or_else(|| Error::InvalidInput {
            message: format!("{model} vision patch count overflow"),
        })?;
    if pixel_values
        .dim(0)
        .map_err(|e| candle_to_ocr_inference(model, "read vision pixel_values length", e))?
        != num_patches
    {
        return Err(Error::InvalidInput {
            message: format!(
                "{model} pixel_values patch count ({}) does not match grid {grid_thw:?} ({num_patches})",
                pixel_values.dims().first().copied().unwrap_or(0)
            ),
        });
    }
    Ok(())
}

fn image_spans(ids: &[u32], image_token_id: u32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    while cursor < ids.len() {
        if ids[cursor] != image_token_id {
            cursor += 1;
            continue;
        }
        let start = cursor;
        while cursor < ids.len() && ids[cursor] == image_token_id {
            cursor += 1;
        }
        spans.push((start, cursor - start));
    }
    spans
}

pub(crate) fn build_position_ids(
    input_ids: &[u32],
    grids: &[(usize, usize, usize)],
    merge: usize,
    image_token_id: u32,
    model: &str,
    device: &Device,
) -> Result<(Tensor, i64), Error> {
    let spans = image_spans(input_ids, image_token_id);
    if merge == 0 || spans.len() != grids.len() || spans.is_empty() {
        return Err(Error::invalid_input(
            "image grids do not match prompt groups",
        ));
    }
    let mut axes: [Vec<i64>; 3] = std::array::from_fn(|_| Vec::with_capacity(input_ids.len()));
    let mut cursor = 0;
    let mut position = 0i64;
    for ((start, len), &(t, h, w)) in spans.into_iter().zip(grids) {
        if !h.is_multiple_of(merge)
            || !w.is_multiple_of(merge)
            || t == 0
            || h == 0
            || w == 0
            || len != t * (h / merge) * (w / merge)
        {
            return Err(Error::invalid_input(
                "prompt image tokens do not match merged grid",
            ));
        }
        for _ in cursor..start {
            for axis in &mut axes {
                axis.push(position);
            }
            position += 1;
        }
        let (h, w) = (h / merge, w / merge);
        for temporal in 0..t {
            for row in 0..h {
                for col in 0..w {
                    axes[0].push(position + temporal as i64);
                    axes[1].push(position + row as i64);
                    axes[2].push(position + col as i64);
                }
            }
        }
        position += t.max(h).max(w) as i64;
        cursor = start + len;
    }
    for _ in cursor..input_ids.len() {
        for axis in &mut axes {
            axis.push(position);
        }
        position += 1;
    }
    let delta = position - input_ids.len() as i64;
    let tensor = Tensor::from_vec(
        axes.into_iter().flatten().collect::<Vec<_>>(),
        (3, 1, input_ids.len()),
        device,
    )
    .map_err(|e| candle_to_ocr_inference(model, "multimodal positions", e))?;
    Ok((tensor, delta))
}

fn text_position_ids(position: i64, model: &str, device: &Device) -> Result<Tensor, Error> {
    Tensor::new(position, device)
        .and_then(|value| value.broadcast_as((3, 1, 1)))
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{model}: create decode position ids"),
                e,
            )
        })
}

pub(crate) fn select_greedy_token(logits: &Tensor, model: &str) -> Result<u32, Error> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() && matches!(logits.dtype(), DType::BF16 | DType::F32) {
        let vocab_size = logits.elem_count();
        let logits = logits
            .reshape((1, vocab_size))
            .and_then(|logits| logits.contiguous())
            .map_err(|e| candle_to_ocr_inference(model, "reshape GPU logits", e))?;
        let tokens = match logits.dtype() {
            DType::BF16 => logits.apply_op1_no_bwd(&ArgmaxFirstBf16),
            DType::F32 => logits.apply_op1_no_bwd(&ArgmaxFirstF32),
            _ => unreachable!("dtype checked above"),
        }
        .map_err(|e| candle_to_ocr_inference(model, "stable GPU argmax", e))?;
        return tokens
            .i(0)
            .and_then(|token| token.to_scalar::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "copy selected token", e));
    }

    logits
        .argmax(candle_core::D::Minus1)
        .and_then(|token| token.to_scalar::<u32>())
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{model}: greedy argmax"),
                e,
            )
        })
}

/// The fast processor's fused normalization constants, from the `f64` values in `processor_config.json`.
fn fused_normalization(path: &Path, model: &str) -> Result<([f32; 3], [f32; 3]), Error> {
    let raw: serde_json::Value =
        crate::runtime::checkpoint::load_json_config(path, model, "processor_config.json")?;
    torchvision_normalization(&raw["image_processor"], model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_tokens_union_text_top_level_and_tokenizer_eos() {
        // Released checkpoints: tower EOS 248044 (<|endoftext|>), top-level
        // EOS 248046 (<|im_end|>), tokenizer EOS 248046.
        assert_eq!(
            build_stop_token_ids(248_044, Some(248_046), 248_046),
            [248_044, 248_046]
        );
        assert_eq!(build_stop_token_ids(248_044, None, 248_044), [248_044]);
    }

    #[test]
    fn greedy_argmax_prefers_the_first_tied_token() {
        let logits = Tensor::from_vec(vec![1f32, 3., 3., 2.], 4, &Device::Cpu).unwrap();
        assert_eq!(select_greedy_token(&logits, "test").unwrap(), 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_greedy_argmax_prefers_the_first_tied_token() -> candle_core::Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        for dtype in [DType::F32, DType::BF16] {
            let logits = Tensor::from_vec(vec![1f32, 3., 3., 2.], 4, &device)?.to_dtype(dtype)?;
            assert_eq!(select_greedy_token(&logits, "test").unwrap(), 1);
        }
        Ok(())
    }

    #[test]
    fn generation_length_is_checked_without_overflow() {
        validate_generation_length(775, 4_096, 262_144, "test").unwrap();
        assert!(validate_generation_length(775, 262_000, 262_144, "test").is_err());
        assert!(validate_generation_length(1, usize::MAX, usize::MAX, "test").is_err());
    }

    #[test]
    fn requests_follow_the_no_thinking_chat_template() {
        let prompt = build_prompt::<Qwen35VlConfig>(None, "grounding", [2]);
        assert_eq!(
            prompt,
            "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>grounding<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // A system message comes first, trimmed, and the user turn may hold the image alone.
        assert_eq!(
            build_prompt::<Qwen35VlConfig>(Some("  Transcribe the page.\n"), "", [1]),
            "<|im_start|>system\nTranscribe the page.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn layout_golden_position_ids_match_upstream() {
        let mut ids = vec![1u32; 775];
        ids[4..652].fill(248_056);
        let (positions, delta) =
            build_position_ids(&ids, &[(1, 54, 48)], 2, 248_056, "test", &Device::Cpu).unwrap();
        assert_eq!(delta, -621);
        let positions = positions.to_vec3::<i64>().unwrap();
        assert_eq!(positions[0][0][4], 4);
        assert_eq!(positions[1][0][651], 30);
        assert_eq!(positions[2][0][651], 27);
        assert_eq!(positions[0][0][652], 31);
        assert_eq!(positions[0][0][774], 153);
    }
}
