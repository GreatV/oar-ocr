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
use crate::backbones::qwen_vl_processing::{build_mrope_position_ids, text_position_ids};
use crate::backbones::qwen3_vl::Qwen3VlVisionModel;
use crate::backbones::qwen3_vl::vision::Qwen3VlVisionConfig;
use crate::error::Error;
use crate::runtime::errors::{candle_to_ocr_inference, candle_to_ocr_processing};
use crate::runtime::image::torchvision_normalization;
use crate::runtime::layers::LinearLayer;
#[cfg(test)]
pub(crate) use crate::runtime::sampling::select_greedy_token;
use crate::runtime::sampling::{RepetitionHistory, greedy_from_hidden, greedy_from_logits};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module};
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

#[derive(Clone, Copy, Default)]
pub(crate) struct RequestOptions {
    pub text_first: bool,
    pub presence_penalty: f32,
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
    lm_head: LinearLayer,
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
        let (device, dtype, quant) = runtime.resolve_all();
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
        let vb = crate::runtime::checkpoint::load_safetensors(&weight_files, dtype, &device)
            .map_err(|e| candle_to_ocr_inference(model_name, "load safetensors", e))?;
        let text = Qwen35TextModel::load(
            cfg.text(),
            model_name,
            vb.pp("model").pp("language_model"),
            quant,
        )?;
        let vision = Qwen3VlVisionModel::load(&cfg.vision(), vb.pp("model").pp("visual"))?;
        // The checkpoints tie the language-model output projection to token
        // embeddings (some additionally carry unused MTP weights that this
        // inference path never reads).
        let lm_head = Linear::new(text.token_embedding_weight(), None);
        let lm_head = LinearLayer::for_lm_head(lm_head, quant)?;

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
        step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.generate_with_options(
            images,
            system,
            instruction,
            max_new_tokens,
            RequestOptions::default(),
            step_top,
        )
    }

    pub(crate) fn generate_with_options(
        &self,
        images: &[RgbImage],
        system: Option<&str>,
        instruction: &str,
        max_new_tokens: usize,
        options: RequestOptions,
        mut step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        if images.is_empty() {
            return Err(Error::invalid_input(format!(
                "{} needs at least one image per request",
                self.model_name
            )));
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
        let prompt = frame_prompt::<C>(
            options.text_first,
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
        let mut token = greedy_from_hidden(
            &self.lm_head,
            &last_hidden.unsqueeze(0)?,
            step_top.as_deref_mut(),
            self.model_name,
        )?;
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

        let mut history = (options.presence_penalty != 0.)
            .then(|| RepetitionHistory::new(self.cfg.text().vocab_size));
        for step in 0..max_new_tokens {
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
            let position_ids = text_position_ids(position, 1, self.model_name, &self.device)?;
            let graph_logits =
                self.text
                    .decode_step_graph(&token_embed, &position_ids, &self.lm_head)?;
            let logits = if let Some(logits) = graph_logits {
                logits
            } else {
                let hidden = self.text.forward(&token_embed, &position_ids)?;
                if history.is_none() {
                    token = greedy_from_hidden(
                        &self.lm_head,
                        &hidden,
                        step_top.as_deref_mut(),
                        self.model_name,
                    )?;
                    continue;
                }
                self.lm_head.forward(&hidden)?.flatten_all()?
            };
            let logits = if let Some(history) = &mut history {
                history.insert(token);
                penalize_presence(&logits, history, options.presence_penalty)?
            } else {
                logits
            };
            token = greedy_from_logits(&logits, step_top.as_deref_mut(), self.model_name)?;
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

// Subtract once per distinct generated token, excluding the user prompt.
// Keep the vocabulary-sized logit row on device, including during graph replay.
fn penalize_presence(
    logits: &Tensor,
    history: &RepetitionHistory,
    penalty: f32,
) -> candle_core::Result<Tensor> {
    let logits = logits.flatten_all()?.to_dtype(DType::F32)?;
    if history.is_empty() {
        return Ok(logits);
    }
    let ids = Tensor::new(history.ids(), logits.device())?;
    let offsets = Tensor::full(-penalty, history.ids().len(), logits.device())?;
    logits.scatter_add(&ids, &offsets, 0)
}

#[cfg(test)]
pub(crate) fn build_prompt<C: CheckpointConfig>(
    system: Option<&str>,
    instruction: &str,
    image_counts: impl IntoIterator<Item = usize>,
) -> String {
    frame_prompt::<C>(false, system, instruction, image_counts)
}

/// Render the no-thinking template in the user turn's content order.
fn frame_prompt<C: CheckpointConfig>(
    text_first: bool,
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
    let instruction = C::instruction(instruction);
    if text_first {
        prompt.push_str(instruction);
    }
    for count in image_counts {
        prompt.push_str("<|vision_start|>");
        for _ in 0..count {
            prompt.push_str("<|image_pad|>");
        }
        prompt.push_str("<|vision_end|>");
    }
    if !text_first {
        prompt.push_str(instruction);
    }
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
    if grids.is_empty() {
        return Err(Error::invalid_input(
            "image grids do not match prompt groups",
        ));
    }
    build_mrope_position_ids(
        input_ids,
        grids,
        merge,
        image_token_id,
        None,
        true,
        model,
        device,
    )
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
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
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
    fn text_first_matches_dt_ocr_without_a_separator() {
        assert_eq!(
            frame_prompt::<Qwen35VlConfig>(true, None, "Extract the text in the image.", [1]),
            "<|im_start|>user\nExtract the text in the image.<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn empty_presence_history_returns_flat_f32_logits() {
        let logits = Tensor::new(&[[1f64, -2., 0.5]], &Device::Cpu).unwrap();
        let output = penalize_presence(&logits, &RepetitionHistory::new(3), 1.5).unwrap();
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(output.to_vec1::<f32>().unwrap(), [1., -2., 0.5]);
    }

    #[test]
    fn presence_is_additive_and_only_counts_each_token_once() {
        let row = Tensor::new(&[1f32, 2., -1.], &Device::Cpu).unwrap();
        let history = RepetitionHistory::from_tokens(3, &[1, 1, 2]);
        assert_eq!(
            penalize_presence(&row, &history, 1.5)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [1., 0.5, -2.5]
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
