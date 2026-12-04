//! Image-to-text generation for `Qwen3_5ForConditionalGeneration` checkpoints.
//!
//! [`Qwen35Vlm`] owns what every such checkpoint shares: the checkpoint layout, image preprocessing, the
//! no-thinking chat framing, interleaved multimodal positions and greedy decoding over the
//! [`Qwen35TextModel`] and the Qwen3-VL vision tower. Model modules own their prompts, page sizes and
//! post-processing.

use super::text::Qwen35TextModel;
use super::vlm_config::{Qwen35VlConfig, Qwen35VlProcessorConfig};
use super::vlm_processing::{
    Qwen35VlImageInputs, Qwen35VlPipeline, Qwen35VlResize, preprocess_image,
};
use crate::backbones::qwen3_vl::Qwen3VlVisionModel;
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

/// A loaded `Qwen3_5ForConditionalGeneration` checkpoint.
pub(crate) struct Qwen35Vlm {
    model_name: &'static str,
    device: Device,
    dtype: DType,
    cfg: Qwen35VlConfig,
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
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        self.text.set_cuda_graphs(enabled);
    }

    /// Load a Hugging Face model directory: `config.json`, `processor_config.json`, `tokenizer.json`
    /// and the safetensors weights. `pipeline` selects the Transformers image pipeline to reproduce.
    pub(crate) fn load(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
        model_name: &'static str,
        pipeline: Qwen35VlPipeline,
    ) -> Result<Self, Error> {
        let (device, dtype) = runtime.resolve();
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
        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("failed to load {model_name} tokenizer.json: {e}"),
            })?;
        let token = |token, expected| require_token_id(&tokenizer, token, expected, model_name);
        token("<|image_pad|>", Some(cfg.image_token_id))?;
        token("<|vision_start|>", Some(cfg.vision_start_token_id))?;
        token("<|vision_end|>", Some(cfg.vision_end_token_id))?;
        token("<|im_start|>", None)?;
        let tokenizer_eos = token("<|im_end|>", None)?;

        let weight_files = crate::runtime::checkpoint::collect_safetensors(model_dir, model_name)?;
        // SAFETY: The model files must remain unchanged while their mmap is in use.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&weight_files, dtype, &device)
                .map_err(|e| candle_to_ocr_inference(model_name, "load safetensors", e))?
        };
        let text = Qwen35TextModel::load(
            &cfg.text_config,
            model_name,
            vb.pp("model").pp("language_model"),
        )?;
        let vision = Qwen3VlVisionModel::load(
            &cfg.vision_config.to_qwen3_vl(),
            vb.pp("model").pp("visual"),
        )?;
        // The checkpoints tie the language-model output projection to token
        // embeddings (some additionally carry unused MTP weights that this
        // inference path never reads).
        let lm_head = Linear::new(text.token_embedding_weight(), None);

        // Stop on both the text tower's EOS (`<|endoftext|>`), the top-level
        // model-config EOS (`<|im_end|>`), and the tokenizer's EOS token.
        let stop_token_ids = build_stop_token_ids(
            cfg.text_config.eos_token_id,
            cfg.eos_token_id,
            tokenizer_eos,
        );
        let image_token_id = cfg.image_token_id;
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
        mut step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.text.clear_cache();
        let _cache_guard = TextCacheGuard(&self.text);
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        if max_new_tokens > self.cfg.text_config.max_position_embeddings {
            return Err(Error::InvalidInput {
                message: format!(
                    "{} max_new_tokens {max_new_tokens} exceeds context limit {}",
                    self.model_name, self.cfg.text_config.max_position_embeddings
                ),
            });
        }
        let image_inputs = preprocess_image(
            image,
            &self.processor_cfg,
            &self.cfg.vision_config,
            self.resize,
            self.model_name,
            &self.device,
            self.dtype,
        )?;
        let prompt = build_prompt(system, instruction, image_inputs.num_image_tokens);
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
            self.cfg.text_config.max_position_embeddings,
            self.model_name,
        )?;

        let inputs_embeds = self.prepare_inputs(&input_ids, &image_inputs)?;
        let (position_ids, rope_delta) = build_position_ids(
            &input_ids,
            image_inputs.grid_thw,
            self.cfg.vision_config.spatial_merge_size,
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
        image_inputs: &Qwen35VlImageInputs,
    ) -> Result<Tensor, Error> {
        let seq_len = input_ids.len();
        let token_ids = Tensor::from_vec(input_ids.to_vec(), (1, seq_len), &self.device)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "create prompt token ids", e))?;
        let embeds = self.text.embed(&token_ids)?;
        let image_embeds = self
            .vision
            .forward(&image_inputs.pixel_values, &[image_inputs.grid_thw])?
            .0
            .to_dtype(self.dtype)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "cast image embeddings", e))?;

        let image_positions: Vec<usize> = input_ids
            .iter()
            .enumerate()
            .filter_map(|(index, &token)| (token == self.image_token_id).then_some(index))
            .collect();
        let image_len = image_embeds
            .dim(0)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "image embedding length", e))?;
        if image_positions.len() != image_len || image_positions.is_empty() {
            return Err(Error::InvalidInput {
                message: format!(
                    "{}: image placeholder count ({}) != image embedding count ({image_len})",
                    self.model_name,
                    image_positions.len()
                ),
            });
        }
        let start = image_positions[0];
        if image_positions
            .iter()
            .enumerate()
            .any(|(offset, &position)| position != start + offset)
        {
            return Err(Error::InvalidInput {
                message: format!(
                    "{}: image placeholder tokens must be contiguous",
                    self.model_name
                ),
            });
        }
        let end = start + image_positions.len();
        let hidden_size = embeds
            .dim(2)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "embedding hidden size", e))?;
        let prefix = if start == 0 {
            Tensor::zeros((1, 0, hidden_size), embeds.dtype(), embeds.device())
        } else {
            embeds.narrow(1, 0, start)
        }
        .map_err(|e| candle_to_ocr_inference(self.model_name, "embedding prefix", e))?;
        let suffix = if end == seq_len {
            Tensor::zeros((1, 0, hidden_size), embeds.dtype(), embeds.device())
        } else {
            embeds.narrow(1, end, seq_len - end)
        }
        .map_err(|e| candle_to_ocr_inference(self.model_name, "embedding suffix", e))?;
        let image_embeds = image_embeds
            .unsqueeze(0)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "image embedding batch", e))?;
        Tensor::cat(&[&prefix, &image_embeds, &suffix], 1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "merge multimodal embeddings", e))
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

    pub(crate) fn config(&self) -> &Qwen35VlConfig {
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

fn build_stop_token_ids(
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

fn validate_generation_length(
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
/// off: the system message when there is one, one image span, the instruction
/// text, and the empty think block before the assistant turn. The template
/// trims the content of every message.
fn build_prompt(system: Option<&str>, instruction: &str, num_image_tokens: usize) -> String {
    let system = system.map(str::trim);
    let mut prompt = String::with_capacity(
        system.map_or(0, str::len) + instruction.len() + num_image_tokens * 13 + 160,
    );
    if let Some(system) = system {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(system);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>user\n<|vision_start|>");
    for _ in 0..num_image_tokens {
        prompt.push_str("<|image_pad|>");
    }
    prompt.push_str("<|vision_end|>");
    prompt.push_str(instruction);
    prompt.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    prompt
}

fn build_position_ids(
    input_ids: &[u32],
    grid_thw: (usize, usize, usize),
    spatial_merge_size: usize,
    image_token_id: u32,
    model: &str,
    device: &Device,
) -> Result<(Tensor, i64), Error> {
    let image_start = input_ids
        .iter()
        .position(|&token| token == image_token_id)
        .ok_or_else(|| Error::InvalidInput {
            message: format!("{model}: image token missing from prompt"),
        })?;
    let image_len = input_ids
        .iter()
        .skip(image_start)
        .take_while(|&&token| token == image_token_id)
        .count();
    if input_ids[image_start + image_len..].contains(&image_token_id) {
        return Err(Error::InvalidInput {
            message: format!("{model}: non-contiguous image token span"),
        });
    }
    let (grid_t, grid_h, grid_w) = grid_thw;
    if spatial_merge_size == 0
        || !grid_h.is_multiple_of(spatial_merge_size)
        || !grid_w.is_multiple_of(spatial_merge_size)
    {
        return Err(Error::Config {
            message: format!(
                "{model}: invalid image grid {grid_thw:?} for merge size {spatial_merge_size}"
            ),
        });
    }
    let llm_h = grid_h / spatial_merge_size;
    let llm_w = grid_w / spatial_merge_size;
    if image_len != grid_t * llm_h * llm_w {
        return Err(Error::InvalidInput {
            message: format!(
                "{model}: image token count {image_len} != merged grid token count {}",
                grid_t * llm_h * llm_w
            ),
        });
    }

    let seq_len = input_ids.len();
    let mut axes = [
        Vec::with_capacity(seq_len),
        Vec::with_capacity(seq_len),
        Vec::with_capacity(seq_len),
    ];
    for position in 0..image_start as i64 {
        for axis in &mut axes {
            axis.push(position);
        }
    }
    let vision_start = image_start as i64;
    for temporal in 0..grid_t {
        for row in 0..llm_h {
            for col in 0..llm_w {
                axes[0].push(vision_start + temporal as i64);
                axes[1].push(vision_start + row as i64);
                axes[2].push(vision_start + col as i64);
            }
        }
    }
    let text_start = vision_start + llm_h.max(llm_w) as i64;
    for (offset, _) in (image_start + image_len..seq_len).enumerate() {
        let current = text_start + offset as i64;
        for axis in &mut axes {
            axis.push(current);
        }
    }
    let max_position = axes
        .iter()
        .flat_map(|axis| axis.iter())
        .copied()
        .max()
        .unwrap_or(0);
    let rope_delta = max_position + 1 - seq_len as i64;
    let data: Vec<i64> = axes.into_iter().flatten().collect();
    let tensor = Tensor::from_vec(data, (3, 1, seq_len), device).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            format!("{model}: create multimodal position ids"),
            e,
        )
    })?;
    Ok((tensor, rope_delta))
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

fn select_greedy_token(logits: &Tensor, model: &str) -> Result<u32, Error> {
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
        let prompt = build_prompt(None, "grounding", 2);
        assert_eq!(
            prompt,
            "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>grounding<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // A system message comes first, trimmed, and the user turn may hold the image alone.
        assert_eq!(
            build_prompt(Some("  Transcribe the page.\n"), "", 1),
            "<|im_start|>system\nTranscribe the page.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn layout_golden_position_ids_match_upstream() {
        let mut ids = vec![1u32; 775];
        ids[4..652].fill(248_056);
        let (positions, delta) =
            build_position_ids(&ids, (1, 54, 48), 2, 248_056, "test", &Device::Cpu).unwrap();
        assert_eq!(delta, -621);
        let positions = positions.to_vec3::<i64>().unwrap();
        assert_eq!(positions[0][0][4], 4);
        assert_eq!(positions[1][0][651], 30);
        assert_eq!(positions[2][0][651], 27);
        assert_eq!(positions[0][0][652], 31);
        assert_eq!(positions[0][0][774], 153);
    }
}
