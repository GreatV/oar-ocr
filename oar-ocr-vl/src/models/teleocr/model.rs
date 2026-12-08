//! TeleOCR (Vision-Language) model implementation.
//!
//! TeleOCR is a Qwen2.5-VL checkpoint; generation is greedy with the
//! checkpoint's `repetition_penalty` (1.05) applied as a logits processor,
//! matching `generate(do_sample=False)` in the official quickstart. Prompts
//! use the stock Qwen chat template with the instruction following
//! `<|vision_end|>` directly (no separator).

use super::config::TeleOcrConfig;
use super::vision::TeleOcrVisionModel;
use crate::backbones::qwen2_vl::{Qwen2VlVlm, Qwen2VlVlmSpec};
use crate::error::Error;
pub use crate::runtime::trace::GenerationTrace;
use candle_core::Device;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

pub struct TeleOcr {
    vlm: Qwen2VlVlm<TeleOcrVisionModel>,
}

impl TeleOcr {
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.vlm.set_cuda_graphs(enabled);
        self
    }

    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        let cfg = TeleOcrConfig::from_path(model_dir.join("config.json"))?;
        cfg.validate()?;
        let spec = Qwen2VlVlmSpec {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            table_prompt: super::TeleOcrTask::Table.prompt(),
            model_name: "TeleOCR",
            text_cfg: cfg.qwen2_vl_text_config()?,
            patch_size: cfg.vision_config.patch_size,
            spatial_merge_size: cfg.vision_config.spatial_merge_size,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            // `text_config.tie_word_embeddings` is true, so the LM head shares the
            // input embedding even though the checkpoint also ships `lm_head.weight`.
            tie_word_embeddings: cfg.tie_word_embeddings(),
            bos_token_id: cfg.bos_token_id,
            eos_token_id: cfg.effective_eos_token_id(),
            pad_token_id: cfg.effective_pad_token_id(),
            include_cfg_pad_in_eos: true,
            image_token_id: cfg.image_token_id,
            vision_start_token_id: cfg.vision_start_token_id,
            video_token_id: cfg.video_token_id,
            insert_prompt_space: false,
            advance_temporal: false,
            // The official TeleOCR quickstart sets no no_repeat_ngram_size, so
            // unlike MinerU2.5 the default here stays disabled.
            default_no_repeat_ngram_size: 0,
            // The OTSL markers `<nl>`/`<fcel>`/... are plain BPE text, not
            // special tokens, so they survive `skip_special_tokens=true`
            // (matching the official quickstart's `batch_decode`).
            skip_special_tokens: true,
            validate_image_cfg: true,
        };
        let vlm = Qwen2VlVlm::from_dir_with_runtime(model_dir, runtime, spec, |vb| {
            TeleOcrVisionModel::load(&cfg.vision_config, vb)
        })?;
        Ok(Self { vlm })
    }

    /// Generate text for a batch of images and instructions.
    ///
    /// Unequal prompt lengths are left-padded. Both prefill and incremental
    /// decode mask those padding KV positions, so mixed image sizes remain
    /// correct in the same batch.
    pub fn generate(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        self.vlm.generate(
            images,
            instructions,
            crate::GenerationOptions::new(max_new_tokens),
        )
    }

    /// Generate raw baseline tokens (excluding stop tokens) before skip-token
    /// filtering and tokenizer decode.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        self.vlm.generate_tokens(
            images,
            instructions,
            crate::GenerationOptions::new(max_new_tokens),
        )
    }

    /// Greedy generation of one image with per-step top-3 logits, for
    /// numerical alignment against the upstream reference (see the
    /// `teleocr_alignment` test).
    pub fn generate_traced(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        self.vlm.generate_traced(image, instruction, max_new_tokens)
    }

    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.vlm.decode_tokens(tokens)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        self.vlm.tokenizer()
    }

    pub(super) fn generate_with_options(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        options: crate::GenerationOptions,
    ) -> crate::error::BatchResult<String> {
        self.vlm.generate(images, instructions, options)
    }

    pub(super) fn continuous_batch_limit(&self, slots: usize) -> Option<usize> {
        self.vlm.mixed_task_batch_limit(slots)
    }

    pub(super) fn preferred_batch_size(&self) -> usize {
        self.vlm.preferred_batch_size()
    }
}

#[cfg(test)]
mod tests {
    use crate::backbones::qwen2_vl::build_qwen2_vl_prompt;

    #[test]
    fn build_prompt_places_instruction_directly_after_vision_end() {
        let prompt = build_qwen2_vl_prompt("Please output the text content from the image.", false);
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Please output the text content from the image.<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
