use super::config::MinerUConfig;
use super::vision::Qwen2VlVisionModel;
use crate::backbones::qwen2_vl::{Qwen2VlVlm, Qwen2VlVlmSpec};
use crate::error::Error;
pub use crate::runtime::trace::GenerationTrace;
use crate::structure::LayoutElementType;
use candle_core::Device;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

/// Canonical MinerU2.5 per-element prompts (mirrors `DEFAULT_PROMPTS` in the
/// official `mineru_vl_utils`). The `two_step_extract` flow routes each cropped
/// region to the matching prompt; a lone `Text Recognition:` prompt over a whole
/// page yields generic markdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum MinerUTaskPrompt {
    /// `\nText Recognition:` — default for body text, titles, paragraphs,
    /// lists, captions, references, footnotes, page numbers, etc.
    Text,
    /// `\nFormula Recognition:` — display formulas (`Formula`,
    /// `FormulaNumber`).
    Formula,
    /// `\nTable Recognition:` — tables.
    Table,
    /// `\nImage Analysis:` — figure / image / chart blocks.
    ImageAnalysis,
    /// `\nLayout Detection:` — full-page layout dump (only used by
    /// `two_step_extract` Stage 0). Kept for completeness with the official
    /// `mineru_vl_utils` prompt set so callers can drive the layout pass
    /// externally if they choose.
    #[allow(dead_code)]
    LayoutDetection,
}

#[allow(dead_code)]
impl MinerUTaskPrompt {
    /// Canonical prompt string (with the leading `\n` that MinerU's
    /// `two_step_extract` builds via its chat-template wrapper).
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Text => "\nText Recognition:",
            Self::Formula => "\nFormula Recognition:",
            Self::Table => "\nTable Recognition:",
            Self::ImageAnalysis => "\nImage Analysis:",
            Self::LayoutDetection => "\nLayout Detection:",
        }
    }

    /// Map an OAR `LayoutElementType` to the MinerU element prompt that best
    /// matches its content kind. Mirrors the mapping the official `mineru_vl_utils`
    /// client uses when picking a per-block prompt (`[default]` for text-like blocks,
    /// `table` for tables, `equation` for equations, and `image` for images and charts).
    pub fn for_layout(t: LayoutElementType) -> Self {
        use LayoutElementType::*;
        match t {
            Table => Self::Table,
            Formula | FormulaNumber => Self::Formula,
            Image | Chart | Seal | HeaderImage | FooterImage => Self::ImageAnalysis,
            _ => Self::Text,
        }
    }
}

pub struct MinerU {
    pub(super) image_analysis: bool,
    vlm: Qwen2VlVlm<Qwen2VlVisionModel>,
}

impl MinerU {
    /// Set whether native page parsing recognizes eligible images and charts. Enabled by default.
    pub fn with_image_analysis(mut self, enabled: bool) -> Self {
        self.image_analysis = enabled;
        self
    }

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
        let cfg = MinerUConfig::from_path(model_dir.join("config.json"))?;
        let spec = Qwen2VlVlmSpec {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            table_prompt: MinerUTaskPrompt::Table.prompt(),
            model_name: "MinerU2.5",
            text_cfg: cfg.qwen2_vl_text_config()?,
            patch_size: cfg.vision_config.patch_size,
            spatial_merge_size: cfg.vision_config.spatial_merge_size,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            tie_word_embeddings: cfg.tie_word_embeddings(),
            bos_token_id: cfg.bos_token_id,
            eos_token_id: cfg.eos_token_id,
            pad_token_id: cfg.pad_token_id,
            include_cfg_pad_in_eos: false,
            image_token_id: cfg.image_token_id,
            vision_start_token_id: cfg.vision_start_token_id,
            video_token_id: cfg.video_token_id,
            insert_prompt_space: true,
            advance_temporal: true,
            // generation_config.json ships no `no_repeat_ngram_size`, but the
            // official two-step extraction (`mineru_vl_utils`) sets it to 100.
            default_no_repeat_ngram_size: 100,
            skip_special_tokens: false,
            validate_image_cfg: false,
        };
        let vlm = Qwen2VlVlm::from_dir_with_runtime(model_dir, runtime, spec, |vb| {
            Qwen2VlVisionModel::load(&cfg.vision_config, vb)
        })?;
        Ok(Self {
            image_analysis: true,
            vlm,
        })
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

    /// Generate raw baseline tokens for oracle-draft / tokenizer round-trip
    /// experiments. Tokens are exactly the ids emitted by the decode loop,
    /// excluding stop tokens, before skip-token filtering and tokenizer decode.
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
    /// `mineru_alignment` test).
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

    /// Decode tokens in the form the model actually emitted. MinerU2.5's
    /// `decode_tokens` only filters bos/eos/pad before `tokenizer.decode` —
    /// there is no markdown / wrapping / layout post-process at this layer
    /// (layout-aware reordering happens in `two_step_extract`, not here).
    /// This alias exists for API symmetry with PaddleOCR-VL / GLM-OCR.
    pub fn decode_tokens_raw(&self, tokens: &[u32]) -> Result<String, Error> {
        self.vlm.decode_tokens(tokens)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        self.vlm.tokenizer()
    }

    pub(super) fn generate_tokens_with_options(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        options: crate::GenerationOptions,
    ) -> Result<Vec<Vec<u32>>, Error> {
        self.vlm.generate_tokens(images, instructions, options)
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
    use super::*;

    #[test]
    fn task_prompts_and_layout_routing_match_official() {
        for (prompt, expected) in [
            (MinerUTaskPrompt::Text, "\nText Recognition:"),
            (MinerUTaskPrompt::Formula, "\nFormula Recognition:"),
            (MinerUTaskPrompt::Table, "\nTable Recognition:"),
            (MinerUTaskPrompt::ImageAnalysis, "\nImage Analysis:"),
            (MinerUTaskPrompt::LayoutDetection, "\nLayout Detection:"),
        ] {
            assert_eq!(prompt.prompt(), expected);
        }
        assert_eq!(
            MinerUTaskPrompt::for_layout(LayoutElementType::Table),
            MinerUTaskPrompt::Table
        );
        for ty in [LayoutElementType::Formula, LayoutElementType::FormulaNumber] {
            assert_eq!(MinerUTaskPrompt::for_layout(ty), MinerUTaskPrompt::Formula);
        }
        for ty in [
            LayoutElementType::Image,
            LayoutElementType::Chart,
            LayoutElementType::Seal,
            LayoutElementType::HeaderImage,
            LayoutElementType::FooterImage,
        ] {
            assert_eq!(
                MinerUTaskPrompt::for_layout(ty),
                MinerUTaskPrompt::ImageAnalysis
            );
        }
        for ty in [
            LayoutElementType::Text,
            LayoutElementType::Content,
            LayoutElementType::DocTitle,
            LayoutElementType::ParagraphTitle,
            LayoutElementType::List,
            LayoutElementType::Reference,
            LayoutElementType::Footnote,
            LayoutElementType::Number,
            LayoutElementType::Header,
            LayoutElementType::Footer,
        ] {
            assert_eq!(MinerUTaskPrompt::for_layout(ty), MinerUTaskPrompt::Text);
        }
    }
}
