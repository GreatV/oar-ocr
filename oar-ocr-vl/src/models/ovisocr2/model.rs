use super::config::{OvisOcr2Config, OvisOcr2ImageProcessorConfig};
use crate::api::recognition::RecognitionTask;
use crate::backbones::qwen3_5::vlm::{CheckpointConfig, Qwen35Vlm};
use crate::backbones::qwen3_5::vlm_processing::Qwen35VlResize;
use crate::error::Error;
pub use crate::runtime::trace::GenerationTrace;
use candle_core::Device;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

const MODEL_NAME: &str = "OvisOCR2";

/// Official OvisOCR2 full-page document parsing instruction.
pub const DEFAULT_PROMPT: &str = "\nExtract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing.";

/// Upstream generation limit used by the official OvisOCR2 example.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 16_384;

/// End-to-end OvisOCR2 page parser backed by Qwen3.5-0.8B.
pub struct OvisOcr2 {
    engine: Qwen35Vlm<OvisOcr2Config>,
    image_cfg: OvisOcr2ImageProcessorConfig,
}

impl CheckpointConfig for OvisOcr2Config {
    fn instruction(text: &str) -> &str {
        text.trim_end()
    }
    fn text(&self) -> &super::OvisOcr2TextConfig {
        &self.text_config
    }
    fn vision(&self) -> crate::backbones::qwen3_vl::vision::Qwen3VlVisionConfig {
        self.vision_config.to_qwen3_vl()
    }
    fn vision_token_ids(&self) -> [u32; 3] {
        [
            self.image_token_id,
            self.vision_start_token_id,
            self.vision_end_token_id,
        ]
    }
}

impl OvisOcr2 {
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.engine.set_cuda_graphs(enabled);
        self
    }

    /// Load an OvisOCR2 Hugging Face model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        let cfg = OvisOcr2Config::from_path(model_dir.join("config.json"))?;
        let image_cfg =
            OvisOcr2ImageProcessorConfig::from_path(model_dir.join("preprocessor_config.json"))?;
        let processor = image_cfg.processor(&cfg.vision_config)?;
        let engine = Qwen35Vlm::from_config(
            model_dir,
            runtime,
            MODEL_NAME,
            cfg,
            processor,
            Qwen35VlResize::Pillow,
        )?;
        Ok(Self { engine, image_cfg })
    }

    /// Generate model-native Markdown, retaining visual-region image tags.
    pub fn generate(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_tokens(images, max_new_tokens)?
            .into_iter()
            .map(|result| result.and_then(|tokens| self.decode_tokens(&tokens)))
            .collect())
    }

    /// Parse pages using the official post-processing, which removes visual
    /// region `<img ...>` blocks by default.
    pub fn parse(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        self.parse_with_image_tags(images, max_new_tokens, false)
    }

    /// Parse pages and optionally retain the model's visual-region image tags.
    pub fn parse_with_image_tags(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
        keep_image_tags: bool,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_tokens(images, max_new_tokens)?
            .into_iter()
            .map(|result| {
                result.and_then(|tokens| {
                    let text = self.decode_tokens_raw(&tokens)?;
                    Ok(postprocess_text(text, keep_image_tags))
                })
            })
            .collect())
    }

    /// Generate raw token ids for each input page.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<Vec<u32>> {
        self.generate_tokens_with_prompt(images, DEFAULT_PROMPT, max_new_tokens)
    }

    pub(crate) fn generate_tokens_with_prompt(
        &self,
        images: &[RgbImage],
        task_prompt: &str,
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<Vec<u32>> {
        Ok(images
            .iter()
            .map(|image| self.generate_one(image, task_prompt, max_new_tokens, None))
            .collect())
    }

    /// Greedy generation with per-step top-3 logits, for numerical
    /// alignment against the upstream reference (see the
    /// `ovisocr2_alignment` test).
    pub fn generate_traced(
        &self,
        image: &RgbImage,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        self.generate_traced_with_prompt(image, DEFAULT_PROMPT, max_new_tokens)
    }

    pub(crate) fn generate_traced_with_prompt(
        &self,
        image: &RgbImage,
        task_prompt: &str,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        let mut step_top = Vec::new();
        let tokens = self.generate_one(image, task_prompt, max_new_tokens, Some(&mut step_top))?;
        Ok(GenerationTrace { tokens, step_top })
    }

    fn generate_one(
        &self,
        image: &RgbImage,
        task_prompt: &str,
        max_new_tokens: usize,
        step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.generate_request(
            std::slice::from_ref(image),
            task_prompt,
            max_new_tokens,
            step_top,
        )
    }

    pub(crate) fn generate_request(
        &self,
        images: &[RgbImage],
        task_prompt: &str,
        max_new_tokens: usize,
        step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.engine
            .generate_images(images, None, task_prompt, max_new_tokens, step_top)
    }

    /// Decode generated token ids and apply the official truncated-repeat cleanup.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        Ok(clean_truncated_repeats(&self.decode_tokens_raw(tokens)?))
    }

    /// Decode token ids without OvisOCR2 post-processing.
    pub fn decode_tokens_raw(&self, tokens: &[u32]) -> Result<String, Error> {
        self.engine.decode_tokens_raw(tokens)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        self.engine.tokenizer()
    }

    pub fn config(&self) -> &OvisOcr2Config {
        self.engine.config()
    }

    pub fn image_processor_config(&self) -> &OvisOcr2ImageProcessorConfig {
        &self.image_cfg
    }
}

/// Remove model-emitted visual-region image-tag blocks, matching upstream.
pub fn filter_visual_image_tags(text: &str) -> String {
    text.split("\n\n")
        .filter(|block| !block.trim().starts_with("<img src=\"images/bbox_"))
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub(crate) fn postprocess_text(text: String, keep_image_tags: bool) -> String {
    let text = if keep_image_tags {
        text
    } else {
        filter_visual_image_tags(&text)
    };
    clean_truncated_repeats(&text)
}

pub(crate) fn postprocess_recognition_text(text: String, task: RecognitionTask) -> String {
    postprocess_text(text, task == RecognitionTask::Chart)
}

// The truncated-tail cleaner is shared with Xiaomi-OCR-0 (both models'
// official post-processing carries the same heuristic); it lives in the
// render layer and is re-exported here to preserve the public path.
pub use crate::render::text::clean_truncated_repeats;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backbones::qwen3_5::vlm::{
        build_position_ids, build_prompt, build_stop_token_ids, select_greedy_token,
        validate_generation_length,
    };
    #[cfg(feature = "cuda")]
    use candle_core::DType;
    use candle_core::Tensor;

    #[test]
    fn joint_image_grids_advance_text_positions_between_images() {
        let ids = [9, 8, 42, 42, 42, 42, 42, 42, 7, 8, 42, 42, 7, 9];
        let (pos, delta) = build_position_ids(
            &ids,
            &[(1, 4, 6), (1, 2, 4)],
            2,
            42,
            MODEL_NAME,
            &Device::Cpu,
        )
        .unwrap();
        let axes = pos.to_vec3::<i64>().unwrap();
        assert_eq!(axes[0][0], [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 7, 9, 10]);
        assert_eq!(axes[1][0], [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 7, 9, 10]);
        assert_eq!(axes[2][0], [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(delta, -3);
        assert!(build_position_ids(&ids, &[(1, 4, 6)], 2, 42, MODEL_NAME, &Device::Cpu).is_err());
        let prompt = build_prompt::<OvisOcr2Config>(None, "table prompt", [6, 2]);
        assert_eq!(prompt.matches("<|vision_start|>").count(), 2);
        assert_eq!(prompt.matches("<|image_pad|>").count(), 8);
    }

    #[test]
    fn stop_tokens_include_model_and_tokenizer_eos() {
        assert_eq!(
            build_stop_token_ids(248_044, None, 248_046),
            [248_044, 248_046]
        );
        assert_eq!(build_stop_token_ids(248_044, None, 248_044), [248_044]);
    }

    #[test]
    fn greedy_argmax_prefers_the_first_tied_token() {
        let logits = Tensor::from_vec(vec![1f32, 3., 3., 2.], 4, &Device::Cpu).unwrap();
        assert_eq!(select_greedy_token(&logits, MODEL_NAME).unwrap(), 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_greedy_argmax_prefers_the_first_tied_token() -> candle_core::Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        for dtype in [DType::F32, DType::BF16] {
            let logits = Tensor::from_vec(vec![1f32, 3., 3., 2.], 4, &device)?.to_dtype(dtype)?;
            assert_eq!(select_greedy_token(&logits, MODEL_NAME).unwrap(), 1);
        }
        Ok(())
    }

    #[test]
    fn generation_length_is_checked_without_overflow() {
        validate_generation_length(775, 16_384, 262_144, MODEL_NAME).unwrap();
        assert!(validate_generation_length(775, 262_000, 262_144, MODEL_NAME).is_err());
        assert!(validate_generation_length(1, usize::MAX, usize::MAX, MODEL_NAME).is_err());
    }

    #[test]
    fn official_prompt_has_exact_no_think_framing() {
        assert_eq!(
            build_prompt::<OvisOcr2Config>(None, "read \n\t", [2]),
            build_prompt::<OvisOcr2Config>(None, "read", [2])
        );
        let prompt = build_prompt::<OvisOcr2Config>(None, DEFAULT_PROMPT, [2]);
        assert!(prompt.starts_with(
            "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>\nExtract"
        ));
        assert!(prompt.ends_with("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn layout_golden_position_ids_match_upstream() {
        let mut ids = vec![1u32; 775];
        ids[4..652].fill(248_056);
        let (positions, delta) =
            build_position_ids(&ids, &[(1, 54, 48)], 2, 248_056, MODEL_NAME, &Device::Cpu).unwrap();
        assert_eq!(delta, -621);
        let positions = positions.to_vec3::<i64>().unwrap();
        assert_eq!(positions[0][0][4], 4);
        assert_eq!(positions[1][0][651], 30);
        assert_eq!(positions[2][0][651], 27);
        assert_eq!(positions[0][0][652], 31);
        assert_eq!(positions[0][0][774], 153);
    }

    #[test]
    fn visual_image_tag_blocks_are_removed() {
        let text = "before\n\n<img src=\"images/bbox_1_2_3_4.jpg\" />\n\nafter";
        assert_eq!(filter_visual_image_tags(text), "before\n\nafter");
    }

    #[test]
    fn chart_recognition_keeps_visual_image_tags() {
        let text = "<img src=\"images/bbox_1_2_3_4.jpg\" />";
        assert_eq!(
            postprocess_recognition_text(text.to_string(), RecognitionTask::Chart),
            text
        );
    }

    #[test]
    fn mixed_recognition_tasks_filter_only_non_charts() {
        let text = "<img src=\"images/bbox_1_2_3_4.jpg\" />";
        let tasks = [
            RecognitionTask::Ocr,
            RecognitionTask::Chart,
            RecognitionTask::Table,
            RecognitionTask::Formula,
        ];
        let outputs = tasks.map(|task| postprocess_recognition_text(text.to_string(), task));

        assert_eq!(outputs, ["", text, "", ""]);
    }
}
