//! Region recognition for the document parser, following the VenusOCR SDK: the PaddleX 3.6 PaddleOCR-VL pipeline
//! with VenusOCR's prompts, and chart and seal regions kept as images.

use super::{MODEL_NAME, VenusOcr, VenusOcrTask};
use crate::api::error::{BatchResult, Error};
use crate::api::recognition::{BackendCapabilities, RecognitionBackend, RecognitionTask};
use image::RgbImage;

/// Pixel bounds the SDK requests for every region (`DEFAULT_MIN_PIXELS`, `DEFAULT_MAX_PIXELS`).
const REGION_PIXELS: (u32, u32) = (112_896, 1_003_520);

fn task(task: RecognitionTask) -> Result<VenusOcrTask, Error> {
    match task {
        RecognitionTask::Ocr => Ok(VenusOcrTask::Text),
        RecognitionTask::Table => Ok(VenusOcrTask::Table),
        RecognitionTask::Formula => Ok(VenusOcrTask::Formula),
        RecognitionTask::Chart => Err(Error::invalid_input(format!(
            "{MODEL_NAME} does not recognize charts"
        ))),
    }
}

impl RecognitionBackend for VenusOcr {
    fn doc_parser_profile(&self) -> crate::DocParserProfile {
        use crate::api::recognition::EmptyLayoutBehavior;
        let blockers = [
            "image",
            "header_image",
            "footer_image",
            "chart",
            "seal",
            "table",
        ]
        .map(str::to_string)
        .into();
        // The SDK's `config.yaml` renders plain Markdown (`pretty_markdown: false`) and ignores no labels
        // (`markdown_ignore_labels: []`); formula numbers have no Markdown handler there.
        crate::DocParserProfile {
            table_figure_tokens: true,
            skip_auxiliary_regions: false,
            merge_blocker_labels: Some(blockers),
            markdown_pretty: false,
            markdown_ignore_labels: vec!["formula_number".into()],
            empty_layout: EmptyLayoutBehavior::Empty,
            crop: crate::pipeline::crop::CropOptions::default()
                .with_shape_mode(crate::pipeline::layout::LayoutShapeMode::Auto),
            layout: Some(crate::pipeline::layout::LayoutPostprocessOptions::paddlex()),
            render_style: crate::render::markdown::RenderStyle::default()
                .with_skip_empty_chunks(true)
                .with_normalize_vision_footnotes(true),
            table: crate::render::paddlex::table_options(),
            ..Default::default()
        }
    }

    fn recognition_task_for_label(
        &self,
        label: &str,
        suggested: Option<RecognitionTask>,
    ) -> Option<RecognitionTask> {
        match label {
            "image" | "header_image" | "footer_image" | "chart" | "seal" => None,
            _ => suggested.filter(|task| *task != RecognitionTask::Chart),
        }
    }

    fn recognize(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        max_tokens: usize,
    ) -> Result<String, Error> {
        self.recognize_batch(vec![image], &[task], max_tokens)?
            .pop()
            .ok_or_else(|| Error::invalid_input(format!("{MODEL_NAME}: no result returned")))?
    }

    fn recognize_batch(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        max_tokens: usize,
    ) -> BatchResult<String> {
        let tasks = tasks
            .iter()
            .map(|&requested| task(requested))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self
            .generate_with_pixels(&images, &tasks, max_tokens, REGION_PIXELS)?
            .iter()
            .map(|tokens| self.decode_tokens(tokens))
            .collect())
    }

    fn recognition_batch_key(&self, image: &RgbImage, requested: RecognitionTask) -> u64 {
        task(requested)
            .ok()
            .and_then(|task| self.prompt_len(image, task, REGION_PIXELS))
            .map_or(0, |len| len as u64)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            preprocess_formula_margin: true,
            table_output_is_otsl: true,
            supports_chart: false,
            truncate_repetitive_output: false,
        }
    }

    fn postprocess_region_output(
        &self,
        label: &str,
        task: RecognitionTask,
        raw: &str,
    ) -> Option<String> {
        Some(crate::render::paddlex::region_output(label, task, raw))
    }
}
