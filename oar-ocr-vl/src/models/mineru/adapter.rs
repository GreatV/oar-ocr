//! Region-recognition adapter for MinerU.

use super::MinerU;
use crate::api::error::{BatchResult, Error};
use crate::api::recognition::{BackendCapabilities, RecognitionBackend, RecognitionTask};
use crate::render::table::{
    CellMarkup, HtmlInput, NoTokens, OtslOptions, RowPadding, convert_otsl_to_html_with_options,
};
use crate::utils::image::resize_for_mineru;
use crate::utils::truncate_repetitive_content;
use image::RgbImage;

pub(super) fn table_options() -> OtslOptions {
    OtslOptions {
        row_padding: RowPadding::Widest,
        cell_markup: CellMarkup::EscapeAll,
        no_tokens: NoTokens::Empty,
        html_input: HtmlInput::CompletePassThrough,
        empty_fcel_is_anchor: true,
        emit_unowned_cells: true,
        trim_input: false,
        ..Default::default()
    }
}

fn prompt(task: RecognitionTask) -> &'static str {
    match task {
        RecognitionTask::Ocr => "\nText Recognition:",
        RecognitionTask::Table => "\nTable Recognition:",
        RecognitionTask::Formula => "\nFormula Recognition:",
        RecognitionTask::Chart => "\nImage Analysis:",
    }
}

fn clean(output: String) -> String {
    truncate_repetitive_content(&output, 10, 10, 10)
        .trim()
        .to_string()
}

impl RecognitionBackend for MinerU {
    fn recognize(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        max_tokens: usize,
    ) -> Result<String, Error> {
        let image = resize_for_mineru(&image, 28, 50.0);
        self.generate(&[image], &[prompt(task)], max_tokens)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::invalid_input("MinerU2.5: no result returned"))?
            .map(clean)
    }

    fn recognize_batch(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        max_tokens: usize,
    ) -> BatchResult<String> {
        self.recognize_batch_with_options(images, tasks, &crate::GenerationOptions::new(max_tokens))
    }

    fn recognize_batch_with_options(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        options: &crate::GenerationOptions,
    ) -> BatchResult<String> {
        let images: Vec<_> = images
            .iter()
            .map(|image| resize_for_mineru(image, 28, 50.0))
            .collect();
        let prompts: Vec<_> = tasks.iter().copied().map(prompt).collect();
        Ok(self
            .generate_tokens_with_options(&images, &prompts, *options)?
            .into_iter()
            .map(|tokens| self.decode_tokens(&tokens).map(clean))
            .collect())
    }

    fn mixed_task_batch_limit(&self, slots: usize) -> Option<usize> {
        self.continuous_batch_limit(slots)
    }

    fn recommended_region_batch_size(&self) -> usize {
        self.preferred_batch_size()
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            table_output_is_otsl: true,
            supports_chart: true,
            ..BackendCapabilities::default()
        }
    }

    fn postprocess_region_output(
        &self,
        label: &str,
        task: RecognitionTask,
        raw: &str,
    ) -> Option<String> {
        if task == RecognitionTask::Chart {
            let (kind, content) = super::image_analysis::parse_reply(raw, &table_options());
            let block = crate::DocumentBlock {
                block_type: kind,
                bbox: [0., 0., 1., 1.],
                angle: None,
                content: Some(content),
            };
            return Some(
                crate::pipeline::mineru_postprocess::postprocess_blocks(vec![block])
                    .into_iter()
                    .next()
                    .and_then(|block| block.content)
                    .unwrap_or_default(),
            );
        }
        if task == RecognitionTask::Table {
            return Some(super::image_analysis::wrap_table_formulas(
                &convert_otsl_to_html_with_options(raw, &table_options()),
            ));
        }
        let block = crate::DocumentBlock {
            block_type: if task == RecognitionTask::Formula {
                "equation"
            } else {
                label
            }
            .into(),
            bbox: [0., 0., 1., 1.],
            angle: None,
            content: Some(raw.into()),
        };
        Some(
            crate::pipeline::mineru_postprocess::postprocess_blocks(vec![block])
                .into_iter()
                .next()
                .and_then(|b| b.content)
                .unwrap_or_default(),
        )
    }
}
