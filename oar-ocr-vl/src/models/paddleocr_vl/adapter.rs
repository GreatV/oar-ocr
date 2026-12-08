//! Region-recognition adapter for the model-independent pipeline API.

use super::{PaddleOcrVl, PaddleOcrVlTask};
use crate::api::error::{BatchResult, Error};
use crate::api::recognition::{BackendCapabilities, RecognitionBackend, RecognitionTask};
use image::RgbImage;

fn task(task: RecognitionTask) -> PaddleOcrVlTask {
    match task {
        RecognitionTask::Ocr => PaddleOcrVlTask::Ocr,
        RecognitionTask::Table => PaddleOcrVlTask::Table,
        RecognitionTask::Formula => PaddleOcrVlTask::Formula,
        RecognitionTask::Chart => PaddleOcrVlTask::Chart,
    }
}

impl RecognitionBackend for PaddleOcrVl {
    fn doc_parser_profile(&self) -> crate::DocParserProfile {
        use crate::api::recognition::{
            AuxiliaryLabelAction, AuxiliaryLabelRule, EmptyLayoutBehavior,
        };
        let ignored = crate::render::markdown::default_markdown_ignore_labels();
        let mut blockers: Vec<String> = ["image", "header_image", "footer_image", "seal", "table"]
            .map(str::to_string)
            .into();
        if !self.use_chart_recognition {
            blockers.push("chart".into());
        }
        crate::DocParserProfile {
            table_figure_tokens: true,
            skip_auxiliary_regions: false,
            merge_blocker_labels: Some(blockers),
            auxiliary_labels: ignored
                .iter()
                .map(|label| AuxiliaryLabelRule {
                    label: label.clone(),
                    action: AuxiliaryLabelAction::HideAtRender,
                })
                .collect(),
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
            "image" | "header_image" | "footer_image" => None,
            _ => suggested,
        }
    }

    fn recognize(
        &self,
        image: RgbImage,
        requested: RecognitionTask,
        max_tokens: usize,
    ) -> Result<String, Error> {
        let task = task(requested);
        self.generate_pipeline_raw(&[image], &[task], crate::GenerationOptions::new(max_tokens))?
            .into_iter()
            .next()
            .ok_or_else(|| Error::invalid_input("PaddleOCR-VL: no result returned"))?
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
        let tasks: Vec<_> = tasks.iter().copied().map(task).collect();
        self.generate_pipeline_raw(&images, &tasks, *options)
    }

    fn mixed_task_batch_limit(&self, slots: usize) -> Option<usize> {
        self.continuous_batch_limit(slots)
    }

    fn recommended_region_batch_size(&self) -> usize {
        self.preferred_batch_size()
    }

    fn recognition_batch_key(&self, image: &RgbImage, _task: RecognitionTask) -> u64 {
        PaddleOcrVl::recognition_batch_key(self, image).unwrap_or(0)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            preprocess_formula_margin: true,
            table_output_is_otsl: true,
            supports_chart: self.use_chart_recognition,
            truncate_repetitive_output: false,
        }
    }

    fn postprocess_region_output(
        &self,
        label: &str,
        task: RecognitionTask,
        raw: &str,
    ) -> Option<String> {
        Some(format_region(label, task, raw))
    }
}

fn format_region(label: &str, task: RecognitionTask, raw: &str) -> String {
    let text = crate::render::paddlex::region_output(label, task, raw);
    if task == RecognitionTask::Chart {
        format_chart(&text)
    } else {
        text
    }
}

fn format_chart(text: &str) -> String {
    // PaddleX markdown_format_funcs.format_chart2html_table (Apache-2.0).
    let mut lines = text.split('\n');
    let mut html =
        String::from("<table border=1 style='margin: auto; width: max-content;'>\n  <thead><tr>");
    for cell in lines.next().unwrap_or_default().split('|') {
        html.push_str(&format!(
            "<th style='text-align: center;'>{}</th>",
            cell.trim()
        ));
    }
    html.push_str("</tr></thead>\n  <tbody>\n");
    for line in lines {
        html.push_str("    <tr>");
        for cell in line.split('|') {
            html.push_str(&format!(
                "<td style='text-align: center;'>{}</td>",
                cell.trim()
            ));
        }
        html.push_str("</tr>\n");
    }
    html.push_str("  </tbody>\n</table>");
    html
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_cleanup_preserves_newlines_and_observes_task_length_gates() {
        assert_eq!(
            format_region(
                "display_formula",
                RecognitionTask::Formula,
                "\\[a\\\\\n+b\\]"
            ),
            " $$ a\\\\\n+b $$ "
        );
        assert_eq!(
            format_region("text", RecognitionTask::Ocr, "a...._____"),
            "a...._____"
        );
        assert_eq!(
            format_region("formula_number", RecognitionTask::Ocr, r"\(1\)"),
            "  1 "
        );
        assert!(
            format_region("table", RecognitionTask::Table, "<fcel>\\(x\\)<nl>").contains("$ x $")
        );
        assert!(
            format_region("chart", RecognitionTask::Chart, "Year | Value\n2024 | 7")
                .contains("<td style='text-align: center;'>7</td>")
        );
    }
}
