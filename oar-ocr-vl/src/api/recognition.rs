//! Model-independent contracts for cropped-region recognition.

use crate::api::error::{BatchResult, Error};
use crate::api::generation::GenerationOptions;
use crate::pipeline::crop::CropOptions;
use image::RgbImage;

pub use super::recognition_profile::{
    AuxiliaryLabelAction, AuxiliaryLabelRule, DocParserOptions, DocParserProfile,
    EmptyLayoutBehavior, FormulaNumberComposition, RegionErrorBehavior,
};

/// Region-recognition behavior consumed by the pipeline scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub table_output_is_otsl: bool,
    pub preprocess_formula_margin: bool,
    pub truncate_repetitive_output: bool,
    /// Whether the backend can recognize chart regions. Backends whose
    /// prompts ignore figures set this to `false`; the parser then leaves
    /// chart regions unrecognized instead of collecting empty output.
    pub supports_chart: bool,
}

impl Default for BackendCapabilities {
    fn default() -> Self {
        Self {
            table_output_is_otsl: false,
            preprocess_formula_margin: false,
            truncate_repetitive_output: false,
            supports_chart: true,
        }
    }
}

/// Semantic task requested for a detected document region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecognitionTask {
    /// General OCR/text recognition.
    Ocr,
    /// Table structure recognition.
    Table,
    /// Formula recognition.
    Formula,
    /// Chart recognition.
    Chart,
}

/// A model adapter that recognizes cropped document regions.
///
/// Backends supply recognition requests and parameters for the shared parser.
pub trait RecognitionBackend {
    /// Supply a page transform run once before layout detection.
    fn page_preprocessor(&self) -> Option<&dyn crate::PagePreprocessor> {
        None
    }

    /// Supply document defaults as behavior parameters.
    fn doc_parser_profile(&self) -> DocParserProfile {
        DocParserProfile::default()
    }

    /// Return a label-specific token budget; None uses the profile default.
    fn region_token_budget(&self, _label: &str, _task: RecognitionTask) -> Option<usize> {
        None
    }

    /// Generate text/content for one cropped image region.
    fn recognize(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        max_tokens: usize,
    ) -> Result<String, Error>;

    /// Recognize one region using the extensible generation options contract.
    fn recognize_with_options(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        options: &GenerationOptions,
    ) -> Result<String, Error> {
        self.recognize(image, task, options.max_new_tokens)
    }

    /// Generate content for multiple cropped regions.
    ///
    /// Backends with native batching should override this method. The outer
    /// result represents a batch-level failure; inner results retain per-item
    /// decode or post-processing failures.
    fn recognize_batch(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        max_tokens: usize,
    ) -> BatchResult<String> {
        if images.len() != tasks.len() {
            return Err(Error::invalid_input(format!(
                "region batch: images count ({}) != tasks count ({})",
                images.len(),
                tasks.len()
            )));
        }
        Ok(images
            .into_iter()
            .zip(tasks.iter().copied())
            .map(|(image, task)| self.recognize(image, task, max_tokens))
            .collect())
    }

    /// Recognize a region batch using the extensible generation options contract.
    fn recognize_batch_with_options(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        options: &GenerationOptions,
    ) -> BatchResult<String> {
        self.recognize_batch(images, tasks, options.max_new_tokens)
    }

    /// Refine the scheduled task using the layout's original semantic label.
    /// Returning `None` leaves the region unrecognized.
    fn recognition_task_for_label(
        &self,
        _label: &str,
        suggested: Option<RecognitionTask>,
    ) -> Option<RecognitionTask> {
        suggested
    }

    /// Recognize labeled regions, allowing model-native prompts and token
    /// budgets without adding every model task to the shared task enum.
    fn recognize_labeled_batch_with_options(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        labels: &[&str],
        options: &GenerationOptions,
    ) -> BatchResult<String> {
        if labels.len() != tasks.len() {
            return Err(Error::invalid_input("region label and task counts differ"));
        }
        self.recognize_batch_with_options(images, tasks, options)
    }

    /// Optionally predict a reading-order permutation for detected regions.
    /// Boxes use source-image pixels. `None` preserves the detector's order.
    fn predict_reading_order(
        &self,
        _image: &RgbImage,
        _regions: &[crate::document::structure::LayoutElement],
        _max_tokens: usize,
    ) -> Result<Option<Vec<usize>>, Error> {
        Ok(None)
    }

    /// Whether adjacent text crops may be merged into one recognition request.
    fn merge_adjacent_text_regions(&self) -> bool {
        true
    }

    /// Optionally replace a plain, unrectified region crop using neighboring geometry.
    /// Return None to use the standard crop path for the requested geometry.
    fn crop_unrectified(
        &self,
        _image: &RgbImage,
        _index: usize,
        _elements: &[crate::LayoutElement],
        _polygons: &[Option<crate::geometry::BoundingBox>],
        _crop: &CropOptions,
    ) -> Option<Result<RgbImage, Error>> {
        None
    }

    /// Render a model-specific Markdown projection without changing the recognized blocks.
    /// The parser supplies the effective label filters and formula number placement.
    fn page_markdown(
        &self,
        _elements: &[crate::LayoutElement],
        _size: Option<(u32, u32)>,
        _ignored: &[String],
        _formula_numbers: FormulaNumberComposition,
    ) -> Option<String> {
        None
    }

    /// Supply model-native final formatting for one region. `None` uses the
    /// shared task formatter; `Some` preserves the backend's returned markup.
    fn postprocess_region_output(
        &self,
        _label: &str,
        _task: RecognitionTask,
        _raw: &str,
    ) -> Option<String> {
        None
    }

    /// Preferred number of compatible regions per request unless the caller overrides it.
    fn recommended_region_batch_size(&self) -> usize {
        1
    }

    /// Maximum compatible crops in one mixed-task call with the given live-slot cap.
    /// Returning `None` keeps same-task, fixed-size batches.
    fn mixed_task_batch_limit(&self, _slots: usize) -> Option<usize> {
        None
    }

    /// Stable grouping key for requests with compatible prepared shapes.
    fn recognition_batch_key(&self, _image: &RgbImage, _task: RecognitionTask) -> u64 {
        0
    }

    /// Describe preprocessing and output-format requirements declaratively.
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }
}

impl<T: RecognitionBackend + ?Sized> RecognitionBackend for &T {
    fn recommended_region_batch_size(&self) -> usize {
        (**self).recommended_region_batch_size()
    }

    fn mixed_task_batch_limit(&self, slots: usize) -> Option<usize> {
        (**self).mixed_task_batch_limit(slots)
    }

    fn page_preprocessor(&self) -> Option<&dyn crate::PagePreprocessor> {
        (**self).page_preprocessor()
    }

    fn doc_parser_profile(&self) -> DocParserProfile {
        (**self).doc_parser_profile()
    }

    fn region_token_budget(&self, label: &str, task: RecognitionTask) -> Option<usize> {
        (**self).region_token_budget(label, task)
    }

    fn recognize(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        max_tokens: usize,
    ) -> Result<String, Error> {
        (**self).recognize(image, task, max_tokens)
    }

    fn recognize_with_options(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        options: &GenerationOptions,
    ) -> Result<String, Error> {
        (**self).recognize_with_options(image, task, options)
    }

    fn recognize_batch(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        max_tokens: usize,
    ) -> BatchResult<String> {
        (**self).recognize_batch(images, tasks, max_tokens)
    }

    fn recognize_batch_with_options(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        options: &GenerationOptions,
    ) -> BatchResult<String> {
        (**self).recognize_batch_with_options(images, tasks, options)
    }

    fn recognition_task_for_label(
        &self,
        label: &str,
        suggested: Option<RecognitionTask>,
    ) -> Option<RecognitionTask> {
        (**self).recognition_task_for_label(label, suggested)
    }

    fn recognize_labeled_batch_with_options(
        &self,
        images: Vec<RgbImage>,
        tasks: &[RecognitionTask],
        labels: &[&str],
        options: &GenerationOptions,
    ) -> BatchResult<String> {
        (**self).recognize_labeled_batch_with_options(images, tasks, labels, options)
    }

    fn predict_reading_order(
        &self,
        image: &RgbImage,
        regions: &[crate::document::structure::LayoutElement],
        max_tokens: usize,
    ) -> Result<Option<Vec<usize>>, Error> {
        (**self).predict_reading_order(image, regions, max_tokens)
    }

    fn merge_adjacent_text_regions(&self) -> bool {
        (**self).merge_adjacent_text_regions()
    }

    fn crop_unrectified(
        &self,
        image: &RgbImage,
        index: usize,
        elements: &[crate::LayoutElement],
        polygons: &[Option<crate::geometry::BoundingBox>],
        crop: &CropOptions,
    ) -> Option<Result<RgbImage, Error>> {
        (**self).crop_unrectified(image, index, elements, polygons, crop)
    }

    fn page_markdown(
        &self,
        elements: &[crate::LayoutElement],
        size: Option<(u32, u32)>,
        ignored: &[String],
        formula_numbers: FormulaNumberComposition,
    ) -> Option<String> {
        (**self).page_markdown(elements, size, ignored, formula_numbers)
    }

    fn postprocess_region_output(
        &self,
        label: &str,
        task: RecognitionTask,
        raw: &str,
    ) -> Option<String> {
        (**self).postprocess_region_output(label, task, raw)
    }

    fn recognition_batch_key(&self, image: &RgbImage, task: RecognitionTask) -> u64 {
        (**self).recognition_batch_key(image, task)
    }

    fn capabilities(&self) -> BackendCapabilities {
        (**self).capabilities()
    }
}

/// Metal can compact any live width. CUDA graphs use the incoming batch size
/// to choose a fixed bucket, so respect a smaller override before graph capture.
pub(crate) fn continuous_batch_limit(
    device: &candle_core::Device,
    preferred: usize,
    slots: usize,
) -> Option<usize> {
    (preferred > 1 && slots > 1).then(|| {
        if device.is_cuda() && slots < preferred {
            slots
        } else {
            slots.min(8) * 8
        }
    })
}
