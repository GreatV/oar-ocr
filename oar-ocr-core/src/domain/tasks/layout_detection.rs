//! Concrete task implementations for layout detection.
//!
//! This module provides the layout detection task that identifies document layout elements.

use super::validation::ensure_non_empty_images;
use crate::ConfigValidator;
use crate::core::OCRError;
use crate::core::traits::TaskDefinition;
use crate::core::traits::task::{ImageTaskInput, Task, TaskType};
use crate::processors::BoundingBox;
use crate::utils::{ScoreValidator, validate_max_value};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Bounding box merge mode for layout elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MergeBboxMode {
    /// Keep the larger bounding box
    #[default]
    Large,
    /// Merge to union of bounding boxes
    Union,
    /// Keep the smaller bounding box
    Small,
}

/// Unclip ratio configuration for layout detection.
/// Controls how bounding boxes are scaled while keeping the center fixed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UnclipRatio {
    /// Single ratio applied to both width and height
    Uniform(f32),
    /// Separate ratios for (width, height)
    Separate(f32, f32),
    /// Per-class ratios: class_id -> (width_ratio, height_ratio)
    PerClass(HashMap<usize, (f32, f32)>),
}

impl Default for UnclipRatio {
    fn default() -> Self {
        UnclipRatio::Separate(1.0, 1.0)
    }
}

/// Configuration for layout detection task.
#[derive(Debug, Clone, Serialize, Deserialize, ConfigValidator)]
pub struct LayoutDetectionConfig {
    /// Default score threshold for detection (default: 0.5, matches PaddleX's
    /// `draw_threshold: 0.5` post-NMS visibility threshold from the published
    /// `inference.yml` for the PP-DocLayout / PicoDet layout families).
    #[validate(range(min = 0.0, max = 1.0))]
    pub score_threshold: f32,
    /// Maximum number of layout elements (default: 100)
    #[validate(min = 1)]
    pub max_elements: usize,
    /// Per-class score thresholds (overrides score_threshold for specific classes)
    /// PP-StructureV3 defaults:
    /// - paragraph_title: 0.3
    /// - formula: 0.3
    /// - text: 0.4
    /// - seal: 0.45
    /// - others: 0.5
    #[serde(default)]
    pub class_thresholds: Option<HashMap<String, f32>>,
    /// Per-class bounding box merge modes
    #[serde(default)]
    pub class_merge_modes: Option<HashMap<String, MergeBboxMode>>,
    /// Enable NMS for layout detection (default: true)
    #[serde(default = "default_layout_nms")]
    pub layout_nms: bool,
    /// NMS threshold (default: 0.5)
    #[serde(default = "default_nms_threshold")]
    pub nms_threshold: f32,
    /// Unclip ratio for expanding/shrinking bounding boxes (PP-StructureV3)
    /// Default: [1.0, 1.0] (no change)
    #[serde(default)]
    pub layout_unclip_ratio: Option<UnclipRatio>,
}

fn default_layout_nms() -> bool {
    true
}

fn default_nms_threshold() -> f32 {
    0.5
}

impl Default for LayoutDetectionConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.5,
            max_elements: 100,
            class_thresholds: None,
            class_merge_modes: None,
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: None,
        }
    }
}

impl LayoutDetectionConfig {
    /// Creates a config with PP-StructureV3 default class thresholds.
    ///
    /// PP-StructureV3 uses different thresholds for different element types:
    /// - paragraph_title: 0.3
    /// - formula: 0.3
    /// - text: 0.4
    /// - seal: 0.45
    /// - others: 0.5 (default)
    pub fn with_pp_structurev3_thresholds() -> Self {
        let mut class_thresholds = HashMap::new();
        class_thresholds.insert("paragraph_title".to_string(), 0.3);
        class_thresholds.insert("formula".to_string(), 0.3);
        class_thresholds.insert("text".to_string(), 0.4);
        class_thresholds.insert("seal".to_string(), 0.45);

        Self {
            // Use the minimum of the per-class thresholds so the postprocessor doesn't drop
            // candidates before the per-class filter runs.
            score_threshold: 0.3,
            max_elements: 100,
            class_thresholds: Some(class_thresholds),
            class_merge_modes: None,
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: Some(UnclipRatio::Separate(1.0, 1.0)),
        }
    }

    /// Creates a config with PP-DocLayoutV2 default thresholds and merge modes.
    ///
    /// These defaults follow the per-class thresholds and merge-mode settings
    /// used by upstream PP-DocLayoutV2 deployments.
    ///
    /// Notes:
    /// - The postprocessor applies `score_threshold` before per-class thresholds, so we set it
    ///   to the minimum per-class threshold (0.4) to avoid dropping valid candidates early.
    /// - `class_merge_modes` is populated for all labels so merge behavior is deterministic.
    pub fn with_pp_doclayoutv2_defaults() -> Self {
        let mut class_thresholds = HashMap::new();
        class_thresholds.insert("abstract".to_string(), 0.5);
        class_thresholds.insert("algorithm".to_string(), 0.5);
        class_thresholds.insert("aside_text".to_string(), 0.5);
        class_thresholds.insert("chart".to_string(), 0.5);
        class_thresholds.insert("content".to_string(), 0.5);
        class_thresholds.insert("display_formula".to_string(), 0.4);
        class_thresholds.insert("doc_title".to_string(), 0.4);
        class_thresholds.insert("figure_title".to_string(), 0.5);
        class_thresholds.insert("footer".to_string(), 0.5);
        class_thresholds.insert("footer_image".to_string(), 0.5);
        class_thresholds.insert("footnote".to_string(), 0.5);
        class_thresholds.insert("formula_number".to_string(), 0.5);
        class_thresholds.insert("header".to_string(), 0.5);
        class_thresholds.insert("header_image".to_string(), 0.5);
        class_thresholds.insert("image".to_string(), 0.5);
        class_thresholds.insert("inline_formula".to_string(), 0.4);
        class_thresholds.insert("number".to_string(), 0.5);
        class_thresholds.insert("paragraph_title".to_string(), 0.4);
        class_thresholds.insert("reference".to_string(), 0.5);
        class_thresholds.insert("reference_content".to_string(), 0.5);
        class_thresholds.insert("seal".to_string(), 0.45);
        class_thresholds.insert("table".to_string(), 0.5);
        class_thresholds.insert("text".to_string(), 0.4);
        class_thresholds.insert("vertical_text".to_string(), 0.4);
        class_thresholds.insert("vision_footnote".to_string(), 0.5);

        let mut merge_modes = HashMap::new();
        merge_modes.insert("abstract".to_string(), MergeBboxMode::Union);
        merge_modes.insert("algorithm".to_string(), MergeBboxMode::Union);
        merge_modes.insert("aside_text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("chart".to_string(), MergeBboxMode::Large);
        merge_modes.insert("content".to_string(), MergeBboxMode::Union);
        merge_modes.insert("display_formula".to_string(), MergeBboxMode::Large);
        merge_modes.insert("doc_title".to_string(), MergeBboxMode::Large);
        merge_modes.insert("figure_title".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footer".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footer_image".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footnote".to_string(), MergeBboxMode::Union);
        merge_modes.insert("formula_number".to_string(), MergeBboxMode::Union);
        merge_modes.insert("header".to_string(), MergeBboxMode::Union);
        merge_modes.insert("header_image".to_string(), MergeBboxMode::Union);
        merge_modes.insert("image".to_string(), MergeBboxMode::Union);
        merge_modes.insert("inline_formula".to_string(), MergeBboxMode::Large);
        merge_modes.insert("number".to_string(), MergeBboxMode::Union);
        merge_modes.insert("paragraph_title".to_string(), MergeBboxMode::Large);
        merge_modes.insert("reference".to_string(), MergeBboxMode::Union);
        merge_modes.insert("reference_content".to_string(), MergeBboxMode::Union);
        merge_modes.insert("seal".to_string(), MergeBboxMode::Union);
        merge_modes.insert("table".to_string(), MergeBboxMode::Union);
        merge_modes.insert("text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("vertical_text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("vision_footnote".to_string(), MergeBboxMode::Union);

        Self {
            score_threshold: 0.4,
            max_elements: 100,
            class_thresholds: Some(class_thresholds),
            class_merge_modes: Some(merge_modes),
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: Some(UnclipRatio::Separate(1.0, 1.0)),
        }
    }

    /// Creates a config with PP-DocLayoutV3 defaults (0.3 threshold + PP-DocLayout merge modes).
    ///
    /// PP-DocLayoutV3 keeps the same label set as PP-DocLayoutV2 but uses a lower
    /// global threshold in the reference pipeline.
    pub fn with_pp_doclayoutv3_defaults() -> Self {
        let mut merge_modes = HashMap::new();
        merge_modes.insert("abstract".to_string(), MergeBboxMode::Union);
        merge_modes.insert("algorithm".to_string(), MergeBboxMode::Union);
        merge_modes.insert("aside_text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("chart".to_string(), MergeBboxMode::Large);
        merge_modes.insert("content".to_string(), MergeBboxMode::Union);
        merge_modes.insert("display_formula".to_string(), MergeBboxMode::Large);
        merge_modes.insert("doc_title".to_string(), MergeBboxMode::Large);
        merge_modes.insert("figure_title".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footer".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footer_image".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footnote".to_string(), MergeBboxMode::Union);
        merge_modes.insert("formula_number".to_string(), MergeBboxMode::Union);
        merge_modes.insert("header".to_string(), MergeBboxMode::Union);
        merge_modes.insert("header_image".to_string(), MergeBboxMode::Union);
        merge_modes.insert("image".to_string(), MergeBboxMode::Union);
        merge_modes.insert("inline_formula".to_string(), MergeBboxMode::Large);
        merge_modes.insert("number".to_string(), MergeBboxMode::Union);
        merge_modes.insert("paragraph_title".to_string(), MergeBboxMode::Large);
        merge_modes.insert("reference".to_string(), MergeBboxMode::Union);
        merge_modes.insert("reference_content".to_string(), MergeBboxMode::Union);
        merge_modes.insert("seal".to_string(), MergeBboxMode::Union);
        merge_modes.insert("table".to_string(), MergeBboxMode::Union);
        merge_modes.insert("text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("vertical_text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("vision_footnote".to_string(), MergeBboxMode::Union);

        Self {
            score_threshold: 0.3,
            max_elements: 100,
            class_thresholds: None,
            class_merge_modes: Some(merge_modes),
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: Some(UnclipRatio::Separate(1.0, 1.0)),
        }
    }

    /// Creates a config with PP-DocLayoutV4 defaults, matching PaddleX's
    /// `PaddleOCR-VL-1.8` pipeline: a 0.3 threshold, layout NMS, the
    /// PP-DocLayout merge modes and a unit unclip ratio, which are the
    /// PP-DocLayoutV3 values.
    pub fn with_pp_doclayoutv4_defaults() -> Self {
        Self::with_pp_doclayoutv3_defaults()
    }

    /// Creates a config with PP-StructureV3 default thresholds, merge modes, and unclip ratio.
    ///
    /// Merge modes follow standard configuration:
    /// - "large": paragraph_title, image, formula, chart
    /// - "union": all other PP-DocLayout_plus-L classes
    pub fn with_pp_structurev3_defaults() -> Self {
        let mut cfg = Self::with_pp_structurev3_thresholds();

        let mut merge_modes = HashMap::new();
        merge_modes.insert("paragraph_title".to_string(), MergeBboxMode::Large);
        merge_modes.insert("image".to_string(), MergeBboxMode::Large);
        merge_modes.insert("text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("number".to_string(), MergeBboxMode::Union);
        merge_modes.insert("abstract".to_string(), MergeBboxMode::Union);
        merge_modes.insert("content".to_string(), MergeBboxMode::Union);
        merge_modes.insert("figure_table_chart_title".to_string(), MergeBboxMode::Union);
        merge_modes.insert("formula".to_string(), MergeBboxMode::Large);
        merge_modes.insert("table".to_string(), MergeBboxMode::Union);
        merge_modes.insert("reference".to_string(), MergeBboxMode::Union);
        merge_modes.insert("doc_title".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footnote".to_string(), MergeBboxMode::Union);
        merge_modes.insert("header".to_string(), MergeBboxMode::Union);
        merge_modes.insert("algorithm".to_string(), MergeBboxMode::Union);
        merge_modes.insert("footer".to_string(), MergeBboxMode::Union);
        merge_modes.insert("seal".to_string(), MergeBboxMode::Union);
        merge_modes.insert("chart".to_string(), MergeBboxMode::Large);
        merge_modes.insert("formula_number".to_string(), MergeBboxMode::Union);
        merge_modes.insert("aside_text".to_string(), MergeBboxMode::Union);
        merge_modes.insert("reference_content".to_string(), MergeBboxMode::Union);

        cfg.class_merge_modes = Some(merge_modes);
        cfg.layout_unclip_ratio = Some(UnclipRatio::Separate(1.0, 1.0));
        cfg
    }

    /// Gets the threshold for a specific class.
    ///
    /// Returns the class-specific threshold if configured, otherwise the default threshold.
    pub fn get_class_threshold(&self, class_name: &str) -> f32 {
        self.class_thresholds
            .as_ref()
            .and_then(|thresholds| thresholds.get(class_name).copied())
            .unwrap_or(self.score_threshold)
    }

    /// Gets the merge mode for a specific class.
    ///
    /// Returns the class-specific merge mode if configured, otherwise Large (default).
    pub fn get_class_merge_mode(&self, class_name: &str) -> MergeBboxMode {
        self.class_merge_modes
            .as_ref()
            .and_then(|modes| modes.get(class_name).copied())
            .unwrap_or(MergeBboxMode::Large)
    }
}

/// A detected layout element from the layout detection model.
///
/// This represents the raw output from layout detection before conversion
/// to the final `LayoutElement` in `domain::structure`.
#[derive(Debug, Clone)]
pub struct LayoutDetectionElement {
    /// Bounding box of the element
    pub bbox: BoundingBox,
    /// Type of layout element (raw string label from model)
    pub element_type: String,
    /// Confidence score (0.0 to 1.0)
    pub score: f32,
}

/// Output from layout detection task.
#[derive(Debug, Clone)]
pub struct LayoutDetectionOutput {
    /// Detected layout elements per image
    pub elements: Vec<Vec<LayoutDetectionElement>>,
    /// Whether elements are already sorted by reading order (e.g., from PP-DocLayoutV2)
    ///
    /// When `true`, downstream consumers can skip reading order sorting algorithms
    /// as the elements are already in the correct reading order based on model output.
    pub is_reading_order_sorted: bool,
}

impl LayoutDetectionOutput {
    /// Creates an empty layout detection output.
    pub fn empty() -> Self {
        Self {
            elements: Vec::new(),
            is_reading_order_sorted: false,
        }
    }

    /// Creates a layout detection output with the given capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            elements: Vec::with_capacity(capacity),
            is_reading_order_sorted: false,
        }
    }

    /// Sets the reading order sorted flag.
    pub fn with_reading_order_sorted(mut self, sorted: bool) -> Self {
        self.is_reading_order_sorted = sorted;
        self
    }
}

/// Page geometry predicted by layout models with a deformation head
/// (PP-DocLayoutV4's `warp_params`).
///
/// The values describe the correction that rectifies the page as the model
/// saw it, squashed to its square input: `roll` and `shear` in degrees, `kx`
/// and `ky` the perspective (keystone) terms. Field names match
/// `oar_ocr_vl::PageDeformation`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PageDeformation {
    /// Rotation in degrees, in `[-180, 180)`.
    pub roll: f32,
    /// Confidence of the predicted quarter turn, in `[0, 1]`.
    pub quadrant_conf: f32,
    /// Horizontal shear in degrees.
    pub shear: f32,
    /// Horizontal perspective term.
    pub kx: f32,
    /// Vertical perspective term.
    pub ky: f32,
}

impl PageDeformation {
    /// Creates a page deformation from its components.
    pub fn new(roll: f32, quadrant_conf: f32, shear: f32, kx: f32, ky: f32) -> Self {
        Self {
            roll,
            quadrant_conf,
            shear,
            kx,
            ky,
        }
    }

    /// Reads PaddleX's `warp_params` order: `[roll, quadrant_conf, shear, kx, ky]`.
    pub fn from_warp_params(params: [f32; 5]) -> Self {
        let [roll, quadrant_conf, shear, kx, ky] = params;
        Self::new(roll, quadrant_conf, shear, kx, ky)
    }

    /// Returns PaddleX's `warp_params` order: `[roll, quadrant_conf, shear, kx, ky]`.
    pub fn to_warp_params(&self) -> [f32; 5] {
        [self.roll, self.quadrant_conf, self.shear, self.kx, self.ky]
    }
}

/// [`LayoutDetectionOutput`] plus the page geometry of models that predict it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LayoutDetectionDetailedOutput {
    /// Detected layout elements per image.
    pub elements: Vec<Vec<LayoutDetectionElement>>,
    /// Whether elements are already sorted by reading order.
    pub is_reading_order_sorted: bool,
    /// Page geometry per image; `None` for models without a deformation head.
    pub page_deformations: Vec<Option<PageDeformation>>,
}

impl LayoutDetectionDetailedOutput {
    /// Wraps an output whose model predicts no page geometry.
    pub fn from_output(output: LayoutDetectionOutput) -> Self {
        Self {
            page_deformations: vec![None; output.elements.len()],
            elements: output.elements,
            is_reading_order_sorted: output.is_reading_order_sorted,
        }
    }

    /// Drops the page geometry.
    pub fn into_output(self) -> LayoutDetectionOutput {
        LayoutDetectionOutput {
            elements: self.elements,
            is_reading_order_sorted: self.is_reading_order_sorted,
        }
    }
}

impl TaskDefinition for LayoutDetectionOutput {
    const TASK_NAME: &'static str = "layout_detection";
    const TASK_DOC: &'static str = "Layout detection/analysis";

    fn empty() -> Self {
        LayoutDetectionOutput::empty()
    }
}

/// Layout detection task implementation.
#[derive(Debug, Default)]
pub struct LayoutDetectionTask {
    config: LayoutDetectionConfig,
}

impl LayoutDetectionTask {
    /// Creates a new layout detection task.
    pub fn new(config: LayoutDetectionConfig) -> Self {
        Self { config }
    }
}

impl Task for LayoutDetectionTask {
    type Config = LayoutDetectionConfig;
    type Input = ImageTaskInput;
    type Output = LayoutDetectionOutput;

    fn task_type(&self) -> TaskType {
        TaskType::LayoutDetection
    }

    fn validate_input(&self, input: &Self::Input) -> Result<(), OCRError> {
        ensure_non_empty_images(&input.images, "No images provided for layout detection")?;

        Ok(())
    }

    fn validate_output(&self, output: &Self::Output) -> Result<(), OCRError> {
        let validator = ScoreValidator::new_unit_range("score");

        for (idx, elements) in output.elements.iter().enumerate() {
            // Validate element count
            validate_max_value(
                elements.len(),
                self.config.max_elements,
                "element count",
                &format!("Image {}", idx),
            )?;

            // Validate scores
            let scores: Vec<f32> = elements.iter().map(|e| e.score).collect();
            validator.validate_scores_with(&scores, |elem_idx| {
                format!("Image {}, element {}", idx, elem_idx)
            })?;
        }

        Ok(())
    }

    fn empty_output(&self) -> Self::Output {
        LayoutDetectionOutput::empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processors::Point;
    use image::RgbImage;

    #[test]
    fn test_layout_detection_task_creation() {
        let task = LayoutDetectionTask::default();
        assert_eq!(task.task_type(), TaskType::LayoutDetection);
    }

    #[test]
    fn test_input_validation() {
        let task = LayoutDetectionTask::default();

        // Empty images should fail
        let empty_input = ImageTaskInput::new(vec![]);
        assert!(task.validate_input(&empty_input).is_err());

        // Valid images should pass
        let valid_input = ImageTaskInput::new(vec![RgbImage::new(100, 100)]);
        assert!(task.validate_input(&valid_input).is_ok());
    }

    #[test]
    fn test_output_validation() {
        let task = LayoutDetectionTask::default();

        // Valid output should pass
        let box1 = BoundingBox::new(vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ]);
        let element = LayoutDetectionElement {
            bbox: box1,
            element_type: "text".to_string(),
            score: 0.95,
        };
        let output = LayoutDetectionOutput {
            elements: vec![vec![element]],
            is_reading_order_sorted: false,
        };
        assert!(task.validate_output(&output).is_ok());
    }
}
