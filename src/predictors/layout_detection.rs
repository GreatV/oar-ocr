//! Layout Detection Predictor
//!
//! Detects document layout elements using PicoDet, RT-DETR, or PP-DocLayout (V1/V2/V3/V4).

use std::borrow::Cow;
use std::collections::HashMap;

use image::RgbImage;
use ndarray::Axis;
use serde::{Deserialize, Serialize};

use super::pp_doclayout_v4::{self, V4Image, V4Params};
use crate::core::config::{ModelInferenceConfig, OrtSessionConfig};
use crate::core::inference::OrtInfer;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::detection::scale_aware_detector::{
    PP_DOCLAYOUT_V4_ROW_LEN, PpDocLayoutV4Outputs,
};
use crate::models::detection::{
    PPDocLayoutModel, PPDocLayoutModelBuilder, PPDocLayoutPreprocessConfig, PicoDetModel,
    PicoDetModelBuilder, PicoDetPostprocessConfig, RTDetrModel, RTDetrModelBuilder,
    RTDetrPostprocessConfig,
};
use crate::processors::{BoundingBox, ImageScaleInfo, LayoutPostProcess, apply_nms_with_merge};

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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UnclipRatio {
    /// Single ratio applied to both width and height
    Uniform(f32),
    /// Separate ratios for (width, height)
    Separate(f32, f32),
    /// Per-class ratios: `class_id -> (width_ratio, height_ratio)`
    PerClass(HashMap<usize, (f32, f32)>),
}

impl Default for UnclipRatio {
    fn default() -> Self {
        Self::Separate(1.0, 1.0)
    }
}

/// Page geometry predicted by layout models with a deformation head (PP-DocLayoutV4's `warp_params`).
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
    pub fn new(roll: f32, quadrant_conf: f32, shear: f32, kx: f32, ky: f32) -> Self {
        Self {
            roll,
            quadrant_conf,
            shear,
            kx,
            ky,
        }
    }

    pub fn from_warp_params(params: [f32; 5]) -> Self {
        let [roll, quadrant_conf, shear, kx, ky] = params;
        Self::new(roll, quadrant_conf, shear, kx, ky)
    }

    pub fn to_warp_params(&self) -> [f32; 5] {
        [self.roll, self.quadrant_conf, self.shear, self.kx, self.ky]
    }
}

/// Configuration for layout detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutDetectionConfig {
    /// Default score threshold for detection (default: 0.5)
    pub score_threshold: f32,
    /// Maximum number of layout elements per image (default: 100)
    pub max_elements: usize,
    /// Per-class score thresholds (overrides `score_threshold` for specific classes)
    #[serde(default)]
    pub class_thresholds: Option<HashMap<String, f32>>,
    /// Per-class bounding box merge modes
    #[serde(default)]
    pub class_merge_modes: Option<HashMap<String, MergeBboxMode>>,
    /// Enable NMS for layout detection (default: true)
    #[serde(default = "default_layout_nms")]
    pub layout_nms: bool,
    /// NMS IoU threshold (default: 0.5)
    #[serde(default = "default_nms_threshold")]
    pub nms_threshold: f32,
    /// Unclip ratio for expanding/shrinking bounding boxes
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

const DOCLAYOUT_V2_LARGE_MERGE_CLASSES: &[&str] = &[
    "chart",
    "display_formula",
    "doc_title",
    "inline_formula",
    "paragraph_title",
];

fn doclayout_v2_merge_modes() -> HashMap<String, MergeBboxMode> {
    DOCLAYOUT_V2_LABELS
        .iter()
        .map(|&label| {
            let mode = if DOCLAYOUT_V2_LARGE_MERGE_CLASSES.contains(&label) {
                MergeBboxMode::Large
            } else {
                MergeBboxMode::Union
            };
            (label.to_string(), mode)
        })
        .collect()
}

impl LayoutDetectionConfig {
    /// Sets the default score threshold.
    pub fn with_score_threshold(mut self, score_threshold: f32) -> Self {
        self.score_threshold = score_threshold;
        self
    }

    /// Sets the maximum number of layout elements per image.
    pub fn with_max_elements(mut self, max_elements: usize) -> Self {
        self.max_elements = max_elements;
        self
    }

    /// Sets per-class score thresholds, keyed by class label.
    pub fn with_class_thresholds(mut self, class_thresholds: HashMap<String, f32>) -> Self {
        self.class_thresholds = Some(class_thresholds);
        self
    }

    /// Sets per-class bounding box merge modes, keyed by class label.
    pub fn with_class_merge_modes(
        mut self,
        class_merge_modes: HashMap<String, MergeBboxMode>,
    ) -> Self {
        self.class_merge_modes = Some(class_merge_modes);
        self
    }

    /// Enables or disables NMS.
    pub fn with_layout_nms(mut self, layout_nms: bool) -> Self {
        self.layout_nms = layout_nms;
        self
    }

    /// Sets the NMS IoU threshold.
    pub fn with_nms_threshold(mut self, nms_threshold: f32) -> Self {
        self.nms_threshold = nms_threshold;
        self
    }

    /// Sets the unclip ratio for expanding or shrinking bounding boxes.
    pub fn with_layout_unclip_ratio(mut self, layout_unclip_ratio: UnclipRatio) -> Self {
        self.layout_unclip_ratio = Some(layout_unclip_ratio);
        self
    }

    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("max_elements", self.max_elements, 1)
    }

    /// PP-StructureV3 default per-class thresholds.
    pub fn with_pp_structurev3_thresholds() -> Self {
        let class_thresholds = [
            ("paragraph_title", 0.3),
            ("formula", 0.3),
            ("text", 0.4),
            ("seal", 0.45),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        Self {
            score_threshold: 0.3,
            max_elements: 100,
            class_thresholds: Some(class_thresholds),
            class_merge_modes: None,
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: Some(UnclipRatio::Separate(1.0, 1.0)),
        }
    }

    /// PP-StructureV3 default thresholds, merge modes, and unclip ratio.
    pub fn with_pp_structurev3_defaults() -> Self {
        let mut cfg = Self::with_pp_structurev3_thresholds();
        const LARGE: &[&str] = &["paragraph_title", "image", "formula", "chart"];
        const CLASSES: &[&str] = &[
            "paragraph_title",
            "image",
            "text",
            "number",
            "abstract",
            "content",
            "figure_table_chart_title",
            "formula",
            "table",
            "reference",
            "doc_title",
            "footnote",
            "header",
            "algorithm",
            "footer",
            "seal",
            "chart",
            "formula_number",
            "aside_text",
            "reference_content",
        ];
        cfg.class_merge_modes = Some(
            CLASSES
                .iter()
                .map(|&c| {
                    let mode = if LARGE.contains(&c) {
                        MergeBboxMode::Large
                    } else {
                        MergeBboxMode::Union
                    };
                    (c.to_string(), mode)
                })
                .collect(),
        );
        cfg
    }

    /// PP-DocLayoutV2 default per-class thresholds and merge modes.
    pub fn with_pp_doclayoutv2_defaults() -> Self {
        let class_thresholds = DOCLAYOUT_V2_LABELS
            .iter()
            .map(|&label| {
                let thresh = match label {
                    "display_formula" | "doc_title" | "inline_formula" | "paragraph_title"
                    | "text" | "vertical_text" => 0.4,
                    "seal" => 0.45,
                    _ => 0.5,
                };
                (label.to_string(), thresh)
            })
            .collect();

        Self {
            score_threshold: 0.4,
            max_elements: 100,
            class_thresholds: Some(class_thresholds),
            class_merge_modes: Some(doclayout_v2_merge_modes()),
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: Some(UnclipRatio::Separate(1.0, 1.0)),
        }
    }

    /// PP-DocLayoutV3 defaults (0.3 threshold + PP-DocLayout merge modes).
    pub fn with_pp_doclayoutv3_defaults() -> Self {
        Self {
            score_threshold: 0.3,
            max_elements: 100,
            class_thresholds: None,
            class_merge_modes: Some(doclayout_v2_merge_modes()),
            layout_nms: true,
            nms_threshold: 0.5,
            layout_unclip_ratio: Some(UnclipRatio::Separate(1.0, 1.0)),
        }
    }

    /// PP-DocLayoutV4 defaults (matches PP-DocLayoutV3 threshold and merge modes).
    pub fn with_pp_doclayoutv4_defaults() -> Self {
        Self::with_pp_doclayoutv3_defaults()
    }

    pub fn get_class_threshold(&self, class_name: &str) -> f32 {
        self.class_thresholds
            .as_ref()
            .and_then(|thresholds| thresholds.get(class_name).copied())
            .unwrap_or(self.score_threshold)
    }

    pub fn get_class_merge_mode(&self, class_name: &str) -> MergeBboxMode {
        self.class_merge_modes
            .as_ref()
            .and_then(|modes| modes.get(class_name).copied())
            .unwrap_or(MergeBboxMode::Large)
    }
}

/// A detected layout element from the layout detection model.
#[derive(Debug, Clone)]
pub struct LayoutDetectionElement {
    /// Bounding box of the element
    pub bbox: BoundingBox,
    /// Raw string label from model
    pub element_type: String,
    /// Confidence score (0.0 to 1.0)
    pub score: f32,
}

/// Layout detection prediction result.
#[derive(Debug, Clone)]
pub struct LayoutDetectionResult {
    /// Detected layout elements for each input image
    pub elements: Vec<Vec<LayoutDetectionElement>>,
    /// Whether elements are already sorted by reading order (e.g., PP-DocLayoutV2/V3/V4)
    pub is_reading_order_sorted: bool,
}

/// Layout detection result with optional page geometry (PP-DocLayoutV4 `warp_params`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LayoutDetectionDetailedResult {
    /// Detected layout elements for each input image.
    pub elements: Vec<Vec<LayoutDetectionElement>>,
    /// Whether elements are already sorted by reading order.
    pub is_reading_order_sorted: bool,
    /// Page geometry for each input image; `None` for models without a deformation head.
    pub page_deformations: Vec<Option<PageDeformation>>,
}

/// Configuration for a layout detection model family and class table.
#[derive(Debug, Clone)]
pub struct LayoutModelConfig {
    pub model_name: String,
    pub num_classes: usize,
    pub class_labels: HashMap<usize, String>,
    pub model_type: String,
    pub input_size: Option<(u32, u32)>,
}

const PICODET_3_LABELS: &[&str] = &["image", "table", "seal"];
const DOCLAYOUT_23_LABELS: &[&str] = &[
    "paragraph_title",
    "image",
    "text",
    "number",
    "abstract",
    "content",
    "figure_title",
    "formula",
    "table",
    "table_title",
    "reference",
    "doc_title",
    "footnote",
    "header",
    "algorithm",
    "footer",
    "seal",
    "chart_title",
    "chart",
    "formula_number",
    "header_image",
    "footer_image",
    "aside_text",
];
const DOCLAYOUT_PLUS_LABELS: &[&str] = &[
    "paragraph_title",
    "image",
    "text",
    "number",
    "abstract",
    "content",
    "figure_title",
    "formula",
    "table",
    "reference",
    "doc_title",
    "footnote",
    "header",
    "algorithm",
    "footer",
    "seal",
    "chart",
    "formula_number",
    "aside_text",
    "reference_content",
];
const DOCLAYOUT_V2_LABELS: &[&str] = &[
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
];

macro_rules! layout_presets {
    ($( $preset:ident => ($name:literal, $kind:literal, $size:expr, $labels:expr); )*) => {
        $(
            pub fn $preset() -> Self {
                Self::from_labels($name, $kind, $size, $labels)
            }
        )*
    };
}

impl LayoutModelConfig {
    // The S and M checkpoints use PicoDet preprocessing but retain PP-DocLayout postprocessing.
    fn doclayout_preprocess(&self) -> PPDocLayoutPreprocessConfig {
        let mut config = match self.model_name.as_str() {
            "pp-doclayout-s" | "pp-doclayout-m" => PPDocLayoutPreprocessConfig::picodet(),
            _ => PPDocLayoutPreprocessConfig::pp_doclayout(),
        };
        if let Some((height, width)) = self.input_size {
            config.image_shape = (height, width);
            config.limit_side_len = height.max(width);
        }
        config
    }

    fn class_id(&self, name: &str) -> Option<usize> {
        self.class_labels
            .iter()
            .find_map(|(&i, label)| (label == name).then_some(i))
    }

    fn label(&self, class: usize) -> String {
        self.class_labels
            .get(&class)
            .cloned()
            .unwrap_or_else(|| "unknown".into())
    }

    fn by_class<T: Copy>(&self, values: Option<&HashMap<String, T>>) -> Option<HashMap<usize, T>> {
        let values = values?;
        Some(
            self.class_labels
                .iter()
                .filter_map(|(&i, label)| Some((i, *values.get(label)?)))
                .collect(),
        )
    }

    fn from_labels(name: &str, model_type: &str, input_size: (u32, u32), labels: &[&str]) -> Self {
        Self {
            model_name: name.into(),
            model_type: model_type.into(),
            num_classes: labels.len(),
            input_size: Some(input_size),
            class_labels: labels
                .iter()
                .enumerate()
                .map(|(i, &label)| (i, label.into()))
                .collect(),
        }
    }

    layout_presets! {
        picodet_layout_1x => ("picodet_layout_1x", "picodet", (800, 608), &["text", "title", "list", "table", "figure"]);
        picodet_layout_1x_table => ("picodet_layout_1x_table", "picodet", (800, 608), &["table"]);
        picodet_s_layout_3cls => ("picodet-s_layout_3cls", "picodet", (480, 480), PICODET_3_LABELS);
        picodet_l_layout_3cls => ("picodet-l_layout_3cls", "picodet", (640, 640), PICODET_3_LABELS);
        picodet_s_layout_17cls => ("picodet-s_layout_17cls", "picodet", (480, 480), &DOCLAYOUT_23_LABELS[..17]);
        picodet_l_layout_17cls => ("picodet-l_layout_17cls", "picodet", (640, 640), &DOCLAYOUT_23_LABELS[..17]);
        rtdetr_h_layout_3cls => ("rt-detr-h_layout_3cls", "rtdetr", (640, 640), PICODET_3_LABELS);
        rtdetr_h_layout_17cls => ("rt-detr-h_layout_17cls", "rtdetr", (640, 640), &DOCLAYOUT_23_LABELS[..17]);
        pp_docblocklayout => ("pp-docblocklayout", "pp-doclayout", (640, 640), &["region"]);
        pp_doclayout_s => ("pp-doclayout-s", "pp-doclayout", (480, 480), DOCLAYOUT_23_LABELS);
        pp_doclayout_m => ("pp-doclayout-m", "pp-doclayout", (640, 640), DOCLAYOUT_23_LABELS);
        pp_doclayout_l => ("pp-doclayout-l", "pp-doclayout", (640, 640), DOCLAYOUT_23_LABELS);
        pp_doclayout_plus_l => ("pp-doclayout_plus-l", "pp-doclayout", (800, 800), DOCLAYOUT_PLUS_LABELS);
        pp_doclayoutv2 => ("pp-doclayoutv2", "pp-doclayout", (800, 800), DOCLAYOUT_V2_LABELS);
        pp_doclayoutv3 => ("pp-doclayoutv3", "pp-doclayout", (800, 800), DOCLAYOUT_V2_LABELS);
        pp_doclayoutv4 => ("pp-doclayoutv4", "pp-doclayout", (800, 800), DOCLAYOUT_V2_LABELS);
    }

    /// Resolves a model preset by name (case- and hyphen/underscore-insensitive).
    pub fn from_name(model_name: &str) -> Option<Self> {
        let normalized = model_name.to_lowercase().replace('-', "_");
        Some(match normalized.as_str() {
            "picodet_layout_1x" => Self::picodet_layout_1x(),
            "picodet_layout_1x_table" => Self::picodet_layout_1x_table(),
            "picodet_s_layout_3cls" => Self::picodet_s_layout_3cls(),
            "picodet_l_layout_3cls" => Self::picodet_l_layout_3cls(),
            "picodet_s_layout_17cls" => Self::picodet_s_layout_17cls(),
            "picodet_l_layout_17cls" => Self::picodet_l_layout_17cls(),
            "rtdetr_h_layout_3cls" | "rt_detr_h_layout_3cls" => Self::rtdetr_h_layout_3cls(),
            "rtdetr_h_layout_17cls" | "rt_detr_h_layout_17cls" => Self::rtdetr_h_layout_17cls(),
            "pp_docblocklayout" => Self::pp_docblocklayout(),
            "pp_doclayout_s" => Self::pp_doclayout_s(),
            "pp_doclayout_m" => Self::pp_doclayout_m(),
            "pp_doclayout_l" => Self::pp_doclayout_l(),
            "pp_doclayout_plus_l" => Self::pp_doclayout_plus_l(),
            "pp_doclayoutv2" | "pp_doclayout_v2" => Self::pp_doclayoutv2(),
            "pp_doclayoutv3" | "pp_doclayout_v3" => Self::pp_doclayoutv3(),
            "pp_doclayoutv4" | "pp_doclayout_v4" => Self::pp_doclayoutv4(),
            _ => return None,
        })
    }
}

#[derive(Clone)]
struct LayoutBox {
    bbox: BoundingBox,
    class: usize,
    score: f32,
    order: (f32, f32),
}

fn unclip(bbox: BoundingBox, class: usize, config: &LayoutDetectionConfig) -> BoundingBox {
    let (w, h) = match &config.layout_unclip_ratio {
        None => return bbox,
        Some(UnclipRatio::Uniform(r)) => (*r, *r),
        Some(UnclipRatio::Separate(w, h)) => (*w, *h),
        Some(UnclipRatio::PerClass(ratios)) => ratios.get(&class).copied().unwrap_or((1., 1.)),
    };
    crate::processors::layout_postprocess::unclip_box(bbox, w, h)
}

fn cap_by_score(elements: &mut Vec<LayoutDetectionElement>, max_elements: usize) {
    if elements.len() <= max_elements {
        return;
    }
    let mut ranked: Vec<usize> = (0..elements.len()).collect();
    ranked.sort_by(|&a, &b| {
        elements[b]
            .score
            .total_cmp(&elements[a].score)
            .then(a.cmp(&b))
    });
    let mut keep = vec![false; elements.len()];
    for &index in &ranked[..max_elements] {
        keep[index] = true;
    }
    let mut index = 0;
    elements.retain(|_| {
        index += 1;
        keep[index - 1]
    });
}

#[derive(Debug)]
enum LayoutModel {
    PicoDet(PicoDetModel),
    RTDetr(RTDetrModel),
    PPDocLayout(PPDocLayoutModel),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PpDocLayoutOrderMode {
    None,
    V2,
    V3,
}

/// Layout detection predictor supporting PicoDet, RT-DETR, and PP-DocLayout V1–V4.
#[derive(Debug)]
pub struct LayoutDetectionPredictor {
    model: LayoutModel,
    postprocessor: LayoutPostProcess,
    model_config: LayoutModelConfig,
    config: LayoutDetectionConfig,
}

impl LayoutDetectionPredictor {
    pub fn builder() -> LayoutDetectionPredictorBuilder {
        LayoutDetectionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        4
    }

    /// Predict layout elements in the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<LayoutDetectionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict layout elements for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<LayoutDetectionResult> {
        let detailed = self.predict_detailed_refs(images)?;
        Ok(LayoutDetectionResult {
            elements: detailed.elements,
            is_reading_order_sorted: detailed.is_reading_order_sorted,
        })
    }

    /// Predict layout elements and, for models that estimate it (PP-DocLayoutV4), each page's deformation.
    pub fn predict_detailed(
        &self,
        images: &[RgbImage],
    ) -> OcrResult<LayoutDetectionDetailedResult> {
        self.predict_detailed_refs(&super::slice_refs(images))
    }

    /// Predict layout elements and optional page deformations for borrowed image references.
    pub fn predict_detailed_refs(
        &self,
        images: &[&RgbImage],
    ) -> OcrResult<LayoutDetectionDetailedResult> {
        super::ensure_non_empty(images, "layout detection")?;
        let batch_len = images.len();
        let cows: Vec<Cow<'_, RgbImage>> = images.iter().map(|&img| Cow::Borrowed(img)).collect();

        if let LayoutModel::PPDocLayout(model) = &self.model
            && (self.model_config.model_name == "pp-doclayoutv4" || model.is_pp_doclayout_v4())
        {
            return model
                .forward_v4_with(cows, |outputs, img_shapes| {
                    Ok(Self::postprocess_pp_doclayout_v4(
                        &self.model_config,
                        outputs,
                        img_shapes,
                        &self.config,
                    ))
                })
                .map_err(|e| {
                    OCRError::adapter_execution_error(
                        "LayoutDetectionPredictor",
                        format!("PP-DocLayoutV4 forward (batch_size={batch_len})"),
                        e,
                    )
                });
        }

        let num_classes = self.model_config.num_classes;
        let error = |name, e| {
            OCRError::adapter_execution_error(
                "LayoutDetectionPredictor",
                format!("{name} forward (batch_size={batch_len})"),
                e,
            )
        };
        let (predictions, img_shapes) = match &self.model {
            LayoutModel::PicoDet(model) | LayoutModel::PPDocLayout(model) => {
                let (output, shapes) = model
                    .forward_rgb(cows, &PicoDetPostprocessConfig { num_classes })
                    .map_err(|e| {
                        let name = if matches!(self.model, LayoutModel::PPDocLayout(_)) {
                            "PPDocLayout"
                        } else {
                            "PicoDet"
                        };
                        error(name, e)
                    })?;
                (output.predictions, shapes)
            }
            LayoutModel::RTDetr(model) => {
                let (output, shapes) = model
                    .forward_rgb(cows, &RTDetrPostprocessConfig { num_classes })
                    .map_err(|e| error("RTDetr", e))?;
                (output.predictions, shapes)
            }
        };

        let feature_dim = predictions.shape().get(3).copied().unwrap_or(0);
        let has_reading_order = feature_dim == 7 || feature_dim == 8;

        let elements = self.postprocess(&predictions, img_shapes, &self.config);
        let page_deformations = vec![None; elements.len()];
        Ok(LayoutDetectionDetailedResult {
            elements,
            is_reading_order_sorted: has_reading_order,
            page_deformations,
        })
    }

    fn postprocess(
        &self,
        predictions: &ndarray::Array4<f32>,
        img_shapes: Vec<ImageScaleInfo>,
        config: &LayoutDetectionConfig,
    ) -> Vec<Vec<LayoutDetectionElement>> {
        if self.model_config.model_type == "pp-doclayout" {
            return self.postprocess_pp_doclayout(predictions, img_shapes, config);
        }

        let (boxes, class_ids, scores) = self.postprocessor.apply(predictions, img_shapes);
        let mut elements = Vec::with_capacity(boxes.len());

        for ((mut img_boxes, mut img_classes), mut img_scores) in
            boxes.into_iter().zip(class_ids).zip(scores)
        {
            if config.layout_unclip_ratio.is_some() {
                img_boxes = img_boxes
                    .into_iter()
                    .zip(&img_classes)
                    .map(|(bbox, &class)| unclip(bbox, class, config))
                    .collect();
            }

            if let Some(ref merge_modes) = config.class_merge_modes {
                (img_boxes, img_classes, img_scores) = apply_nms_with_merge(
                    img_boxes,
                    img_classes,
                    img_scores,
                    &self.model_config.class_labels,
                    merge_modes,
                    config.nms_threshold,
                    config.max_elements,
                );
            }

            elements.push(
                img_boxes
                    .into_iter()
                    .zip(img_classes)
                    .zip(img_scores)
                    .filter_map(|((bbox, class), score)| {
                        let element_type = self.model_config.label(class);
                        (score >= config.get_class_threshold(&element_type)).then_some(
                            LayoutDetectionElement {
                                bbox,
                                element_type,
                                score,
                            },
                        )
                    })
                    .take(config.max_elements.max(1))
                    .collect(),
            );
        }

        elements
    }

    fn postprocess_pp_doclayout(
        &self,
        predictions: &ndarray::Array4<f32>,
        img_shapes: Vec<ImageScaleInfo>,
        config: &LayoutDetectionConfig,
    ) -> Vec<Vec<LayoutDetectionElement>> {
        let feature_dim = predictions.shape().get(3).copied().unwrap_or(0);
        let order_mode = match feature_dim {
            8 => PpDocLayoutOrderMode::V2,
            7 => PpDocLayoutOrderMode::V3,
            _ => PpDocLayoutOrderMode::None,
        };

        let class_thresholds = self.model_config.by_class(config.class_thresholds.as_ref());
        let class_merge_modes = self
            .model_config
            .by_class(config.class_merge_modes.as_ref());
        let image_class_id = self.model_config.class_id("image");
        let formula_class_id = self.model_config.class_id("formula");

        let mut elements = Vec::with_capacity(predictions.shape()[0]);

        for (img_idx, img_shape) in img_shapes.iter().enumerate() {
            let pred = predictions.index_axis(Axis(0), img_idx);
            let num_boxes = pred.shape()[0];
            let (orig_width, orig_height) = (img_shape.src_w, img_shape.src_h);

            let mut boxes = Vec::new();
            for box_idx in 0..num_boxes {
                let class_id = pred[[box_idx, 0, 0]] as i32;
                let score = pred[[box_idx, 0, 1]];
                if class_id < 0 || (class_id as usize) >= self.model_config.num_classes {
                    continue;
                }
                let threshold = class_thresholds
                    .as_ref()
                    .and_then(|map| map.get(&(class_id as usize)).copied())
                    .unwrap_or(config.score_threshold.max(0.0));
                if score < threshold {
                    continue;
                }
                let (sx1, sy1, sx2, sy2) = LayoutPostProcess::convert_bbox_coords(
                    pred[[box_idx, 0, 2]],
                    pred[[box_idx, 0, 3]],
                    pred[[box_idx, 0, 4]],
                    pred[[box_idx, 0, 5]],
                    orig_width,
                    orig_height,
                );
                if !LayoutPostProcess::is_valid_box(sx1, sy1, sx2, sy2) {
                    continue;
                }
                let order = match order_mode {
                    PpDocLayoutOrderMode::V2 => (pred[[box_idx, 0, 6]], pred[[box_idx, 0, 7]]),
                    PpDocLayoutOrderMode::V3 => (pred[[box_idx, 0, 6]], 0.0),
                    PpDocLayoutOrderMode::None => (0.0, 0.0),
                };
                boxes.push(LayoutBox {
                    bbox: BoundingBox::from_coords(sx1, sy1, sx2, sy2),
                    class: class_id as usize,
                    score,
                    order,
                });
            }

            if config.layout_nms {
                boxes = Self::paddlex_layout_nms(&boxes)
                    .into_iter()
                    .map(|i| boxes[i].clone())
                    .collect();
            }
            if let Some(image_id) = image_class_id {
                let max_area = (if orig_width > orig_height { 0.82 } else { 0.93 })
                    * (orig_width * orig_height);
                let keep = |b: &LayoutBox| {
                    let (x1, y1, x2, y2) = b.bbox.aabb();
                    b.class != image_id
                        || (x2.min(orig_width) - x1.max(0.)) * (y2.min(orig_height) - y1.max(0.))
                            <= max_area
                };
                if boxes.len() > 1 && boxes.iter().any(keep) {
                    boxes.retain(keep);
                }
            }
            if let Some(modes) = &class_merge_modes
                && !modes.is_empty()
            {
                Self::apply_paddlex_merge_modes(&mut boxes, modes, formula_class_id);
            }
            if order_mode != PpDocLayoutOrderMode::None {
                boxes.sort_by(|a, b| {
                    a.order
                        .0
                        .total_cmp(&b.order.0)
                        .then_with(|| a.order.1.total_cmp(&b.order.1))
                });
            }
            elements.push(
                boxes
                    .into_iter()
                    .take(config.max_elements.max(1))
                    .map(|b| LayoutDetectionElement {
                        bbox: unclip(b.bbox, b.class, config),
                        element_type: self.model_config.label(b.class),
                        score: b.score,
                    })
                    .collect(),
            );
        }

        elements
    }

    fn postprocess_pp_doclayout_v4(
        model_config: &LayoutModelConfig,
        outputs: &PpDocLayoutV4Outputs<'_>,
        img_shapes: &[ImageScaleInfo],
        config: &LayoutDetectionConfig,
    ) -> LayoutDetectionDetailedResult {
        let class_thresholds = model_config.by_class(config.class_thresholds.as_ref());
        let merge_modes = model_config.by_class(config.class_merge_modes.as_ref());
        let params = V4Params {
            score_threshold: config.score_threshold.max(0.0),
            class_thresholds: class_thresholds.as_ref(),
            num_classes: model_config.num_classes,
            layout_nms: config.layout_nms,
            image_class_id: model_config.class_id("image"),
            formula_class_id: model_config.class_id("formula"),
            merge_modes: merge_modes.as_ref().filter(|m| !m.is_empty()),
        };

        let q = outputs.num_queries;
        let mut first_row = 0;
        let mut elements = Vec::with_capacity(img_shapes.len());
        let mut page_deformations = Vec::with_capacity(img_shapes.len());
        for (img_idx, img_shape) in img_shapes.iter().enumerate() {
            let count = outputs.bbox_num[img_idx];
            let row_len = PP_DOCLAYOUT_V4_ROW_LEN;
            let boxes = &outputs.boxes[first_row * row_len..(first_row + count) * row_len];
            first_row += count;
            let qi: Vec<i64> = (0..count)
                .map(|k| outputs.qi.get(img_idx * q + k))
                .collect();
            let matrix = img_idx * q * q..(img_idx + 1) * q * q;
            let (width, height) = (img_shape.src_w, img_shape.src_h);
            let detections = pp_doclayout_v4::postprocess_image(
                &V4Image {
                    boxes,
                    qi: &qi,
                    rel_logits: &outputs.rel_logits[matrix.clone()],
                    roor_logits: &outputs.roor_logits[matrix],
                    num_queries: q,
                    width,
                    height,
                },
                &params,
            );

            let mut img_elements: Vec<_> = detections
                .iter()
                .filter_map(|detection| {
                    let [x1, y1, x2, y2] = detection.aabb;
                    let bbox = unclip(
                        BoundingBox::from_coords(x1, y1, x2, y2),
                        detection.class_id,
                        config,
                    );
                    let x1 = bbox.x_min().max(0.0).trunc();
                    let y1 = bbox.y_min().max(0.0).trunc();
                    let x2 = bbox.x_max().min(width).trunc();
                    let y2 = bbox.y_max().min(height).trunc();
                    LayoutPostProcess::is_valid_box(x1, y1, x2, y2).then(|| {
                        LayoutDetectionElement {
                            bbox: BoundingBox::from_coords(x1, y1, x2, y2),
                            element_type: model_config.label(detection.class_id),
                            score: detection.score,
                        }
                    })
                })
                .collect();
            cap_by_score(&mut img_elements, config.max_elements);
            elements.push(img_elements);
            page_deformations.push(outputs.warp_params.map(|params| {
                let row = &params[img_idx * 5..(img_idx + 1) * 5];
                PageDeformation::from_warp_params([row[0], row[1], row[2], row[3], row[4]])
            }));
        }

        LayoutDetectionDetailedResult {
            elements,
            is_reading_order_sorted: true,
            page_deformations,
        }
    }

    fn paddlex_layout_nms(boxes: &[LayoutBox]) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..boxes.len()).collect();
        indices.sort_by(|&a, &b| {
            boxes[b]
                .score
                .partial_cmp(&boxes[a].score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut suppressed = vec![false; indices.len()];
        let mut selected = Vec::with_capacity(indices.len());
        for pos in 0..indices.len() {
            if suppressed[pos] {
                continue;
            }
            let current = indices[pos];
            let current_class = boxes[current].class;
            let current_box = &boxes[current].bbox;
            selected.push(current);

            for next_pos in (pos + 1)..indices.len() {
                if suppressed[next_pos] {
                    continue;
                }
                let idx = indices[next_pos];
                let threshold = if boxes[idx].class == current_class {
                    0.6
                } else {
                    0.98
                };
                let iou = Self::paddlex_iou(current_box, &boxes[idx].bbox);
                if iou >= threshold || iou.is_nan() {
                    suppressed[next_pos] = true;
                }
            }
        }
        selected
    }

    fn paddlex_iou(box1: &BoundingBox, box2: &BoundingBox) -> f32 {
        let (x1, y1, x2, y2) = (box1.x_min(), box1.y_min(), box1.x_max(), box1.y_max());
        let (x1p, y1p, x2p, y2p) = (box2.x_min(), box2.y_min(), box2.x_max(), box2.y_max());

        let inter_w = (x2.min(x2p) - x1.max(x1p) + 1.0).max(0.0);
        let inter_h = (y2.min(y2p) - y1.max(y1p) + 1.0).max(0.0);
        let inter_area = inter_w * inter_h;

        let area1 = (x2 - x1 + 1.0) * (y2 - y1 + 1.0);
        let area2 = (x2p - x1p + 1.0) * (y2p - y1p + 1.0);
        let union = area1 + area2 - inter_area;

        if union > 0.0 { inter_area / union } else { 0.0 }
    }

    fn apply_paddlex_merge_modes(
        boxes: &mut Vec<LayoutBox>,
        modes: &HashMap<usize, MergeBboxMode>,
        formula: Option<usize>,
    ) {
        let mut keep = vec![true; boxes.len()];
        for (&class, &mode) in modes {
            if mode == MergeBboxMode::Union {
                continue;
            }
            let mut inside = vec![false; boxes.len()];
            let mut contains = vec![false; boxes.len()];
            for (i, inner) in boxes.iter().enumerate() {
                for (j, outer) in boxes.iter().enumerate() {
                    if i == j || Some(inner.class) == formula && Some(outer.class) != formula {
                        continue;
                    }
                    let target = if mode == MergeBboxMode::Large {
                        outer.class
                    } else {
                        inner.class
                    };
                    if target == class && inner.bbox.ioa(&outer.bbox) >= 0.9 {
                        inside[i] = true;
                        contains[j] = true;
                    }
                }
            }
            for (i, keep) in keep.iter_mut().enumerate() {
                *keep &= if mode == MergeBboxMode::Large {
                    !inside[i]
                } else {
                    !contains[i] || inside[i]
                };
            }
        }
        let mut mask = keep.into_iter();
        boxes.retain(|_| mask.next().unwrap());
    }
}

/// Builder for [`LayoutDetectionPredictor`].
#[derive(Debug, Clone)]
pub struct LayoutDetectionPredictorBuilder {
    config: LayoutDetectionConfig,
    ort_config: Option<OrtSessionConfig>,
    model_name: Option<String>,
    model_config: Option<LayoutModelConfig>,
}

impl LayoutDetectionPredictorBuilder {
    const SUPPORTED_MODELS: &'static [&'static str] = &[
        "picodet_layout_1x",
        "picodet_layout_1x_table",
        "picodet_s_layout_3cls",
        "picodet_l_layout_3cls",
        "picodet_s_layout_17cls",
        "picodet_l_layout_17cls",
        "rtdetr_h_layout_3cls",
        "rt_detr_h_layout_3cls",
        "rtdetr_h_layout_17cls",
        "rt_detr_h_layout_17cls",
        "pp_docblocklayout",
        "pp_doclayout_s",
        "pp_doclayout_m",
        "pp_doclayout_l",
        "pp_doclayout_plus_l",
        "pp_doclayoutv2",
        "pp_doclayout_v2",
        "pp_doclayoutv3",
        "pp_doclayout_v3",
        "pp_doclayoutv4",
        "pp_doclayout_v4",
    ];

    pub fn new() -> Self {
        Self {
            config: LayoutDetectionConfig::default(),
            ort_config: None,
            model_name: None,
            model_config: None,
        }
    }

    pub fn with_pp_structurev3_thresholds() -> Self {
        Self {
            config: LayoutDetectionConfig::with_pp_structurev3_thresholds(),
            ort_config: None,
            model_name: None,
            model_config: None,
        }
    }

    pub fn with_config(mut self, config: LayoutDetectionConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_ort_config(mut self, config: OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    pub fn model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = Some(name.into());
        self
    }

    pub fn model_config(mut self, config: LayoutModelConfig) -> Self {
        self.model_config = Some(config);
        self
    }

    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.config.score_threshold = threshold;
        self
    }

    pub fn max_elements(mut self, max: usize) -> Self {
        self.config.max_elements = max;
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<LayoutDetectionPredictor> {
        self.config.validate()?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let model_config = match (self.model_config, self.model_name) {
            (Some(cfg), _) => cfg,
            (None, Some(name)) => {
                LayoutModelConfig::from_name(&name).ok_or_else(|| OCRError::ConfigError {
                    message: format!(
                        "Unknown model name: '{name}'. Supported models: {}",
                        Self::SUPPORTED_MODELS.join(", ")
                    ),
                })?
            }
            (None, None) => {
                return Err(OCRError::InvalidInput {
                    message: "Model configuration or model_name is required".to_string(),
                });
            }
        };

        let input_name = (model_config.model_type == "pp-doclayout").then_some("image");
        let inference = if let Some(ort) = self.ort_config {
            let common = ModelInferenceConfig {
                ort_session: Some(super::prefer_heuristic_cudnn_search(ort)),
                ..Default::default()
            };
            OrtInfer::from_config(&common, model_source, input_name)?
        } else {
            OrtInfer::new(model_source, input_name)?
        };

        let postprocessor = LayoutPostProcess::new(
            model_config.num_classes,
            self.config.score_threshold,
            self.config.nms_threshold,
            self.config.max_elements,
            model_config.model_type.clone(),
        )
        .with_apply_nms(self.config.layout_nms);

        let model = match model_config.model_type.as_str() {
            "picodet" => {
                let mut builder = PicoDetModelBuilder::new();
                if let Some((h, w)) = model_config.input_size {
                    builder = builder.image_shape(h, w);
                }
                LayoutModel::PicoDet(builder.build(inference)?)
            }
            "rtdetr" => {
                let mut builder = RTDetrModelBuilder::new();
                if let Some((h, w)) = model_config.input_size {
                    builder = builder.image_shape(h, w);
                }
                LayoutModel::RTDetr(builder.build(inference)?)
            }
            "pp-doclayout" => LayoutModel::PPDocLayout(
                PPDocLayoutModelBuilder::new()
                    .preprocess_config(model_config.doclayout_preprocess())
                    .build(inference)?,
            ),
            other => {
                return Err(OCRError::InvalidInput {
                    message: format!(
                        "Unknown model type: '{other}'. Supported types: picodet, rtdetr, pp-doclayout"
                    ),
                });
            }
        };

        Ok(LayoutDetectionPredictor {
            model,
            postprocessor,
            model_config,
            config: self.config,
        })
    }
}

impl Default for LayoutDetectionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doclayout_small_and_medium_use_imagenet_with_layout_postprocessing() {
        for (model, size) in [
            (LayoutModelConfig::pp_doclayout_s(), 480),
            (LayoutModelConfig::pp_doclayout_m(), 640),
        ] {
            let config = model.doclayout_preprocess();
            assert_eq!(model.model_type, "pp-doclayout");
            assert_eq!(config.image_shape, (size, size));
            assert_eq!(
                config.color_order,
                crate::processors::types::ColorOrder::RGB
            );
            assert_eq!(config.mean, [0.485, 0.456, 0.406]);
            assert_eq!(config.std, [0.229, 0.224, 0.225]);
        }
        let large = LayoutModelConfig::pp_doclayout_l().doclayout_preprocess();
        assert_eq!(large.mean, [0.0; 3]);
        assert_eq!(large.std, [1.0; 3]);
    }

    #[test]
    fn rtdetr_three_class_layout_uses_image_label() {
        assert_eq!(LayoutModelConfig::rtdetr_h_layout_3cls().label(0), "image");
    }

    #[test]
    fn pp_doclayoutv4_slices_rows_per_image() {
        use crate::models::detection::scale_aware_detector::IntSlice;

        let quad = |x1: f32, y1: f32, x2: f32, y2: f32| [x1, y1, x2, y1, x2, y2, x1, y2];
        let row = |class: f32, score: f32, q: [f32; 8]| {
            let mut row = vec![class, score];
            row.extend(q);
            row
        };
        let rows = [
            row(22., 0.9, quad(10., 60., 90., 80.)),
            row(22., 0.8, quad(10., 10., 90., 30.)),
            row(6., 0.7, quad(-5., 5., 250., 40.)),
        ]
        .concat();
        let mut roor = vec![-1.0f32; 2 * 2 * 2];
        roor[2] = 4.0;
        let rel = vec![0.0f32; 8];
        let warp = [10., 0.95, 1., 0., 0., -90., 0.5, 0., 0.1, 0.];
        let mut outputs = PpDocLayoutV4Outputs {
            boxes: &rows,
            bbox_num: vec![2, 1],
            qi: IntSlice::I32(&[0, 1, 0, 0]),
            num_queries: 2,
            rel_logits: &rel,
            roor_logits: &roor,
            warp_params: Some(&warp),
        };
        let shapes = [
            ImageScaleInfo::new(100., 100., 8., 8.),
            ImageScaleInfo::new(50., 200., 16., 4.),
        ];
        let run = |outputs: &PpDocLayoutV4Outputs<'_>| {
            LayoutDetectionPredictor::postprocess_pp_doclayout_v4(
                &LayoutModelConfig::pp_doclayoutv4(),
                outputs,
                &shapes,
                &LayoutDetectionConfig::with_pp_doclayoutv4_defaults(),
            )
        };
        let output = run(&outputs);
        assert!(output.is_reading_order_sorted);
        let summary: Vec<Vec<_>> = output
            .elements
            .iter()
            .map(|page| {
                page.iter()
                    .map(|e| (e.element_type.as_str(), e.bbox.y_min(), e.bbox.x_max()))
                    .collect()
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                vec![("text", 10., 90.), ("text", 60., 90.)],
                vec![("doc_title", 5., 200.)],
            ]
        );
        assert_eq!(
            output.page_deformations,
            vec![
                Some(PageDeformation::new(10., 0.95, 1., 0., 0.)),
                Some(PageDeformation::new(-90., 0.5, 0., 0.1, 0.)),
            ]
        );

        outputs.warp_params = None;
        assert_eq!(run(&outputs).page_deformations, vec![None, None]);
    }

    #[test]
    fn capping_drops_the_lowest_scores_in_reading_order() {
        let element = |score| LayoutDetectionElement {
            bbox: BoundingBox::from_coords(0., 0., 1., 1.),
            element_type: "text".into(),
            score,
        };
        let mut elements: Vec<_> = [0.5, 0.9, 0.4, 0.8].map(element).into();
        cap_by_score(&mut elements, 2);
        let scores: Vec<f32> = elements.iter().map(|e| e.score).collect();
        assert_eq!(scores, vec![0.9, 0.8]);
    }

    #[test]
    fn paddlex_layout_nms_matches_compacting_reference_on_dense_input() {
        let mut boxes: Vec<_> = (0..128)
            .map(|i| {
                let x = ((i * 37) % 80) as f32;
                let y = ((i * 53) % 80) as f32;
                let size = 18.0 + (i % 11) as f32;
                LayoutBox {
                    bbox: BoundingBox::from_coords(x, y, x + size, y + size),
                    class: i % 7,
                    score: ((i * 97) % 1_000) as f32 / 1_000.0,
                    order: (0., 0.),
                }
            })
            .collect();
        boxes.push(LayoutBox {
            bbox: BoundingBox::from_coords(f32::NAN, 0.0, 10.0, 10.0),
            class: 0,
            score: 0.001,
            order: (0., 0.),
        });
        let mut indices: Vec<usize> = (0..boxes.len()).collect();
        indices.sort_by(|&a, &b| {
            boxes[b]
                .score
                .partial_cmp(&boxes[a].score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut expected = Vec::new();
        while let Some(&current) = indices.first() {
            let current_class = boxes[current].class;
            expected.push(current);
            indices = indices
                .into_iter()
                .skip(1)
                .filter(|&idx| {
                    let threshold = if boxes[idx].class == current_class {
                        0.6
                    } else {
                        0.98
                    };
                    LayoutDetectionPredictor::paddlex_iou(&boxes[current].bbox, &boxes[idx].bbox)
                        < threshold
                })
                .collect();
        }
        assert_eq!(
            LayoutDetectionPredictor::paddlex_layout_nms(&boxes),
            expected
        );
    }

    #[test]
    fn layout_sessions_default_cudnn_search_to_heuristic() {
        use crate::core::config::{OrtExecutionProvider, OrtSessionConfig};
        let cuda = |search: Option<&str>| OrtExecutionProvider::CUDA {
            device_id: Some(0),
            gpu_mem_limit: None,
            arena_extend_strategy: None,
            cudnn_conv_algo_search: search.map(str::to_string),
            cudnn_conv_use_max_workspace: None,
        };
        let config = OrtSessionConfig::new().with_execution_providers(vec![
            cuda(None),
            cuda(Some("Default")),
            cuda(Some("Exhaustive")),
            OrtExecutionProvider::CPU,
        ]);
        let searches: Vec<_> = super::super::prefer_heuristic_cudnn_search(config)
            .execution_providers
            .unwrap()
            .into_iter()
            .map(|provider| match provider {
                OrtExecutionProvider::CUDA {
                    cudnn_conv_algo_search,
                    ..
                } => cudnn_conv_algo_search,
                _ => None,
            })
            .collect();
        assert_eq!(
            searches,
            [
                Some("Heuristic".to_string()),
                Some("Default".to_string()),
                Some("Exhaustive".to_string()),
                None
            ]
        );
    }
}
