//! Layout Detection Adapter
//!
//! This module provides adapters for layout detection models.

use super::pp_doclayout_v4::{self, V4Image, V4Params};
use crate::core::inference::OrtInfer;
use crate::core::traits::task::ImageTaskInput;
use crate::core::traits::{
    adapter::{AdapterBuilder, AdapterInfo, ModelAdapter},
    task::Task,
};
use crate::core::{OCRError, TaskType};
use crate::domain::tasks::{
    LayoutDetectionConfig, LayoutDetectionDetailedOutput, LayoutDetectionElement,
    LayoutDetectionOutput, LayoutDetectionTask, MergeBboxMode, PageDeformation, UnclipRatio,
};
use crate::models::detection::scale_aware_detector::{
    PP_DOCLAYOUT_V4_ROW_LEN, PpDocLayoutV4Outputs,
};
use crate::models::detection::{
    PPDocLayoutModel, PPDocLayoutModelBuilder, PicoDetModel, PicoDetModelBuilder,
    PicoDetPostprocessConfig, RTDetrModel, RTDetrModelBuilder, RTDetrPostprocessConfig,
};
use crate::processors::{BoundingBox, ImageScaleInfo, LayoutPostProcess, apply_nms_with_merge};
use ndarray::Axis;
use std::collections::HashMap;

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

/// Configuration for layout detection models.
#[derive(Debug, Clone)]
pub struct LayoutModelConfig {
    /// Model name
    pub model_name: String,
    /// Number of classes
    pub num_classes: usize,
    /// Class label mapping (class_id -> label string)
    pub class_labels: HashMap<usize, String>,
    /// Model type (e.g., "picodet", "rtdetr", "pp-doclayout")
    pub model_type: String,
    /// Optional fixed input image size (height, width)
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
    ($( $(#[$doc:meta])* $preset:ident => ($name:literal, $kind:literal, $size:expr, $labels:expr); )*) => {
        $(
            $(#[$doc])*
            pub fn $preset() -> Self {
                Self::from_labels($name, $kind, $size, $labels)
            }
        )*
    };
}

impl LayoutModelConfig {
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
        /// Create configuration for PicoDet layout 1x model (5 classes).
        picodet_layout_1x => ("picodet_layout_1x", "picodet", (800, 608), &["text", "title", "list", "table", "figure"]);
        /// Create configuration for PicoDet layout 1x table-only model.
        picodet_layout_1x_table => ("picodet_layout_1x_table", "picodet", (800, 608), &["table"]);
        /// Create configuration for PicoDet-S layout 3 class model.
        picodet_s_layout_3cls => ("picodet-s_layout_3cls", "picodet", (480, 480), PICODET_3_LABELS);
        /// Create configuration for PicoDet-L layout 3 class model.
        picodet_l_layout_3cls => ("picodet-l_layout_3cls", "picodet", (640, 640), PICODET_3_LABELS);
        /// Create configuration for PicoDet-S layout 17 class model.
        picodet_s_layout_17cls => ("picodet-s_layout_17cls", "picodet", (480, 480), &DOCLAYOUT_23_LABELS[..17]);
        /// Create configuration for PicoDet-L layout 17 class model.
        picodet_l_layout_17cls => ("picodet-l_layout_17cls", "picodet", (640, 640), &DOCLAYOUT_23_LABELS[..17]);
        /// Create configuration for RT-DETR-H layout 3 class model.
        rtdetr_h_layout_3cls => ("rt-detr-h_layout_3cls", "rtdetr", (640, 640), &["figure", "table", "seal"]);
        /// Create configuration for RT-DETR-H layout 17 class model.
        rtdetr_h_layout_17cls => ("rt-detr-h_layout_17cls", "rtdetr", (640, 640), &DOCLAYOUT_23_LABELS[..17]);
        /// Create configuration for PP-DocBlockLayout model (1 class: Region).
        /// This model uses 640x640 input size and only detects generic regions.
        pp_docblocklayout => ("pp-docblocklayout", "pp-doclayout", (640, 640), &["region"]);
        /// Create configuration for PP-DocLayout-S model (23 classes).
        pp_doclayout_s => ("pp-doclayout-s", "pp-doclayout", (480, 480), DOCLAYOUT_23_LABELS);
        /// Create configuration for PP-DocLayout-M model (23 classes).
        pp_doclayout_m => ("pp-doclayout-m", "pp-doclayout", (640, 640), DOCLAYOUT_23_LABELS);
        /// Create configuration for PP-DocLayout-L model (23 classes).
        pp_doclayout_l => ("pp-doclayout-l", "pp-doclayout", (640, 640), DOCLAYOUT_23_LABELS);
        /// Create configuration for PP-DocLayout-plus-L model (20 classes).
        pp_doclayout_plus_l => ("pp-doclayout_plus-l", "pp-doclayout", (800, 800), DOCLAYOUT_PLUS_LABELS);
        /// Create configuration for PP-DocLayoutV2 model (25 classes).
        pp_doclayoutv2 => ("pp-doclayoutv2", "pp-doclayout", (800, 800), DOCLAYOUT_V2_LABELS);
        /// Create configuration for PP-DocLayoutV3 model (25 classes).
        pp_doclayoutv3 => ("pp-doclayoutv3", "pp-doclayout", (800, 800), DOCLAYOUT_V2_LABELS);
    }

    /// Create configuration for PP-DocLayoutV4 model (25 classes).
    ///
    /// PP-DocLayoutV4 keeps the PP-DocLayoutV3 labels and predicts a
    /// quadrilateral per region plus pairwise reading-order logits.
    pub fn pp_doclayoutv4() -> Self {
        Self {
            model_name: "pp-doclayoutv4".to_string(),
            ..Self::pp_doclayoutv3()
        }
    }
}

/// Keeps the `max_elements` highest-scoring elements (ties to the earlier
/// one), in their existing reading order.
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

/// Enum for different layout detection model types.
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

/// Generic layout detection adapter.
///
/// This adapter uses one of the layout detection models (PicoDet, RT-DETR, or PP-DocLayout)
/// and adapts the model output to the LayoutDetectionTask output format.
#[derive(Debug)]
pub struct LayoutDetectionAdapter {
    model: LayoutModel,
    postprocessor: LayoutPostProcess,
    model_config: LayoutModelConfig,
    info: AdapterInfo,
    config: LayoutDetectionConfig,
}

impl LayoutDetectionAdapter {
    /// Creates a new layout detection adapter with PicoDet model.
    pub fn new_picodet(
        model: PicoDetModel,
        postprocessor: LayoutPostProcess,
        model_config: LayoutModelConfig,
        info: AdapterInfo,
        config: LayoutDetectionConfig,
    ) -> Self {
        Self {
            model: LayoutModel::PicoDet(model),
            postprocessor,
            model_config,
            info,
            config,
        }
    }

    /// Creates a new layout detection adapter with RT-DETR model.
    pub fn new_rtdetr(
        model: RTDetrModel,
        postprocessor: LayoutPostProcess,
        model_config: LayoutModelConfig,
        info: AdapterInfo,
        config: LayoutDetectionConfig,
    ) -> Self {
        Self {
            model: LayoutModel::RTDetr(model),
            postprocessor,
            model_config,
            info,
            config,
        }
    }

    /// Creates a new layout detection adapter with PP-DocLayout model.
    pub fn new_pp_doclayout(
        model: PPDocLayoutModel,
        postprocessor: LayoutPostProcess,
        model_config: LayoutModelConfig,
        info: AdapterInfo,
        config: LayoutDetectionConfig,
    ) -> Self {
        Self {
            model: LayoutModel::PPDocLayout(model),
            postprocessor,
            model_config,
            info,
            config,
        }
    }

    /// Postprocesses model predictions to layout elements.
    fn postprocess(
        &self,
        predictions: &ndarray::Array4<f32>,
        img_shapes: Vec<ImageScaleInfo>,
        config: &LayoutDetectionConfig,
    ) -> LayoutDetectionOutput {
        if self.model_config.model_type == "pp-doclayout" {
            return self.postprocess_pp_doclayout(predictions, img_shapes, config);
        }

        let (boxes, class_ids, scores) = self.postprocessor.apply(predictions, img_shapes);

        let mut elements = Vec::with_capacity(boxes.len());

        // Convert to layout elements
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

            // Apply NMS with merge modes if configured (PP-StructureV3 merge_bboxes_mode)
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

        LayoutDetectionOutput {
            elements,
            is_reading_order_sorted: false, // Will be set by execute() based on model output
        }
    }

    fn postprocess_pp_doclayout(
        &self,
        predictions: &ndarray::Array4<f32>,
        img_shapes: Vec<ImageScaleInfo>,
        config: &LayoutDetectionConfig,
    ) -> LayoutDetectionOutput {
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

            let orig_width = img_shape.src_w;
            let orig_height = img_shape.src_h;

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

                let x1 = pred[[box_idx, 0, 2]];
                let y1 = pred[[box_idx, 0, 3]];
                let x2 = pred[[box_idx, 0, 4]];
                let y2 = pred[[box_idx, 0, 5]];

                let (sx1, sy1, sx2, sy2) =
                    LayoutPostProcess::convert_bbox_coords(x1, y1, x2, y2, orig_width, orig_height);

                if !LayoutPostProcess::is_valid_box(sx1, sy1, sx2, sy2) {
                    continue;
                }

                let bbox = crate::processors::BoundingBox::from_coords(sx1, sy1, sx2, sy2);
                let order_pair = match order_mode {
                    PpDocLayoutOrderMode::V2 => (pred[[box_idx, 0, 6]], pred[[box_idx, 0, 7]]),
                    PpDocLayoutOrderMode::V3 => (pred[[box_idx, 0, 6]], 0.0),
                    PpDocLayoutOrderMode::None => (0.0, 0.0),
                };
                boxes.push(LayoutBox {
                    bbox,
                    class: class_id as usize,
                    score,
                    order: order_pair,
                });
            }

            // Keep floating-point coords here to match PaddleX: crops are truncated later.
            // Rounding at this stage introduces ~1px shifts that can destabilize table structure.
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
            // V2 sorts by column then row. V3 has a single order key and a constant second component.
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

        LayoutDetectionOutput {
            elements,
            is_reading_order_sorted: false,
        }
    }

    /// Post-processes PP-DocLayoutV4 outputs: quads are filtered by quad
    /// geometry and the survivors sorted by the decoded reading order, then
    /// emitted as their enclosing boxes clipped to the page, with each page's
    /// predicted deformation.
    fn postprocess_pp_doclayout_v4(
        model_config: &LayoutModelConfig,
        outputs: &PpDocLayoutV4Outputs<'_>,
        img_shapes: &[ImageScaleInfo],
        config: &LayoutDetectionConfig,
    ) -> LayoutDetectionDetailedOutput {
        // Task configs key thresholds and merge modes by label; the
        // detector works with class IDs.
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
                    // PaddleX `restructured_boxes`: clip to the page, then
                    // truncate to integer pixels.
                    let x1 = bbox.x_min().max(0.0).trunc();
                    let y1 = bbox.y_min().max(0.0).trunc();
                    let x2 = bbox.x_max().min(width).trunc();
                    let y2 = bbox.y_max().min(height).trunc();
                    LayoutPostProcess::is_valid_box(x1, y1, x2, y2).then(|| {
                        LayoutDetectionElement {
                            bbox: crate::processors::BoundingBox::from_coords(x1, y1, x2, y2),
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

        LayoutDetectionDetailedOutput {
            elements,
            is_reading_order_sorted: true,
            page_deformations,
        }
    }

    /// Runs layout detection and also returns the page geometry of models
    /// that predict it (PP-DocLayoutV4's `warp_params`); other models report
    /// `None` per image.
    pub fn execute_detailed(
        &self,
        input: ImageTaskInput,
        config: Option<&LayoutDetectionConfig>,
    ) -> Result<LayoutDetectionDetailedOutput, OCRError> {
        // Use provided config or fall back to stored config
        let effective_config = config.unwrap_or(&self.config);
        let batch_len = input.images.len();
        let images = input
            .images
            .iter()
            .map(|img| std::borrow::Cow::Borrowed(img.as_ref()))
            .collect();

        if let LayoutModel::PPDocLayout(model) = &self.model
            && (self.model_config.model_name == "pp-doclayoutv4" || model.is_pp_doclayout_v4())
        {
            return model
                .forward_v4_with(images, |outputs, img_shapes| {
                    Ok(Self::postprocess_pp_doclayout_v4(
                        &self.model_config,
                        outputs,
                        img_shapes,
                        effective_config,
                    ))
                })
                .map_err(|e| {
                    OCRError::adapter_execution_error(
                        "LayoutDetectionAdapter",
                        format!("PP-DocLayoutV4 forward (batch_size={})", batch_len),
                        e,
                    )
                });
        }

        let num_classes = self.model_config.num_classes;
        let error = |name, e| {
            OCRError::adapter_execution_error(
                "LayoutDetectionAdapter",
                format!("{name} forward (batch_size={batch_len})"),
                e,
            )
        };
        let (predictions, img_shapes) = match &self.model {
            LayoutModel::PicoDet(model) | LayoutModel::PPDocLayout(model) => {
                let (output, shapes) = model
                    .forward_rgb(images, &PicoDetPostprocessConfig { num_classes })
                    .map_err(|e| {
                        if matches!(self.model, LayoutModel::PPDocLayout(_)) {
                            tracing::error!("PPDocLayout forward error: {:?}", e);
                            error("PPDocLayout", e)
                        } else {
                            error("PicoDet", e)
                        }
                    })?;
                (output.predictions, shapes)
            }
            LayoutModel::RTDetr(model) => {
                let (output, shapes) = model
                    .forward_rgb(images, &RTDetrPostprocessConfig { num_classes })
                    .map_err(|e| error("RTDetr", e))?;
                (output.predictions, shapes)
            }
        };

        // Check if predictions include reading order info
        // Shape is [batch, num_boxes, 1, N] where:
        // - N=8: PP-DocLayoutV2 format with (col, row) order indices
        // - N=7: PP-DocLayoutV3 format with single order_key index
        let feature_dim = predictions.shape().get(3).copied().unwrap_or(0);
        let has_reading_order = feature_dim == 7 || feature_dim == 8;

        // Postprocess predictions
        let mut output = self.postprocess(&predictions, img_shapes, effective_config);
        output.is_reading_order_sorted = has_reading_order;

        Ok(LayoutDetectionDetailedOutput::from_output(output))
    }

    fn paddlex_layout_nms(boxes: &[LayoutBox]) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..boxes.len()).collect();
        indices.sort_by(|&a, &b| {
            boxes[b]
                .score
                .partial_cmp(&boxes[a].score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Keep the score-sorted candidate list immutable and mark suppressed
        // positions in place. Rebuilding a filtered `Vec` after every selected
        // box copies the entire surviving tail repeatedly (O(n^2) extra moves)
        // on dense layout outputs. NMS still performs the required pairwise IoU
        // checks, but now uses one allocation and no candidate-list compaction.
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
                // Match the previous `iou < threshold` filter exactly: invalid
                // (NaN) IoUs are discarded instead of leaking into later NMS
                // iterations.
                if iou >= threshold || iou.is_nan() {
                    suppressed[next_pos] = true;
                }
            }
        }
        selected
    }

    fn paddlex_iou(
        box1: &crate::processors::BoundingBox,
        box2: &crate::processors::BoundingBox,
    ) -> f32 {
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

impl ModelAdapter for LayoutDetectionAdapter {
    type Task = LayoutDetectionTask;

    fn info(&self) -> AdapterInfo {
        self.info.clone()
    }

    fn execute(
        &self,
        input: <Self::Task as Task>::Input,
        config: Option<&<Self::Task as Task>::Config>,
    ) -> Result<<Self::Task as Task>::Output, OCRError> {
        self.execute_detailed(input, config)
            .map(LayoutDetectionDetailedOutput::into_output)
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn recommended_batch_size(&self) -> usize {
        4 // Default batch size for layout detection
    }
}

/// Builder for layout detection adapters.
#[derive(Debug, Default)]
pub struct LayoutDetectionAdapterBuilder {
    config: super::builder_config::AdapterBuilderConfig<LayoutDetectionConfig>,
    model_config: Option<LayoutModelConfig>,
}

impl LayoutDetectionAdapterBuilder {
    /// Creates a new builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the model configuration.
    pub fn model_config(mut self, config: LayoutModelConfig) -> Self {
        self.model_config = Some(config);
        self
    }

    /// Sets the task configuration.
    pub fn task_config(mut self, config: LayoutDetectionConfig) -> Self {
        self.config = self.config.with_task_config(config);
        self
    }

    /// Sets the score threshold.
    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.config.task_config.score_threshold = threshold;
        self
    }

    /// Sets the maximum number of elements.
    pub fn max_elements(mut self, max: usize) -> Self {
        self.config.task_config.max_elements = max;
        self
    }

    /// Builds the adapter with the specified model configuration.
    fn build_with_config(
        self,
        model_source: crate::core::ModelSource,
        model_config: LayoutModelConfig,
    ) -> Result<LayoutDetectionAdapter, OCRError> {
        let (task_config, ort_config) =
            self.config
                .into_validated_parts()
                .map_err(|err| OCRError::ConfigError {
                    message: err.to_string(),
                })?;

        let input_name = (model_config.model_type == "pp-doclayout").then_some("image");
        let inference = if let Some(ort) = ort_config {
            let config = crate::core::config::ModelInferenceConfig {
                ort_session: Some(super::prefer_heuristic_cudnn_search(ort)),
                ..Default::default()
            };
            OrtInfer::from_config(&config, model_source, input_name)?
        } else {
            OrtInfer::new(model_source, input_name)?
        };

        // Create postprocessor
        let postprocessor = LayoutPostProcess::new(
            model_config.num_classes,
            task_config.score_threshold,
            task_config.nms_threshold, // Use config value instead of hardcoded 0.5
            task_config.max_elements,
            model_config.model_type.clone(),
        );

        // Create adapter info
        let info = AdapterInfo::new(
            format!("LayoutDetection_{}", model_config.model_name),
            TaskType::LayoutDetection,
            format!(
                "Layout detection adapter for {} with {} classes",
                model_config.model_name, model_config.num_classes
            ),
        );

        let model = match model_config.model_type.as_str() {
            "picodet" => {
                let mut builder = PicoDetModelBuilder::new();
                if let Some((height, width)) = model_config.input_size {
                    builder = builder.image_shape(height, width);
                }
                LayoutModel::PicoDet(builder.build(inference)?)
            }
            "rtdetr" => LayoutModel::RTDetr(RTDetrModelBuilder::new().build(inference)?),
            "pp-doclayout" => {
                let mut builder = PPDocLayoutModelBuilder::new();
                if let Some((height, width)) = model_config.input_size {
                    builder = builder.image_shape(height, width);
                }
                LayoutModel::PPDocLayout(builder.build(inference)?)
            }
            _ => {
                return Err(OCRError::InvalidInput {
                    message: format!(
                        "Unknown model type: '{}'. Supported types: picodet, rtdetr, pp-doclayout",
                        model_config.model_type
                    ),
                });
            }
        };

        Ok(LayoutDetectionAdapter {
            model,
            postprocessor,
            model_config,
            info,
            config: task_config,
        })
    }
}

impl AdapterBuilder for LayoutDetectionAdapterBuilder {
    type Config = LayoutDetectionConfig;
    type Adapter = LayoutDetectionAdapter;

    fn build(
        self,
        model_source: impl Into<crate::core::ModelSource>,
    ) -> Result<Self::Adapter, OCRError> {
        let model_config = self
            .model_config
            .clone()
            .ok_or_else(|| OCRError::InvalidInput {
                message: "Model configuration is required".to_string(),
            })?;

        self.build_with_config(model_source.into(), model_config)
    }

    fn with_config(mut self, config: Self::Config) -> Self {
        self.config = self.config.with_task_config(config);
        self
    }

    fn adapter_type(&self) -> &str {
        "LayoutDetection"
    }
}

impl crate::core::traits::OrtConfigurable for LayoutDetectionAdapterBuilder {
    fn with_ort_config(mut self, config: crate::core::config::OrtSessionConfig) -> Self {
        self.config = self.config.with_ort_config(config);
        self
    }
}

// Type aliases and builders for specific models

macro_rules! layout_builder_impl {
    ($builder:ident, $kind:literal, $default:ident) => {
        #[doc = concat!("Builder for the ", $kind, " detection adapter.")]
        pub struct $builder {
            inner: LayoutDetectionAdapterBuilder,
        }

        impl Default for $builder {
            fn default() -> Self {
                Self::from_model_config(LayoutModelConfig::$default())
            }
        }
        impl $builder {
            fn from_model_config(config: LayoutModelConfig) -> Self {
                Self {
                    inner: LayoutDetectionAdapterBuilder::new().model_config(config),
                }
            }

            /// Sets the task configuration.
            pub fn task_config(mut self, config: LayoutDetectionConfig) -> Self {
                self.inner = self.inner.task_config(config);
                self
            }

            /// Sets the score threshold.
            pub fn score_threshold(mut self, threshold: f32) -> Self {
                self.inner = self.inner.score_threshold(threshold);
                self
            }

            /// Sets the maximum number of elements.
            pub fn max_elements(mut self, max: usize) -> Self {
                self.inner = self.inner.max_elements(max);
                self
            }
        }

        impl crate::core::traits::OrtConfigurable for $builder {
            fn with_ort_config(mut self, config: crate::core::config::OrtSessionConfig) -> Self {
                self.inner = self.inner.with_ort_config(config);
                self
            }
        }

        impl AdapterBuilder for $builder {
            type Config = LayoutDetectionConfig;
            type Adapter = LayoutDetectionAdapter;

            fn build(
                self,
                model_source: impl Into<crate::core::ModelSource>,
            ) -> Result<Self::Adapter, OCRError> {
                self.inner.build(model_source)
            }

            fn with_config(mut self, config: Self::Config) -> Self {
                self.inner = self.inner.with_config(config);
                self
            }

            fn adapter_type(&self) -> &str {
                $kind
            }
        }
    };
}

/// PicoDet layout detection adapter.
pub type PicoDetLayoutAdapter = LayoutDetectionAdapter;

impl PicoDetLayoutAdapterBuilder {
    /// Creates a new builder with default PicoDet layout 1x configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new builder with PicoDet-S layout 3 class configuration.
    pub fn new_3cls() -> Self {
        Self::from_model_config(LayoutModelConfig::picodet_s_layout_3cls())
    }
}

layout_builder_impl!(
    PicoDetLayoutAdapterBuilder,
    "PicoDetLayout",
    picodet_layout_1x
);

/// RT-DETR layout detection adapter.
pub type RTDetrLayoutAdapter = LayoutDetectionAdapter;

impl RTDetrLayoutAdapterBuilder {
    /// Creates a new builder with default RT-DETR-H layout 3 class configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new builder with RT-DETR-H layout 17 class configuration.
    pub fn new_17cls() -> Self {
        Self::from_model_config(LayoutModelConfig::rtdetr_h_layout_17cls())
    }
}

layout_builder_impl!(
    RTDetrLayoutAdapterBuilder,
    "RTDetrLayout",
    rtdetr_h_layout_3cls
);

/// PP-DocLayout detection adapter.
pub type PPDocLayoutAdapter = LayoutDetectionAdapter;

impl PPDocLayoutAdapterBuilder {
    /// Creates a new builder with the specified PP-DocLayout model variant.
    ///
    /// # Arguments
    ///
    /// * `model_name` - Model variant name. Supported values (any other value
    ///   falls back to `"PP-DocLayout-L"`):
    ///   - `"PP-DocLayout-S"` - Small model (480x480)
    ///   - `"PP-DocLayout-M"` - Medium model (640x640)
    ///   - `"PP-DocLayout-L"` - Large model (640x640, default)
    ///   - `"PP-DocLayout_plus-L"` - Plus-Large model (800x800)
    ///   - `"PP-DocLayoutV2"` / `"PP-DocLayout-V2"` - PP-DocLayoutV2 model (800x800)
    ///   - `"PP-DocLayoutV3"` / `"PP-DocLayout-V3"` - PP-DocLayoutV3 model (800x800)
    ///   - `"PP-DocLayoutV4"` / `"PP-DocLayout-V4"` - PP-DocLayoutV4 model (800x800, quadrilaterals and decoded reading order)
    ///   - `"PP-DocBlockLayout"` - Block layout model (640x640)
    ///
    /// # Example
    ///
    /// ```no_run
    /// use std::path::Path;
    /// use oar_ocr_core::core::traits::adapter::AdapterBuilder;
    /// use oar_ocr_core::domain::adapters::PPDocLayoutAdapterBuilder;
    ///
    /// # fn main() -> Result<(), oar_ocr_core::core::OCRError> {
    /// let _adapter = PPDocLayoutAdapterBuilder::new("PP-DocLayout-S")
    ///     .build(Path::new("model.onnx"))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(model_name: impl AsRef<str>) -> Self {
        let name = model_name.as_ref();
        let config = match name {
            "PP-DocLayout-S" => LayoutModelConfig::pp_doclayout_s(),
            "PP-DocLayout-M" => LayoutModelConfig::pp_doclayout_m(),
            "PP-DocLayout-L" => LayoutModelConfig::pp_doclayout_l(),
            "PP-DocLayout_plus-L" => LayoutModelConfig::pp_doclayout_plus_l(),
            "PP-DocLayoutV2" | "PP-DocLayout-V2" => LayoutModelConfig::pp_doclayoutv2(),
            "PP-DocLayoutV3" | "PP-DocLayout-V3" => LayoutModelConfig::pp_doclayoutv3(),
            "PP-DocLayoutV4" | "PP-DocLayout-V4" => LayoutModelConfig::pp_doclayoutv4(),
            "PP-DocBlockLayout" => LayoutModelConfig::pp_docblocklayout(),
            _ => {
                // Default to pp-doclayout-l for unknown variants
                LayoutModelConfig::pp_doclayout_l()
            }
        };

        Self::from_model_config(config)
    }
}

layout_builder_impl!(PPDocLayoutAdapterBuilder, "PPDocLayout", pp_doclayout_l);

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows are split per image by `bbox_num`, each image decodes order from
    /// its own matrices, boxes are clipped to their own page, and each page
    /// keeps its own deformation.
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
        // Image 0: query 1 directly precedes query 0. Image 1 has one box.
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
            LayoutDetectionAdapter::postprocess_pp_doclayout_v4(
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

    /// Over the cap, the lowest scores go and the rest keep reading order.
    #[test]
    fn capping_drops_the_lowest_scores_in_reading_order() {
        let element = |score| LayoutDetectionElement {
            bbox: crate::processors::BoundingBox::from_coords(0., 0., 1., 1.),
            element_type: "text".into(),
            score,
        };
        let mut elements: Vec<_> = [0.5, 0.9, 0.4, 0.8].map(element).into();
        cap_by_score(&mut elements, 2);
        let scores: Vec<f32> = elements.iter().map(|e| e.score).collect();
        assert_eq!(scores, vec![0.9, 0.8]);
    }

    fn compacting_nms_reference(
        boxes: &[crate::processors::BoundingBox],
        classes: &[usize],
        scores: &[f32],
    ) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..boxes.len()).collect();
        indices.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut selected = Vec::new();
        while let Some(&current) = indices.first() {
            let current_class = classes[current];
            selected.push(current);
            indices = indices
                .into_iter()
                .skip(1)
                .filter(|&idx| {
                    let threshold = if classes[idx] == current_class {
                        0.6
                    } else {
                        0.98
                    };
                    LayoutDetectionAdapter::paddlex_iou(&boxes[current], &boxes[idx]) < threshold
                })
                .collect();
        }
        selected
    }

    #[test]
    fn paddlex_layout_nms_matches_compacting_reference_on_dense_input() {
        let mut boxes: Vec<_> = (0..256)
            .map(|i| {
                let x = ((i * 37) % 80) as f32;
                let y = ((i * 53) % 80) as f32;
                let size = 18.0 + (i % 11) as f32;
                crate::processors::BoundingBox::from_coords(x, y, x + size, y + size)
            })
            .collect();
        boxes.push(crate::processors::BoundingBox::from_coords(
            f32::NAN,
            0.0,
            10.0,
            10.0,
        ));
        let classes: Vec<_> = (0..boxes.len()).map(|i| i % 7).collect();
        let scores: Vec<_> = (0..boxes.len())
            .map(|i| ((i * 97) % 1_000) as f32 / 1_000.0)
            .collect();

        let expected = compacting_nms_reference(&boxes, &classes, &scores);
        let candidates: Vec<_> = boxes
            .into_iter()
            .zip(classes)
            .zip(scores)
            .map(|((bbox, class), score)| LayoutBox {
                bbox,
                class,
                score,
                order: (0., 0.),
            })
            .collect();
        let actual = LayoutDetectionAdapter::paddlex_layout_nms(&candidates);

        assert_eq!(actual, expected);
    }

    /// An unset cuDNN search becomes Heuristic for layout detectors, while
    /// explicit choices and other providers are left alone.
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
