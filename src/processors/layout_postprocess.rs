//! Layout Detection Post-processing
//!
//! This module implements post-processing for layout detection models including
//! PicoDet, RT-DETR, and PP-DocLayout series models.

use crate::predictors::MergeBboxMode;
use crate::processors::{BoundingBox, ImageScaleInfo};
use ndarray::{ArrayView3, Axis};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

type LayoutPostprocessOutput = (Vec<Vec<BoundingBox>>, Vec<Vec<usize>>, Vec<Vec<f32>>);
type Detections = (Vec<BoundingBox>, Vec<usize>, Vec<f32>);

/// Layout detection post-processor for models like PicoDet and RT-DETR.
///
/// This processor converts model predictions into bounding boxes with class labels
/// and confidence scores for document layout elements.
#[derive(Debug, Clone)]
pub struct LayoutPostProcess {
    /// Number of classes the model predicts
    num_classes: usize,
    /// Score threshold for filtering predictions
    score_threshold: f32,
    /// Non-maximum suppression threshold
    nms_threshold: f32,
    nms_enabled: bool,
    /// Maximum number of detections to return
    max_detections: usize,
    /// Model type (e.g., "picodet", "rtdetr", "pp-doclayout")
    model_type: String,
}

impl LayoutPostProcess {
    /// Creates a new layout detection post-processor.
    pub fn new(
        num_classes: usize,
        score_threshold: f32,
        nms_threshold: f32,
        max_detections: usize,
        model_type: String,
    ) -> Self {
        Self {
            num_classes,
            score_threshold,
            nms_threshold,
            nms_enabled: true,
            max_detections,
            model_type,
        }
    }

    /// Enable or disable non-maximum suppression (enabled by default).
    /// Score filtering, the detection limit and reading order still apply.
    pub fn with_apply_nms(mut self, enabled: bool) -> Self {
        self.nms_enabled = enabled;
        self
    }

    /// Applies post-processing to layout detection model predictions.
    ///
    /// # Arguments
    /// * `predictions` - Model output tensor [batch, num_boxes, 4 + num_classes]
    /// * `img_shapes` - Original image dimensions for each image in batch
    ///
    /// # Returns
    /// Tuple of (bounding_boxes, class_ids, scores) for each image in batch
    pub fn apply(
        &self,
        predictions: &ndarray::Array4<f32>,
        img_shapes: Vec<ImageScaleInfo>,
    ) -> LayoutPostprocessOutput {
        let batch_size = predictions.shape()[0];
        let n = batch_size.min(img_shapes.len());

        // Each batch entry is independent; the postprocess loop
        // (parsing, NMS, score thresholding) is dominated by CPU work, so
        // we fan it out across cores. The threads only read shared state
        // (model_type strings, thresholds) which is immutable.
        (0..n)
            .into_par_iter()
            .map(|batch_idx| {
                let img_shape = &img_shapes[batch_idx];
                let pred = predictions.index_axis(Axis(0), batch_idx);
                if self.model_type == "pp-doclayout" {
                    self.process_pp_doclayout(pred, img_shape)
                } else {
                    self.process_picodet(pred, img_shape)
                }
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }

    /// Process PicoDet model output.
    fn process_picodet(
        &self,
        predictions: ArrayView3<f32>,
        img_shape: &ImageScaleInfo,
    ) -> Detections {
        let mut boxes = Vec::new();
        let mut classes = Vec::new();
        let mut scores = Vec::new();

        let feature_dim = predictions.shape()[2];
        if feature_dim == 0 {
            return (boxes, classes, scores);
        }
        let data: Cow<'_, [f32]> = match predictions.as_slice() {
            Some(slice) => Cow::Borrowed(slice),
            None => {
                let (mut vec, offset) = predictions.to_owned().into_raw_vec_and_offset();
                if let Some(offset) = offset
                    && offset != 0
                {
                    vec.drain(0..offset);
                }
                Cow::Owned(vec)
            }
        };

        for row in data
            .chunks_exact(feature_dim)
            .take(predictions.len() / feature_dim)
        {
            let (class, score, x1, y1, x2, y2) = if feature_dim == 4 + self.num_classes {
                // Keep the first maximum, including the original all-negative score behavior.
                let (class, score) = row[4..].iter().enumerate().fold(
                    (0, f32::NEG_INFINITY),
                    |best, (i, &score)| {
                        if score > best.1 { (i, score) } else { best }
                    },
                );
                (class, score, row[0], row[1], row[2], row[3])
            } else if let Some(prediction) = self.parse_compact_prediction(row) {
                if prediction.0 >= self.num_classes {
                    continue;
                }
                prediction
            } else {
                continue;
            };
            if score.is_nan() || score < self.score_threshold {
                continue;
            }
            if let Some(bbox) = Self::scaled_box(x1, y1, x2, y2, img_shape) {
                boxes.push(bbox);
                classes.push(class);
                scores.push(score);
            }
        }
        self.apply_nms(boxes, classes, scores, &[])
    }

    /// Process PP-DocLayout model output.
    ///
    /// Handles 6-dim format (PP-DocLayout), 7-dim format (PP-DocLayoutV3), and 8-dim format (PP-DocLayoutV2).
    /// - 6-dim: [class_id, score, x1, y1, x2, y2]
    /// - 7-dim: [class_id, score, x1, y1, x2, y2, extra]
    /// - 8-dim: [class_id, score, x1, y1, x2, y2, col_index, row_index]
    ///
    /// For 8-dim format, boxes are sorted by reading order (col_index ascending, row_index ascending)
    /// after NMS filtering.
    fn process_pp_doclayout(
        &self,
        predictions: ArrayView3<f32>,
        img_shape: &ImageScaleInfo,
    ) -> (Vec<BoundingBox>, Vec<usize>, Vec<f32>) {
        let (rows, width, features) = predictions.dim();
        let mut boxes = Vec::new();
        let mut classes = Vec::new();
        let mut scores = Vec::new();
        let mut reading_order = Vec::new();
        if width == 0 || features < 6 {
            return (boxes, classes, scores);
        }
        for i in 0..rows {
            let row: ndarray::ArrayView1<'_, f32> = predictions.slice(ndarray::s![i, 0, ..]);
            let class = row[0] as i32;
            let score = row[1];
            if score.is_nan()
                || score < self.score_threshold
                || class < 0
                || class as usize >= self.num_classes
            {
                continue;
            }
            if let Some(bbox) = Self::scaled_box(row[2], row[3], row[4], row[5], img_shape) {
                boxes.push(bbox);
                classes.push(class as usize);
                scores.push(score);
                if features == 8 {
                    reading_order.push((row[6], row[7]));
                }
            }
        }
        self.apply_nms(boxes, classes, scores, &reading_order)
    }

    fn scaled_box(
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        shape: &ImageScaleInfo,
    ) -> Option<BoundingBox> {
        let (x1, y1, x2, y2) = Self::convert_bbox_coords(x1, y1, x2, y2, shape.src_w, shape.src_h);
        Self::is_valid_box(x1, y1, x2, y2).then(|| BoundingBox::from_coords(x1, y1, x2, y2))
    }

    fn parse_compact_prediction(&self, row: &[f32]) -> Option<(usize, f32, f32, f32, f32, f32)> {
        if row.len() < 6 {
            return None;
        }
        // Try class/score/coords, coords/score/class, then score/class/coords in model order.
        for (class, score, coords) in [(0, 1, 2), (5, 4, 0), (1, 0, 2)] {
            let score = row[score];
            let valid_score = if self.model_type == "rtdetr" {
                score.is_finite()
            } else {
                Self::is_valid_score(score)
            };
            if valid_score && Self::is_valid_class(row[class], self.num_classes) {
                let b = &row[coords..];
                return Some((
                    row[class].round() as usize,
                    self.adjust_score(score),
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                ));
            }
        }
        None
    }

    pub(crate) fn convert_bbox_coords(
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        orig_width: f32,
        orig_height: f32,
    ) -> (f32, f32, f32, f32) {
        let normalized = x2 <= 1.05
            && y2 <= 1.05
            && x1 >= -0.05
            && y1 >= -0.05
            && orig_width > 0.0
            && orig_height > 0.0;

        if normalized {
            (
                x1.clamp(0.0, 1.0) * orig_width,
                y1.clamp(0.0, 1.0) * orig_height,
                x2.clamp(0.0, 1.0) * orig_width,
                y2.clamp(0.0, 1.0) * orig_height,
            )
        } else {
            (
                x1.clamp(0.0, orig_width),
                y1.clamp(0.0, orig_height),
                x2.clamp(0.0, orig_width),
                y2.clamp(0.0, orig_height),
            )
        }
    }

    pub(crate) fn is_valid_box(x1: f32, y1: f32, x2: f32, y2: f32) -> bool {
        x2 > x1 && y2 > y1 && x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()
    }

    fn is_valid_score(score: f32) -> bool {
        score.is_finite() && (0.0..=1.0 + f32::EPSILON).contains(&score)
    }

    fn is_valid_class(raw: f32, num_classes: usize) -> bool {
        if !raw.is_finite() {
            return false;
        }
        let class_id = raw.round() as i32;
        class_id >= 0 && (class_id as usize) < num_classes + 5
    }

    fn adjust_score(&self, raw_score: f32) -> f32 {
        if self.model_type == "rtdetr" {
            raw_score.clamp(0.0, 1.0)
        } else {
            raw_score
        }
    }

    /// Compute indices to keep after NMS.
    /// Returns the indices of boxes that survive non-maximum suppression.
    fn compute_nms_keep_indices(
        &self,
        boxes: &[BoundingBox],
        classes: &[usize],
        scores: &[f32],
    ) -> Vec<usize> {
        // Sort by score in descending order
        let mut indices: Vec<usize> = (0..boxes.len()).collect();
        indices.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if !self.nms_enabled {
            indices.truncate(self.max_detections);
            return indices;
        }

        // Precompute AABB bounds once (used by every IoU). This collapses
        // the original 4 separate `fold` passes per box down to one pass.
        let bounds: Vec<(f32, f32, f32, f32)> = boxes.iter().map(|b| b.aabb()).collect();

        let mut keep = Vec::new();
        let mut suppressed = vec![false; boxes.len()];

        for pos in 0..indices.len() {
            let i = indices[pos];
            if suppressed[i] {
                continue;
            }

            keep.push(i);
            if keep.len() >= self.max_detections {
                break;
            }

            let (ix1, iy1, ix2, iy2) = bounds[i];
            let ic = classes[i];
            let area_i = (ix2 - ix1) * (iy2 - iy1);

            // Suppress later boxes with high IoU against `i`. `indices` is sorted
            // by descending score, so only boxes after `pos` can be suppressed by
            // `i` (earlier ones were already processed). Uses precomputed AABB
            // bounds and skips mismatched classes / already-suppressed boxes.
            for &j in &indices[pos + 1..] {
                if suppressed[j] || classes[j] != ic {
                    continue;
                }
                let (jx1, jy1, jx2, jy2) = bounds[j];
                let inter_x_min = ix1.max(jx1);
                let inter_y_min = iy1.max(jy1);
                let inter_x_max = ix2.min(jx2);
                let inter_y_max = iy2.min(jy2);
                if inter_x_min >= inter_x_max || inter_y_min >= inter_y_max {
                    continue;
                }
                let inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min);
                let area_j = (jx2 - jx1) * (jy2 - jy1);
                let union_area = area_i + area_j - inter_area;
                if union_area > 0.0 {
                    let iou = inter_area / union_area;
                    if iou > self.nms_threshold {
                        suppressed[j] = true;
                    }
                }
            }
        }

        keep
    }

    /// Apply Non-Maximum Suppression to filter overlapping boxes.
    fn apply_nms(
        &self,
        boxes: Vec<BoundingBox>,
        classes: Vec<usize>,
        scores: Vec<f32>,
        reading_order: &[(f32, f32)],
    ) -> Detections {
        let mut keep = self.compute_nms_keep_indices(&boxes, &classes, &scores);
        if !reading_order.is_empty() {
            keep.sort_by(|&i, &j| {
                let (col, row) = reading_order[i];
                let (next_col, next_row) = reading_order[j];
                col.total_cmp(&next_col)
                    .then_with(|| row.total_cmp(&next_row))
            });
        }
        let filtered_boxes: Vec<BoundingBox> = keep.iter().map(|&i| boxes[i].clone()).collect();
        let filtered_classes: Vec<usize> = keep.iter().map(|&i| classes[i]).collect();
        let filtered_scores: Vec<f32> = keep.iter().map(|&i| scores[i]).collect();

        (filtered_boxes, filtered_classes, filtered_scores)
    }
}

/// Apply unclip ratio to expand/shrink bounding boxes while keeping center fixed.
///
/// This follows PP-StructureV3's `layout_unclip_ratio` parameter behavior.
///
/// # Arguments
/// * `boxes` - Input bounding boxes
/// * `classes` - Class IDs for each box
/// * `width_ratio` - Ratio to apply to box width (1.0 = no change)
/// * `height_ratio` - Ratio to apply to box height (1.0 = no change)
/// * `per_class_ratios` - Optional per-class ratios: class_id -> (width_ratio, height_ratio)
///
/// # Returns
/// Transformed bounding boxes with same center but scaled dimensions
pub fn unclip_boxes(
    boxes: &[BoundingBox],
    classes: &[usize],
    width_ratio: f32,
    height_ratio: f32,
    per_class_ratios: Option<&std::collections::HashMap<usize, (f32, f32)>>,
) -> Vec<BoundingBox> {
    boxes
        .iter()
        .zip(classes.iter())
        .map(|(bbox, &class_id)| {
            // Get ratio for this class
            let (w_ratio, h_ratio) = per_class_ratios
                .and_then(|ratios| ratios.get(&class_id).copied())
                .unwrap_or((width_ratio, height_ratio));

            unclip_box(bbox.clone(), w_ratio, h_ratio)
        })
        .collect()
}

pub(crate) fn unclip_box(bbox: BoundingBox, w_ratio: f32, h_ratio: f32) -> BoundingBox {
    // Skip if ratios are 1.0 (no change)
    if (w_ratio - 1.0).abs() < 1e-6 && (h_ratio - 1.0).abs() < 1e-6 {
        return bbox;
    }

    // Get current bounds in a single pass
    let (x_min, y_min, x_max, y_max) = bbox.aabb();

    // Calculate center and dimensions
    let width = x_max - x_min;
    let height = y_max - y_min;
    let center_x = x_min + width * 0.5;
    let center_y = y_min + height * 0.5;

    let half_w = width * w_ratio * 0.5;
    let half_h = height * h_ratio * 0.5;
    BoundingBox::from_coords(
        center_x - half_w,
        center_y - half_h,
        center_x + half_w,
        center_y + half_h,
    )
}

/// Merge two bounding boxes according to the specified mode.
///
/// # Arguments
/// * `box1` - First bounding box
/// * `box2` - Second bounding box
/// * `mode` - Merge mode to apply
///
/// # Returns
/// Merged bounding box according to the mode
pub fn merge_boxes(box1: &BoundingBox, box2: &BoundingBox, mode: MergeBboxMode) -> BoundingBox {
    let (x1_min, y1_min, x1_max, y1_max) = box1.aabb();
    let (x2_min, y2_min, x2_max, y2_max) = box2.aabb();

    let area1 = (x1_max - x1_min) * (y1_max - y1_min);
    let area2 = (x2_max - x2_min) * (y2_max - y2_min);

    match mode {
        MergeBboxMode::Large if area1 >= area2 => box1.clone(),
        MergeBboxMode::Small if area1 <= area2 => box1.clone(),
        MergeBboxMode::Small | MergeBboxMode::Large => box2.clone(),
        MergeBboxMode::Union => BoundingBox::from_coords(
            x1_min.min(x2_min),
            y1_min.min(y2_min),
            x1_max.max(x2_max),
            y1_max.max(y2_max),
        ),
    }
}

/// Apply Non-Maximum Suppression with per-class merge modes.
///
/// Unlike standard NMS which simply suppresses (discards) overlapping boxes,
/// this function can merge overlapping boxes according to the specified mode.
///
/// # Arguments
/// * `boxes` - Input bounding boxes
/// * `classes` - Class IDs for each box
/// * `scores` - Confidence scores for each box
/// * `class_labels` - Mapping from class ID to label string
/// * `class_merge_modes` - Per-class merge modes (label -> mode)
/// * `nms_threshold` - IoU threshold for overlap detection
/// * `max_detections` - Maximum number of detections to return
///
/// # Returns
/// Tuple of (filtered_boxes, filtered_classes, filtered_scores)
pub fn apply_nms_with_merge(
    boxes: Vec<BoundingBox>,
    classes: Vec<usize>,
    scores: Vec<f32>,
    class_labels: &HashMap<usize, String>,
    class_merge_modes: &HashMap<String, MergeBboxMode>,
    nms_threshold: f32,
    max_detections: usize,
) -> (Vec<BoundingBox>, Vec<usize>, Vec<f32>) {
    if boxes.is_empty() {
        return (boxes, classes, scores);
    }

    // Sort by score in descending order
    let mut indices: Vec<usize> = (0..boxes.len()).collect();
    indices.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut merged = Vec::new();
    let mut processed = vec![false; boxes.len()];

    for &i in &indices {
        if processed[i] {
            continue;
        }

        processed[i] = true;

        // Get merge mode for this class
        let class_label = class_labels
            .get(&classes[i])
            .map(|s| s.as_str())
            .unwrap_or("unknown");
        let merge_mode = class_merge_modes
            .get(class_label)
            .copied()
            .unwrap_or(MergeBboxMode::Large);

        let mut merged_box = boxes[i].clone();
        let mut best_score = scores[i];
        let mut order_idx = i;

        // Find overlapping boxes of the same class and merge them
        for &j in &indices {
            if i != j && !processed[j] && classes[i] == classes[j] {
                let iou = merged_box.iou(&boxes[j]);
                if iou > nms_threshold {
                    // Merge the boxes
                    merged_box = merge_boxes(&merged_box, &boxes[j], merge_mode);
                    best_score = best_score.max(scores[j]);
                    order_idx = order_idx.min(j);
                    processed[j] = true;
                }
            }
        }

        merged.push((order_idx, merged_box, classes[i], best_score));
    }

    // Keep the highest scores, then restore their input reading order.
    merged.truncate(max_detections);
    merged.sort_by_key(|(a, _, _, _)| *a);

    merged
        .into_iter()
        .map(|(_, bbox, class, score)| (bbox, class, score))
        .collect()
}

impl Default for LayoutPostProcess {
    fn default() -> Self {
        Self::new(5, 0.5, 0.5, 100, "picodet".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layout_postprocess_creation() {
        let processor = LayoutPostProcess::default();
        assert_eq!(processor.num_classes, 5);
        assert_eq!(processor.score_threshold, 0.5);
    }

    #[test]
    fn disabling_nms_retains_overlapping_boxes_up_to_the_detection_limit() {
        let rows = ndarray::array![
            [[0.0, 0.7, 60.0, 60.0, 90.0, 90.0]],
            [[0.0, 0.8, 11.0, 11.0, 51.0, 51.0]],
            [[0.0, 0.9, 10.0, 10.0, 50.0, 50.0]],
        ];
        let shape = ImageScaleInfo::new(100.0, 100.0, 1.0, 1.0);
        for (model_type, classes) in [("rtdetr", 1), ("picodet", 3)] {
            let processor = LayoutPostProcess::new(classes, 0.5, 0.5, 2, model_type.into());
            let (_, _, scores) = processor.process_picodet(rows.view(), &shape);
            assert_eq!(scores, [0.9, 0.7]);
            let (_, _, scores) = processor
                .with_apply_nms(false)
                .process_picodet(rows.view(), &shape);
            assert_eq!(scores, [0.9, 0.8]);
        }
    }

    #[test]
    fn test_iou_calculation() {
        let bbox = BoundingBox::from_coords(0., 0., 100., 100.);
        assert_eq!(bbox.iou(&bbox), 1.);
        assert_eq!(
            bbox.iou(&BoundingBox::from_coords(200., 200., 300., 300.)),
            0.
        );
    }

    #[test]
    fn test_pp_doclayout_under_width_output_does_not_panic() {
        // Regression: `process_pp_doclayout` must not index `[box_idx, 0, 5]`
        // when the model emits fewer than 6 feature columns. It should return
        // empty results instead of panicking.
        let processor = LayoutPostProcess::new(17, 0.5, 0.5, 100, "pp-doclayout".to_string());
        let img_shape = ImageScaleInfo::new(100.0, 100.0, 1.0, 1.0);

        // feature_dim = 4 (< 6)
        let preds = ndarray::Array3::<f32>::zeros((3, 1, 4));
        let (boxes, classes, scores) = processor.process_pp_doclayout(preds.view(), &img_shape);
        assert!(boxes.is_empty() && classes.is_empty() && scores.is_empty());

        // Zero rows in the middle dimension.
        let preds = ndarray::Array3::<f32>::zeros((3, 0, 8));
        let (boxes, _, _) = processor.process_pp_doclayout(preds.view(), &img_shape);
        assert!(boxes.is_empty());
    }

    #[test]
    fn test_picodet_argmax_handles_non_positive_scores() {
        // Regression: the class argmax must not seed with 0.0, otherwise a box
        // whose true max class score is negative is mislabeled as class 0 / 0.0.
        // Use a negative threshold so the (correctly-found) max survives filtering.
        let processor = LayoutPostProcess::new(3, -1.0, 1.0, 100, "picodet".to_string());
        let img_shape = ImageScaleInfo::new(100.0, 100.0, 1.0, 1.0);

        // One box: bbox [10,10,50,50], class scores [-0.9, -0.2, -0.5].
        // The true argmax is class 1 (-0.2), not class 0.
        let preds = ndarray::Array3::<f32>::from_shape_vec(
            (1, 1, 4 + 3),
            vec![10.0, 10.0, 50.0, 50.0, -0.9, -0.2, -0.5],
        )
        .unwrap();
        let (boxes, classes, scores) = processor.process_picodet(preds.view(), &img_shape);
        assert_eq!(boxes.len(), 1);
        assert_eq!(classes[0], 1);
        assert!((scores[0] - (-0.2)).abs() < 1e-6);
    }
}
