//! RT-DETR Layout Detection Model
//!
//! This module provides a pure implementation of the RT-DETR model for layout detection.
//! The model is independent of any specific task and can be reused in different contexts.

use crate::core::OCRError;
use crate::core::inference::{OrtInfer, TensorInput};
use crate::processors::{
    DetResizeForTest, ImageScaleInfo, LimitType, NormalizeImage, TensorLayout,
};
use image::RgbImage;
use ndarray::Array2;
use std::borrow::Cow;

type RTDetrPreprocessArtifacts = (
    ndarray::Array4<f32>,
    Vec<ImageScaleInfo>,
    Vec<[f32; 2]>,
    Vec<[f32; 2]>,
);
type RTDetrPreprocessResult = Result<RTDetrPreprocessArtifacts, OCRError>;

/// Preprocessing configuration for RT-DETR model.
#[derive(Debug, Clone)]
pub struct RTDetrPreprocessConfig {
    /// Target image shape (height, width)
    pub image_shape: (u32, u32),
    /// Whether to keep aspect ratio when resizing
    pub keep_ratio: bool,
    /// Limit side length
    pub limit_side_len: u32,
    /// Normalization scale factor
    pub scale: f32,
    /// Normalization mean values (RGB)
    pub mean: Vec<f32>,
    /// Normalization std values (RGB)
    pub std: Vec<f32>,
}

impl Default for RTDetrPreprocessConfig {
    fn default() -> Self {
        Self {
            image_shape: (640, 640),
            keep_ratio: false,
            limit_side_len: 640,
            scale: 1.0 / 255.0,
            // Paddle's RT-DETR exports expect inputs scaled to [0,1] without mean/std shift
            mean: vec![0.0, 0.0, 0.0],
            std: vec![1.0, 1.0, 1.0],
        }
    }
}

/// Postprocessing configuration for RT-DETR model.
#[derive(Debug, Clone)]
pub struct RTDetrPostprocessConfig {
    /// Number of classes
    pub num_classes: usize,
}

/// Output from RT-DETR model.
#[derive(Debug, Clone)]
pub struct RTDetrModelOutput {
    /// Detection predictions tensor [batch_size, num_detections, 6]
    /// Each detection: [x1, y1, x2, y2, score, class_id]
    pub predictions: ndarray::Array4<f32>,
}

/// RT-DETR layout detection model.
///
/// This is a pure model implementation that handles:
/// - Preprocessing: Image resizing and normalization
/// - Inference: Running the ONNX model
/// - Postprocessing: Returning raw predictions
///
/// The model is independent of any specific task or adapter.
#[derive(Debug)]
pub struct RTDetrModel {
    primary_output: usize,
    bbox_num_output: Option<usize>,
    inference: OrtInfer,
    resizer: DetResizeForTest,
    normalizer: NormalizeImage,
    _preprocess_config: RTDetrPreprocessConfig,
}

impl RTDetrModel {
    /// Creates a new RT-DETR model.
    pub fn new(
        inference: OrtInfer,
        preprocess_config: RTDetrPreprocessConfig,
    ) -> Result<Self, OCRError> {
        // Create resizer
        let resizer = DetResizeForTest::new(
            None,
            Some((
                preprocess_config.image_shape.0,
                preprocess_config.image_shape.1,
            )),
            Some(preprocess_config.keep_ratio),
            Some(preprocess_config.limit_side_len),
            Some(LimitType::Max),
            None,
            None,
        );

        // Create normalizer.
        // Paddle models expect BGR input; treat config mean/std as RGB and reorder.
        let normalizer = NormalizeImage::with_color_order_from_rgb_stats(
            Some(preprocess_config.scale),
            preprocess_config.mean.clone(),
            preprocess_config.std.clone(),
            Some(TensorLayout::CHW),
            crate::processors::types::ColorOrder::BGR,
        )?;

        let (primary_output, bbox_num_output) = {
            let session = inference.get_session()?;
            let outputs = session.outputs();
            let primary = outputs
                .iter()
                .position(|output| output.name() == "fetch_name_0")
                .unwrap_or(0);
            let bbox_num = outputs
                .iter()
                .position(|output| output.name() == "fetch_name_1" || output.name() == "bbox_num")
                .filter(|&idx| idx != primary);
            (primary, bbox_num)
        };
        Ok(Self {
            primary_output,
            bbox_num_output,
            inference,
            resizer,
            normalizer,
            _preprocess_config: preprocess_config,
        })
    }

    /// Preprocesses images for RT-DETR model.
    ///
    /// Returns:
    /// - Batch tensor ready for inference
    /// - Image shapes after resizing [h, w, ratio_h, ratio_w]
    /// - Original shapes [h, w]
    /// - Resized shapes [h, w]
    pub fn preprocess(&self, images: Vec<RgbImage>) -> RTDetrPreprocessResult {
        self.preprocess_rgb(images.into_iter().map(Cow::Owned).collect())
    }

    fn preprocess_rgb(&self, images: Vec<Cow<'_, RgbImage>>) -> RTDetrPreprocessResult {
        // Store original dimensions
        let orig_shapes: Vec<[f32; 2]> = images
            .iter()
            .map(|img| [img.height() as f32, img.width() as f32])
            .collect();

        let (resized, img_shapes): (Vec<_>, Vec<_>) =
            self.resizer.apply_rgb(images).into_iter().unzip();
        let resized_shapes = resized
            .iter()
            .map(|img| [img.height() as f32, img.width() as f32])
            .collect();
        let refs: Vec<_> = resized.iter().map(AsRef::as_ref).collect();
        let batch_tensor = self.normalizer.normalize_batch_refs(&refs)?;
        Ok((batch_tensor, img_shapes, orig_shapes, resized_shapes))
    }

    /// Runs inference on the preprocessed batch tensor.
    ///
    /// RT-DETR requires both `scale_factor` and `im_shape` inputs.
    pub fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
        scale_factor: &Array2<f32>,
        im_shape: &Array2<f32>,
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        let inputs = vec![
            ("image", TensorInput::Array4(batch_tensor)),
            ("scale_factor", TensorInput::Array2(scale_factor)),
            ("im_shape", TensorInput::Array2(im_shape)),
        ];

        let index = self.primary_output;
        let bbox_num_index = self.bbox_num_output;
        let batch_size = batch_tensor.shape()[0];
        self.inference.infer_with_outputs(&inputs, |outputs| {
            let value = outputs.get(index).ok_or_else(|| OCRError::InvalidInput {
                message: "RT-DETR: no output returned".into(),
            })?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| OCRError::tensor_operation("RT-DETR output", e))?;
            match shape.as_ref() {
                &[n, d] => {
                    let num_boxes = usize::try_from(n).map_err(|_| OCRError::InvalidInput {
                        message: format!("RT-DETR: invalid box count {n}"),
                    })?;
                    let feature_dim = usize::try_from(d).map_err(|_| OCRError::InvalidInput {
                        message: format!("RT-DETR: invalid feature dim {d}"),
                    })?;
                    let bbox_nums = if batch_size > 1 {
                        bbox_num_index
                            .and_then(|idx| outputs.get(idx))
                            .and_then(extract_bbox_num_counts)
                    } else {
                        None
                    };
                    pack_rtdetr_2d_output(
                        data,
                        num_boxes,
                        feature_dim,
                        batch_size,
                        bbox_nums.as_deref(),
                    )
                }
                &[b, n, h, d] => {
                    let dims = [b, n, h, d]
                        .into_iter()
                        .map(|dim| {
                            usize::try_from(dim).map_err(|_| OCRError::InvalidInput {
                                message: format!("RT-DETR: negative output dimension {dim}"),
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    ndarray::Array4::from_shape_vec(
                        [dims[0], dims[1], dims[2], dims[3]],
                        data.to_vec(),
                    )
                    .map_err(|e| OCRError::tensor_operation("RT-DETR output shape", e))
                }
                other => Err(OCRError::InvalidInput {
                    message: format!("RT-DETR: expected 2D or 4D output, got {other:?}"),
                }),
            }
        })
    }

    /// Postprocesses model predictions.
    ///
    /// For RT-DETR, we just return the raw predictions.
    /// The adapter layer will handle converting these to task-specific outputs.
    pub fn postprocess(
        &self,
        predictions: ndarray::Array4<f32>,
        _config: &RTDetrPostprocessConfig,
    ) -> Result<RTDetrModelOutput, OCRError> {
        Ok(RTDetrModelOutput { predictions })
    }

    /// Runs the complete forward pass: preprocess -> infer -> postprocess.
    pub fn forward(
        &self,
        images: Vec<RgbImage>,
        config: &RTDetrPostprocessConfig,
    ) -> Result<(RTDetrModelOutput, Vec<ImageScaleInfo>), OCRError> {
        self.forward_rgb(images.into_iter().map(Cow::Owned).collect(), config)
    }

    pub(crate) fn forward_rgb(
        &self,
        images: Vec<Cow<'_, RgbImage>>,
        config: &RTDetrPostprocessConfig,
    ) -> Result<(RTDetrModelOutput, Vec<ImageScaleInfo>), OCRError> {
        let (batch_tensor, img_shapes, _orig_shapes, resized_shapes) =
            self.preprocess_rgb(images)?;

        let batch_size = batch_tensor.shape()[0];

        // Build scale_factor array [ratio_h, ratio_w]
        let scale_data: Vec<f32> = img_shapes
            .iter()
            .flat_map(|shape| [shape.ratio_h, shape.ratio_w])
            .collect();
        let scale_factor = Array2::from_shape_vec((batch_size, 2), scale_data).map_err(|e| {
            OCRError::InvalidInput {
                message: format!("Failed to create scale_factor array: {}", e),
            }
        })?;

        // Build im_shape array using resized dimensions
        let im_shape_data: Vec<f32> = resized_shapes
            .iter()
            .flat_map(|shape| [shape[0], shape[1]])
            .collect();
        let im_shape = Array2::from_shape_vec((batch_size, 2), im_shape_data).map_err(|e| {
            OCRError::InvalidInput {
                message: format!("Failed to create im_shape array: {}", e),
            }
        })?;

        let predictions = self.infer(&batch_tensor, &scale_factor, &im_shape)?;
        let output = self.postprocess(predictions, config)?;
        Ok((output, img_shapes))
    }
}

/// Builder for RT-DETR model.
#[derive(Debug, Default)]
pub struct RTDetrModelBuilder {
    preprocess_config: Option<RTDetrPreprocessConfig>,
}

impl RTDetrModelBuilder {
    /// Creates a new builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the preprocessing configuration.
    pub fn preprocess_config(mut self, config: RTDetrPreprocessConfig) -> Self {
        self.preprocess_config = Some(config);
        self
    }

    /// Sets the image shape.
    pub fn image_shape(mut self, height: u32, width: u32) -> Self {
        let mut config = self.preprocess_config.unwrap_or_default();
        config.image_shape = (height, width);
        config.limit_side_len = height.max(width);
        self.preprocess_config = Some(config);
        self
    }

    /// Builds the RT-DETR model.
    pub fn build(self, inference: OrtInfer) -> Result<RTDetrModel, OCRError> {
        let preprocess_config = self.preprocess_config.unwrap_or_default();
        RTDetrModel::new(inference, preprocess_config)
    }
}

fn extract_bbox_num_counts(value: &ort::value::DynValue) -> Option<Vec<usize>> {
    if let Ok((_, data)) = value.try_extract_tensor::<i32>() {
        return data
            .iter()
            .map(|&n| usize::try_from(n).ok())
            .collect::<Option<Vec<_>>>();
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i64>() {
        return data
            .iter()
            .map(|&n| usize::try_from(n).ok())
            .collect::<Option<Vec<_>>>();
    }
    None
}

fn pack_rtdetr_2d_output(
    data: &[f32],
    num_boxes: usize,
    feature_dim: usize,
    batch_size: usize,
    bbox_nums: Option<&[usize]>,
) -> Result<ndarray::Array4<f32>, OCRError> {
    if batch_size == 0 {
        return Err(OCRError::InvalidInput {
            message: "RT-DETR: batch size must be positive".into(),
        });
    }
    let expected_len =
        num_boxes
            .checked_mul(feature_dim)
            .ok_or_else(|| OCRError::InvalidInput {
                message: format!("RT-DETR: output size overflow ({num_boxes}x{feature_dim})"),
            })?;
    if data.len() != expected_len {
        return Err(OCRError::InvalidInput {
            message: format!(
                "RT-DETR: output length {} does not match shape [{num_boxes}, {feature_dim}]",
                data.len()
            ),
        });
    }
    if batch_size == 1 {
        return ndarray::Array4::from_shape_vec([1, num_boxes, 1, feature_dim], data.to_vec())
            .map_err(|e| OCRError::tensor_operation("RT-DETR output shape", e));
    }

    if let Some(counts) = bbox_nums {
        if counts.len() != batch_size {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "RT-DETR: bbox_num length {} does not match batch size {batch_size}",
                    counts.len()
                ),
            });
        }
        let total: usize = counts.iter().copied().sum();
        if total != num_boxes {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "RT-DETR: bbox_num sum {total} does not match total box count {num_boxes}"
                ),
            });
        }
        let max_boxes = counts.iter().copied().max().unwrap_or(0);
        // Fill unused padded slots with -inf so both class and score filters ignore them.
        let mut packed = vec![f32::NEG_INFINITY; batch_size * max_boxes * feature_dim];
        let mut src_box = 0usize;
        for (batch_idx, &count) in counts.iter().enumerate() {
            let copy_elems = count * feature_dim;
            let src_start = src_box * feature_dim;
            let dst_start = batch_idx * max_boxes * feature_dim;
            packed[dst_start..dst_start + copy_elems]
                .copy_from_slice(&data[src_start..src_start + copy_elems]);
            src_box += count;
        }
        return ndarray::Array4::from_shape_vec([batch_size, max_boxes, 1, feature_dim], packed)
            .map_err(|e| OCRError::tensor_operation("RT-DETR ragged batch shape", e));
    }

    if num_boxes.is_multiple_of(batch_size) {
        let per_image = num_boxes / batch_size;
        return ndarray::Array4::from_shape_vec(
            [batch_size, per_image, 1, feature_dim],
            data.to_vec(),
        )
        .map_err(|e| OCRError::tensor_operation("RT-DETR batched output shape", e));
    }

    Err(OCRError::InvalidInput {
        message: format!(
            "RT-DETR: 2D output [{num_boxes}, {feature_dim}] for batch size {batch_size} cannot be split without bbox_num"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_2d_splits_ragged_and_fixed_batches() {
        let data = vec![
            0.0, 0.9, 1.0, 2.0, 3.0, 4.0, // img 0 box 0
            0.0, 0.8, 5.0, 6.0, 7.0, 8.0, // img 0 box 1
            1.0, 0.7, 9.0, 10.0, 11.0, 12.0, // img 2 box 0
        ];
        let packed = pack_rtdetr_2d_output(&data, 3, 6, 3, Some(&[2, 0, 1])).unwrap();
        assert_eq!(packed.shape(), &[3, 2, 1, 6]);
        assert_eq!(packed[[0, 0, 0, 1]], 0.9);
        assert_eq!(packed[[0, 1, 0, 1]], 0.8);
        assert_eq!(packed[[1, 0, 0, 1]], f32::NEG_INFINITY);
        assert_eq!(packed[[2, 0, 0, 1]], 0.7);
        assert_eq!(packed[[2, 1, 0, 1]], f32::NEG_INFINITY);

        // Fixed equal count without bbox_num splits evenly; uneven counts without bbox_num error.
        let fixed = pack_rtdetr_2d_output(&data[..12], 2, 6, 2, None).unwrap();
        assert_eq!(fixed.shape(), &[2, 1, 1, 6]);
        assert_eq!(fixed[[1, 0, 0, 1]], 0.8);
        assert!(pack_rtdetr_2d_output(&data, 3, 6, 2, None).is_err());
    }
}
