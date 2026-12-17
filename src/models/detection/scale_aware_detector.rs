//! Scale-Aware Object Detector
//!
//! This module provides a unified, generic implementation for object detection models
//! that require scale information as auxiliary inputs during inference.
//!
//! Both PicoDet (general object detection) and PP-DocLayout (document layout detection)
//! are thin wrappers around this core implementation, eliminating code duplication
//! while maintaining clean, model-specific APIs.

use crate::core::OCRError;
use crate::core::inference::{OrtInfer, TensorInput};
use crate::core::validation::{
    validate_division, validate_image_dimensions, validate_non_empty, validate_positive,
    validate_same_length,
};
use crate::processors::types::ColorOrder;
use crate::processors::{
    DetResizeForTest, ImageScaleInfo, LimitType, NormalizeImage, TensorLayout,
};
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use rayon::prelude::*;

/// Specifies which auxiliary inputs the model requires for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleAwareDetectorInferenceMode {
    /// Only requires scale_factor (e.g., PicoDet S/M models)
    ScaleFactorOnly,
    /// Requires both scale_factor and im_shape (e.g., PP-DocLayout L/plus-L models)
    ScaleFactorAndImageShape,
}

/// Preprocessing configuration for scale-aware detection models.
#[derive(Debug, Clone)]
pub struct ScaleAwareDetectorPreprocessConfig {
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
    /// Interpolation filter for resizing
    pub resize_filter: FilterType,
    /// Expected output color order for the model
    pub color_order: ColorOrder,
}

impl ScaleAwareDetectorPreprocessConfig {
    /// Creates configuration for PicoDet models (608x800 default)
    pub fn picodet() -> Self {
        Self {
            image_shape: (800, 608),
            keep_ratio: false,
            limit_side_len: 800,
            scale: 1.0 / 255.0,
            mean: vec![0.485, 0.456, 0.406],
            std: vec![0.229, 0.224, 0.225],
            resize_filter: FilterType::CatmullRom,
            color_order: ColorOrder::RGB,
        }
    }

    /// Creates configuration for PP-DocLayout models (800x800 default)
    pub fn pp_doclayout() -> Self {
        Self {
            image_shape: (800, 800),
            keep_ratio: false,
            limit_side_len: 800,
            scale: 1.0 / 255.0,
            mean: vec![0.0, 0.0, 0.0],
            std: vec![1.0, 1.0, 1.0],
            resize_filter: FilterType::CatmullRom,
            color_order: ColorOrder::RGB,
        }
    }

    /// Validates the configuration parameters.
    pub fn validate(&self) -> Result<(), OCRError> {
        // Validate image dimensions
        validate_image_dimensions(
            self.image_shape.0,
            self.image_shape.1,
            "ScaleAwareDetectorPreprocessConfig",
        )?;

        // Validate limit_side_len
        validate_positive(self.limit_side_len, "limit_side_len")?;

        // Validate scale
        validate_positive(self.scale, "scale")?;

        // Validate mean and std have same length
        validate_same_length(&self.mean, &self.std, "mean", "std")?;

        // Validate mean and std lengths (should be 3 for RGB)
        validate_non_empty(&self.mean, "mean")?;
        validate_non_empty(&self.std, "std")?;

        // Validate std values are positive
        for (i, &std_val) in self.std.iter().enumerate() {
            validate_positive(std_val, &format!("std[{}]", i))?;
        }

        Ok(())
    }
}

/// Postprocessing configuration for scale-aware detection models.
#[derive(Debug, Clone)]
pub struct ScaleAwareDetectorPostprocessConfig {
    /// Number of classes
    pub num_classes: usize,
}

/// Output from scale-aware detection models.
#[derive(Debug, Clone)]
pub struct ScaleAwareDetectorModelOutput {
    /// Detection predictions tensor [batch_size, num_detections, 6]
    /// Each detection: [x1, y1, x2, y2, score, class_id]
    pub predictions: ndarray::Array4<f32>,
}

type ScaleAwareDetectorPreprocessArtifacts = (
    ndarray::Array4<f32>,
    Vec<ImageScaleInfo>,
    Vec<[f32; 2]>,
    Vec<[f32; 2]>,
);
type ScaleAwareDetectorPreprocessResult = Result<ScaleAwareDetectorPreprocessArtifacts, OCRError>;

/// Generic scale-aware object detection model.
///
/// This unified implementation supports detection models that require scale information
/// as auxiliary inputs (PicoDet, PP-DocLayout, etc.), eliminating code duplication
/// by parameterizing the inference mode.
#[derive(Debug)]
pub struct ScaleAwareDetectorModel {
    inference: OrtInfer,
    preprocess: DetectorPreprocessor,
    inference_mode: ScaleAwareDetectorInferenceMode,
}

/// Shared RGB resize and normalization for the layout and table cell detectors.
#[derive(Debug)]
pub(super) struct DetectorPreprocessor {
    resizer: DetResizeForTest,
    cv2_cubic_resize: bool,
    normalizer: NormalizeImage,
}

impl DetectorPreprocessor {
    pub(super) fn new(
        preprocess_config: ScaleAwareDetectorPreprocessConfig,
        cv2_cubic_resize: bool,
    ) -> Result<Self, OCRError> {
        // Validate configuration before proceeding
        preprocess_config.validate()?;

        // Create resizer
        let resizer = DetResizeForTest::new(
            None,
            Some(preprocess_config.image_shape),
            Some(preprocess_config.keep_ratio),
            Some(preprocess_config.limit_side_len),
            Some(LimitType::Max),
            None,
            None,
        )
        .with_filter(preprocess_config.resize_filter);

        // Create normalizer using the configured output color order.
        let normalizer = NormalizeImage::with_color_order_from_rgb_stats(
            Some(preprocess_config.scale),
            preprocess_config.mean,
            preprocess_config.std,
            Some(TensorLayout::CHW),
            preprocess_config.color_order,
        )?;

        Ok(Self {
            resizer,
            cv2_cubic_resize,
            normalizer,
        })
    }

    pub(super) fn apply(
        &self,
        images: Vec<std::borrow::Cow<'_, RgbImage>>,
    ) -> ScaleAwareDetectorPreprocessResult {
        // Validate input is not empty
        validate_non_empty(&images, "images")?;

        if let Some(fused) = self.preprocess_fused(&images)? {
            return Ok(fused);
        }

        // Store original dimensions
        let orig_shapes: Vec<[f32; 2]> = images
            .iter()
            .map(|img| [img.height() as f32, img.width() as f32])
            .collect();

        let (batch_tensor, img_shapes, resized_shapes) = if self.cv2_cubic_resize {
            let input = images
                .into_iter()
                .map(|img| DynamicImage::ImageRgb8(img.into_owned()))
                .collect();
            let (resized, info) = self.resizer.apply_with_cv2_cubic(input);
            let shapes = resized
                .iter()
                .map(|img| [img.height() as f32, img.width() as f32])
                .collect();
            (self.normalizer.normalize_batch_to(resized)?, info, shapes)
        } else {
            let (resized, info): (Vec<_>, Vec<_>) =
                self.resizer.apply_rgb(images).into_iter().unzip();
            let shapes = resized
                .iter()
                .map(|img| [img.height() as f32, img.width() as f32])
                .collect();
            let refs: Vec<_> = resized.iter().map(AsRef::as_ref).collect();
            (self.normalizer.normalize_batch_refs(&refs)?, info, shapes)
        };

        Ok((batch_tensor, img_shapes, orig_shapes, resized_shapes))
    }

    /// Resizes with the cv2 cubic kernel straight into the NCHW batch through
    /// per-channel lookup tables, skipping the intermediate images and the
    /// separate normalization pass for fixed-size inputs.
    fn preprocess_fused(
        &self,
        images: &[impl std::borrow::Borrow<RgbImage> + Sync],
    ) -> Result<Option<ScaleAwareDetectorPreprocessArtifacts>, OCRError> {
        let Some((height, width)) = self.resizer.fixed_output_shape() else {
            return Ok(None);
        };
        if !self.cv2_cubic_resize
            || !matches!(self.normalizer.order, TensorLayout::CHW)
            || images
                .iter()
                .any(|image| image.borrow().width() + image.borrow().height() < 64)
        {
            return Ok(None);
        }
        // Match the CHW normalizer, including ImageNet's per-channel offsets.
        let lut: [[f32; 256]; 3] = std::array::from_fn(|c| {
            let (alpha, beta) = (self.normalizer.alpha[c], self.normalizer.beta[c]);
            std::array::from_fn(|v| v as f32 * alpha + beta)
        });
        let src_channels = self.normalizer.src_channels();
        let plane = 3 * height as usize * width as usize;
        let mut batch =
            ndarray::Array4::<f32>::zeros((images.len(), 3, height as usize, width as usize));
        let data = batch.as_slice_mut().ok_or_else(|| OCRError::InvalidInput {
            message: "batch tensor is not contiguous".to_string(),
        })?;
        let infos: Option<Vec<ImageScaleInfo>> = data
            .par_chunks_mut(plane)
            .zip(images.par_iter())
            .map(|(out, image)| {
                self.resizer
                    .cv2_cubic_resize_to_chw(image.borrow(), &lut, src_channels, out)
            })
            .collect();
        let Some(infos) = infos else {
            return Ok(None);
        };
        let orig_shapes = images
            .iter()
            .map(|image| {
                [
                    image.borrow().height() as f32,
                    image.borrow().width() as f32,
                ]
            })
            .collect();
        let resized_shapes = vec![[height as f32, width as f32]; images.len()];
        Ok(Some((batch, infos, orig_shapes, resized_shapes)))
    }
}

impl ScaleAwareDetectorModel {
    /// Creates a new scale-aware detector model.
    pub fn new(
        inference: OrtInfer,
        preprocess_config: ScaleAwareDetectorPreprocessConfig,
        inference_mode: ScaleAwareDetectorInferenceMode,
    ) -> Result<Self, OCRError> {
        Ok(Self {
            inference,
            preprocess: DetectorPreprocessor::new(preprocess_config, false)?,
            inference_mode,
        })
    }

    /// Preprocesses images for object detection.
    ///
    /// Returns:
    /// - Batch tensor ready for inference
    /// - Image shapes after resizing [h, w, ratio_h, ratio_w]
    /// - Original shapes [h, w]
    /// - Resized shapes [h, w]
    pub fn preprocess(&self, images: Vec<RgbImage>) -> ScaleAwareDetectorPreprocessResult {
        self.preprocess
            .apply(images.into_iter().map(std::borrow::Cow::Owned).collect())
    }

    /// Runs inference on the preprocessed batch tensor.
    ///
    /// Automatically handles different inference modes:
    /// - ScaleFactorOnly: Only passes scale_factor
    /// - ScaleFactorAndImageShape: Passes both scale_factor and im_shape
    pub fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
        orig_shapes: &[[f32; 2]],
        resized_shapes: &[[f32; 2]],
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        let batch_size = batch_tensor.shape()[0];

        // Validate batch size
        if batch_size == 0 {
            return Err(OCRError::InvalidInput {
                message: "Batch size cannot be zero".to_string(),
            });
        }

        // Validate shape arrays match batch size
        validate_same_length(orig_shapes, resized_shapes, "orig_shapes", "resized_shapes")?;

        if orig_shapes.len() != batch_size {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "Shape arrays length ({}) does not match batch size ({})",
                    orig_shapes.len(),
                    batch_size
                ),
            });
        }

        let scale_factor = Self::scale_factor(orig_shapes, resized_shapes)?;

        // Handle different inference modes
        match self.inference_mode {
            ScaleAwareDetectorInferenceMode::ScaleFactorOnly => {
                // PicoDet-style: only scale_factor
                let inputs = vec![
                    ("image", TensorInput::Array4(batch_tensor)),
                    ("scale_factor", TensorInput::Array2(&scale_factor)),
                ];
                self.run_inference_with_inputs(&inputs, batch_size)
            }
            ScaleAwareDetectorInferenceMode::ScaleFactorAndImageShape => {
                // PP-DocLayout-style: both scale_factor and image_shape
                let image_shape = Self::image_shape_input(resized_shapes)?;
                let inputs = vec![
                    ("image", TensorInput::Array4(batch_tensor)),
                    ("scale_factor", TensorInput::Array2(&scale_factor)),
                    ("im_shape", TensorInput::Array2(&image_shape)),
                ];
                self.run_inference_with_inputs(&inputs, batch_size)
            }
        }
    }

    /// `[resized / original]` per image as the `(batch, 2)` `scale_factor` input.
    fn scale_factor(
        orig_shapes: &[[f32; 2]],
        resized_shapes: &[[f32; 2]],
    ) -> Result<ndarray::Array2<f32>, OCRError> {
        let batch_size = orig_shapes.len();
        // Calculate scale factors (resized / original) with bounds checking and division validation
        let mut scale_factors = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            // Safe indexing - already validated lengths match
            let orig_h = orig_shapes[i][0];
            let orig_w = orig_shapes[i][1];
            let resized_h = resized_shapes[i][0];
            let resized_w = resized_shapes[i][1];

            // Validate divisions
            validate_division(
                resized_h,
                orig_h,
                &format!("scale_y calculation for image {}", i),
            )?;
            validate_division(
                resized_w,
                orig_w,
                &format!("scale_x calculation for image {}", i),
            )?;

            let scale_y = resized_h / orig_h;
            let scale_x = resized_w / orig_w;
            scale_factors.push([scale_y, scale_x]);
        }

        ndarray::Array2::from_shape_vec(
            (batch_size, 2),
            scale_factors.into_iter().flatten().collect(),
        )
        .map_err(|e| OCRError::InvalidInput {
            message: format!("Failed to create scale_factor array: {}", e),
        })
    }

    /// Resized `[h, w]` per image as the `(batch, 2)` `im_shape` input.
    fn image_shape_input(resized_shapes: &[[f32; 2]]) -> Result<ndarray::Array2<f32>, OCRError> {
        ndarray::Array2::from_shape_vec(
            (resized_shapes.len(), 2),
            resized_shapes
                .iter()
                .flat_map(|s| s.iter().copied())
                .collect(),
        )
        .map_err(|e| OCRError::InvalidInput {
            message: format!("Failed to create image_shape array: {}", e),
        })
    }

    /// Helper method to run inference with the given inputs and handle output processing.
    fn run_inference_with_inputs(
        &self,
        inputs: &[(&str, TensorInput)],
        batch_size: usize,
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        // Layout consumes only the first output. In particular, do not copy or
        // widen PP-DocLayoutV3's unused integer masks into an owned tensor.
        // Keep output-validation errors separate from inference errors.
        self.inference
            .infer_first_output_f32(inputs, |shape, data| {
                Ok(Self::reshape_predictions(shape, data, batch_size))
            })
            .map_err(|e| OCRError::Inference {
                model_name: "Scale-Aware Detector".to_string(),
                context: "failed to run inference".to_string(),
                source: Box::new(e),
            })?
    }

    fn reshape_predictions(
        output_shape: &[usize],
        data: &[f32],
        batch_size: usize,
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        // Handle both 2D and 4D output formats
        match output_shape.len() {
            2 => {
                // 2D format: [num_boxes, N] where N can be 6, 7, or 8
                let num_boxes = output_shape[0];
                let box_dim = output_shape[1];

                if ![6, 7, 8].contains(&box_dim) {
                    return Err(OCRError::InvalidInput {
                        message: format!(
                            "Expected box dimension 6, 7, or 8, got {} with shape {:?}",
                            box_dim, output_shape
                        ),
                    });
                }

                if !num_boxes.is_multiple_of(batch_size) {
                    return Err(OCRError::InvalidInput {
                        message: format!(
                            "2D detector output has {} boxes, not divisible by batch size {}",
                            num_boxes, batch_size
                        ),
                    });
                }

                // Convert flattened 2D output back to [batch, boxes_per_image, 1, N].
                // PP-DocLayout exports output as [300 * batch, N].
                let boxes_per_image = num_boxes / batch_size;
                ndarray::Array::from_shape_vec(
                    (batch_size, boxes_per_image, 1, box_dim),
                    data.to_vec(),
                )
                .map_err(|e| OCRError::InvalidInput {
                    message: format!("Failed to reshape 2D output to 4D: {}", e),
                })
            }
            4 => {
                // Standard 4D output format; retain the public owned array.
                ndarray::Array::from_shape_vec(
                    (
                        output_shape[0],
                        output_shape[1],
                        output_shape[2],
                        output_shape[3],
                    ),
                    data.to_vec(),
                )
                .map_err(|e| OCRError::InvalidInput {
                    message: format!("Failed to convert to 4D array: {}", e),
                })
            }
            _ => Err(OCRError::InvalidInput {
                message: format!(
                    "Layout inference: expected 2D or 4D output tensor, got {}D with shape {:?}",
                    output_shape.len(),
                    output_shape
                ),
            }),
        }
    }

    /// Postprocesses model predictions.
    ///
    /// Returns raw predictions for adapter layer to process.
    pub fn postprocess(
        &self,
        predictions: ndarray::Array4<f32>,
        _config: &ScaleAwareDetectorPostprocessConfig,
    ) -> Result<ScaleAwareDetectorModelOutput, OCRError> {
        Ok(ScaleAwareDetectorModelOutput { predictions })
    }

    /// Runs the complete forward pass: preprocess -> infer -> postprocess.
    pub fn forward(
        &self,
        images: Vec<RgbImage>,
        config: &ScaleAwareDetectorPostprocessConfig,
    ) -> Result<(ScaleAwareDetectorModelOutput, Vec<ImageScaleInfo>), OCRError> {
        self.forward_rgb(
            images.into_iter().map(std::borrow::Cow::Owned).collect(),
            config,
        )
    }

    pub(crate) fn forward_rgb(
        &self,
        images: Vec<std::borrow::Cow<'_, RgbImage>>,
        config: &ScaleAwareDetectorPostprocessConfig,
    ) -> Result<(ScaleAwareDetectorModelOutput, Vec<ImageScaleInfo>), OCRError> {
        let (batch_tensor, img_shapes, orig_shapes, resized_shapes) =
            self.preprocess.apply(images)?;
        let predictions = self.infer(&batch_tensor, &orig_shapes, &resized_shapes)?;
        let output = self.postprocess(predictions, config)?;
        Ok((output, img_shapes))
    }

    /// Whether the session has the PP-DocLayoutV4 output layout: quad rows
    /// `[class, score, x1, y1, ..., x4, y4]` followed by `bbox_num`, `qi` and
    /// the two pairwise reading-order matrices.
    pub(crate) fn is_pp_doclayout_v4(&self) -> bool {
        let outputs = self.inference.output_shapes();
        outputs.len() >= 5
            && outputs[0].1.len() == 2
            && outputs[0].1[1] == PP_DOCLAYOUT_V4_ROW_LEN as i64
    }

    /// Runs a PP-DocLayoutV4 export and hands its outputs to `f`, borrowed
    /// from ONNX Runtime's buffers, with the per-image scale information.
    ///
    /// The other detectors read only the first output; V4 also needs the
    /// reading-order matrices, so every output is passed through, uncopied.
    pub(crate) fn forward_v4_with<R>(
        &self,
        images: Vec<std::borrow::Cow<'_, RgbImage>>,
        f: impl FnOnce(&PpDocLayoutV4Outputs<'_>, &[ImageScaleInfo]) -> Result<R, OCRError>,
    ) -> Result<R, OCRError> {
        let (batch_tensor, img_shapes, orig_shapes, resized_shapes) =
            self.preprocess.apply(images)?;
        let batch_size = batch_tensor.shape()[0];
        let scale_factor = Self::scale_factor(&orig_shapes, &resized_shapes)?;
        let image_shape = Self::image_shape_input(&resized_shapes)?;
        let inputs = vec![
            ("image", TensorInput::Array4(&batch_tensor)),
            ("scale_factor", TensorInput::Array2(&scale_factor)),
            ("im_shape", TensorInput::Array2(&image_shape)),
        ];
        self.inference.infer_with_outputs(&inputs, |values| {
            let outputs = PpDocLayoutV4Outputs::from_values(values, batch_size)?;
            f(&outputs, &img_shapes)
        })
    }
}

/// Columns of one PP-DocLayoutV4 detection row.
pub(crate) const PP_DOCLAYOUT_V4_ROW_LEN: usize = 10;

/// The outputs of a PP-DocLayoutV4 ONNX export, borrowed and validated
/// against each other.
#[derive(Debug, Clone)]
pub(crate) struct PpDocLayoutV4Outputs<'a> {
    /// `total_boxes` rows `[class, score, x1, y1, ..., x4, y4]`, corners in
    /// original-image pixels.
    pub boxes: &'a [f32],
    /// Number of rows belonging to each image, in batch order.
    pub bbox_num: Vec<usize>,
    /// `[batch, num_queries]` decoder query of each row; the export emits
    /// `i64`, `i32` is accepted too.
    pub qi: IntSlice<'a>,
    pub num_queries: usize,
    /// `[batch, num_queries, num_queries]` relative-order logits.
    pub rel_logits: &'a [f32],
    /// `[batch, num_queries, num_queries]` direct-successor logits.
    pub roor_logits: &'a [f32],
    /// `[batch, 5]` `[roll_deg, quadrant_conf, shear_deg, kx, ky]`, present
    /// when the checkpoint has the page deformation head.
    pub warp_params: Option<&'a [f32]>,
}

/// An integer output that may be exported as `i32` or `i64`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum IntSlice<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl IntSlice<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
        }
    }

    pub(crate) fn get(&self, index: usize) -> i64 {
        match self {
            Self::I32(values) => i64::from(values[index]),
            Self::I64(values) => values[index],
        }
    }
}

impl<'a> PpDocLayoutV4Outputs<'a> {
    fn from_values(
        values: &'a [ort::value::DynValue],
        batch_size: usize,
    ) -> Result<Self, OCRError> {
        let invalid = |message: String| OCRError::InvalidInput {
            message: format!("PP-DocLayoutV4 output: {message}"),
        };
        if values.len() < 5 {
            return Err(invalid(format!(
                "expected at least 5 outputs, got {}",
                values.len()
            )));
        }
        let floats = |index: usize| -> Result<(Vec<usize>, &'a [f32]), OCRError> {
            let (shape, data) = values[index]
                .try_extract_tensor::<f32>()
                .map_err(|e| invalid(format!("output {index} is not f32: {e}")))?;
            Ok((shape.iter().map(|&d| d as usize).collect(), data))
        };
        let ints = |index: usize| -> Result<(Vec<usize>, IntSlice<'a>), OCRError> {
            if let Ok((shape, data)) = values[index].try_extract_tensor::<i64>() {
                return Ok((
                    shape.iter().map(|&d| d as usize).collect(),
                    IntSlice::I64(data),
                ));
            }
            let (shape, data) = values[index]
                .try_extract_tensor::<i32>()
                .map_err(|e| invalid(format!("output {index} is not an integer tensor: {e}")))?;
            Ok((
                shape.iter().map(|&d| d as usize).collect(),
                IntSlice::I32(data),
            ))
        };

        let (box_shape, boxes) = floats(0)?;
        let (_, bbox_num) = ints(1)?;
        let (qi_shape, qi) = ints(2)?;
        let (rel_shape, rel_logits) = floats(3)?;
        let (roor_shape, roor_logits) = floats(4)?;
        let warp_params = values
            .get(5)
            .map(|_| floats(5))
            .transpose()?
            .map(|(shape, data)| {
                if shape.as_slice() != [batch_size, 5].as_slice() {
                    return Err(invalid(format!(
                        "expected warp_params of shape [{batch_size}, 5], got {shape:?}"
                    )));
                }
                Ok(data)
            })
            .transpose()?;

        let bbox_num = (0..bbox_num.len())
            .map(|i| {
                let n = bbox_num.get(i);
                usize::try_from(n).map_err(|_| invalid(format!("negative bbox_num {n}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = Self {
            boxes,
            bbox_num,
            qi,
            num_queries: qi_shape.get(1).copied().unwrap_or(0),
            rel_logits,
            roor_logits,
            warp_params,
        };
        outputs.validate(batch_size, &box_shape, &qi_shape, &rel_shape, &roor_shape)?;
        Ok(outputs)
    }

    fn validate(
        &self,
        batch_size: usize,
        box_shape: &[usize],
        qi_shape: &[usize],
        rel_shape: &[usize],
        roor_shape: &[usize],
    ) -> Result<(), OCRError> {
        let invalid = |message: String| OCRError::InvalidInput {
            message: format!("PP-DocLayoutV4 output: {message}"),
        };
        if box_shape.len() != 2 || box_shape[1] != PP_DOCLAYOUT_V4_ROW_LEN {
            return Err(invalid(format!(
                "expected boxes of shape [N, {PP_DOCLAYOUT_V4_ROW_LEN}], got {box_shape:?}"
            )));
        }
        if self.bbox_num.len() != batch_size || self.bbox_num.iter().sum::<usize>() != box_shape[0]
        {
            return Err(invalid(format!(
                "bbox_num {:?} does not cover {} boxes in a batch of {batch_size}",
                self.bbox_num, box_shape[0]
            )));
        }
        let q = self.num_queries;
        if qi_shape != [batch_size, q].as_slice()
            || rel_shape != [batch_size, q, q].as_slice()
            || roor_shape != [batch_size, q, q].as_slice()
        {
            return Err(invalid(format!(
                "qi {qi_shape:?}, rel_logits {rel_shape:?} and roor_logits {roor_shape:?} do not match batch {batch_size}"
            )));
        }
        if self.bbox_num.iter().any(|&n| n > q)
            || (0..self.qi.len()).any(|i| !(0..q as i64).contains(&self.qi.get(i)))
        {
            return Err(invalid("query indices exceed the order matrices".into()));
        }
        Ok(())
    }
}

/// Builder for scale-aware detection models.
#[derive(Debug, Default)]
pub struct ScaleAwareDetectorModelBuilder {
    cv2_cubic_resize: bool,
    preprocess_config: Option<ScaleAwareDetectorPreprocessConfig>,
    inference_mode: Option<ScaleAwareDetectorInferenceMode>,
}

impl ScaleAwareDetectorModelBuilder {
    /// Creates a new builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures as PicoDet model (ScaleFactorOnly mode).
    pub fn picodet() -> Self {
        Self {
            cv2_cubic_resize: true,
            preprocess_config: Some(ScaleAwareDetectorPreprocessConfig::picodet()),
            inference_mode: Some(ScaleAwareDetectorInferenceMode::ScaleFactorOnly),
        }
    }

    /// Configures as PP-DocLayout model (ScaleFactorAndImageShape mode).
    pub fn pp_doclayout() -> Self {
        Self {
            cv2_cubic_resize: true,
            preprocess_config: Some(ScaleAwareDetectorPreprocessConfig::pp_doclayout()),
            inference_mode: Some(ScaleAwareDetectorInferenceMode::ScaleFactorAndImageShape),
        }
    }

    /// Set whether to resize with OpenCV's generic cubic kernel. PicoDet and PP-DocLayout enable it by default.
    pub fn with_cv2_cubic_resize(mut self, enabled: bool) -> Self {
        self.cv2_cubic_resize = enabled;
        self
    }

    /// Sets the preprocessing configuration.
    pub fn preprocess_config(mut self, config: ScaleAwareDetectorPreprocessConfig) -> Self {
        self.preprocess_config = Some(config);
        self
    }

    /// Sets the inference mode.
    pub fn inference_mode(mut self, mode: ScaleAwareDetectorInferenceMode) -> Self {
        self.inference_mode = Some(mode);
        self
    }

    /// Sets the image shape.
    pub fn image_shape(mut self, height: u32, width: u32) -> Self {
        let mut config = self
            .preprocess_config
            .unwrap_or_else(ScaleAwareDetectorPreprocessConfig::picodet);
        config.image_shape = (height, width);
        config.limit_side_len = height.max(width);
        self.preprocess_config = Some(config);
        self
    }

    /// Builds the scale-aware detector model.
    pub fn build(self, inference: OrtInfer) -> Result<ScaleAwareDetectorModel, OCRError> {
        let preprocess_config = self
            .preprocess_config
            .unwrap_or_else(ScaleAwareDetectorPreprocessConfig::picodet);
        let inference_mode = self
            .inference_mode
            .unwrap_or(ScaleAwareDetectorInferenceMode::ScaleFactorOnly);

        Ok(ScaleAwareDetectorModel {
            inference,
            preprocess: DetectorPreprocessor::new(preprocess_config, self.cv2_cubic_resize)?,
            inference_mode,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picodet_fused_resize_matches_cubic_then_imagenet_normalization() {
        let builder = ScaleAwareDetectorModelBuilder::picodet().image_shape(13, 17);
        let config = builder.preprocess_config.unwrap();
        assert_eq!(config.color_order, ColorOrder::RGB);
        assert_eq!(config.resize_filter, FilterType::CatmullRom);
        let preprocess = DetectorPreprocessor::new(config, builder.cv2_cubic_resize).unwrap();
        let image = RgbImage::from_fn(64, 48, |x, y| image::Rgb([x as u8, y as u8, (x * y) as u8]));
        let (batch, _, _, _) = preprocess
            .preprocess_fused(std::slice::from_ref(&image))
            .unwrap()
            .unwrap();
        let (resized, _) = preprocess
            .resizer
            .apply_with_cv2_cubic(vec![DynamicImage::ImageRgb8(image)]);
        let reference = preprocess.normalizer.normalize_batch_to(resized).unwrap();
        assert_eq!(batch, reference);
    }
}
