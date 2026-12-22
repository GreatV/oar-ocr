//! DB (Differentiable Binarization) Model
//!
//! This module provides a pure implementation of the DB text detection model.
//! The model handles preprocessing, inference, and postprocessing independently of tasks.

use crate::core::inference::{OrtInfer, TensorInput};
use crate::core::{OCRError, validate_positive, validate_range};
use crate::processors::{
    BoundingBox, BoxType, DBPostProcess, DBPostProcessConfig, DetResizeForTest, ImageScaleInfo,
    LimitType, NormalizeImage, ScoreMode, TensorLayout,
};
use image::{DynamicImage, RgbImage};
use std::borrow::Cow;
use tracing::debug;

/// Configuration for DB model preprocessing.
#[derive(Debug, Clone, Default)]
pub struct DBPreprocessConfig {
    /// Limit for the side length of the image
    pub limit_side_len: Option<u32>,
    /// Type of limit to apply
    pub limit_type: Option<LimitType>,
    /// Maximum side limit for the image
    pub max_side_limit: Option<u32>,
    /// Resize long dimension (alternative to limit_side_len)
    pub resize_long: Option<u32>,
}

/// Configuration for DB model postprocessing.
#[derive(Debug, Clone)]
pub struct DBPostprocessConfig {
    /// Pixel-level threshold for text detection
    pub score_threshold: f32,
    /// Box-level threshold for filtering detections
    pub box_threshold: f32,
    /// Expansion ratio for detected regions using Vatti clipping
    pub unclip_ratio: f32,
    /// Maximum number of candidate detections
    pub max_candidates: usize,
    /// Whether to use dilation
    pub use_dilation: bool,
    /// Score calculation mode
    pub score_mode: ScoreMode,
    /// Type of bounding box (Quad or Poly)
    pub box_type: BoxType,
}

impl Default for DBPostprocessConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.3,
            box_threshold: 0.7,
            unclip_ratio: 1.5,
            max_candidates: 1000,
            use_dilation: false,
            score_mode: ScoreMode::Fast,
            box_type: BoxType::Quad,
        }
    }
}

impl DBPostprocessConfig {
    /// Validates the configuration parameters.
    pub fn validate(&self) -> Result<(), OCRError> {
        // Validate score_threshold is in [0, 1]
        validate_range(self.score_threshold, 0.0, 1.0, "score_threshold")?;

        // Validate box_threshold is in [0, 1]
        validate_range(self.box_threshold, 0.0, 1.0, "box_threshold")?;

        // Validate unclip_ratio is positive
        validate_positive(self.unclip_ratio, "unclip_ratio")?;

        // Validate max_candidates is positive
        validate_positive(self.max_candidates, "max_candidates")?;

        Ok(())
    }
}

/// DB model output containing bounding boxes and confidence scores.
#[derive(Debug, Clone)]
pub struct DBModelOutput {
    /// Detected bounding boxes for each image in the batch
    pub boxes: Vec<Vec<BoundingBox>>,
    /// Confidence scores for each bounding box
    pub scores: Vec<Vec<f32>>,
}

/// Input resize and border policy for text detection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DetectionPreprocessing {
    /// Use the resize and normalization settings of the DB model.
    #[default]
    Standard,
    /// Add a white margin and scale the long side to the detection limit with a fourfold enlargement cap.
    PaddedLongSide,
    /// Shrink the long side to the detection limit by area averaging and scale RGB values to [-1, 1].
    AreaLongSide,
}
/// Polygon extraction policy for a DB probability map.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DbGeometry {
    /// Use the configured Paddle DB postprocessor.
    #[default]
    Standard,
    /// Retry rejected horizontal text lines whose boxes are stretched by narrow protrusions.
    ///
    /// Uses the standard DB input and quadrilateral scoring. It preserves accepted boxes
    /// and applies the same box threshold to the trimmed contour on a second pass.
    DenseLines,
    /// Score a rasterized quadrilateral and expand its truncated vertices with a round offset.
    OpenCv,
    /// Grow each connected component of a shrunk-kernel map back into a line box and join collinear boxes.
    ///
    /// The score threshold binarizes the map and the box threshold is the least mean probability of a component. The unclip ratio and candidate limit are not used.
    LineKernels,
}
/// Sliding-window inference for text detection.
///
/// The detector input is resized and capped as usual. When its longer side exceeds `window`, the model runs on `window`-sized tiles of that input one at a time, each pixel of the probability map is taken from the tile whose center is nearest along each axis, and the stitched map is decoded once. Inputs that fit in one window take the whole-image path unchanged.
///
/// This bounds the detector's peak memory on large pages. On CPU it is slower than whole-image inference, and it does not improve accuracy. With the default overlap of 192, accuracy on OmniDocBench pages matched whole-image detection; an overlap of 96 lost lines on dense newspaper pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DetectionTiling {
    /// Tile side length in pixels of the resized input; a positive multiple of 32 (default: 960).
    pub window: u32,
    /// Overlap between neighboring tiles in pixels; less than `window` (default: 192).
    pub overlap: u32,
}

impl Default for DetectionTiling {
    fn default() -> Self {
        Self {
            window: 960,
            overlap: 192,
        }
    }
}

impl DetectionTiling {
    /// Sets the tile side length.
    pub fn with_window(mut self, window: u32) -> Self {
        self.window = window;
        self
    }

    /// Sets the overlap between neighboring tiles.
    pub fn with_overlap(mut self, overlap: u32) -> Self {
        self.overlap = overlap;
        self
    }

    pub(crate) fn validate(&self) -> Result<(), OCRError> {
        if self.window == 0 || !self.window.is_multiple_of(32) || self.overlap >= self.window {
            return Err(OCRError::ConfigError {
                message: format!(
                    "detection tiling needs a window that is a positive multiple of 32 and an overlap below it, got window {} and overlap {}",
                    self.window, self.overlap
                ),
            });
        }
        Ok(())
    }

    /// Tile starts along an axis of `len` pixels, the tile size, and the span of the axis each tile owns. The last tile ends at the far edge, and neighbors split their overlap at its middle.
    fn spans(&self, len: u32) -> (Vec<u32>, u32, Vec<(u32, u32)>) {
        if len <= self.window {
            return (vec![0], len, vec![(0, len)]);
        }
        let stride = self.window - self.overlap;
        let count = (len - self.overlap).div_ceil(stride);
        let starts: Vec<u32> = (0..count)
            .map(|i| (i * stride).min(len - self.window))
            .collect();
        let mut cuts = vec![0];
        cuts.extend(
            starts
                .windows(2)
                .map(|pair| (pair[0] + self.window + pair[1]) / 2),
        );
        cuts.push(len);
        let owned = cuts.windows(2).map(|pair| (pair[0], pair[1])).collect();
        (starts, self.window, owned)
    }
}

/// Pure DB model implementation.
///
/// This model implements the core DB architecture and can be configured
/// for different detection tasks through preprocessing and postprocessing configs.
#[derive(Debug)]
pub struct DBModel {
    /// ONNX Runtime inference engine
    inference: OrtInfer,
    /// Image resizer for preprocessing
    resizer: DetResizeForTest,
    /// Image normalizer for preprocessing
    normalizer: NormalizeImage,
    /// Postprocessor for converting predictions to bounding boxes
    postprocessor: DBPostProcess,
}

impl DBModel {
    /// Creates a new DB model.
    pub fn new(
        inference: OrtInfer,
        resizer: DetResizeForTest,
        normalizer: NormalizeImage,
        postprocessor: DBPostProcess,
    ) -> Self {
        Self {
            inference,
            resizer,
            normalizer,
            postprocessor,
        }
    }

    /// Preprocesses images for detection.
    pub fn preprocess(
        &self,
        images: Vec<RgbImage>,
    ) -> Result<(ndarray::Array4<f32>, Vec<ImageScaleInfo>), OCRError> {
        // Convert to DynamicImage
        let dynamic_images: Vec<DynamicImage> =
            images.into_iter().map(DynamicImage::ImageRgb8).collect();

        // Apply detection resizing
        let (resized_images, img_shapes) = self.resizer.apply(
            dynamic_images,
            None, // Use default limit_side_len
            None, // Use default limit_type
            None, // Use default max_side_limit
        );

        debug!("After resize: {} images", resized_images.len());
        for (i, (img, shape)) in resized_images.iter().zip(&img_shapes).enumerate() {
            debug!(
                "  Image {}: {}x{}, shape=[src_h={:.0}, src_w={:.0}, ratio_h={:.3}, ratio_w={:.3}]",
                i,
                img.width(),
                img.height(),
                shape.src_h,
                shape.src_w,
                shape.ratio_h,
                shape.ratio_w
            );
        }

        // Apply ImageNet normalization and convert to tensor.
        //
        // Note: External models often decode images as BGR and then normalize with
        // mean/std as provided in their configs. In this repo, input images are
        // loaded as RGB; we keep them in RGB here and rely on `NormalizeImage`
        // with `ColorOrder::BGR` to map channels (RGB -> BGR) without a manual swap.
        let batch_tensor = self.normalizer.normalize_batch_to(resized_images)?;
        debug!("Batch tensor shape: {:?}", batch_tensor.shape());

        Ok((batch_tensor, img_shapes))
    }

    fn resize_images<'a>(
        &self,
        images: Vec<Cow<'a, RgbImage>>,
    ) -> Vec<(usize, Cow<'a, RgbImage>, ImageScaleInfo)> {
        self.resizer
            .apply_rgb(images)
            .into_iter()
            .enumerate()
            .map(|(idx, (image, shape))| (idx, image, shape))
            .collect()
    }

    /// Runs inference on the preprocessed batch.
    pub fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        let input_name = self.inference.input_name();
        let inputs = vec![(input_name, TensorInput::Array4(batch_tensor))];

        let outputs = self
            .inference
            .infer(&inputs)
            .map_err(|e| OCRError::Inference {
                model_name: "DB".to_string(),
                context: format!(
                    "failed to run inference on batch with shape {:?}",
                    batch_tensor.shape()
                ),
                source: Box::new(e),
            })?;

        let output = outputs
            .into_iter()
            .next()
            .ok_or_else(|| OCRError::InvalidInput {
                message: "DB: no output returned from inference".to_string(),
            })?;

        output
            .1
            .try_into_array4_f32()
            .map_err(|e| OCRError::Inference {
                model_name: "DB".to_string(),
                context: "failed to convert output to 4D array".to_string(),
                source: Box::new(e),
            })
    }

    /// Postprocesses model predictions to bounding boxes.
    pub fn postprocess(
        &self,
        predictions: &ndarray::Array4<f32>,
        img_shapes: Vec<ImageScaleInfo>,
        score_threshold: f32,
        box_threshold: f32,
        unclip_ratio: f32,
    ) -> DBModelOutput {
        let config = DBPostProcessConfig::new(score_threshold, box_threshold, unclip_ratio);
        let (boxes, scores) = self
            .postprocessor
            .apply(predictions, img_shapes, Some(&config));
        DBModelOutput { boxes, scores }
    }

    fn forward_resized_batch(
        &self,
        batch: Vec<(usize, Cow<'_, RgbImage>, ImageScaleInfo)>,
        boxes_by_image: &mut [Vec<BoundingBox>],
        scores_by_image: &mut [Vec<f32>],
        config: &DBPostProcessConfig,
        recover_lines: bool,
    ) -> Result<(), OCRError> {
        let mut original_indices = Vec::with_capacity(batch.len());
        let mut resized_images = Vec::with_capacity(batch.len());
        let mut img_shapes = Vec::with_capacity(batch.len());

        for (original_idx, resized_image, img_shape) in batch {
            original_indices.push(original_idx);
            resized_images.push(resized_image);
            img_shapes.push(img_shape);
        }

        let image_refs: Vec<_> = resized_images.iter().map(AsRef::as_ref).collect();
        let batch_tensor = self.normalizer.normalize_batch_refs(&image_refs)?;
        drop(image_refs);
        drop(resized_images);

        // The callback borrows the ORT-owned output after releasing the session
        // lock. Contours/scoring/unclip can run without copying the heatmap or
        // serializing another caller's inference behind postprocessing.
        let inputs = [(
            self.inference.input_name(),
            TensorInput::Array4(&batch_tensor),
        )];
        let group_output = self
            .inference
            .infer_first_output_f32(&inputs, |shape, data| {
                let &[batch, channels, height, width] = shape else {
                    return Err(OCRError::InvalidInput {
                        message: format!("DB: expected 4D output, got shape {shape:?}"),
                    });
                };
                if batch != img_shapes.len() || channels == 0 || height == 0 || width == 0 {
                    return Err(OCRError::InvalidInput {
                        message: format!(
                            "DB: unexpected output shape {shape:?} for batch size {}",
                            img_shapes.len()
                        ),
                    });
                }
                let predictions =
                    ndarray::ArrayView4::from_shape((batch, channels, height, width), data)
                        .map_err(|e| OCRError::InvalidInput {
                            message: format!("DB: failed to view output as 4D array: {e}"),
                        })?;
                let (boxes, scores) = self.postprocessor.apply_view(
                    predictions,
                    &img_shapes,
                    Some(config),
                    recover_lines,
                );
                Ok(DBModelOutput { boxes, scores })
            })
            .map_err(|e| OCRError::Inference {
                model_name: "DB".to_string(),
                context: format!(
                    "failed to process inference on batch with shape {:?}",
                    batch_tensor.shape()
                ),
                source: Box::new(e),
            })?;

        for (original_idx, (boxes, scores)) in original_indices
            .into_iter()
            .zip(group_output.boxes.into_iter().zip(group_output.scores))
        {
            boxes_by_image[original_idx] = boxes;
            scores_by_image[original_idx] = scores;
        }

        Ok(())
    }

    /// Runs the model on tiles of one resized input and returns the stitched `[1, 1, h, w]` probability map.
    fn infer_tiled(
        &self,
        input: &RgbImage,
        tiling: DetectionTiling,
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        let (width, height) = input.dimensions();
        let (xs, tile_w, owned_x) = tiling.spans(width);
        let (ys, tile_h, owned_y) = tiling.spans(height);
        let mut map = ndarray::Array4::<f32>::zeros((1, 1, height as usize, width as usize));
        for (&y0, &(top, bottom)) in ys.iter().zip(&owned_y) {
            for (&x0, &(left, right)) in xs.iter().zip(&owned_x) {
                let tile = image::imageops::crop_imm(input, x0, y0, tile_w, tile_h).to_image();
                let tensor = self.normalizer.normalize_batch_refs(&[&tile])?;
                drop(tile);
                let inputs = [(self.inference.input_name(), TensorInput::Array4(&tensor))];
                self.inference
                    .infer_first_output_f32(&inputs, |shape, data| {
                        if shape != [1, 1, tile_h as usize, tile_w as usize] {
                            return Err(OCRError::InvalidInput {
                                message: format!(
                                    "DB: expected a [1, 1, {tile_h}, {tile_w}] tile map, got {shape:?}"
                                ),
                            });
                        }
                        let tile_map = ndarray::ArrayView2::from_shape(
                            (tile_h as usize, tile_w as usize),
                            data,
                        )
                        .map_err(|e| OCRError::InvalidInput {
                            message: format!("DB: failed to view tile output: {e}"),
                        })?;
                        let span = |a: u32, b: u32, origin: u32| {
                            (a - origin) as usize..(b - origin) as usize
                        };
                        map.slice_mut(ndarray::s![
                            0,
                            0,
                            top as usize..bottom as usize,
                            left as usize..right as usize
                        ])
                        .assign(&tile_map.slice(ndarray::s![
                            span(top, bottom, y0),
                            span(left, right, x0)
                        ]));
                        Ok(())
                    })
                    .map_err(|e| OCRError::Inference {
                        model_name: "DB".to_string(),
                        context: format!("failed to run inference on a {tile_w}x{tile_h} tile"),
                        source: Box::new(e),
                    })?;
            }
        }
        Ok(map)
    }

    /// Runs the complete forward pass: preprocess -> infer -> postprocess.
    pub fn forward(
        &self,
        images: Vec<RgbImage>,
        score_threshold: f32,
        box_threshold: f32,
        unclip_ratio: f32,
    ) -> Result<DBModelOutput, OCRError> {
        let images = images.into_iter().map(Cow::Owned).collect();
        self.forward_images(
            images,
            &DBPostProcessConfig::new(score_threshold, box_threshold, unclip_ratio),
            None,
            false,
        )
    }

    /// Keeps shared page pixels borrowed through resizing and normalization.
    pub(crate) fn forward_refs(
        &self,
        images: &[&RgbImage],
        score_threshold: f32,
        box_threshold: f32,
        unclip_ratio: f32,
    ) -> Result<DBModelOutput, OCRError> {
        let images = images.iter().map(|&image| Cow::Borrowed(image)).collect();
        self.forward_images(
            images,
            &DBPostProcessConfig::new(score_threshold, box_threshold, unclip_ratio),
            None,
            false,
        )
    }

    /// Detect with the selected policies. With `with_faint`, also return each image's faint short-token candidates, which only [`DbGeometry::LineKernels`] finds. `tiling` requires standard preprocessing and a DB quadrilateral decoder.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn detect_with_geometry(
        &self,
        images: &[&RgbImage],
        preprocessing: DetectionPreprocessing,
        geometry: DbGeometry,
        tiling: Option<DetectionTiling>,
        limit: u32,
        config: &DBPostProcessConfig,
        with_faint: bool,
    ) -> Result<(DBModelOutput, Vec<Vec<BoundingBox>>), OCRError> {
        if preprocessing == DetectionPreprocessing::Standard
            && matches!(geometry, DbGeometry::Standard | DbGeometry::DenseLines)
        {
            let output = self.forward_images(
                images.iter().map(|&image| Cow::Borrowed(image)).collect(),
                config,
                tiling,
                geometry == DbGeometry::DenseLines,
            )?;
            return Ok((output, vec![Vec::new(); images.len()]));
        }
        let mut output = DBModelOutput {
            boxes: Vec::with_capacity(images.len()),
            scores: Vec::with_capacity(images.len()),
        };
        let mut faint = Vec::with_capacity(images.len());
        for &img in images {
            let (w, h) = img.dimensions();
            if w == 0 || h == 0 {
                return Err(OCRError::invalid_input("empty detector input"));
            }
            let (input, shapes, pad) = if preprocessing == DetectionPreprocessing::PaddedLongSide {
                let pad = 8.max((w.min(h) as f64 * 0.05) as u32);
                let make_size = |n: u32| {
                    n.checked_add(2 * pad)
                        .ok_or_else(|| OCRError::invalid_input("padded image dimensions overflow"))
                };
                let (pw, ph) = (make_size(w)?, make_size(h)?);
                let mut padded = RgbImage::from_pixel(pw, ph, image::Rgb([255; 3]));
                image::imageops::replace(&mut padded, img, pad as i64, pad as i64);
                let scale = (f64::from(limit) / f64::from(pw.max(ph))).min(4.);
                let scaled =
                    |n: u32| ((f64::from(n) * scale / 32.).round_ties_even() as u32).max(1) * 32;
                let (rw, rh) = (scaled(pw), scaled(ph));
                let resized = crate::processors::raster::resize_rgb(&padded, rw, rh);
                let input = ndarray::Array4::from_shape_fn(
                    (1, 3, rh as usize, rw as usize),
                    |(_, c, y, x)| {
                        (resized[(x as u32, y as u32)][2 - c] as f32 / 255.
                            - [0.485, 0.456, 0.406][c])
                            / [0.229, 0.224, 0.225][c]
                    },
                );
                (
                    input,
                    vec![ImageScaleInfo::new(
                        ph as f32,
                        pw as f32,
                        rh as f32 / ph as f32,
                        rw as f32 / pw as f32,
                    )],
                    pad,
                )
            } else if preprocessing == DetectionPreprocessing::AreaLongSide {
                let scale = (f64::from(limit) / f64::from(w.max(h))).min(1.);
                let scaled =
                    |n: u32| ((f64::from(n) * scale / 32.).round_ties_even() as u32).max(1) * 32;
                let (rw, rh) = (scaled(w), scaled(h));
                let resized = crate::processors::raster::scalar::resize(
                    img,
                    rw,
                    rh,
                    crate::processors::raster::Interp::Area,
                );
                let input = ndarray::Array4::from_shape_fn(
                    (1, 3, rh as usize, rw as usize),
                    |(_, c, y, x)| resized[(x as u32, y as u32)][c] as f32 / 127.5 - 1.,
                );
                (
                    input,
                    vec![ImageScaleInfo::new(
                        h as f32,
                        w as f32,
                        rh as f32 / h as f32,
                        rw as f32 / w as f32,
                    )],
                    0,
                )
            } else {
                let (input, shapes) = self.preprocess(vec![img.clone()])?;
                (input, shapes, 0)
            };
            let prob = self.infer(&input)?;
            let (batch, channels, ph, pw) = prob.dim();
            let single_map = || {
                if batch != 1 || channels != 1 || pw == 0 || ph == 0 {
                    return Err(OCRError::invalid_input(
                        "DB expects a nonempty single-channel probability map",
                    ));
                }
                prob.as_slice()
                    .ok_or_else(|| OCRError::invalid_input("noncontiguous detector output"))
            };
            let mut tokens = Vec::new();
            let (boxes, scores) = if geometry == DbGeometry::OpenCv {
                self.postprocessor
                    .opencv_quads(single_map()?, (pw, ph), (w, h), pad, config)
            } else if geometry == DbGeometry::LineKernels {
                let found = crate::processors::line_kernels::detect(
                    single_map()?,
                    &crate::processors::line_kernels::MapGeometry {
                        map: (pw, ph),
                        input: (input.dim().3, input.dim().2),
                        source: (w, h),
                        pad,
                    },
                    config.thresh,
                    config.box_thresh,
                    with_faint,
                );
                tokens = found.faint;
                (found.lines, found.scores)
            } else {
                let (mut boxes, mut scores) = self.postprocessor.apply(&prob, shapes, Some(config));
                let mut boxes = boxes.pop().unwrap_or_default();
                for b in &mut boxes {
                    for p in &mut b.points {
                        p.x = (p.x - pad as f32).clamp(0., (w - 1) as f32);
                        p.y = (p.y - pad as f32).clamp(0., (h - 1) as f32);
                    }
                }
                (boxes, scores.pop().unwrap_or_default())
            };
            output.boxes.push(boxes);
            output.scores.push(scores);
            faint.push(tokens);
        }
        Ok((output, faint))
    }
    fn forward_images(
        &self,
        images: Vec<Cow<'_, RgbImage>>,
        config: &DBPostProcessConfig,
        tiling: Option<DetectionTiling>,
        recover_lines: bool,
    ) -> Result<DBModelOutput, OCRError> {
        if images.is_empty() {
            return Ok(DBModelOutput {
                boxes: Vec::new(),
                scores: Vec::new(),
            });
        }

        let image_count = images.len();
        let resized = self.resize_images(images);
        let mut groups: Vec<Vec<(usize, Cow<'_, RgbImage>, ImageScaleInfo)>> = Vec::new();
        let mut tiled = Vec::new();

        for item in resized {
            let dims = item.1.dimensions();
            if let Some(tiling) = tiling
                && dims.0.max(dims.1) > tiling.window
            {
                tiled.push((tiling, item));
                continue;
            }
            if let Some(group) = groups
                .iter_mut()
                .find(|group| group.first().map(|(_, img, _)| img.dimensions()) == Some(dims))
            {
                group.push(item);
            } else {
                groups.push(vec![item]);
            }
        }

        debug!(
            "DB forward: {} images grouped into {} shape batch(es)",
            image_count,
            groups.len()
        );

        let mut boxes_by_image = vec![Vec::new(); image_count];
        let mut scores_by_image = vec![Vec::new(); image_count];

        for group in groups {
            self.forward_resized_batch(
                group,
                &mut boxes_by_image,
                &mut scores_by_image,
                config,
                recover_lines,
            )?;
        }

        for (tiling, (idx, input, shape)) in tiled {
            let map = self.infer_tiled(&input, tiling)?;
            drop(input);
            let (mut boxes, mut scores) = self.postprocessor.apply_view(
                map.view(),
                std::slice::from_ref(&shape),
                Some(config),
                recover_lines,
            );
            boxes_by_image[idx] = boxes.pop().unwrap_or_default();
            scores_by_image[idx] = scores.pop().unwrap_or_default();
        }

        Ok(DBModelOutput {
            boxes: boxes_by_image,
            scores: scores_by_image,
        })
    }
}

/// Builder for DB model.
pub struct DBModelBuilder {
    /// Preprocessing configuration
    preprocess_config: DBPreprocessConfig,
    /// Postprocessing configuration
    postprocess_config: DBPostprocessConfig,
    /// ONNX Runtime session configuration
    ort_config: Option<crate::core::config::OrtSessionConfig>,
}

impl DBModelBuilder {
    /// Creates a new DB model builder with default settings.
    pub fn new() -> Self {
        Self {
            preprocess_config: DBPreprocessConfig::default(),
            postprocess_config: DBPostprocessConfig::default(),
            ort_config: None,
        }
    }

    /// Sets the preprocessing configuration.
    pub fn preprocess_config(mut self, config: DBPreprocessConfig) -> Self {
        self.preprocess_config = config;
        self
    }

    /// Sets the postprocessing configuration.
    pub fn postprocess_config(mut self, config: DBPostprocessConfig) -> Self {
        self.postprocess_config = config;
        self
    }

    /// Sets the ONNX Runtime session configuration.
    pub fn with_ort_config(mut self, config: crate::core::config::OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    /// Builds the DB model.
    pub fn build(
        self,
        model_source: impl Into<crate::core::ModelSource>,
    ) -> Result<DBModel, OCRError> {
        // Create ONNX inference engine
        let inference = if self.ort_config.is_some() {
            use crate::core::config::ModelInferenceConfig;
            let common_config = ModelInferenceConfig {
                ort_session: self.ort_config,
                ..Default::default()
            };
            OrtInfer::from_config(&common_config, model_source, Some("x"))?
        } else {
            OrtInfer::new(model_source, Some("x"))?
        };

        // Create resizer
        let resizer = DetResizeForTest::new(
            None,                                  // input_shape
            None,                                  // image_shape
            None,                                  // keep_ratio
            self.preprocess_config.limit_side_len, // limit_side_len
            self.preprocess_config.limit_type,     // limit_type
            self.preprocess_config.resize_long,    // resize_long
            self.preprocess_config.max_side_limit, // max_side_limit
        );

        // Create normalizer.
        // External models read images in BGR. Their configs use ImageNet stats
        // in that *same* channel order (B, G, R). Our images are loaded as RGB,
        // so we keep them in RGB and use `ColorOrder::BGR` to map channels
        // into BGR order during normalization.
        let normalizer = NormalizeImage::with_color_order(
            Some(1.0 / 255.0),               // scale
            Some(vec![0.485, 0.456, 0.406]), // mean
            Some(vec![0.229, 0.224, 0.225]), // std
            Some(TensorLayout::CHW),         // order
            Some(crate::processors::types::ColorOrder::BGR),
        )?;

        // Create postprocessor
        let postprocessor = DBPostProcess::new(
            Some(self.postprocess_config.score_threshold),
            Some(self.postprocess_config.box_threshold),
            Some(self.postprocess_config.max_candidates),
            Some(self.postprocess_config.unclip_ratio),
            Some(self.postprocess_config.use_dilation),
            Some(self.postprocess_config.score_mode),
            Some(self.postprocess_config.box_type),
        );

        Ok(DBModel::new(inference, resizer, normalizer, postprocessor))
    }
}

impl Default for DBModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::DetectionTiling;

    #[test]
    fn tiles_cover_the_axis_and_split_overlaps_at_the_middle() {
        let tiling = DetectionTiling::default();
        assert_eq!(tiling.spans(960), (vec![0], 960, vec![(0, 960)]));
        // The last tile is pulled back to end at the edge; each cut halves an overlap.
        assert_eq!(
            tiling.spans(2000),
            (
                vec![0, 768, 1040],
                960,
                vec![(0, 864), (864, 1384), (1384, 2000)]
            )
        );
        for len in [992, 1728, 2976, 4000] {
            let (starts, size, owned) = tiling.spans(len);
            assert_eq!(owned.first().unwrap().0, 0);
            assert_eq!(owned.last().unwrap().1, len);
            for (i, (&start, &(a, b))) in starts.iter().zip(&owned).enumerate() {
                assert!(
                    start <= a && a < b && b <= start + size,
                    "len {len} tile {i}"
                );
                if let Some(&next) = starts.get(i + 1) {
                    assert!(start + size - next >= tiling.overlap);
                    assert_eq!(owned[i + 1].0, b);
                }
            }
        }
    }
}
