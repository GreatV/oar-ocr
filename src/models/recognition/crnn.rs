//! CRNN (Convolutional Recurrent Neural Network) Model
//!
//! This module provides a pure implementation of the CRNN text recognition model.
//! The model handles preprocessing, inference, and postprocessing independently of tasks.

use crate::core::OCRError;
use crate::core::inference::{OrtInfer, TensorInput};
use crate::processors::{CTCArgmaxOutput, CTCLabelDecode, OCRResize};
use image::RgbImage;
use rayon::prelude::*;

/// CRNN model output containing recognized text and confidence scores.
#[derive(Debug, Clone)]
pub struct CRNNModelOutput {
    /// Recognized text strings for each image in the batch
    pub texts: Vec<String>,
    /// Confidence scores for each recognized text
    pub scores: Vec<f32>,
    /// Character positions (normalized 0.0-1.0) for each text line
    /// Only populated when return_word_box is enabled
    pub char_positions: Vec<Vec<f32>>,
    /// Column indices for each character in the CTC output
    /// Used for accurate word box generation. Each value is the timestep index.
    pub char_col_indices: Vec<Vec<usize>>,
    /// Total number of columns (sequence length) in the CTC output for each text line
    pub sequence_lengths: Vec<usize>,
}

/// Pure CRNN model implementation.
///
/// This model implements the CRNN architecture for text recognition.
#[derive(Debug)]
pub struct CRNNModel {
    /// ONNX Runtime inference engine
    inference: OrtInfer,
    /// Image resizer for preprocessing
    resizer: OCRResize,
    align_width: bool,
    fixed_batch: Option<i64>,
    /// CTC decoder for postprocessing
    decoder: CTCLabelDecode,
    #[cfg(feature = "cuda")]
    cuda_reducer: super::ctc_cuda::CtcReducer,
}

#[derive(Clone, Copy)]
enum Padding {
    PerCrop,
    PerBatch,
    Aligned,
}

/// Group crops by aspect ratio subject to the model's padding policy.
fn width_batches(
    ratios: &[f32],
    limit: usize,
    width: impl Fn(f32) -> usize,
    padding: Padding,
) -> Vec<Vec<usize>> {
    let mut order: Vec<_> = (0..ratios.len()).collect();
    order.sort_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));
    let chunk_limit = limit.max(1);
    let mut batches = Vec::new();
    match padding {
        Padding::Aligned => {
            let mut rest = order.as_slice();
            while let Some(&first) = rest.first() {
                let first_w = width(ratios[first]);
                let n = rest
                    .iter()
                    .take(chunk_limit)
                    .take_while(|&&i| {
                        width(ratios[i]).saturating_mul(10) <= first_w.saturating_mul(13)
                    })
                    .count()
                    .max(1);
                batches.push(rest[..n].to_vec());
                rest = &rest[n..];
            }
        }
        Padding::PerCrop => {
            for group in order.chunk_by(|&a, &b| width(ratios[a]) == width(ratios[b])) {
                batches.extend(group.chunks(chunk_limit).map(<[usize]>::to_vec));
            }
        }
        Padding::PerBatch => {
            batches.extend(order.chunks(chunk_limit).map(<[usize]>::to_vec));
        }
    }
    batches
}

impl CRNNModel {
    /// Creates a new CRNN model.
    pub fn new(inference: OrtInfer, resizer: OCRResize, decoder: CTCLabelDecode) -> Self {
        #[cfg(feature = "cuda")]
        let cuda_reducer = super::ctc_cuda::CtcReducer::new(&inference);
        let fixed_batch = inference
            .primary_input_shape()
            .and_then(|shape| shape.first().copied())
            .filter(|&dim| dim > 0);
        Self {
            fixed_batch,
            inference,
            resizer,
            decoder,
            align_width: false,
            #[cfg(feature = "cuda")]
            cuda_reducer,
        }
    }

    pub(crate) fn effective_batch_limit(&self, limit: usize) -> usize {
        if self.fixed_batch == Some(1) {
            1
        } else {
            limit.max(1)
        }
    }

    pub(crate) fn batches(
        &self,
        crops: &[std::sync::Arc<RgbImage>],
        limit: usize,
        independent: bool,
    ) -> Vec<Vec<usize>> {
        let limit = self.effective_batch_limit(limit);
        let ratios: Vec<_> = crops
            .iter()
            .map(|img| img.width() as f32 / img.height().max(1) as f32)
            .collect();
        let padding = if self.align_width {
            Padding::Aligned
        } else if independent {
            Padding::PerCrop
        } else {
            Padding::PerBatch
        };
        width_batches(
            &ratios,
            limit,
            |ratio| self.padded_width(self.tensor_width(ratio)),
            padding,
        )
    }

    pub(crate) fn padded_ratio(&self, ratio: f32) -> f32 {
        let [_, h, _] = self.resizer.rec_image_shape;
        self.padded_width(self.tensor_width(ratio)) as f32 / h.max(1) as f32
    }

    /// Effective width fraction of `crop` inside a batch whose widest crop has `batch_max_ratio`.
    ///
    /// Mirrors `preprocess_refs`'s exact integer resize and padding widths so word-box
    /// coordinates stay accurate even when a line hits `max_img_w` or width bucketing pads
    /// the tensor to a multiple of 64.
    pub(crate) fn crop_width_fraction(&self, crop: &RgbImage, batch_max_ratio: f32) -> f32 {
        let [_, img_h, _] = self.resizer.rec_image_shape;
        let content_width = self.tensor_width(batch_max_ratio);
        let tensor_width = self.padded_width(content_width);
        if img_h == 0 || content_width == 0 || tensor_width == 0 {
            return 0.0;
        }
        let ratio = crop.width() as f32 / crop.height().max(1) as f32;
        let resized_w = ((img_h as f32 * ratio).ceil() as usize)
            .max(1)
            .min(content_width);
        resized_w as f32 / tensor_width as f32
    }

    fn padded_width(&self, width: usize) -> usize {
        if self.align_width {
            width.saturating_add(63) / 64 * 64
        } else {
            width
        }
        .min(self.resizer.max_img_w)
    }

    fn tensor_width(&self, ratio: f32) -> usize {
        let [_, h, w] = self.resizer.rec_image_shape;
        ((h as f32 * ratio.max(w as f32 / h.max(1) as f32)) as usize).min(self.resizer.max_img_w)
    }

    /// Preprocesses images for recognition.
    ///
    /// # Arguments
    ///
    /// * `images` - Input RGB images
    ///
    /// # Returns
    ///
    /// A 4D tensor ready for inference
    pub fn preprocess(&self, images: Vec<RgbImage>) -> Result<ndarray::Array4<f32>, OCRError> {
        let image_refs: Vec<&RgbImage> = images.iter().collect();
        self.preprocess_refs(&image_refs)
    }

    /// Preprocesses borrowed images for recognition without cloning their pixel buffers.
    ///
    /// This is used by task adapters whose inputs are shared through `Arc<RgbImage>`.
    /// The resized tensor owns all data needed by inference, so retaining ownership of
    /// the source images during preprocessing is unnecessary.
    pub fn preprocess_refs(&self, images: &[&RgbImage]) -> Result<ndarray::Array4<f32>, OCRError> {
        self.preprocess_at_widths(images, self.batch_widths(images)?)
    }

    fn batch_widths(&self, images: &[&RgbImage]) -> Result<(usize, usize), OCRError> {
        if images.is_empty() {
            return Ok((0, 0));
        }

        // Match standard behavior:
        // 1. Calculate max_wh_ratio to determine final tensor width
        // 2. For each image: resize maintaining aspect ratio, normalize, pad with zeros
        let [_img_c, img_h, img_w] = self.resizer.rec_image_shape;
        if img_h == 0 || img_w == 0 || self.resizer.max_img_w == 0 {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "CRNN input shape height/width and max_img_w must be positive, got shape={:?}, max_img_w={}",
                    self.resizer.rec_image_shape, self.resizer.max_img_w
                ),
            });
        }
        for (idx, img) in images.iter().enumerate() {
            if img.width() == 0 || img.height() == 0 {
                return Err(OCRError::InvalidInput {
                    message: format!(
                        "CRNN input image {idx} has zero dimension: {}x{}",
                        img.width(),
                        img.height()
                    ),
                });
            }
        }
        let base_ratio = img_w as f32 / img_h as f32;
        let max_wh_ratio = images
            .iter()
            .map(|img| img.width() as f32 / img.height() as f32)
            .fold(base_ratio, |acc, r| acc.max(r));

        // Calculate final tensor width
        let content_width = self.tensor_width(max_wh_ratio);
        let tensor_width = self.padded_width(content_width);
        if content_width == 0 || tensor_width == 0 {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "CRNN computed non-positive tensor width: content_width={content_width}, tensor_width={tensor_width}"
                ),
            });
        }

        Ok((content_width, tensor_width))
    }

    fn preprocess_at_widths(
        &self,
        images: &[&RgbImage],
        (content_width, tensor_width): (usize, usize),
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        if images.is_empty() {
            return Ok(ndarray::Array4::zeros((0, 0, 0, 0)));
        }
        let [_, img_h, _] = self.resizer.rec_image_shape;
        let batch_size = images.len();
        let image_len = img_h
            .checked_mul(tensor_width)
            .and_then(|plane| plane.checked_mul(3))
            .ok_or_else(|| OCRError::InvalidInput {
                message: format!("CRNN image tensor size overflows for 3x{img_h}x{tensor_width}"),
            })?;
        let total_elems = batch_size
            .checked_mul(image_len)
            .filter(|&elems| std::alloc::Layout::array::<f32>(elems).is_ok())
            .ok_or_else(|| OCRError::InvalidInput {
                message: format!(
                    "CRNN batch tensor size overflows for {batch_size}x3x{img_h}x{tensor_width}"
                ),
            })?;

        // Allocate the final contiguous tensor once and let each worker write
        // directly into its non-overlapping batch slice. The previous
        // `Vec<Vec<f32>>` staging allocated once per crop and then copied every
        // normalized float into a second buffer before inference.
        let mut data = vec![0.0f32; total_elems];
        data.par_chunks_mut(image_len)
            .zip(images.par_iter())
            .for_each(|(tensor, img)| {
                let (orig_w, orig_h) = (img.width() as f32, img.height().max(1) as f32);
                let ratio = orig_w / orig_h;
                let resized_w = ((img_h as f32 * ratio).ceil() as usize)
                    .max(1)
                    .min(content_width);
                let resized = image::imageops::resize(
                    *img,
                    resized_w as u32,
                    img_h as u32,
                    image::imageops::FilterType::Triangle,
                );

                // Normalize `(v / 255 - 0.5) / 0.5` in BGR order into the padded
                // CHW tensor via the SIMD kernel, reading the resized crop's raw
                // interleaved bytes (no per-pixel `get_pixel`).
                crate::processors::simd::normalize_crnn_chw_into(
                    resized.as_raw(),
                    resized_w,
                    img_h,
                    tensor_width,
                    tensor,
                );
            });

        ndarray::Array4::from_shape_vec((batch_size, 3, img_h, tensor_width), data)
            .map_err(|e| OCRError::tensor_operation("Failed to create CRNN input tensor", e))
    }

    /// Runs inference on the preprocessed tensor.
    ///
    /// # Arguments
    ///
    /// * `batch_tensor` - Preprocessed 4D tensor
    ///
    /// # Returns
    ///
    /// A 3D tensor containing CTC predictions
    pub fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
    ) -> Result<ndarray::Array3<f32>, OCRError> {
        let input_name = self.inference.input_name();
        let inputs = vec![(input_name, TensorInput::Array4(batch_tensor))];

        let outputs = self
            .inference
            .infer(&inputs)
            .map_err(|e| OCRError::Inference {
                model_name: "CRNN".to_string(),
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
                message: "CRNN: no output returned from inference".to_string(),
            })?;

        output
            .1
            .try_into_array3_f32()
            .map_err(|e| OCRError::Inference {
                model_name: "CRNN".to_string(),
                context: "failed to convert output to 3D array".to_string(),
                source: Box::new(e),
            })
    }

    /// Postprocesses model predictions to text strings.
    ///
    /// # Arguments
    ///
    /// * `predictions` - 3D tensor from model inference
    /// * `return_positions` - Whether to return character positions for word boxes
    ///
    /// # Returns
    ///
    /// Model output containing recognized texts, scores, and optionally character positions
    pub fn postprocess<S>(
        &self,
        predictions: &ndarray::ArrayBase<S, ndarray::Ix3>,
        return_positions: bool,
    ) -> CRNNModelOutput
    where
        S: ndarray::Data<Elem = f32> + Sync,
    {
        let argmax = self.decoder.argmax_predictions(predictions);
        self.postprocess_argmax(&argmax, return_positions)
    }

    /// Finishes CTC decoding from compact per-timestep argmax results.
    ///
    /// This phase does not need the logits buffer and can run after the ONNX
    /// Runtime session lock has been released.
    fn postprocess_argmax(
        &self,
        argmax: &CTCArgmaxOutput,
        return_positions: bool,
    ) -> CRNNModelOutput {
        if return_positions {
            // Decode CTC predictions with character positions and column indices
            let (texts, scores, char_positions, char_col_indices, sequence_lengths) =
                self.decoder.decode_argmax_with_positions(argmax);
            CRNNModelOutput {
                texts,
                scores,
                char_positions,
                char_col_indices,
                sequence_lengths,
            }
        } else {
            // Decode CTC predictions without positions
            let (texts, scores) = self.decoder.decode_argmax(argmax);
            CRNNModelOutput {
                texts,
                scores,
                char_positions: Vec::new(),
                char_col_indices: Vec::new(),
                sequence_lengths: Vec::new(),
            }
        }
    }

    /// Runs the complete forward pass: preprocess -> infer -> postprocess.
    ///
    /// # Arguments
    ///
    /// * `images` - Input RGB images
    /// * `return_positions` - Whether to return character positions for word boxes
    ///
    /// # Returns
    ///
    /// Model output containing recognized texts, scores, and optionally character positions
    pub fn forward(
        &self,
        images: Vec<RgbImage>,
        return_positions: bool,
    ) -> Result<CRNNModelOutput, OCRError> {
        let image_refs: Vec<&RgbImage> = images.iter().collect();
        self.forward_refs(&image_refs, return_positions)
    }

    /// Runs recognition from borrowed images without copying their pixel buffers.
    pub fn forward_refs(
        &self,
        images: &[&RgbImage],
        return_positions: bool,
    ) -> Result<CRNNModelOutput, OCRError> {
        tracing::debug!("CRNN forward: {} images", images.len());
        if !images.is_empty() {
            tracing::debug!(
                "First image size: {}x{}",
                images[0].width(),
                images[0].height()
            );
        }
        // All chunks must share the original padding for CTC scores and word boxes.
        let widths = self.batch_widths(images)?;
        #[cfg(feature = "cuda")]
        if self.inference.cuda_device.is_some()
            && let Some(limit) = self.cuda_reducer.max_batch_for_width(widths.1)
            && self.can_split(images.len(), limit)
        {
            return self.forward_chunks(images, return_positions, widths, limit);
        }
        self.forward_chunk(images, return_positions, widths)
    }

    #[cfg(any(feature = "cuda", test))]
    fn can_split(&self, batch: usize, limit: usize) -> bool {
        self.fixed_batch.is_none() && (1..batch).contains(&limit)
    }

    #[cfg(any(feature = "cuda", test))]
    fn forward_chunks(
        &self,
        images: &[&RgbImage],
        return_positions: bool,
        widths: (usize, usize),
        limit: usize,
    ) -> Result<CRNNModelOutput, OCRError> {
        let (first, rest) = images.split_at(limit);
        let mut output = self.forward_chunk(first, return_positions, widths)?;
        for chunk in rest.chunks(limit) {
            let part = self.forward_chunk(chunk, return_positions, widths)?;
            output.texts.extend(part.texts);
            output.scores.extend(part.scores);
            output.char_positions.extend(part.char_positions);
            output.char_col_indices.extend(part.char_col_indices);
            output.sequence_lengths.extend(part.sequence_lengths);
        }
        Ok(output)
    }

    fn forward_chunk(
        &self,
        images: &[&RgbImage],
        return_positions: bool,
        widths: (usize, usize),
    ) -> Result<CRNNModelOutput, OCRError> {
        let batch_tensor = self.preprocess_at_widths(images, widths)?;
        tracing::debug!("CRNN preprocess output shape: {:?}", batch_tensor.shape());

        // Reduce straight from ONNX Runtime's output buffer. Building an owned
        // `Array3` here would force a multi-hundred-MB (often multi-GB) copy of
        // the `(batch, time, vocab)` logits per call. The callback retains the
        // ORT buffer without holding the session lock; CTC collapse and string
        // construction happen after this call returns.
        let decode = |shape: &[usize], data: &[f32]| {
            let &[batch, steps, classes] = shape else {
                return Err(OCRError::InvalidInput {
                    message: format!(
                        "CRNN: expected 3D output (batch, time, vocab), got shape {shape:?}"
                    ),
                });
            };
            if batch != images.len() || steps == 0 || classes == 0 {
                return Err(OCRError::InvalidInput {
                    message: format!(
                        "CRNN: unexpected output shape {shape:?} for batch size {}",
                        images.len()
                    ),
                });
            }
            let view =
                ndarray::ArrayView3::from_shape((batch, steps, classes), data).map_err(|e| {
                    OCRError::InvalidInput {
                        message: format!("CRNN: failed to view output as 3D array: {e}"),
                    }
                })?;
            Ok(self.decoder.argmax_predictions(&view))
        };
        #[cfg(feature = "cuda")]
        if let Some(device) = self.inference.cuda_device
            && self
                .cuda_reducer
                .allows(batch_tensor.shape()[0], batch_tensor.shape()[3])
        {
            // The owned ORT tensor can be rebound for a host retry without copying pixels.
            let input = ort::value::Tensor::from_array(batch_tensor)
                .map_err(|e| OCRError::tensor_operation("CRNN input", e))?;
            if let Some(predictions) = self.inference.infer_cuda_output(&input)? {
                match self.cuda_reducer.reduce(&predictions, device) {
                    Ok(Some(output))
                        if output.batch_size == images.len() && output.sequence_length > 0 =>
                    {
                        return Ok(self.postprocess_argmax(&output, return_positions));
                    }
                    Ok(Some(output)) => {
                        return Err(OCRError::InvalidInput {
                            message: format!(
                                "CRNN: unexpected CUDA output batch/time ({}, {}) for batch size {}",
                                output.batch_size,
                                output.sequence_length,
                                images.len()
                            ),
                        });
                    }
                    Ok(None) => {}
                    Err(error) => {
                        tracing::warn!(%error, "CUDA CTC reduction failed; rerunning with CPU output")
                    }
                }
            }
            let logits = self.inference.host_logits(&input)?;
            let (shape, data) = logits
                .try_extract_tensor()
                .map_err(|e| OCRError::tensor_operation("CRNN output", e))?;
            let shape = shape.iter().map(|&d| d as usize).collect::<Vec<_>>();
            return Ok(self.postprocess_argmax(&decode(&shape, data)?, return_positions));
        }
        let inputs = [(
            self.inference.input_name(),
            TensorInput::Array4(&batch_tensor),
        )];
        let output = self.inference.infer_first_output_f32(&inputs, decode)?;
        let output = self.postprocess_argmax(&output, return_positions);
        tracing::debug!(
            "CRNN postprocess: {} texts, first 3: {:?}",
            output.texts.len(),
            &output.texts[..3.min(output.texts.len())]
        );
        Ok(output)
    }
}

/// Configuration for CRNN model preprocessing.
#[derive(Debug, Clone)]
pub struct CRNNPreprocessConfig {
    /// Model input shape [channels, height, width]
    pub model_input_shape: [usize; 3],
    /// Maximum image width (None for dynamic width)
    pub max_img_w: Option<usize>,
}

impl Default for CRNNPreprocessConfig {
    fn default() -> Self {
        Self {
            model_input_shape: [3, 48, 320],
            max_img_w: None,
        }
    }
}

/// Builder for CRNN model.
pub struct CRNNModelBuilder {
    align_width: bool,
    /// Preprocessing configuration
    preprocess_config: CRNNPreprocessConfig,
    /// Character dictionary
    character_dict: Option<Vec<String>>,
    /// ONNX Runtime session configuration
    ort_config: Option<crate::core::config::OrtSessionConfig>,
}

impl CRNNModelBuilder {
    /// Creates a new CRNN model builder with default settings.
    pub fn new() -> Self {
        Self {
            align_width: false,
            preprocess_config: CRNNPreprocessConfig::default(),
            character_dict: None,
            ort_config: None,
        }
    }

    /// Sets the preprocessing configuration.
    pub fn preprocess_config(mut self, config: CRNNPreprocessConfig) -> Self {
        self.preprocess_config = config;
        self
    }

    /// Sets the model input shape.
    pub fn model_input_shape(mut self, shape: [usize; 3]) -> Self {
        self.preprocess_config.model_input_shape = shape;
        self
    }

    /// Sets the character dictionary.
    pub fn character_dict(mut self, character_dict: Vec<String>) -> Self {
        self.character_dict = Some(character_dict);
        self
    }

    /// Bucket dynamic-width tensors to multiples of 64. Extra right padding can change CTC scores and text.
    pub fn with_width_bucketing(mut self, enable: bool) -> Self {
        self.align_width = enable;
        self
    }

    /// Sets the maximum image width.
    pub fn max_img_w(mut self, max_img_w: usize) -> Self {
        self.preprocess_config.max_img_w = Some(max_img_w);
        self
    }

    /// Sets the ONNX Runtime session configuration.
    pub fn with_ort_config(mut self, config: crate::core::config::OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    /// Builds the CRNN model.
    pub fn build(
        self,
        model_source: impl Into<crate::core::ModelSource>,
    ) -> Result<CRNNModel, OCRError> {
        // Create ONNX inference engine
        let inference = if self.ort_config.is_some() {
            let common = crate::core::config::ModelInferenceConfig {
                ort_session: self.ort_config,
                ..Default::default()
            };
            OrtInfer::from_config(&common, model_source, None)?
        } else {
            OrtInfer::new(model_source, None)?
        };

        if self.preprocess_config.max_img_w == Some(0)
            || self.preprocess_config.model_input_shape[1] == 0
            || self.preprocess_config.model_input_shape[2] == 0
        {
            return Err(OCRError::InvalidInput {
                message: "CRNN input height, width, and maximum width must be positive".into(),
            });
        }
        // Create resizer
        let resizer = OCRResize::with_max_width(
            Some(self.preprocess_config.model_input_shape),
            None,
            self.preprocess_config.max_img_w,
        );

        // Create CTC decoder
        let decoder = if let Some(character_dict) = self.character_dict {
            CTCLabelDecode::from_string_list(Some(&character_dict), true, false)
        } else {
            // Use default character dictionary
            CTCLabelDecode::new(None, true)
        };

        let align = self.align_width
            && inference
                .primary_input_shape()
                .is_some_and(|dims| matches!(dims.as_slice(), [_,_,_,width] if *width < 0));
        let mut model = CRNNModel::new(inference, resizer, decoder);
        model.align_width = align;
        Ok(model)
    }
}

impl Default for CRNNModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[path = "crnn_frames.rs"]
mod frames;
pub use frames::{CtcDecoding, RecognitionPreprocessing};
pub(crate) use frames::{GRAY_LINE_HEIGHT, gray_line};

#[cfg(test)]
mod batching_tests {
    use super::*;

    #[test]
    fn dynamic_chunks_share_padding_and_preserve_decoded_fields() -> Result<(), OCRError> {
        // Squeeze height from [B,3,1,W] to [B,3,W]. Each RGB channel is a CTC
        // step, and the brightest column determines its class.
        let graph = b"\x08\x07\x3a\x5f\x0a\x1c\x0a\x01x\x12\x01y\x22\x07Squeeze\
            \x2a\x0b\x0a\x04axes\x40\x02\xa0\x01\x07\x12\x05crops\
            \x5a\x1d\x0a\x01x\x12\x18\x0a\x16\x08\x01\x12\x12\
            \x0a\x03\x12\x01B\x0a\x02\x08\x03\x0a\x02\x08\x01\x0a\x03\x12\x01W\
            \x62\x19\x0a\x01y\x12\x14\x0a\x12\x08\x01\x12\x0e\
            \x0a\x03\x12\x01B\x0a\x02\x08\x03\x0a\x03\x12\x01W\x42\x02\x10\x0b";
        let mut model = CRNNModelBuilder::new()
            .model_input_shape([3, 1, 4])
            .character_dict(["a", "b", "c"].map(String::from).to_vec())
            .with_width_bucketing(true)
            .build(graph.as_slice())?;
        assert!(model.can_split(5, 2));
        assert!(!model.can_split(5, 0));
        assert!(!model.can_split(5, 5));
        let crops = [(5, 1), (6, 2), (71, 3), (9, 2), (7, 1)].map(|(width, peak)| {
            RgbImage::from_fn(width, 1, |x, _| {
                image::Rgb([if x == peak { 255 } else { 0 }; 3])
            })
        });
        let images = crops.each_ref();
        let widths = model.batch_widths(&images)?;
        assert_eq!(widths, (71, 128));
        assert_eq!(model.batch_widths(&images[..2])?, (6, 64));
        let full = model.preprocess_refs(&images)?;
        for (i, chunk) in images.chunks(2).enumerate() {
            let start = 2 * i;
            assert_eq!(
                model.preprocess_at_widths(chunk, widths)?,
                full.slice(ndarray::s![start..start + chunk.len(), .., .., ..])
            );
        }
        for positions in [false, true] {
            let expected = model.forward_refs(&images, positions)?;
            let actual = model.forward_chunks(&images, positions, widths, 2)?;
            assert_eq!(actual.texts, ["a", "b", "c", "b", "a"]);
            assert_eq!(actual.texts, expected.texts);
            assert_eq!(actual.scores, expected.scores);
            assert_eq!(actual.char_positions, expected.char_positions);
            assert_eq!(actual.char_col_indices, expected.char_col_indices);
            assert_eq!(actual.sequence_lengths, expected.sequence_lengths);
            assert_eq!(actual.sequence_lengths.len(), if positions { 5 } else { 0 });
        }
        for fixed in [1, 5] {
            model.fixed_batch = Some(fixed);
            assert!(!model.can_split(5, 2));
        }
        Ok(())
    }

    #[test]
    fn width_alignment_pads_without_stretching_and_respects_the_cap() -> Result<(), OCRError> {
        let session = OrtInfer::new(include_bytes!("ctc_reduce.onnx").as_slice(), None)?;
        let resizer = OCRResize::with_max_width(Some([3, 48, 320]), None, Some(360));
        let mut model = CRNNModel::new(session, resizer, CTCLabelDecode::new(None, true));
        let img = RgbImage::from_fn(339, 48, |x, y| {
            image::Rgb([x as u8, y as u8, (x ^ y) as u8])
        });
        let original = model.preprocess_refs(&[&img])?;
        assert_eq!(original.dim(), (1, 3, 48, 339));
        model.align_width = true;
        let padded = model.preprocess_refs(&[&img])?;
        assert_eq!(padded.dim(), (1, 3, 48, 360));
        assert_eq!(
            padded.slice(ndarray::s![.., .., .., ..339]),
            original.view()
        );
        assert!(
            padded
                .slice(ndarray::s![.., .., .., 339..])
                .iter()
                .all(|&v| v == 0.)
        );
        model.resizer.max_img_w = 512;
        assert_eq!(model.padded_width(339), 384);
        Ok(())
    }

    #[test]
    fn width_buckets_preserve_padding_and_scatter_order() {
        let ratios = [10., 2., 2.4, 8., 1., 10., 2.1, 1.1];
        let width = |r: f32| ((48. * r) as usize).max(320);
        let groups = width_batches(&ratios, 3, width, Padding::PerCrop);
        // All ratios <= 6.67 map to the same 320px floor, so they stay packed up to limit=3.
        assert_eq!(groups, [vec![4, 7, 1], vec![6, 2], vec![3], vec![0, 5]]);
        let mut scattered = vec![0; ratios.len()];
        for batch in groups {
            for &i in &batch {
                scattered[i] = width(ratios[*batch.last().unwrap()]);
            }
        }
        assert_eq!(scattered, ratios.map(width));
        let aligned = width_batches(&ratios, 4, width, Padding::Aligned);
        assert_eq!(aligned, [vec![4, 7, 1, 6], vec![2, 3], vec![0, 5]]);
        let groups = width_batches(&ratios, 4, width, Padding::PerBatch);
        assert_eq!(groups, [vec![4, 7, 1, 6], vec![2, 3, 0, 5]]);
    }

    #[test]
    fn ultra_wide_batch_caps_effective_width_fraction_and_rejects_zero_dims() -> Result<(), OCRError>
    {
        let session = OrtInfer::new(include_bytes!("ctc_reduce.onnx").as_slice(), None)?;
        let resizer = OCRResize::with_max_width(Some([3, 48, 320]), None, Some(3200));
        let mut model = CRNNModel::new(session, resizer, CTCLabelDecode::new(None, true));

        let short = RgbImage::new(400, 10); // aspect ratio 40 -> resized_w = 1920
        let wide = RgbImage::new(1000, 10); // aspect ratio 100 -> clamped to 3200
        let batch_max_ratio = 100.0;

        // Without width alignment, tensor width is capped at 3200 (ratio 3200/48), not 100.
        assert!((model.padded_ratio(batch_max_ratio) - (3200.0 / 48.0)).abs() < 1e-4);
        assert!((model.crop_width_fraction(&short, batch_max_ratio) - 0.6).abs() < 1e-6);
        assert!((model.crop_width_fraction(&wide, batch_max_ratio) - 1.0).abs() < 1e-6);

        // With 64-px width alignment, ultra-wide line fraction stays clamped at <= 1.0,
        // and non-64-aligned widths (e.g. 339 -> 384) divide by the padded tensor width.
        model.align_width = true;
        assert!((model.crop_width_fraction(&short, batch_max_ratio) - 0.6).abs() < 1e-6);
        assert!((model.crop_width_fraction(&wide, batch_max_ratio) - 1.0).abs() < 1e-6);
        model.resizer.max_img_w = 512;
        let medium = RgbImage::new(339, 48);
        assert!((model.crop_width_fraction(&medium, 339.0 / 48.0) - (339.0 / 384.0)).abs() < 1e-6);
        model.resizer.max_img_w = 3200;

        // Fixed batch=1 models clamp every batch limit to 1 regardless of requested batch size.
        model.fixed_batch = Some(1);
        assert_eq!(model.effective_batch_limit(4), 1);
        let crops = [
            std::sync::Arc::new(short.clone()),
            std::sync::Arc::new(wide),
        ];
        assert_eq!(model.batches(&crops, 4, false), vec![vec![0], vec![1]]);

        // Zero-dimension crop returns InvalidInput instead of panicking in chunks_mut(0).
        let zero = RgbImage::new(0, 10);
        assert!(model.preprocess_refs(&[&zero]).is_err());

        // Zero input height returns InvalidInput instead of panicking in chunks_mut(0).
        model.resizer.rec_image_shape = [3, 0, 320];
        assert!(model.preprocess_refs(&[&short]).is_err());
        Ok(())
    }
}
