//! Text Recognition Predictor
//!
//! Recognizes text from cropped line images using a CRNN + CTC model.

use std::borrow::Borrow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::recognition::crnn::{
    CRNNModel, CRNNModelBuilder, CRNNPreprocessConfig, CtcDecoding, RecognitionPreprocessing,
};
use crate::processors::CtcReading;

/// Configuration for text recognition.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TextRecognitionConfig {
    /// Minimum confidence score threshold (default: 0.0)
    pub score_threshold: f32,
}

impl TextRecognitionConfig {
    /// Sets the minimum confidence score threshold.
    pub fn with_score_threshold(mut self, score_threshold: f32) -> Self {
        self.score_threshold = score_threshold;
        self
    }

    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)
    }
}

/// Text recognition prediction result.
#[derive(Debug, Clone, Default)]
pub struct TextRecognitionResult {
    /// Recognized text for each input image
    pub texts: Vec<String>,
    /// Confidence scores for each recognition
    pub scores: Vec<f32>,
    /// Normalized character positions (0.0 to 1.0) when word boxes are enabled
    pub char_positions: Vec<Vec<f32>>,
    /// CTC column indices for each recognized character when word boxes are enabled
    pub char_col_indices: Vec<Vec<usize>>,
    /// Total CTC sequence length per image when word boxes are enabled
    pub sequence_lengths: Vec<usize>,
}

/// Text recognition predictor backed by a CRNN model.
#[derive(Debug)]
pub struct TextRecognitionPredictor {
    model: CRNNModel,
    config: TextRecognitionConfig,
    return_word_box: bool,
}

impl TextRecognitionPredictor {
    pub fn builder() -> TextRecognitionPredictorBuilder {
        TextRecognitionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        64
    }

    /// Predict text in the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<TextRecognitionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    pub(crate) fn effective_batch_limit(&self, limit: usize) -> usize {
        self.model.effective_batch_limit(limit)
    }

    pub(crate) fn crop_width_fraction(&self, crop: &RgbImage, batch_max_ratio: f32) -> f32 {
        self.model.crop_width_fraction(crop, batch_max_ratio)
    }

    /// Predict text for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<TextRecognitionResult> {
        super::ensure_non_empty(images, "text recognition")?;
        let chunk_limit = self.effective_batch_limit(images.len());
        if chunk_limit < images.len() {
            let mut texts = Vec::with_capacity(images.len());
            let mut scores = Vec::with_capacity(images.len());
            let mut char_positions = Vec::with_capacity(images.len());
            let mut char_col_indices = Vec::with_capacity(images.len());
            let mut sequence_lengths = Vec::with_capacity(images.len());
            for chunk in images.chunks(chunk_limit) {
                let sub = self.predict_refs(chunk)?;
                texts.extend(sub.texts);
                scores.extend(sub.scores);
                char_positions.extend(sub.char_positions);
                char_col_indices.extend(sub.char_col_indices);
                sequence_lengths.extend(sub.sequence_lengths);
            }
            return Ok(TextRecognitionResult {
                texts,
                scores,
                char_positions,
                char_col_indices,
                sequence_lengths,
            });
        }
        let model_output = self
            .model
            .forward_refs(images, self.return_word_box)
            .map_err(|e| {
                OCRError::adapter_execution_error(
                    "TextRecognitionPredictor",
                    format!(
                        "forward (batch_size={}, return_word_box={})",
                        images.len(),
                        self.return_word_box
                    ),
                    e,
                )
            })?;

        let n = model_output.texts.len();
        let mut texts = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n);
        let mut char_positions = Vec::with_capacity(n);
        let mut char_col_indices = Vec::with_capacity(n);
        let mut sequence_lengths = Vec::with_capacity(n);

        for (((text, score), positions), (col_indices, seq_len)) in model_output
            .texts
            .into_iter()
            .zip(model_output.scores)
            .zip(
                model_output
                    .char_positions
                    .into_iter()
                    .chain(std::iter::repeat(Vec::new())),
            )
            .zip(
                model_output
                    .char_col_indices
                    .into_iter()
                    .zip(model_output.sequence_lengths)
                    .chain(std::iter::repeat((Vec::new(), 0))),
            )
        {
            if score >= self.config.score_threshold {
                texts.push(text);
                scores.push(score);
                char_positions.push(positions);
                char_col_indices.push(col_indices);
                sequence_lengths.push(seq_len);
            } else {
                // Keep 1:1 index correspondence for batched callers.
                texts.push(String::new());
                scores.push(score);
                char_positions.push(Vec::new());
                char_col_indices.push(Vec::new());
                sequence_lengths.push(seq_len);
            }
        }

        Ok(TextRecognitionResult {
            texts,
            scores,
            char_positions,
            char_col_indices,
            sequence_lengths,
        })
    }

    /// Plan ratio-sorted batches and report each batch's padded aspect ratio for word boxes.
    pub fn recognition_batches(
        &self,
        crops: &[Arc<RgbImage>],
        limit: usize,
    ) -> Vec<(Vec<usize>, f32)> {
        self.model
            .batches(crops, limit, false)
            .into_iter()
            .map(|ids| {
                let last = &crops[*ids.last().unwrap()];
                let ratio = last.width() as f32 / last.height().max(1) as f32;
                (ids, self.model.padded_ratio(ratio))
            })
            .collect()
    }

    /// Batch crops formerly recognized individually, returning each text and score
    /// at its original index. Default padding preserves each singleton tensor width.
    pub fn recognize_independent(
        &self,
        crops: &[Arc<RgbImage>],
        limit: usize,
    ) -> OcrResult<Vec<(String, f32)>> {
        let mut readings = vec![(String::new(), 0.0); crops.len()];
        for indices in self.model.batches(crops, limit, true) {
            let refs: Vec<&RgbImage> = indices.iter().map(|&i| crops[i].as_ref()).collect();
            let output = self.predict_refs(&refs)?;
            for (i, reading) in indices
                .into_iter()
                .zip(output.texts.into_iter().zip(output.scores))
            {
                readings[i] = reading;
            }
        }
        Ok(readings)
    }

    /// Recognize line crops with the selected pixel normalization and CTC run policy.
    pub fn read_lines(
        &self,
        crops: &[impl Borrow<RgbImage>],
        preprocessing: RecognitionPreprocessing,
        decoding: CtcDecoding,
        batch_size: usize,
    ) -> OcrResult<Vec<CtcReading>> {
        self.model.read_lines(
            crops,
            preprocessing,
            decoding,
            batch_size,
            self.return_word_box,
        )
    }
}

/// Builder for [`TextRecognitionPredictor`].
#[derive(Debug, Clone)]
pub struct TextRecognitionPredictorBuilder {
    config: TextRecognitionConfig,
    ort_config: Option<OrtSessionConfig>,
    preprocess_config: CRNNPreprocessConfig,
    dict_path: Option<PathBuf>,
    character_dict: Option<Vec<String>>,
    return_word_box: bool,
    align_width: bool,
}

impl TextRecognitionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: TextRecognitionConfig::default(),
            ort_config: None,
            preprocess_config: CRNNPreprocessConfig::default(),
            dict_path: None,
            character_dict: None,
            return_word_box: false,
            align_width: false,
        }
    }

    pub fn with_config(mut self, config: TextRecognitionConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_ort_config(mut self, config: OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.config.score_threshold = threshold;
        self
    }

    pub fn dict_path<P: AsRef<Path>>(mut self, path: P) -> Self {
        self.dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    pub fn character_dict(mut self, dict: Vec<String>) -> Self {
        self.character_dict = Some(dict);
        self
    }

    pub fn model_input_shape(mut self, shape: [usize; 3]) -> Self {
        self.preprocess_config.model_input_shape = shape;
        self
    }

    pub fn max_img_w(mut self, max_img_w: usize) -> Self {
        self.preprocess_config.max_img_w = Some(max_img_w);
        self
    }

    pub fn return_word_box(mut self, enable: bool) -> Self {
        self.return_word_box = enable;
        self
    }

    /// Enable 64-pixel width buckets for dynamic-width CRNN models.
    /// Added padding may change recognition scores and text.
    pub fn with_width_bucketing(mut self, enable: bool) -> Self {
        self.align_width = enable;
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<TextRecognitionPredictor> {
        self.config.validate()?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let character_dict = match (self.character_dict, self.dict_path) {
            (Some(dict), _) => dict,
            (None, Some(path)) => {
                let path = super::resolve_asset_path(&path)?;
                std::fs::read_to_string(&path)?
                    .lines()
                    .map(str::to_owned)
                    .collect()
            }
            (None, None) => {
                return Err(OCRError::missing_field(
                    "dict_path",
                    "TextRecognitionPredictor",
                ));
            }
        };

        let mut model_builder = CRNNModelBuilder::new()
            .preprocess_config(self.preprocess_config)
            .with_width_bucketing(self.align_width)
            .character_dict(character_dict);
        if let Some(ort_cfg) = self.ort_config {
            model_builder = model_builder.with_ort_config(ort_cfg);
        }
        let model = model_builder.build(model_source)?;

        Ok(TextRecognitionPredictor {
            model,
            config: self.config,
            return_word_box: self.return_word_box,
        })
    }
}

impl Default for TextRecognitionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
