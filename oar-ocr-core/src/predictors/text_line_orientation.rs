//! Text Line Orientation Predictor
//!
//! Classifies text line orientation (0° or 180°) using PP-LCNet.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::classifier::{Classification, PplcnetClassifier};
use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OcrResult};

/// Configuration for text line orientation classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextLineOrientationConfig {
    /// Minimum confidence score threshold (default: 0.5)
    pub score_threshold: f32,
    /// Number of top predictions to return (default: 2)
    pub topk: usize,
}

impl Default for TextLineOrientationConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.5,
            topk: 2,
        }
    }
}

impl TextLineOrientationConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("topk", self.topk, 1)
    }
}

/// Text line orientation prediction result.
#[derive(Debug, Clone)]
pub struct TextLineOrientationResult {
    /// Orientation classifications for each input image
    pub orientations: Vec<Vec<Classification>>,
}

/// Text line orientation predictor.
#[derive(Debug)]
pub struct TextLineOrientationPredictor {
    classifier: PplcnetClassifier,
}

impl TextLineOrientationPredictor {
    /// Default input shape for PP-LCNet text line orientation models.
    pub const DEFAULT_INPUT_SHAPE: (u32, u32) = (80, 160);

    pub fn builder() -> TextLineOrientationPredictorBuilder {
        TextLineOrientationPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        64
    }

    /// Predict text line orientations for the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<TextLineOrientationResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict text line orientations for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<TextLineOrientationResult> {
        Ok(TextLineOrientationResult {
            orientations: self.classifier.classify(images)?,
        })
    }
}

/// Builder for [`TextLineOrientationPredictor`].
#[derive(Debug, Clone)]
pub struct TextLineOrientationPredictorBuilder {
    config: TextLineOrientationConfig,
    ort_config: Option<OrtSessionConfig>,
    input_shape: (u32, u32),
}

impl TextLineOrientationPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: TextLineOrientationConfig::default(),
            ort_config: None,
            input_shape: TextLineOrientationPredictor::DEFAULT_INPUT_SHAPE,
        }
    }

    pub fn with_config(mut self, config: TextLineOrientationConfig) -> Self {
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

    pub fn topk(mut self, k: usize) -> Self {
        self.config.topk = k;
        self
    }

    pub fn input_shape(mut self, shape: (u32, u32)) -> Self {
        self.input_shape = shape;
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<TextLineOrientationPredictor> {
        self.config.validate()?;
        let labels = ["0", "180"].into_iter().map(str::to_owned).collect();
        let ort_config = self.ort_config.map(super::prefer_heuristic_cudnn_search);
        let classifier = PplcnetClassifier::build(
            model_source.into(),
            ort_config,
            self.input_shape,
            true,
            labels,
            self.config.topk,
            self.config.score_threshold,
            "text line orientation classification",
        )?;
        Ok(TextLineOrientationPredictor { classifier })
    }
}

impl Default for TextLineOrientationPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
