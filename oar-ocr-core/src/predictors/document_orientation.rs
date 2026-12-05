//! Document Orientation Predictor
//!
//! Classifies document image orientation (0°, 90°, 180°, 270°) using PP-LCNet.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::classifier::{Classification, PplcnetClassifier};
use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OcrResult};

/// Configuration for document orientation classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentOrientationConfig {
    /// Minimum confidence score threshold (default: 0.5)
    pub score_threshold: f32,
    /// Number of top predictions to return (default: 4)
    pub topk: usize,
}

impl Default for DocumentOrientationConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.5,
            topk: 4,
        }
    }
}

impl DocumentOrientationConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("topk", self.topk, 1)
    }
}

/// Document orientation prediction result.
#[derive(Debug, Clone)]
pub struct DocumentOrientationResult {
    /// Orientation classifications for each input image
    pub orientations: Vec<Vec<Classification>>,
}

/// Document orientation predictor.
#[derive(Debug)]
pub struct DocumentOrientationPredictor {
    classifier: PplcnetClassifier,
}

impl DocumentOrientationPredictor {
    /// Default input shape for PP-LCNet document orientation models.
    pub const DEFAULT_INPUT_SHAPE: (u32, u32) = (224, 224);

    /// Creates a new builder.
    pub fn builder() -> DocumentOrientationPredictorBuilder {
        DocumentOrientationPredictorBuilder::new()
    }

    /// Recommended batch size for batched orientation classification.
    pub fn recommended_batch_size(&self) -> usize {
        32
    }

    /// Predict document orientations for the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<DocumentOrientationResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict document orientations for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<DocumentOrientationResult> {
        Ok(DocumentOrientationResult {
            orientations: self.classifier.classify(images)?,
        })
    }
}

/// Builder for [`DocumentOrientationPredictor`].
#[derive(Debug, Clone)]
pub struct DocumentOrientationPredictorBuilder {
    config: DocumentOrientationConfig,
    ort_config: Option<OrtSessionConfig>,
    input_shape: (u32, u32),
}

impl DocumentOrientationPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: DocumentOrientationConfig::default(),
            ort_config: None,
            input_shape: DocumentOrientationPredictor::DEFAULT_INPUT_SHAPE,
        }
    }

    pub fn with_config(mut self, config: DocumentOrientationConfig) -> Self {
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
    ) -> OcrResult<DocumentOrientationPredictor> {
        self.config.validate()?;
        let labels = ["0", "90", "180", "270"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let ort_config = self.ort_config.map(super::prefer_heuristic_cudnn_search);
        let classifier = PplcnetClassifier::build(
            model_source.into(),
            ort_config,
            self.input_shape,
            false,
            labels,
            self.config.topk,
            self.config.score_threshold,
            "document orientation classification",
        )?;
        Ok(DocumentOrientationPredictor { classifier })
    }
}

impl Default for DocumentOrientationPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
