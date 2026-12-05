//! Table Classification Predictor
//!
//! Classifies table images as wired or wireless using PP-LCNet.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::classifier::{Classification, PplcnetClassifier};
use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OcrResult};

/// Configuration for table classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableClassificationConfig {
    /// Minimum confidence score threshold (default: 0.5)
    pub score_threshold: f32,
    /// Number of top predictions to return (default: 2)
    pub topk: usize,
}

impl Default for TableClassificationConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.5,
            topk: 2,
        }
    }
}

impl TableClassificationConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("topk", self.topk, 1)
    }
}

/// Table classification prediction result.
#[derive(Debug, Clone)]
pub struct TableClassificationResult {
    /// Classification results for each input image
    pub classifications: Vec<Vec<Classification>>,
}

/// Table classification predictor.
#[derive(Debug)]
pub struct TableClassificationPredictor {
    classifier: PplcnetClassifier,
}

impl TableClassificationPredictor {
    /// Default input shape for PP-LCNet table classification models.
    pub const DEFAULT_INPUT_SHAPE: (u32, u32) = (224, 224);

    pub fn builder() -> TableClassificationPredictorBuilder {
        TableClassificationPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        32
    }

    /// Predict table classifications for the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<TableClassificationResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict table classifications for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<TableClassificationResult> {
        Ok(TableClassificationResult {
            classifications: self.classifier.classify(images)?,
        })
    }
}

/// Builder for [`TableClassificationPredictor`].
#[derive(Debug, Clone)]
pub struct TableClassificationPredictorBuilder {
    config: TableClassificationConfig,
    ort_config: Option<OrtSessionConfig>,
    input_shape: (u32, u32),
}

impl TableClassificationPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: TableClassificationConfig::default(),
            ort_config: None,
            input_shape: TableClassificationPredictor::DEFAULT_INPUT_SHAPE,
        }
    }

    pub fn with_config(mut self, config: TableClassificationConfig) -> Self {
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
    ) -> OcrResult<TableClassificationPredictor> {
        self.config.validate()?;
        let labels = ["wired_table", "wireless_table"]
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
            "table classification",
        )?;
        Ok(TableClassificationPredictor { classifier })
    }
}

impl Default for TableClassificationPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
