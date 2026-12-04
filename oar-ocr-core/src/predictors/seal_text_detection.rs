//! Seal Text Detection Predictor
//!
//! Detects curved seal/stamp text with polygon bounding boxes using DB.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use super::text_detection::Detection;
use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::detection::db::{
    DBModel, DBModelBuilder, DBPostprocessConfig, DBPreprocessConfig,
};
use crate::processors::{BoxType, LimitType, ScoreMode};

/// Configuration for seal text detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealTextDetectionConfig {
    /// Pixel probability threshold (default: 0.2)
    pub score_threshold: f32,
    /// Box confidence threshold (default: 0.6)
    pub box_threshold: f32,
    /// Polygon unclip ratio (default: 0.5)
    pub unclip_ratio: f32,
    /// Maximum number of candidates per image (default: 1000)
    pub max_candidates: usize,
}

impl Default for SealTextDetectionConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.2,
            box_threshold: 0.6,
            unclip_ratio: 0.5,
            max_candidates: 1000,
        }
    }
}

impl SealTextDetectionConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_unit_range("box_threshold", self.box_threshold)?;
        if self.unclip_ratio < 0.0 {
            return Err(OCRError::ConfigError {
                message: "unclip_ratio must be at least 0.0".to_string(),
            });
        }
        super::validate_min_usize("max_candidates", self.max_candidates, 1)
    }
}

/// Seal text detection prediction result.
#[derive(Debug, Clone)]
pub struct SealTextDetectionResult {
    /// Detected seal text regions for each input image
    pub detections: Vec<Vec<Detection>>,
}

/// Seal text detection predictor.
#[derive(Debug)]
pub struct SealTextDetectionPredictor {
    model: DBModel,
    config: SealTextDetectionConfig,
}

impl SealTextDetectionPredictor {
    pub fn builder() -> SealTextDetectionPredictorBuilder {
        SealTextDetectionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        8
    }

    /// Predict seal text regions in the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<SealTextDetectionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict seal text regions for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<SealTextDetectionResult> {
        super::ensure_non_empty(images, "seal text detection")?;
        let output = self
            .model
            .forward_refs(
                images,
                self.config.score_threshold,
                self.config.box_threshold,
                self.config.unclip_ratio,
            )
            .map_err(|e| {
                OCRError::adapter_execution_error(
                    "SealTextDetectionPredictor",
                    format!(
                        "failed to detect seal text (score_threshold={}, box_threshold={}, unclip_ratio={})",
                        self.config.score_threshold,
                        self.config.box_threshold,
                        self.config.unclip_ratio
                    ),
                    e,
                )
            })?;

        let detections = output
            .boxes
            .into_iter()
            .zip(output.scores)
            .map(|(boxes, scores)| {
                boxes
                    .into_iter()
                    .zip(scores)
                    .map(|(bbox, score)| Detection::new(bbox, score))
                    .collect()
            })
            .collect();
        Ok(SealTextDetectionResult { detections })
    }
}

/// Builder for [`SealTextDetectionPredictor`].
#[derive(Debug, Clone)]
pub struct SealTextDetectionPredictorBuilder {
    config: SealTextDetectionConfig,
    ort_config: Option<OrtSessionConfig>,
}

impl SealTextDetectionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: SealTextDetectionConfig::default(),
            ort_config: None,
        }
    }

    pub fn with_config(mut self, config: SealTextDetectionConfig) -> Self {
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

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<SealTextDetectionPredictor> {
        self.config.validate()?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let preprocess_config = DBPreprocessConfig {
            limit_side_len: Some(736),
            limit_type: Some(LimitType::Min),
            max_side_limit: Some(4000),
            ..Default::default()
        };
        let postprocess_config = DBPostprocessConfig {
            score_threshold: self.config.score_threshold,
            box_threshold: self.config.box_threshold,
            unclip_ratio: self.config.unclip_ratio,
            max_candidates: self.config.max_candidates,
            use_dilation: false,
            score_mode: ScoreMode::Fast,
            box_type: BoxType::Poly,
        };

        let mut model_builder = DBModelBuilder::new()
            .preprocess_config(preprocess_config)
            .postprocess_config(postprocess_config);
        if let Some(ort_cfg) = self.ort_config {
            model_builder = model_builder.with_ort_config(ort_cfg);
        }
        let model = model_builder.build(model_source)?;

        Ok(SealTextDetectionPredictor {
            model,
            config: self.config,
        })
    }
}

impl Default for SealTextDetectionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
