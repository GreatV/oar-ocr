//! Document Rectification Predictor
//!
//! Corrects geometric distortions in document images using UVDoc.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::rectification::uvdoc::{UVDocModel, UVDocModelBuilder, UVDocPreprocessConfig};

/// Configuration for document rectification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentRectificationConfig {
    /// Expected input shape `[channels, height, width]` (`[3, 0, 0]` preserves input size).
    pub rec_image_shape: [usize; 3],
}

impl Default for DocumentRectificationConfig {
    fn default() -> Self {
        Self {
            rec_image_shape: [3, 0, 0],
        }
    }
}

impl DocumentRectificationConfig {
    pub fn validate(&self) -> OcrResult<()> {
        if self.rec_image_shape[0] == 0 {
            return Err(OCRError::ConfigError {
                message: "rec_image_shape channels must be greater than 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Document rectification prediction result.
#[derive(Debug, Clone)]
pub struct DocumentRectificationResult {
    /// Rectified images
    pub images: Vec<RgbImage>,
}

/// Document rectification predictor.
#[derive(Debug)]
pub struct DocumentRectificationPredictor {
    model: UVDocModel,
}

impl DocumentRectificationPredictor {
    pub fn builder() -> DocumentRectificationPredictorBuilder {
        DocumentRectificationPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        8
    }

    /// Rectify the given document images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<DocumentRectificationResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Rectify borrowed document image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<DocumentRectificationResult> {
        super::ensure_non_empty(images, "document rectification")?;
        let output = self.model.forward_refs(images).map_err(|e| {
            OCRError::adapter_execution_error(
                "DocumentRectificationPredictor",
                format!("model forward (batch_size={})", images.len()),
                e,
            )
        })?;
        Ok(DocumentRectificationResult {
            images: output.images,
        })
    }
}

/// Builder for [`DocumentRectificationPredictor`].
#[derive(Debug, Clone)]
pub struct DocumentRectificationPredictorBuilder {
    config: DocumentRectificationConfig,
    ort_config: Option<OrtSessionConfig>,
}

impl DocumentRectificationPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: DocumentRectificationConfig::default(),
            ort_config: None,
        }
    }

    pub fn with_config(mut self, config: DocumentRectificationConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_ort_config(mut self, config: OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    pub fn input_shape(mut self, shape: [usize; 3]) -> Self {
        self.config.rec_image_shape = shape;
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<DocumentRectificationPredictor> {
        self.config.validate()?;
        let model_source = super::resolve_model_source(model_source.into())?;
        let preprocess = UVDocPreprocessConfig {
            rec_image_shape: self.config.rec_image_shape,
        };
        let mut builder = UVDocModelBuilder::new().preprocess_config(preprocess);
        if let Some(ort_cfg) = self.ort_config {
            builder = builder.with_ort_config(ort_cfg);
        }
        let model = builder.build(model_source)?;
        Ok(DocumentRectificationPredictor { model })
    }
}

impl Default for DocumentRectificationPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
