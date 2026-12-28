//! UniMERNet Model
//!
//! Thin wrapper over the shared formula recognition engine (`formula.rs`).

use super::formula::{
    FormulaModelCore, FormulaModelOutput, FormulaPostprocessConfig, FormulaPreprocessSpec,
    FormulaVariant,
};
use crate::core::OCRError;
use crate::core::config::OrtSessionConfig;
use crate::core::inference::OrtInfer;
use image::RgbImage;
use ndarray::{ArrayBase, Data, Ix2};

/// Preprocessing configuration for UniMERNet model.
#[derive(Debug, Clone)]
pub struct UniMERNetPreprocessConfig {
    /// Target size (width, height).
    pub target_size: (u32, u32),
    /// Threshold for binarizing margins during cropping.
    pub crop_threshold: u8,
    /// Padding alignment for tensor export (UniMERNet uses 32).
    pub padding_multiple: usize,
    /// Channel-wise normalization mean.
    pub normalize_mean: [f32; 3],
    /// Channel-wise normalization std.
    pub normalize_std: [f32; 3],
}

impl Default for UniMERNetPreprocessConfig {
    fn default() -> Self {
        Self {
            target_size: (672, 192),
            crop_threshold: 200,
            padding_multiple: 32,
            normalize_mean: [0.7931, 0.7931, 0.7931],
            normalize_std: [0.1738, 0.1738, 0.1738],
        }
    }
}

impl From<UniMERNetPreprocessConfig> for FormulaPreprocessSpec {
    fn from(cfg: UniMERNetPreprocessConfig) -> Self {
        Self {
            target_size: cfg.target_size,
            crop_threshold: cfg.crop_threshold,
            padding_multiple: cfg.padding_multiple,
            normalize_mean: cfg.normalize_mean,
            normalize_std: cfg.normalize_std,
        }
    }
}

/// Postprocessing configuration for UniMERNet model.
pub type UniMERNetPostprocessConfig = FormulaPostprocessConfig;

/// Output from UniMERNet model.
pub type UniMERNetModelOutput = FormulaModelOutput;

/// UniMERNet formula recognition model.
#[derive(Debug)]
pub struct UniMERNetModel {
    core: FormulaModelCore,
}

impl UniMERNetModel {
    /// Creates a new UniMERNet model.
    pub fn new(
        inference: OrtInfer,
        preprocess_config: UniMERNetPreprocessConfig,
    ) -> Result<Self, OCRError> {
        Ok(Self {
            core: FormulaModelCore::new(
                FormulaVariant::UniMERNet,
                inference,
                preprocess_config.into(),
            ),
        })
    }

    pub(crate) fn into_core(self) -> FormulaModelCore {
        self.core
    }

    /// Preprocesses images for formula recognition.
    pub fn preprocess(&self, images: Vec<RgbImage>) -> Result<ndarray::Array4<f32>, OCRError> {
        self.core.preprocess(&images)
    }

    /// Runs inference on the preprocessed batch tensor.
    pub fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
    ) -> Result<ndarray::Array2<i64>, OCRError> {
        self.core.infer(batch_tensor)
    }

    /// Postprocesses model predictions.
    pub fn postprocess(
        &self,
        token_ids: ndarray::Array2<i64>,
        _config: &UniMERNetPostprocessConfig,
    ) -> Result<UniMERNetModelOutput, OCRError> {
        Ok(UniMERNetModelOutput { token_ids })
    }

    /// Runs the complete forward pass: preprocess -> infer -> postprocess.
    pub fn forward(
        &self,
        images: Vec<RgbImage>,
        config: &UniMERNetPostprocessConfig,
    ) -> Result<UniMERNetModelOutput, OCRError> {
        let batch_tensor = self.preprocess(images)?;
        let token_ids = self.infer(&batch_tensor)?;
        self.postprocess(token_ids, config)
    }

    /// Filters out special and sentinel tokens before tokenizer decoding.
    pub fn filter_tokens<D>(
        token_ids: &ArrayBase<D, Ix2>,
        config: &UniMERNetPostprocessConfig,
    ) -> Vec<Vec<u32>>
    where
        D: Data<Elem = i64>,
    {
        FormulaModelCore::filter_tokens(token_ids, config)
    }
}

/// Builder for UniMERNet model.
#[derive(Debug, Default)]
pub struct UniMERNetModelBuilder {
    preprocess_config: Option<UniMERNetPreprocessConfig>,
    ort_config: Option<OrtSessionConfig>,
}

impl UniMERNetModelBuilder {
    /// Creates a new builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the preprocessing configuration.
    pub fn preprocess_config(mut self, config: UniMERNetPreprocessConfig) -> Self {
        self.preprocess_config = Some(config);
        self
    }

    /// Sets the target size.
    pub fn target_size(mut self, width: u32, height: u32) -> Self {
        let mut config = self.preprocess_config.unwrap_or_default();
        config.target_size = (width, height);
        self.preprocess_config = Some(config);
        self
    }

    /// Sets the padding multiple.
    pub fn padding_multiple(mut self, multiple: usize) -> Self {
        let mut config = self.preprocess_config.unwrap_or_default();
        config.padding_multiple = multiple;
        self.preprocess_config = Some(config);
        self
    }

    /// Sets the ONNX Runtime session configuration.
    pub fn with_ort_config(mut self, config: OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    /// Builds the UniMERNet model.
    pub fn build(
        self,
        model_source: impl Into<crate::core::ModelSource>,
    ) -> Result<UniMERNetModel, OCRError> {
        let core = FormulaModelCore::build(
            FormulaVariant::UniMERNet,
            model_source,
            self.ort_config,
            self.preprocess_config.unwrap_or_default().into(),
        )?;
        Ok(UniMERNetModel { core })
    }
}
