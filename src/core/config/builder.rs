//! Model inference configuration types and utilities.

use super::onnx::OrtSessionConfig;
use serde::{Deserialize, Serialize};

/// Configuration for model inference and ONNX Runtime session setup.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelInferenceConfig {
    /// The name of the model (optional), used for logs, error context, and
    /// model-specific runtime hooks.
    pub model_name: Option<String>,
    /// ONNX Runtime session configuration for this model (optional).
    #[serde(default)]
    pub ort_session: Option<OrtSessionConfig>,
}

impl ModelInferenceConfig {
    /// Creates a new config with all fields unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the model name.
    pub fn model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = Some(model_name.into());
        self
    }

    /// Sets the ONNX Runtime session configuration.
    pub fn ort_session(mut self, cfg: OrtSessionConfig) -> Self {
        self.ort_session = Some(cfg);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_common_builder_config_builder_pattern() {
        let ort_cfg = OrtSessionConfig::default();
        let config = ModelInferenceConfig::new()
            .model_name("test_model")
            .ort_session(ort_cfg);

        assert_eq!(config.model_name.as_deref(), Some("test_model"));
        assert!(config.ort_session.is_some());
    }
}
