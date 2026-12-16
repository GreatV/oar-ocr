//! Configuration error types.

use thiserror::Error;

/// Errors that can occur when validating configuration parameters.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum ConfigError {
    /// Error indicating that a batch size is invalid (must be greater than 0).
    #[error("batch size must be greater than 0")]
    InvalidBatchSize,

    /// Error indicating that a batch size exceeds the maximum allowed.
    #[error(
        "batch size {actual} exceeds maximum allowed {max}; consider reducing batch size or increasing memory limits"
    )]
    BatchSizeTooLarge { actual: usize, max: usize },

    /// Error indicating that a model path does not exist.
    #[error("model path does not exist: {path}; ensure the model file has been downloaded")]
    ModelPathNotFound { path: std::path::PathBuf },

    /// Error indicating that a model path is not a file.
    #[error("model path '{path}' is not a file; expected a .onnx model file")]
    ModelPathNotFile { path: std::path::PathBuf },

    /// Error indicating that a configuration is invalid.
    #[error("invalid configuration: {message}")]
    InvalidConfig { message: String },
}
