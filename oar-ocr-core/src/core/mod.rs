//! The core module of the OCR pipeline.
//!
//! This module contains the fundamental components of the OCR pipeline, including:
//! - Configuration management
//! - Constants used throughout the pipeline
//! - Error handling
//! - Inference engine integration
//! - Traits defining interfaces for various components
//!
//! It also provides re-exports of commonly used types and functions for convenience.

pub mod config;
pub mod constants;
#[cfg(feature = "auto-download")]
pub mod download;
pub mod errors;
pub mod inference;
#[macro_use]
pub mod macros;
pub mod traits;
pub mod validation;

pub use config::{ConfigError, ConfigValidator, ConfigValidatorExt, ModelInferenceConfig};
pub use constants::*;
pub use errors::{OCRError, OcrResult, OpaqueError, ProcessingStage};
pub use inference::{
    ModelSource, OrtGlobalThreadPoolOptions, OrtInfer, TensorInput, TensorOutput, load_session,
};
pub use traits::{AdapterBuilder, AdapterInfo, ImageTaskInput, ModelAdapter, Task, TaskType};

pub use validation::{
    validate_batch_size, validate_division, validate_finite, validate_image_dimensions,
    validate_index_bounds, validate_non_empty, validate_non_negative,
    validate_normalization_params, validate_positive, validate_range, validate_same_length,
    validate_tensor_shape,
};
