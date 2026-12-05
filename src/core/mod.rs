//! Core infrastructure of the ONNX OCR pipeline: configuration, constants,
//! errors, ONNX Runtime inference, and validation helpers.

pub mod config;
pub mod constants;
#[cfg(feature = "auto-download")]
pub use oar_ocr_core::core::download;
pub use oar_ocr_core::core::errors;
pub mod inference;
pub mod validation;

pub use config::{ConfigError, ModelInferenceConfig};
pub use constants::*;
pub use errors::{OCRError, OcrResult, OpaqueError, ProcessingStage};
pub use inference::{
    ModelSource, OrtGlobalThreadPoolOptions, OrtInfer, TensorInput, TensorOutput, load_session,
    verify_execution_provider,
};

pub use validation::{
    validate_batch_size, validate_division, validate_finite, validate_image_dimensions,
    validate_index_bounds, validate_non_empty, validate_non_negative,
    validate_normalization_params, validate_positive, validate_range, validate_same_length,
    validate_tensor_shape,
};
