//! Core infrastructure shared across OCR and VL pipelines: configuration
//! errors, error types, and optional model/snapshot auto-downloads.

pub mod config;
#[cfg(feature = "auto-download")]
pub mod download;
pub mod errors;

pub use config::ConfigError;
pub use errors::{OCRError, OcrResult, OpaqueError, ProcessingStage};
