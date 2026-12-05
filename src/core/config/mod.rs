//! Configuration management for the ONNX OCR pipeline.

pub mod builder;
pub use oar_ocr_core::core::config::errors;
pub mod onnx;

pub use crate::processors::types::ColorOrder;
pub use builder::ModelInferenceConfig;
pub use errors::ConfigError;
pub use onnx::*;
