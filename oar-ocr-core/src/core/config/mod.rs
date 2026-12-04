//! Configuration management for the OCR pipeline.

pub mod builder;
pub mod errors;
pub mod onnx;

pub use crate::processors::types::ColorOrder;
pub use builder::ModelInferenceConfig;
pub use errors::ConfigError;
pub use onnx::*;
