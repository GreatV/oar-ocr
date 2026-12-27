//! The OCR pipeline module.
//!
//! This module provides high-level builder APIs for constructing OCR and document
//! structure analysis pipelines. The builders simplify the process of configuring
//! text detection, recognition, and optional preprocessing components.
//!
//! # Main APIs
//!
//! - [`OAROCRBuilder`] - For text detection and recognition
//! - [`OARStructureBuilder`] - For document structure analysis (layout, tables, formulas)

pub(crate) mod builder_utils;
mod components;
pub use components::{LineDetection, TextLineDetector, TextLineRecognizer};
pub mod ocr;
pub(crate) mod preprocess;
pub mod processors;
mod reading;
pub mod result;
pub mod stitching;
pub mod structure;
pub(crate) mod table_analyzer;
mod text_layout;

pub use ocr::*;
pub use processors::{EdgeProcessor, TextCroppingProcessor};
pub use reading::text_column_rows;
pub use result::*;
pub use stitching::*;
pub use structure::*;
