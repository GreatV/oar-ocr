//! # OAR OCR
//!
//! A Rust OCR library that extracts text from document images using ONNX models.
//! Supports text detection, recognition, document orientation, and rectification.
//!
//! ## Features
//!
//! - Complete OCR pipeline from image to text
//! - High-level builder APIs for easy pipeline configuration
//! - Models load from file paths or in-memory bytes (`include_bytes!`)
//! - Batch processing support
//! - ONNX Runtime integration for fast inference
//!
//! ## Components
//!
//! - **Text Detection**: Find text regions in images
//! - **Text Recognition**: Convert text regions to readable text
//! - **Layout Detection**: Identify document structure elements (text blocks, titles, tables, figures)
//! - **Document Orientation**: Detect document rotation (0°, 90°, 180°, 270°)
//! - **Document Rectification**: Fix perspective distortion
//! - **Text Line Classification**: Detect text line orientation
//! - **Seal Text Detection**: Detect text in circular seals
//! - **Formula Recognition**: Recognize mathematical formulas
//!
//! ## Modules
//!
//! * [`core`] - Configuration, error handling, and ONNX Runtime inference
//! * [`domain`] - Text regions, document structure, and DocLang export
//! * [`models`] - Low-level ONNX model implementations
//! * [`oarocr`] - High-level OCR and document structure pipeline builders
//! * [`processors`] - Image processing utilities
//! * [`utils`] - Utility functions for images and tensors
//! * [`predictors`] - Concrete task-specific predictors
//!
//! ## Quick Start
//!
//! ### OCR Pipeline
//!
//! ```rust,no_run
//! use oar_ocr::oarocr::{OAROCRBuilder, OAROCR};
//! use oar_ocr::utils::load_image;
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create OCR pipeline with required components
//! let ocr = OAROCRBuilder::new(
//!     "text_detection.onnx",
//!     "text_recognition.onnx",
//!     "character_dict.txt"
//! )
//! .with_document_image_orientation_classification("doc_orient.onnx")
//! .with_text_line_orientation_classification("line_orient.onnx")
//! .image_batch_size(4)
//! .region_batch_size(32)
//! .build()?;
//!
//! // Process images
//! let image = load_image(Path::new("document.jpg"))?;
//! let results = ocr.predict(&[image])?;
//!
//! for result in results {
//!     for region in result.text_regions {
//!         if let Some(text) = region.text {
//!             println!("Text: {}", text);
//!         }
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! ### Document Structure Analysis
//!
//! ```rust,no_run
//! use oar_ocr::oarocr::{OARStructureBuilder, OARStructure};
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create structure analysis pipeline
//! let structure = OARStructureBuilder::new("layout_detection.onnx")
//!     .with_table_classification("table_classification.onnx")
//!     .with_table_cell_detection("table_cell_detection.onnx", "wired")
//!     .with_table_structure_recognition("table_structure.onnx", "wired")
//!     .table_structure_dict_path("table_structure_dict.txt")
//!     .with_formula_recognition(
//!         "formula_recognition.onnx",
//!         "tokenizer.json",
//!         "pp_formulanet"
//!     )
//!     .build()?;
//!
//! // Analyze document structure
//! let result = structure.predict_path("document.jpg")?;
//!
//! println!("Layout elements: {}", result.layout_elements.len());
//! println!("Tables: {}", result.tables.len());
//! println!("Formulas: {}", result.formulas.len());
//! # Ok(())
//! # }
//! ```

pub mod core;

/// Auto-download of registered model files and repository snapshots.
///
/// Available only when the `auto-download` feature is enabled. See
/// [`oar_ocr_core::core::download`] for details. When the feature is on,
/// the high-level OCR builders accept either a filesystem path or a bare
/// registered file name (e.g. `"pp-ocrv6_tiny_det.onnx"`) for any model
/// path argument.
#[cfg(feature = "auto-download")]
pub mod download {
    pub use oar_ocr_core::core::download::*;
}

pub mod domain {
    pub use oar_ocr_core::domain::*;
}

pub mod models;
pub mod predictors;
pub mod processors;
pub mod utils;

// High-level OCR API
pub mod oarocr;

// Indra OCR, Datalab's ONNX page reader (optional `indra` feature)
#[cfg(feature = "indra")]
pub mod indra;

/// Prelude module for convenient imports.
///
/// Bring the essentials into scope with a single use statement:
///
/// ```rust
/// use oar_ocr::prelude::*;
/// ```
///
/// Included items focus on the most common tasks:
/// - Builder APIs (`OAROCRBuilder`, `OARStructureBuilder`)
/// - Results (`OAROCRResult`, `TextRegion`)
/// - Essential error and result types (`OCRError`, `OcrResult`)
/// - Basic image loading (`load_image`, `load_images`)
///
/// For advanced customization, import directly from the respective modules
/// (e.g., `oar_ocr::models`, `oar_ocr::predictors`, `oar_ocr::core`).
pub mod prelude {
    // High-level builder APIs
    pub use crate::oarocr::{
        LineDetection, OAROCR, OAROCRBuilder, OAROCRPageWithRows, OAROCRResult, OARStructure,
        OARStructureBuilder, PpOcrV6Size, TextLineDetector, TextLineRecognizer, TextRegion,
    };

    // Error Handling
    pub use crate::core::{OCRError, OcrResult};

    // Image Utilities
    pub use crate::utils::{load_image, load_image_from_memory, load_images};

    // Predictors (high-level API)
    pub use crate::predictors::*;
}
