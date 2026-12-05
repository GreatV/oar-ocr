//! # OAR OCR Core
//!
//! Shared pure-Rust foundation for `oar-ocr` and `oar-ocr-vl`: error types,
//! document structure and DocLang models, geometric primitives, image loading,
//! and optional model/snapshot downloads.

pub mod core;
pub mod domain;
pub mod processors;
pub mod utils;

/// Prelude module for convenient imports.
pub mod prelude {
    // Error Handling
    pub use crate::core::{OCRError, OcrResult};

    // Domain types
    pub use crate::domain::TextRegion;
    pub use crate::domain::structure::{
        FormulaResult, LayoutElement, LayoutElementType, RegionBlock, StructureResult, TableCell,
        TableResult, TableType,
    };

    // Geometry types
    pub use crate::processors::{BoundingBox, MinAreaRect, Point};

    // Image Utilities
    pub use crate::utils::{load_image, load_image_from_memory, load_images};
}
