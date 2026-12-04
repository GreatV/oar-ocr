//! # OAR OCR Core
//!
//! Core types, models, processors, and concrete predictors for the OAR OCR library.

pub mod core;
pub mod domain;
pub mod models;
pub mod predictors;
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
    pub use crate::utils::{BBoxCrop, load_image, load_images};

    // Predictors (high-level API)
    pub use crate::predictors::*;
}
