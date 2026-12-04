//! Utility functions for the OCR pipeline.
//!
//! This module provides various utility functions used throughout the OCR pipeline,
//! including image processing helpers, tensor conversion functions, cropping helpers,
//! classification utilities, and logging setup.

pub mod bbox_crop;
pub mod dict;
pub mod image;
pub mod tensor;
pub mod topk;
pub mod transform;
pub mod validation;

// Re-export image processing functions
pub use image::{
    OCRResizePadConfig, PaddingStrategy, dynamic_to_rgb, load_image, load_images, mask_region,
    mask_regions, ocr_resize_and_pad,
};

// Re-export transform utility functions
pub use transform::get_rotate_crop_image;

// Re-export shared processors-style utilities
pub use bbox_crop::BBoxCrop;
pub use topk::{Topk, TopkResult};

// Re-export validation utilities
pub use validation::{
    ScoreValidator, validate_length_match, validate_max_value, validate_positive_dimensions,
};

// Re-export dictionary utilities
pub use dict::{read_character_dict, read_dict_content, require_path};
