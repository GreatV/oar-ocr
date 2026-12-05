//! Shared pure-Rust image loading and masking utilities.

pub mod image;

// Re-export image processing functions
pub use image::{
    OCRResizePadConfig, PaddingStrategy, dynamic_to_rgb, load_image, load_image_from_memory,
    load_images, mask_region, mask_regions, ocr_resize_and_pad, open_image_any_format,
};
