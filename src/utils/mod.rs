//! Utility functions for the OCR pipeline.
//!
//! Re-exports shared image loading/masking helpers from `oar-ocr-core` and
//! provides ONNX-pipeline cropping, transform, dictionary, and top-k utilities.

pub mod bbox_crop;
pub mod dict;
pub(crate) mod math;
pub mod tensor;
pub mod topk;
pub mod transform;

// Re-export shared pure-Rust image utilities from oar-ocr-core.
pub use oar_ocr_core::utils::image;
pub use oar_ocr_core::utils::{
    OCRResizePadConfig, PaddingStrategy, dynamic_to_rgb, load_image, load_image_from_memory,
    load_images, mask_region, mask_regions, ocr_resize_and_pad, open_image_any_format,
};

// Re-export transform utility functions
pub use transform::get_rotate_crop_image;

// Re-export shared processors-style utilities
pub use bbox_crop::BBoxCrop;
pub use topk::{Topk, TopkResult};

// Re-export dictionary utilities
pub use dict::{read_character_dict, read_dict_content, require_path};
