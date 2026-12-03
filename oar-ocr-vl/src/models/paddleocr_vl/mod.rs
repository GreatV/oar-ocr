//! PaddleOCR-VL (Vision-Language) model.
//!
//! Native Rust inference for the 0.9B PaddleOCR-VL, PaddleOCR-VL-1.5,
//! PaddleOCR-VL-1.6, and PaddleOCR-VL-1.8 checkpoints. All four use
//! [`PaddleOcrVl::from_dir`]; 1.8 keeps the 1.5/1.6 architecture with new
//! weights, and its page pipeline pairs it with
//! [`PpDocLayoutV4`](crate::PpDocLayoutV4).
//! Supported tasks include:
//! - OCR (text recognition)
//! - Table recognition (outputs HTML)
//! - Formula recognition (outputs LaTeX)
//! - Chart recognition
//! - Text spotting (1.5, 1.6 and 1.8)
//! - Seal recognition (1.5, 1.6 and 1.8)

mod adapter;
mod config;
mod ernie;
mod model;
mod processing;
mod spotting;

pub use config::{
    PaddleOcrVlConfig, PaddleOcrVlImageProcessorConfig, PaddleOcrVlRopeScaling,
    PaddleOcrVlVisionConfig,
};
pub use model::{GenerationTrace, PaddleOcrVl, PaddleOcrVlTask};
pub use processing::{
    PaddleOcrVlImageInputs, postprocess_table_output, preprocess_images, smart_resize,
    strip_math_wrappers,
};
pub use spotting::{PaddleOcrVlSpottingOutput, postprocess_spotting_output};
