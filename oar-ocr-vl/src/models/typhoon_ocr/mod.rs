//! Typhoon OCR V2 (0.8B and 2B) Thai and English document parsing.
//!
//! [`TyphoonOcr2`] runs `typhoon-ai/typhoon-ocr2-0.8b` (a fine-tune of OvisOCR2) or
//! `typhoon-ai/typhoon-ocr2-2b` (a fine-tune of Infinity-Parser2-Flash). Both are
//! `Qwen3_5ForConditionalGeneration` checkpoints and run on the shared Qwen3.5 engine. Full-page
//! parsing lists the page's layout elements in reading order as JSON records with a category, a
//! 0–1000 box and the text; the 2B model also extracts key information as JSON and answers questions
//! about a page ([`TyphoonOcr2Task`]).
//!
//! Page parsing follows the official `typhoon-ocr2` package and the model card's Transformers
//! recipe: pages whose long side is under 1,600 pixels are enlarged with Lanczos, the Transformers
//! processor resizes them with torchvision's bicubic filter to 32-pixel multiples within 2,048 to
//! 16,777,216 pixels, decoding is greedy, and the package's `output.py` turns the answer into blocks
//! and Markdown ([`parse_output`]).
//!
//! The weights are Apache-2.0 and also subject to the OpenTyphoon Terms and Conditions
//! (<https://opentyphoon.ai/tac>), which among other things forbid using the output to train or
//! fine-tune models.

mod model;
mod output;
mod parser;

pub use model::{TyphoonOcr2, TyphoonOcr2Task};
pub use output::parse_output;
pub use parser::TyphoonOcr2ParseOptions;

const MODEL_NAME: &str = "Typhoon OCR V2";

/// Default generation budget per page, the official package's `max_tokens`.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 16_384;

/// Pages whose long side is shorter than this are enlarged to it by default.
pub const DEFAULT_UPSCALE_MIN_LONG: u32 = 1_600;

/// Default lower bound on the resized page area, in pixels.
pub const DEFAULT_MIN_PIXELS: u32 = 2_048;

/// Default upper bound on the resized page area, in pixels (the model card's `max_pixels`).
pub const DEFAULT_MAX_PIXELS: u32 = 16_777_216;

/// The checkpoint files that inference reads.
#[cfg(feature = "auto-download")]
pub(crate) const INFERENCE_FILES: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "model.safetensors",
];
