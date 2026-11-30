//! Infinity-Parser2-Flash end-to-end document parsing.
//!
//! [`InfinityParser2`] runs `infly/Infinity-Parser2-Flash`, a `Qwen3_5ForConditionalGeneration`
//! checkpoint, on the shared Qwen3.5 engine. It answers the two prompts of the official
//! `infinity_parser2` package ([`InfinityParser2Task`]):
//! - doc2json, the default, lists the page's layout elements in reading order as a JSON array of
//!   `{"bbox", "category", "text"}` records with boxes normalized to 0–1000;
//! - doc2md writes the page as Markdown directly.
//!
//! Page parsing follows the package's Transformers backend: the page is resized with Pillow bicubic
//! to 32-pixel multiples within 2048 to 16,777,216 pixels (`qwen_vl_utils`), decoding is greedy,
//! and the package's post-processing turns the output into blocks and Markdown. Header, footer and
//! page-footnote blocks stay in the blocks but are left out of the Markdown, and a truncated JSON
//! answer keeps its complete elements.

mod layout;
mod model;
mod parser;

pub use layout::parse_output;
pub use model::{InfinityParser2, InfinityParser2Task};
pub use parser::InfinityParser2ParseOptions;

const MODEL_NAME: &str = "Infinity-Parser2-Flash";

/// The Hugging Face repository ID.
pub const REPO_ID: &str = "infly/Infinity-Parser2-Flash";

/// Default generation budget per page, the official package's `max_new_tokens`.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 32_768;

/// Default lower bound on the resized page area, in pixels (the official package's `min_pixels`).
pub const DEFAULT_MIN_PIXELS: u32 = 2_048;

/// Default upper bound on the resized page area, in pixels (the official package's `max_pixels`).
pub const DEFAULT_MAX_PIXELS: u32 = 16_777_216;

/// The checkpoint files that inference reads.
#[cfg(feature = "auto-download")]
pub(crate) const INFERENCE_FILES: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "model.safetensors",
];
