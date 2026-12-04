//! VenusOCR 2.0 (Vision-Language) region recognizer.
//!
//! Native Rust inference for the 1B `flow3rdown/VenusOCR` checkpoint: a SigLIP NaViT vision tower, a 2x2
//! spatial-merge projector and a Qwen3 decoder with multimodal RoPE. Construct with [`VenusOcr::from_dir`].
//! The model reads one cropped region per prompt (see [`VenusOcrTask`]):
//! - text recognition (plain text or Markdown)
//! - formula recognition (LaTeX)
//! - table recognition (OTSL, converted to HTML in document parsing)
//!
//! The checkpoint ships an optional PTPv2 parallel draft under `ptp2/`; [`VenusOcr::from_dir_with_ptp2`] loads it
//! for lossless speculative decoding. Full pages are parsed by pairing the model with PP-DocLayout in a
//! [`LayoutPageParser`](crate::LayoutPageParser), following the VenusOCR SDK: chart and seal regions are kept
//! as images.

mod adapter;
mod config;
mod model;
mod processing;
mod ptp2;

pub use model::VenusOcr;

use crate::error::Error;
use candle_core::Tensor;

pub(crate) const MODEL_NAME: &str = "VenusOCR";

/// Files that region recognition reads from the checkpoint; the PTPv2 draft lives in `ptp2/`.
#[cfg(feature = "auto-download")]
pub(crate) const INFERENCE_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// VenusOCR task with its prompt from the checkpoint's Transformers script and the SDK.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VenusOcrTask {
    /// Text recognition; the model emits plain text or Markdown.
    Text,
    /// Formula recognition; the model emits LaTeX.
    Formula,
    /// Table recognition; the model emits OTSL.
    Table,
}

impl VenusOcrTask {
    /// The prompt following the image.
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Text => "Text Recognition:",
            Self::Formula => "Formula Recognition:",
            Self::Table => "Table Recognition:",
        }
    }
}

/// Greedy token of each row of `(rows, vocab)` logits, the first maximum like `torch.argmax`.
pub(crate) fn greedy_rows(logits: &Tensor) -> Result<Vec<u32>, Error> {
    crate::runtime::sampling::select_greedy_rows(logits, MODEL_NAME)
}
