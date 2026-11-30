//! Chandra OCR 2 page OCR to HTML layout blocks and Markdown.
//!
//! [`ChandraOcr2`] runs `datalab-to/chandra-ocr-2`, a `Qwen3_5ForConditionalGeneration` checkpoint,
//! on the shared Qwen3.5 engine. With the default `ocr_layout` prompt ([`ChandraOcr2Task`]) it
//! writes the page as HTML layout blocks: one `<div>` per block, with a `data-label` and a
//! `data-bbox` box normalized to 0–1000, holding paragraphs, tables, `<math>` formulas, image
//! descriptions, chart data and form checkboxes.
//!
//! Page parsing follows the official `chandra` package's Transformers backend: small pages are
//! enlarged and fitted to a 28-pixel grid with Lanczos, the Transformers processor resizes them to
//! the 32-pixel grid with torchvision's bicubic filter, decoding is greedy, and ports of the
//! package's `chandra/output.py` and of the `markdownify` converter it uses turn the HTML into
//! blocks and Markdown ([`parse_output`]).
//!
//! The weights are under a modified OpenRAIL-M license, shipped as the checkpoint's `LICENSE`:
//! free for research, personal use, and organizations under $2M in revenue or funding; never for
//! competitors of Datalab; and its use restrictions, share-alike and attribution terms also apply
//! to the output. Broader licenses are offered at <https://www.datalab.to/pricing>.

mod html;
mod markdown;
mod model;
mod output;
mod parser;

pub use model::{ChandraOcr2, ChandraOcr2Task};
pub use output::parse_output;
pub use parser::ChandraOcr2ParseOptions;

const MODEL_NAME: &str = "Chandra OCR 2";

/// The Hugging Face repository ID.
pub const REPO_ID: &str = "datalab-to/chandra-ocr-2";

/// Default generation budget per page, the official package's `MAX_OUTPUT_TOKENS`.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 12_384;

/// Pages whose short side is under this are enlarged to it by default, as the package does for
/// image files (`MIN_IMAGE_DIM`).
pub const DEFAULT_MIN_IMAGE_DIM: u32 = 1_536;

/// The checkpoint files that inference reads, with the weights license.
#[cfg(feature = "auto-download")]
pub(crate) const INFERENCE_FILES: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "model.safetensors",
    "LICENSE",
];
