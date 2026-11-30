//! LightOnOCR-3 end-to-end page OCR.
//!
//! [`LightOnOcr3`] loads one of three explicitly named checkpoints ([`LightOnOcr3Variant`]): the 0.8B
//! and 4B use the `Qwen3_5ForConditionalGeneration` architecture and run on the shared Qwen3.5
//! engine, the 1B keeps the LightOnOCR-2 architecture (Pixtral vision encoder, Qwen3 decoder). All
//! three answer in two prompt modes ([`LightOnOcr3Mode`]): transcription (the image alone) writes
//! the page as Markdown, and grounding prefixes every block with `![label](x1,y1,x2,y2)`, a layout
//! label and a box normalized to 0–1000, describing images and turning charts into HTML tables.
//!
//! Page parsing follows the official client: pages are scaled down to the variant's training size,
//! decoding is greedy (the model card samples at temperature 0.2), the output gets the client's
//! escaped-dollar repair ([`fix_escaped_dollars`]), and grounding output is split into blocks with
//! [`parse_grounding`].

mod dollars;
mod grounding;
mod model;
mod parser;
mod pixtral_qwen3;

pub use dollars::fix_escaped_dollars;
pub use grounding::{GroundingBlock, grounding_markdown, parse_grounding};
pub use model::{LightOnOcr3, LightOnOcr3Mode, LightOnOcr3Variant, fit_page};
pub use parser::LightOnOcr3ParseOptions;

const MODEL_NAME: &str = "LightOnOCR-3";

/// Default generation budget per page, the `max_tokens` of the model card's vLLM example.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 4_096;

/// The files of a Qwen3.5-based checkpoint (0.8B, 4B) that inference reads.
#[cfg(feature = "auto-download")]
pub(crate) const QWEN3_5_INFERENCE_FILES: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "model.safetensors",
];

/// The files of the 1B checkpoint that inference reads.
#[cfg(feature = "auto-download")]
pub(crate) const PIXTRAL_INFERENCE_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "model.safetensors",
];
