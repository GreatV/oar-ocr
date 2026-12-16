//! Granite Docling v2 page parsing, including native DocLang output and chained greedy MTP.
mod config;
#[cfg(feature = "cuda")]
mod graph;
mod model;
mod mtp;
mod output;
mod processing;
mod text;
mod vision;

pub use crate::runtime::trace::GenerationTrace;
use crate::{Error, PageDocument, PageParser, ParseDiagnostic};
use image::RgbImage;
pub use model::GraniteDocling;
pub use output::parse_output;

/// Model-card task prompts. Custom combinations use a comma and space between task tags.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum GraniteDoclingTask {
    #[default]
    DocLang,
    Detailed,
    Table,
    Formula,
    Ocr,
    OcrLayout,
    Custom(String),
}
impl GraniteDoclingTask {
    pub fn prompt(&self) -> &str {
        match self {
            Self::DocLang => "<doclang>",
            Self::Detailed => "<doclang> [<detailed>]",
            Self::Table => "<doclang> [<table>]",
            Self::Formula => "<doclang> [<formula>]",
            Self::Ocr => "<doclang> [<ocr>]",
            Self::OcrLayout => "<doclang> [<ocr>, <layout>]",
            Self::Custom(s) => s,
        }
    }
}

/// Checkpoint and decoder acceleration options.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct GraniteDoclingLoadOptions {
    pub mtp: bool,
    pub cuda_graphs: bool,
}
impl Default for GraniteDoclingLoadOptions {
    fn default() -> Self {
        Self {
            mtp: true,
            cuda_graphs: true,
        }
    }
}
impl GraniteDoclingLoadOptions {
    /// Use the checkpoint's MTP heads when present.
    pub fn with_mtp(mut self, enabled: bool) -> Self {
        self.mtp = enabled;
        self
    }
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.cuda_graphs = enabled;
        self
    }
}

/// Prompt, generation budget and Markdown rendering options.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct GraniteDoclingParseOptions {
    pub task: GraniteDoclingTask,
    pub max_new_tokens: usize,
    pub include_headers_footers: bool,
}
impl Default for GraniteDoclingParseOptions {
    fn default() -> Self {
        Self {
            task: Default::default(),
            max_new_tokens: 16_384,
            include_headers_footers: false,
        }
    }
}
impl GraniteDoclingParseOptions {
    pub fn with_task(mut self, task: GraniteDoclingTask) -> Self {
        self.task = task;
        self
    }
    pub fn with_max_new_tokens(mut self, tokens: usize) -> Self {
        self.max_new_tokens = tokens;
        self
    }
    pub fn with_include_headers_footers(mut self, enabled: bool) -> Self {
        self.include_headers_footers = enabled;
        self
    }
}
impl PageParser for GraniteDocling {
    type Options = GraniteDoclingParseOptions;
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let generated = self.run(image, &options.task, options.max_new_tokens, false)?;
        let mut page = parse_output(
            &self.decode_tokens(&generated.tokens)?,
            options.include_headers_footers,
        );
        if !self.finished(&generated.tokens) {
            page.diagnostics.push(ParseDiagnostic {
                block_index: None,
                stage: "generation".into(),
                message: format!(
                    "Generation reached the {} token budget before EOS",
                    options.max_new_tokens
                ),
            });
        }
        Ok(page.with_size(image.width(), image.height()))
    }
}
