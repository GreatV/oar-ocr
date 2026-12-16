//! Complete-page parser adapter for LightOnOCR-3.

use super::grounding::grounding_page;
use super::model::{LightOnOcr3, LightOnOcr3Mode, fit_page};
use super::{DEFAULT_MAX_NEW_TOKENS, fix_escaped_dollars};
use crate::api::error::Error;
use crate::api::page_parser::PageParser;
use crate::document::page::PageDocument;
use image::RgbImage;

/// LightOnOCR-3 page parsing options.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LightOnOcr3ParseOptions {
    /// Prompt mode; transcription by default, as in the official client.
    pub mode: LightOnOcr3Mode,
    /// Maximum number of generated tokens per page.
    pub max_new_tokens: usize,
    /// Longest page edge in pixels before the page reaches the model; `None` uses the variant's
    /// training size ([`LightOnOcr3Variant::longest_edge`](super::LightOnOcr3Variant::longest_edge)).
    pub longest_edge: Option<u32>,
}

impl Default for LightOnOcr3ParseOptions {
    fn default() -> Self {
        Self {
            mode: LightOnOcr3Mode::Transcription,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            longest_edge: None,
        }
    }
}

impl LightOnOcr3ParseOptions {
    /// Select the prompt mode.
    pub fn with_mode(mut self, mode: LightOnOcr3Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the generation budget per page.
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// Scale pages down to this longest edge instead of the variant's training size.
    pub fn with_longest_edge(mut self, longest_edge: u32) -> Self {
        self.longest_edge = Some(longest_edge);
        self
    }
}

impl PageParser for LightOnOcr3 {
    type Options = LightOnOcr3ParseOptions;

    /// Parse one page the way the official client does: fit the page, generate, repair escaped
    /// dollars. Transcription yields Markdown only; grounding also yields one block per marker,
    /// with its label and its box normalized to `[0, 1]`. `raw_output` keeps the model text before
    /// the dollar repair.
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let longest_edge = options
            .longest_edge
            .unwrap_or_else(|| self.variant().longest_edge());
        let page = fit_page(image, longest_edge)?;
        let tokens = self.generate_one(&page, options.mode, options.max_new_tokens)?;
        let raw = self.decode_tokens(&tokens)?;
        let text = fix_escaped_dollars(&raw);
        let mut document = match options.mode {
            LightOnOcr3Mode::Grounding => grounding_page(&text),
            LightOnOcr3Mode::Transcription => PageDocument {
                markdown: Some(text.trim().to_string()),
                ..PageDocument::default()
            },
        };
        document.raw_output = Some(raw);
        Ok(document.with_size(image.width(), image.height()))
    }
}
