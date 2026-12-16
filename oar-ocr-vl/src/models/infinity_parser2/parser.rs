//! Complete-page parser adapter for Infinity-Parser2-Flash.

use super::layout::parse_output;
use super::model::{InfinityParser2, InfinityParser2Task};
use super::{DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS};
use crate::api::error::Error;
use crate::api::page_parser::PageParser;
use crate::document::page::PageDocument;
use image::RgbImage;

/// Infinity-Parser2-Flash page parsing options.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct InfinityParser2ParseOptions {
    /// Prompt; doc2json by default, as in the official package.
    pub task: InfinityParser2Task,
    /// Maximum number of generated tokens per page.
    pub max_new_tokens: usize,
    /// Lower bound on the resized page area, in pixels; positive and at most `max_pixels`.
    pub min_pixels: u32,
    /// Upper bound on the resized page area, in pixels.
    pub max_pixels: u32,
}

impl Default for InfinityParser2ParseOptions {
    fn default() -> Self {
        Self {
            task: InfinityParser2Task::Doc2Json,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            min_pixels: DEFAULT_MIN_PIXELS,
            max_pixels: DEFAULT_MAX_PIXELS,
        }
    }
}

impl InfinityParser2ParseOptions {
    /// Select the prompt.
    pub fn with_task(mut self, task: InfinityParser2Task) -> Self {
        self.task = task;
        self
    }

    /// Set the generation budget per page.
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// Set the lower bound on the resized page area; it must be positive and at most `max_pixels`.
    pub fn with_min_pixels(mut self, min_pixels: u32) -> Self {
        self.min_pixels = min_pixels;
        self
    }

    /// Set the upper bound on the resized page area; lower it to trade accuracy for speed on
    /// large scans.
    pub fn with_max_pixels(mut self, max_pixels: u32) -> Self {
        self.max_pixels = max_pixels;
        self
    }
}

impl PageParser for InfinityParser2 {
    type Options = InfinityParser2ParseOptions;

    /// Parse one page the way the official package does: resize, generate, then
    /// [`parse_output`](super::parse_output). `raw_output` keeps the model text.
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let tokens = self.generate_one(
            image,
            options.task,
            options.max_new_tokens,
            options.min_pixels,
            options.max_pixels,
        )?;
        let raw = self.decode_tokens(&tokens)?;
        let mut document = parse_output(options.task, &raw);
        document.raw_output = Some(raw);
        Ok(document.with_size(image.width(), image.height()))
    }
}
