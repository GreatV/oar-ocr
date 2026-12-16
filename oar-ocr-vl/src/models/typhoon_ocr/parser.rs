//! Complete-page parser adapter for Typhoon OCR V2.

use super::model::{PageSize, TyphoonOcr2, TyphoonOcr2Task};
use super::output::parse_output;
use super::{
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, DEFAULT_UPSCALE_MIN_LONG,
};
use crate::api::error::Error;
use crate::api::page_parser::PageParser;
use crate::document::page::PageDocument;
use image::RgbImage;

/// Typhoon OCR V2 page parsing options; the defaults are the official package's.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TyphoonOcr2ParseOptions {
    /// Task; full-page parsing by default.
    pub task: TyphoonOcr2Task,
    /// Maximum number of generated tokens per page.
    pub max_new_tokens: usize,
    /// Enlarge pages whose long side is shorter than this many pixels to it (Lanczos); `None` keeps
    /// small pages as they are. The model card calls the enlargement required.
    pub upscale_min_long: Option<u32>,
    /// Lower bound on the resized page area, in pixels; positive and at most `max_pixels`.
    pub min_pixels: u32,
    /// Upper bound on the resized page area, in pixels.
    pub max_pixels: u32,
    /// Keep header, footer and page-footnote text in the Markdown of a parsed page.
    pub keep_header_footer: bool,
}

impl Default for TyphoonOcr2ParseOptions {
    fn default() -> Self {
        Self {
            task: TyphoonOcr2Task::Parse,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            upscale_min_long: Some(DEFAULT_UPSCALE_MIN_LONG),
            min_pixels: DEFAULT_MIN_PIXELS,
            max_pixels: DEFAULT_MAX_PIXELS,
            keep_header_footer: false,
        }
    }
}

impl TyphoonOcr2ParseOptions {
    /// Select the task.
    pub fn with_task(mut self, task: TyphoonOcr2Task) -> Self {
        self.task = task;
        self
    }

    /// Set the generation budget per page.
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// Set the long side small pages are enlarged to, or `None` to keep them as they are.
    pub fn with_upscale_min_long(mut self, upscale_min_long: Option<u32>) -> Self {
        self.upscale_min_long = upscale_min_long;
        self
    }

    /// Set the lower bound on the resized page area; it must be positive and at most `max_pixels`.
    pub fn with_min_pixels(mut self, min_pixels: u32) -> Self {
        self.min_pixels = min_pixels;
        self
    }

    /// Set the upper bound on the resized page area. The model was trained up to 4,194,304 pixels;
    /// the default 16,777,216 reads text more accurately at a higher cost.
    pub fn with_max_pixels(mut self, max_pixels: u32) -> Self {
        self.max_pixels = max_pixels;
        self
    }

    /// Keep header, footer and page-footnote text in the Markdown.
    pub fn with_keep_header_footer(mut self, keep_header_footer: bool) -> Self {
        self.keep_header_footer = keep_header_footer;
        self
    }
}

impl PageParser for TyphoonOcr2 {
    type Options = TyphoonOcr2ParseOptions;

    /// Run one page the way the official package does: enlarge and resize the page, generate, then
    /// [`parse_output`](super::parse_output). `raw_output` keeps the model text.
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let page = PageSize {
            upscale_min_long: options.upscale_min_long,
            min_pixels: options.min_pixels,
            max_pixels: options.max_pixels,
        };
        let tokens = self.generate_one(image, &options.task, options.max_new_tokens, page)?;
        let raw = self.decode_tokens(&tokens)?;
        let mut document = parse_output(&raw, options);
        document.raw_output = Some(raw);
        Ok(document.with_size(image.width(), image.height()))
    }
}
