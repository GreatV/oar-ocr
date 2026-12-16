//! Complete-page parser adapter for Chandra OCR 2.

use super::model::{ChandraOcr2, ChandraOcr2Task};
use super::output::parse_output;
use super::{DEFAULT_MAX_NEW_TOKENS, DEFAULT_MIN_IMAGE_DIM};
use crate::api::error::Error;
use crate::api::page_parser::PageParser;
use crate::document::page::PageDocument;
use image::RgbImage;

/// Chandra OCR 2 page parsing options; the defaults are the official package's.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChandraOcr2ParseOptions {
    /// Prompt; layout blocks by default.
    pub task: ChandraOcr2Task,
    /// Maximum number of generated tokens per page.
    pub max_new_tokens: usize,
    /// Enlarge pages whose short side is under this many pixels to it (Lanczos), as the package
    /// does for image files; `None` keeps them, as the package does for PDF pages, which it renders
    /// at 192 DPI and at least 1,024 pixels on the short side.
    pub min_image_dim: Option<u32>,
    /// Keep page headers and footers in the Markdown.
    pub include_headers_footers: bool,
    /// Keep image and figure blocks in the Markdown, as references to their crops.
    pub include_images: bool,
}

impl Default for ChandraOcr2ParseOptions {
    fn default() -> Self {
        Self {
            task: ChandraOcr2Task::OcrLayout,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            min_image_dim: Some(DEFAULT_MIN_IMAGE_DIM),
            include_headers_footers: false,
            include_images: true,
        }
    }
}

impl ChandraOcr2ParseOptions {
    /// Select the prompt.
    pub fn with_task(mut self, task: ChandraOcr2Task) -> Self {
        self.task = task;
        self
    }

    /// Set the generation budget per page.
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// Set the short side small pages are enlarged to, or `None` to keep them as they are.
    pub fn with_min_image_dim(mut self, min_image_dim: Option<u32>) -> Self {
        self.min_image_dim = min_image_dim;
        self
    }

    /// Keep page headers and footers in the Markdown.
    pub fn with_include_headers_footers(mut self, include_headers_footers: bool) -> Self {
        self.include_headers_footers = include_headers_footers;
        self
    }

    /// Keep image and figure blocks in the Markdown.
    pub fn with_include_images(mut self, include_images: bool) -> Self {
        self.include_images = include_images;
        self
    }
}

impl PageParser for ChandraOcr2 {
    type Options = ChandraOcr2ParseOptions;

    /// Parse one page the way the official package does: size the page, generate, then
    /// [`parse_output`](super::parse_output). `raw_output` keeps the model HTML.
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let tokens = self.generate_one(
            image,
            options.task,
            options.max_new_tokens,
            options.min_image_dim,
        )?;
        let raw = self.decode_tokens(&tokens)?;
        let mut document = parse_output(&raw, options);
        document.raw_output = Some(raw);
        Ok(document.with_size(image.width(), image.height()))
    }
}
