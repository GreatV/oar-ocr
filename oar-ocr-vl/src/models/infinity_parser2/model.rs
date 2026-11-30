use super::{DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, MODEL_NAME};
use crate::backbones::qwen3_5::vlm::Qwen35Vlm;
use crate::backbones::qwen3_5::vlm_processing::Qwen35VlPipeline;
use crate::runtime::image::{pil_bicubic_resize, smart_resize};
use crate::{BatchResult, Error, RuntimeConfig};
use candle_core::Device;
use image::RgbImage;
use std::borrow::Cow;
use std::path::Path;
use tokenizers::Tokenizer;

// The official prompts (infinity_parser2/prompts.py), verbatim.
const PROMPT_DOC2JSON: &str = "
- Extract layout information from the provided PDF image.
- For each layout element, output its bbox, category, and the text content within the bbox.
- Bbox format: [x1, y1, x2, y2].
- Allowed layout categories: ['header', 'title', 'text', 'figure', 'table', 'formula', 'figure_caption', 'table_caption', 'formula_caption', 'figure_footnote', 'table_footnote', 'page_footnote', 'footer'].
- Text extraction and formatting:
  1) For 'figure', the text field must be an empty string.
  2) For 'formula', format text as LaTeX.
  3) For 'table', format text as HTML.
  4) For all other categories (e.g., text, title), format text as Markdown.
- The output text must be exactly the original text from the image, with no translation or rewriting.
- Sort all layout elements in human reading order.
- Final output must be a single JSON object.
";

const PROMPT_DOC2MD: &str = "
You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:

1. Text Processing:
- Accurately recognize all text content in the PDF image without guessing or inferring.
- Convert the recognized text into Markdown format.
- Maintain the original document structure, including headings, paragraphs, lists, etc.

2. Mathematical Formula Processing:
- Convert all mathematical formulas to LaTeX format.
- Enclose inline formulas with $ $. For example: This is an inline formula $E = mc^2$
- Enclose block formulas with $$ $$. For example: $$\\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$

3. Table Processing:
- Convert tables to HTML format.

4. Figure Handling:
- Ignore figures content in the PDF image. Do not attempt to describe or convert images.

5. Output Format:
- Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.
- For complex layouts, try to maintain the original document's structure and format as closely as possible.

Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments.
";

/// The two prompts of the official `infinity_parser2` package.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InfinityParser2Task {
    /// The `doc2json` prompt: layout elements in reading order as a JSON array of
    /// `{"bbox": [x1, y1, x2, y2], "category", "text"}` records, boxes normalized to 0–1000.
    #[default]
    Doc2Json,
    /// The `doc2md` prompt: the page as Markdown, with HTML tables and LaTeX formulas.
    Doc2Md,
}

impl InfinityParser2Task {
    /// The official prompt text, as the package sends it.
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Doc2Json => PROMPT_DOC2JSON,
            Self::Doc2Md => PROMPT_DOC2MD,
        }
    }
}

/// Infinity-Parser2-Flash end-to-end document parsing. Decoding is greedy, as in the official
/// package.
pub struct InfinityParser2 {
    engine: Qwen35Vlm,
}

impl InfinityParser2 {
    /// Load an Infinity-Parser2-Flash Hugging Face model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, RuntimeConfig::new(device))
    }

    /// Load an Infinity-Parser2-Flash model directory with an explicit device and compute dtype
    /// policy.
    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        // The package resizes the page itself and calls the fast processor with `do_resize=False`.
        let engine = Qwen35Vlm::load(model_dir, runtime, MODEL_NAME, Qwen35VlPipeline::Prescaled)?;
        Ok(Self { engine })
    }

    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.engine.set_cuda_graphs(enabled);
        self
    }

    /// Generate token ids for each page, resized within the default pixel bounds.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        task: InfinityParser2Task,
        max_new_tokens: usize,
    ) -> BatchResult<Vec<u32>> {
        Ok(images
            .iter()
            .map(|image| {
                self.generate_one(
                    image,
                    task,
                    max_new_tokens,
                    DEFAULT_MIN_PIXELS,
                    DEFAULT_MAX_PIXELS,
                )
            })
            .collect())
    }

    /// Generate each page's raw model text; [`PageParser`](crate::PageParser) adds the official
    /// post-processing.
    pub fn generate(
        &self,
        images: &[RgbImage],
        task: InfinityParser2Task,
        max_new_tokens: usize,
    ) -> BatchResult<String> {
        Ok(self
            .generate_tokens(images, task, max_new_tokens)?
            .into_iter()
            .map(|tokens| tokens.and_then(|tokens| self.decode_tokens(&tokens)))
            .collect())
    }

    pub(crate) fn generate_one(
        &self,
        image: &RgbImage,
        task: InfinityParser2Task,
        max_new_tokens: usize,
        min_pixels: u32,
        max_pixels: u32,
    ) -> Result<Vec<u32>, Error> {
        let processor = &self.engine.processor_config().image_processor;
        let factor = u32::try_from(processor.patch_size * processor.merge_size)
            .map_err(|_| Error::config(format!("{MODEL_NAME} patch/merge factor overflow")))?;
        let page = resize_page(image, factor, min_pixels, max_pixels)?;
        // The chat template trims the user turn, so the prompt loses its trailing newline.
        self.engine
            .generate_request(&page, None, task.prompt().trim_end(), max_new_tokens, None)
    }

    /// Decode token ids to text, skipping special tokens and applying no post-processing.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer().decode(tokens, true).map_err(|e| {
            Error::invalid_input(format!("{MODEL_NAME}: tokenizer decode failed: {e}"))
        })
    }

    /// The checkpoint tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        self.engine.tokenizer()
    }
}

/// Resize a page the way `qwen_vl_utils.fetch_image` does: `smart_resize` to multiples of
/// `factor` within the pixel bounds, then Pillow's default (bicubic) resampling.
fn resize_page(
    image: &RgbImage,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<Cow<'_, RgbImage>, Error> {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::invalid_input(format!(
            "{MODEL_NAME} input image must be non-empty, got {width}x{height}"
        )));
    }
    // A zero floor lets a thin strip round to a zero side, and a zero cap divides by zero.
    if min_pixels == 0 || min_pixels > max_pixels {
        return Err(Error::invalid_input(format!(
            "{MODEL_NAME} needs 0 < min_pixels <= max_pixels, got {min_pixels} and {max_pixels}"
        )));
    }
    let (resized_height, resized_width) =
        smart_resize(height, width, factor, min_pixels, max_pixels)?;
    if (resized_width, resized_height) == (width, height) {
        return Ok(Cow::Borrowed(image));
    }
    Ok(Cow::Owned(pil_bicubic_resize(
        image,
        resized_width,
        resized_height,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_resize_like_qwen_vl_utils() {
        let size = |w, h, max| {
            resize_page(&RgbImage::new(w, h), 32, DEFAULT_MIN_PIXELS, max)
                .unwrap()
                .dimensions()
        };
        // Round to the nearest multiple of 32 (ties to even), floor under the area cap, ceil
        // over the area floor.
        assert_eq!(size(1700, 2200, DEFAULT_MAX_PIXELS), (1696, 2208));
        assert_eq!(size(1648, 2192, DEFAULT_MAX_PIXELS), (1664, 2176));
        assert_eq!(size(1700, 2200, 1_000_000), (864, 1120));
        assert_eq!(size(10, 10, DEFAULT_MAX_PIXELS), (64, 64));
        let strip = RgbImage::new(400, 10);
        assert!(resize_page(&strip, 32, 0, DEFAULT_MAX_PIXELS).is_err());
        assert!(resize_page(&strip, 32, 0, 0).is_err());
    }
}
