use super::MODEL_NAME;
use crate::backbones::qwen3_5::vlm::Qwen35Vlm;
use crate::backbones::qwen3_5::vlm_processing::Qwen35VlPipeline;
use crate::runtime::image::{pil_lanczos_resize, smart_resize, torch_bicubic_aa_resize};
use crate::{BatchResult, Error, RuntimeConfig};
use candle_core::Device;
use image::RgbImage;
use std::borrow::Cow;
use std::path::Path;
use tokenizers::Tokenizer;

// The prompts of the official typhoon-ocr2 package (src/typhoon_ocr2/prompts.py), verbatim.
const PARSE_PROMPT: &str = "- Extract layout information from the provided PDF image.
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
- Final output must be a single JSON object.";

const EXTRACT_ALL_PROMPT: &str = "Perform open-schema key information extraction (WYSIWYG) on this image: one JSON object, printed labels as keys, values copied exactly, \"\" for blank fields, arrays for repeated rows. Return only JSON.";

const EXTRACT_FIELDS_PROMPT: &str = "Extract the following fields from the image and return one JSON object with exactly these keys. Copy values exactly as they appear; use \"\" for fields that are missing or blank. Return only JSON.\n";

/// The tasks of the official `typhoon-ocr2` package.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TyphoonOcr2Task {
    /// Full-page parsing (the package's `parse`): layout elements in reading order as a JSON list of
    /// `{"bbox": [x1, y1, x2, y2], "category", "text"}` records, boxes on a 0–1000 grid.
    #[default]
    Parse,
    /// Key-information extraction without naming the fields (the package's `extract()`): one JSON
    /// object keyed by the printed labels. Meant for the 2B model.
    ExtractAll,
    /// Key-information extraction of the named fields (the package's `extract(fields)`): one JSON
    /// object with exactly these keys. An empty list extracts everything. Meant for the 2B model.
    ExtractFields(Vec<String>),
    /// A question about the page, answered as plain text (the package's `ask`). Meant for the 2B
    /// model.
    Ask(String),
}

impl TyphoonOcr2Task {
    /// The prompt text, as the package sends it.
    pub fn prompt(&self) -> Cow<'_, str> {
        match self {
            Self::Parse => Cow::Borrowed(PARSE_PROMPT),
            Self::ExtractFields(fields) if !fields.is_empty() => {
                Cow::Owned(format!("{EXTRACT_FIELDS_PROMPT}{}", fields.join("\n")))
            }
            Self::ExtractAll | Self::ExtractFields(_) => Cow::Borrowed(EXTRACT_ALL_PROMPT),
            Self::Ask(question) => Cow::Borrowed(question),
        }
    }
}

/// Typhoon OCR V2 (`typhoon-ai/typhoon-ocr2-0.8b` or `typhoon-ai/typhoon-ocr2-2b`) document parsing.
/// Both checkpoints share the architecture, prompts and page handling, so the directory alone
/// selects the model. Decoding is greedy, as in the official package.
///
/// The weights are Apache-2.0 and also subject to the OpenTyphoon Terms and Conditions
/// (<https://opentyphoon.ai/tac>), which among other things forbid using the output to train or
/// fine-tune models.
pub struct TyphoonOcr2 {
    engine: Qwen35Vlm,
}

impl TyphoonOcr2 {
    /// Load a Typhoon OCR V2 Hugging Face model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, RuntimeConfig::new(device))
    }

    /// Load a Typhoon OCR V2 model directory with an explicit device and compute dtype policy.
    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        // The page is enlarged and resized here; the engine only normalizes.
        let engine = Qwen35Vlm::load(model_dir, runtime, MODEL_NAME, Qwen35VlPipeline::Prescaled)?;
        Ok(Self { engine })
    }

    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.engine.set_cuda_graphs(enabled);
        self
    }

    /// Generate token ids for each page, prepared with the default page settings (see
    /// [`TyphoonOcr2ParseOptions`](super::TyphoonOcr2ParseOptions)).
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        task: &TyphoonOcr2Task,
        max_new_tokens: usize,
    ) -> BatchResult<Vec<u32>> {
        let page = PageSize::default();
        Ok(images
            .iter()
            .map(|image| self.generate_one(image, task, max_new_tokens, page))
            .collect())
    }

    /// Generate each page's raw model text; [`parse_output`](super::parse_output) applies the
    /// official post-processing.
    pub fn generate(
        &self,
        images: &[RgbImage],
        task: &TyphoonOcr2Task,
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
        task: &TyphoonOcr2Task,
        max_new_tokens: usize,
        page: PageSize,
    ) -> Result<Vec<u32>, Error> {
        let processor = &self.engine.processor_config().image_processor;
        let factor = u32::try_from(processor.patch_size * processor.merge_size)
            .map_err(|_| Error::config(format!("{MODEL_NAME} patch/merge factor overflow")))?;
        let page = prepare_page(image, factor, page)?;
        self.engine
            .generate_request(&page, None, &task.prompt(), max_new_tokens, None)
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

/// How a page is sized before it reaches the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageSize {
    pub(crate) upscale_min_long: Option<u32>,
    pub(crate) min_pixels: u32,
    pub(crate) max_pixels: u32,
}

impl Default for PageSize {
    fn default() -> Self {
        Self {
            upscale_min_long: Some(super::DEFAULT_UPSCALE_MIN_LONG),
            min_pixels: super::DEFAULT_MIN_PIXELS,
            max_pixels: super::DEFAULT_MAX_PIXELS,
        }
    }
}

/// Prepare a page the way the official package and the Transformers processor do: enlarge it with
/// Lanczos until its long side reaches `upscale_min_long` (each side rounded half to even, like
/// the package's `upscale_min_long`), then `smart_resize` it to multiples of `factor` within the pixel bounds with
/// torchvision's antialiased bicubic filter.
fn prepare_page(image: &RgbImage, factor: u32, page: PageSize) -> Result<Cow<'_, RgbImage>, Error> {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::invalid_input(format!(
            "{MODEL_NAME} input image must be non-empty, got {width}x{height}"
        )));
    }
    let PageSize {
        upscale_min_long,
        min_pixels,
        max_pixels,
    } = page;
    // A zero floor lets a thin strip round to a zero side, and a zero cap divides by zero.
    if min_pixels == 0 || min_pixels > max_pixels {
        return Err(Error::invalid_input(format!(
            "{MODEL_NAME} needs 0 < min_pixels <= max_pixels, got {min_pixels} and {max_pixels}"
        )));
    }
    let mut page = Cow::Borrowed(image);
    if let Some(min_long) = upscale_min_long {
        let scale = f64::from(min_long) / f64::from(width.max(height));
        if scale > 1.0 {
            let side = |value: u32| (f64::from(value) * scale).round_ties_even() as u32;
            page = Cow::Owned(pil_lanczos_resize(image, side(width), side(height))?);
        }
    }
    let (width, height) = page.dimensions();
    let (resized_height, resized_width) =
        smart_resize(height, width, factor, min_pixels, max_pixels)?;
    if (resized_width, resized_height) != (width, height) {
        page = Cow::Owned(torch_bicubic_aa_resize(
            &page,
            resized_width,
            resized_height,
        )?);
    }
    Ok(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_are_enlarged_then_fitted_to_the_patch_grid() {
        let size = |w, h, page| {
            prepare_page(&RgbImage::new(w, h), 32, page)
                .unwrap()
                .dimensions()
        };
        let default = PageSize::default();
        // 1000x700 grows to 1600x1120 (Lanczos), then rounds to 1600x1120 on the 32-pixel grid.
        assert_eq!(size(1000, 700, default), (1600, 1120));
        // 1210x900 grows by 1600/1210: 1600x1190.08 rounds to 1190, then to 1184 on the grid.
        assert_eq!(size(1210, 900, default), (1600, 1184));
        // Large pages only snap to the grid (62.5 rounds to 62); without upscaling, small ones do too.
        assert_eq!(size(2000, 1500, default), (1984, 1504));
        let no_upscale = PageSize {
            upscale_min_long: None,
            ..default
        };
        assert_eq!(size(1000, 700, no_upscale), (992, 704));
        let strip = PageSize {
            min_pixels: 0,
            ..default
        };
        assert!(prepare_page(&RgbImage::new(400, 10), 32, strip).is_err());
    }
}
