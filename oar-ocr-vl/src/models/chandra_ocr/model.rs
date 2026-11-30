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

// The official prompts (chandra/prompts.py), as the package renders them.
const PROMPT_ENDING: &str = r#"Only use these tags ['math', 'br', 'i', 'b', 'u', 'del', 'sup', 'sub', 'table', 'tr', 'td', 'p', 'th', 'div', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'ul', 'ol', 'li', 'input', 'a', 'span', 'img', 'hr', 'tbody', 'small', 'caption', 'strong', 'thead', 'big', 'code', 'chem'], and these attributes ['class', 'colspan', 'rowspan', 'display', 'checked', 'type', 'border', 'value', 'style', 'href', 'alt', 'align', 'data-bbox', 'data-label'].

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural."#;

const OCR_LAYOUT_PROMPT_START: &str = "OCR this image to HTML, arranged as layout blocks.  Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in x0 y0 x1 y1 format.  Bboxes are normalized 0-1000. The data-label attribute is the label for the block.

Use the following labels:
- Caption
- Footnote
- Equation-Block
- List-Group
- Page-Header
- Page-Footer
- Image
- Section-Header
- Table
- Text
- Complex-Block
- Code-Block
- Form
- Table-Of-Contents
- Figure
- Chemical-Block
- Diagram
- Bibliography
- Blank-Page";

/// The two prompts of the official `chandra` package.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChandraOcr2Task {
    /// The `ocr_layout` prompt: the page as HTML layout blocks, each a `<div>` with a `data-label`
    /// (one of 19 labels) and a `data-bbox` box normalized to 0–1000.
    #[default]
    OcrLayout,
    /// The `ocr` prompt: the page as HTML, without layout blocks.
    Ocr,
}

impl ChandraOcr2Task {
    /// The prompt text, as the package sends it.
    pub fn prompt(self) -> String {
        match self {
            Self::OcrLayout => format!("{OCR_LAYOUT_PROMPT_START}\n\n{PROMPT_ENDING}"),
            Self::Ocr => format!("OCR this image to HTML.\n\n{PROMPT_ENDING}"),
        }
    }
}

/// Chandra OCR 2 (`datalab-to/chandra-ocr-2`) page OCR to HTML layout blocks and Markdown.
/// Decoding is greedy, as in the official package's Transformers backend.
///
/// The weights are under a modified OpenRAIL-M license (the `LICENSE` file of the checkpoint):
/// free for research, personal use, and organizations under $2M in revenue or funding, never for
/// competitors of Datalab, and its use restrictions, share-alike and attribution terms also apply
/// to the output.
pub struct ChandraOcr2 {
    engine: Qwen35Vlm,
}

impl ChandraOcr2 {
    /// Load a Chandra OCR 2 Hugging Face model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, RuntimeConfig::new(device))
    }

    /// Load a Chandra OCR 2 model directory with an explicit device and compute dtype policy.
    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        // The page is sized here; the engine only normalizes.
        let engine = Qwen35Vlm::load(model_dir, runtime, MODEL_NAME, Qwen35VlPipeline::Prescaled)?;
        Ok(Self { engine })
    }

    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.engine.set_cuda_graphs(enabled);
        self
    }

    /// Generate token ids for each page, sized with the default page settings (see
    /// [`ChandraOcr2ParseOptions`](super::ChandraOcr2ParseOptions)).
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        task: ChandraOcr2Task,
        max_new_tokens: usize,
    ) -> BatchResult<Vec<u32>> {
        Ok(images
            .iter()
            .map(|image| {
                self.generate_one(
                    image,
                    task,
                    max_new_tokens,
                    Some(super::DEFAULT_MIN_IMAGE_DIM),
                )
            })
            .collect())
    }

    /// Generate each page's raw HTML; [`parse_output`](super::parse_output) applies the official
    /// post-processing.
    pub fn generate(
        &self,
        images: &[RgbImage],
        task: ChandraOcr2Task,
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
        task: ChandraOcr2Task,
        max_new_tokens: usize,
        min_image_dim: Option<u32>,
    ) -> Result<Vec<u32>, Error> {
        let processor = self.engine.processor_config();
        let factor = u32::try_from(
            processor.image_processor.patch_size * processor.image_processor.merge_size,
        )
        .map_err(|_| Error::config(format!("{MODEL_NAME} patch/merge factor overflow")))?;
        let (min_pixels, max_pixels) = processor.pixel_bounds()?;
        let page = prepare_page(image, min_image_dim, factor, min_pixels, max_pixels)?;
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

/// The largest enlarged page before it is fitted to the grid: a 1536-pixel short side at the
/// 200:1 aspect-ratio limit, with room to spare.
const MAX_ENLARGED_PIXELS: f64 = (1u64 << 30) as f64;

/// Size a page the way the official package and the Transformers processor do: enlarge an image
/// whose short side is under `min_image_dim` (the package's `load_image`, Lanczos, sides
/// truncated), fit it to the 28-pixel grid within 1792×28 to 3072×2048 pixels (`scale_to_fit`,
/// Lanczos), then `smart_resize` it to multiples of `factor` with torchvision's antialiased
/// bicubic filter.
fn prepare_page(
    image: &RgbImage,
    min_image_dim: Option<u32>,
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
    // `smart_resize` would reject the page anyway; reject it before enlarging it.
    if f64::from(width.max(height)) / f64::from(width.min(height)) > 200.0 {
        return Err(Error::invalid_input(format!(
            "{MODEL_NAME} page aspect ratio must be at most 200, got {width}x{height}"
        )));
    }
    let mut page = Cow::Borrowed(image);
    if let Some(min_dim) = min_image_dim.filter(|&dim| width < dim || height < dim) {
        let scale = f64::from(min_dim) / f64::from(width.min(height));
        let side = |value: u32| f64::from(value) * scale;
        let (enlarged_width, enlarged_height) = (side(width), side(height));
        if enlarged_width * enlarged_height > MAX_ENLARGED_PIXELS {
            return Err(Error::invalid_input(format!(
                "{MODEL_NAME} min_image_dim {min_dim} would enlarge the {width}x{height} page past {MAX_ENLARGED_PIXELS} pixels"
            )));
        }
        page = Cow::Owned(pil_lanczos_resize(
            image,
            enlarged_width as u32,
            enlarged_height as u32,
        )?);
    }
    let (width, height) = page.dimensions();
    let (fit_width, fit_height) = scale_to_fit(width, height);
    if (fit_width, fit_height) != (width, height) {
        page = Cow::Owned(pil_lanczos_resize(&page, fit_width, fit_height)?);
    }
    let (resized_height, resized_width) =
        smart_resize(fit_height, fit_width, factor, min_pixels, max_pixels)?;
    if (resized_width, resized_height) != (fit_width, fit_height) {
        page = Cow::Owned(torch_bicubic_aa_resize(
            &page,
            resized_width,
            resized_height,
        )?);
    }
    Ok(page)
}

/// `scale_to_fit`: whole 28-pixel blocks within 1792×28 to 3072×2048 pixels, the height following
/// the rounded width, then blocks trimmed from whichever side keeps the aspect ratio closer.
fn scale_to_fit(width: u32, height: u32) -> (u32, u32) {
    const GRID: u64 = 28;
    const MAX_PIXELS: f64 = 3072.0 * 2048.0;
    const MIN_PIXELS: f64 = 1792.0 * 28.0;
    let (w, h) = (f64::from(width), f64::from(height));
    let aspect = w / h;
    let pixels = w * h;
    let scale = if pixels > MAX_PIXELS {
        (MAX_PIXELS / pixels).powf(0.5)
    } else if pixels < MIN_PIXELS {
        (MIN_PIXELS / pixels).powf(0.5)
    } else {
        1.0
    };
    let mut w_blocks = ((w * scale) / GRID as f64).round_ties_even().max(1.0) as u64;
    let mut h_blocks = (w_blocks as f64 * (h / w)).round_ties_even().max(1.0) as u64;
    while (w_blocks * h_blocks * GRID * GRID) as f64 > MAX_PIXELS {
        if w_blocks == 1 && h_blocks == 1 {
            break;
        }
        if w_blocks == 1 {
            h_blocks -= 1;
        } else if h_blocks == 1 {
            w_blocks -= 1;
        } else {
            let width_loss = ((w_blocks - 1) as f64 / h_blocks as f64 - aspect).abs();
            let height_loss = (w_blocks as f64 / (h_blocks - 1) as f64 - aspect).abs();
            if width_loss < height_loss {
                w_blocks -= 1;
            } else {
                h_blocks -= 1;
            }
        }
    }
    ((w_blocks * GRID) as u32, (h_blocks * GRID) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_are_enlarged_fitted_to_28_then_to_32_pixels() {
        // A letter page at 144 DPI: the short side grows to 1536, the 28-pixel grid keeps the
        // aspect ratio, the 32-pixel grid follows.
        let size = |w, h| {
            prepare_page(&RgbImage::new(w, h), Some(1536), 32, 65_536, 16_777_216)
                .unwrap()
                .dimensions()
        };
        assert_eq!(size(1224, 1584), (1536, 1984));
        // A large page scales down to the 3072x2048 area on the 28-pixel grid.
        assert_eq!(scale_to_fit(4000, 3000), (2884, 2156));
        // Portrait, the rounded blocks overshoot the area and lose a column.
        assert_eq!(scale_to_fit(3000, 4000), (2156, 2884));
        assert_eq!(size(4000, 3000), (2880, 2144));
        assert!(prepare_page(&RgbImage::new(0, 10), None, 32, 65_536, 16_777_216).is_err());
        // A 1x500 strip is rejected before it would be enlarged to 1536x768000.
        assert!(prepare_page(&RgbImage::new(1, 500), Some(1536), 32, 65_536, 16_777_216).is_err());
    }
}
