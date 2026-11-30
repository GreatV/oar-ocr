use super::pixtral_qwen3::PixtralQwen3;
use super::{MODEL_NAME, fix_escaped_dollars};
use crate::backbones::qwen3_5::vlm::Qwen35Vlm;
use crate::backbones::qwen3_5::vlm_processing::Qwen35VlPipeline;
use crate::{BatchResult, Error, RuntimeConfig};
use candle_core::Device;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

/// A LightOnOCR-3 checkpoint. The variant is always named explicitly; it decides the architecture
/// and the page size the model was trained on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LightOnOcr3Variant {
    /// lightonai/LightOnOCR-3-0.8B: Qwen3.5 architecture, 2048 px pages.
    V0_8B,
    /// lightonai/LightOnOCR-3-1B: the LightOnOCR-2 architecture (Pixtral vision, Qwen3 text), 1540 px pages.
    V1B,
    /// lightonai/LightOnOCR-3-4B: Qwen3.5 architecture, 2048 px pages.
    V4B,
}

impl LightOnOcr3Variant {
    /// The Hugging Face repository ID.
    pub fn repo_id(self) -> &'static str {
        match self {
            Self::V0_8B => "lightonai/LightOnOCR-3-0.8B",
            Self::V1B => "lightonai/LightOnOCR-3-1B",
            Self::V4B => "lightonai/LightOnOCR-3-4B",
        }
    }

    /// Longest page edge, in pixels, of the training data; the official client scales larger pages
    /// down to it.
    pub fn longest_edge(self) -> u32 {
        match self {
            Self::V1B => 1540,
            Self::V0_8B | Self::V4B => 2048,
        }
    }
}

/// The two prompt modes of LightOnOCR-3.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LightOnOcr3Mode {
    /// Empty prompt (the image alone): the page transcribed as Markdown.
    #[default]
    Transcription,
    /// The `grounding` prompt: every block prefixed by `![label](x1,y1,x2,y2)` with a 0–1000
    /// normalized box; images get a short description and charts an HTML table of their data.
    Grounding,
}

impl LightOnOcr3Mode {
    /// The user-turn text that selects the mode.
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Transcription => "",
            Self::Grounding => "grounding",
        }
    }
}

enum Engine {
    Qwen35(Box<Qwen35Vlm>),
    Pixtral(Box<PixtralQwen3>),
}

/// LightOnOCR-3 end-to-end page OCR: Markdown transcription, or grounded blocks with layout
/// labels and boxes. Decoding is greedy.
pub struct LightOnOcr3 {
    variant: LightOnOcr3Variant,
    engine: Engine,
}

impl LightOnOcr3 {
    /// Load a LightOnOCR-3 Hugging Face model directory of the given variant.
    pub fn from_dir(
        model_dir: impl AsRef<Path>,
        variant: LightOnOcr3Variant,
        device: Device,
    ) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, variant, RuntimeConfig::new(device))
    }

    /// Load a LightOnOCR-3 model directory with an explicit device and compute dtype policy.
    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        variant: LightOnOcr3Variant,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        let engine = match variant {
            // The released checkpoints are compared against Transformers' default fast processor.
            LightOnOcr3Variant::V0_8B | LightOnOcr3Variant::V4B => {
                Engine::Qwen35(Box::new(Qwen35Vlm::load(
                    model_dir,
                    runtime,
                    MODEL_NAME,
                    Qwen35VlPipeline::Torchvision,
                )?))
            }
            LightOnOcr3Variant::V1B => {
                Engine::Pixtral(Box::new(PixtralQwen3::load(model_dir, runtime)?))
            }
        };
        Ok(Self { variant, engine })
    }

    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        match &mut self.engine {
            Engine::Qwen35(engine) => engine.set_cuda_graphs(enabled),
            Engine::Pixtral(engine) => engine.set_cuda_graphs(enabled),
        }
        self
    }

    /// The checkpoint variant this model was loaded as.
    pub fn variant(&self) -> LightOnOcr3Variant {
        self.variant
    }

    /// Generate token ids for each image as given; see [`fit_page`] for the official page size.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        mode: LightOnOcr3Mode,
        max_new_tokens: usize,
    ) -> BatchResult<Vec<u32>> {
        Ok(images
            .iter()
            .map(|image| self.generate_one(image, mode, max_new_tokens))
            .collect())
    }

    /// Generate each image's text with the official escaped-dollar repair applied.
    pub fn generate(
        &self,
        images: &[RgbImage],
        mode: LightOnOcr3Mode,
        max_new_tokens: usize,
    ) -> BatchResult<String> {
        Ok(self
            .generate_tokens(images, mode, max_new_tokens)?
            .into_iter()
            .map(|tokens| {
                tokens
                    .and_then(|tokens| self.decode_tokens(&tokens))
                    .map(|text| fix_escaped_dollars(&text))
            })
            .collect())
    }

    pub(crate) fn generate_one(
        &self,
        image: &RgbImage,
        mode: LightOnOcr3Mode,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        match &self.engine {
            Engine::Qwen35(engine) => {
                engine.generate_request(image, None, mode.prompt(), max_new_tokens, None)
            }
            Engine::Pixtral(engine) => engine.generate(image, mode.prompt(), max_new_tokens),
        }
    }

    /// Decode token ids to text, skipping special tokens and applying no post-processing.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer().decode(tokens, true).map_err(|e| {
            Error::invalid_input(format!("{MODEL_NAME}: tokenizer decode failed: {e}"))
        })
    }

    /// The checkpoint tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        match &self.engine {
            Engine::Qwen35(engine) => engine.tokenizer(),
            Engine::Pixtral(engine) => engine.tokenizer(),
        }
    }
}

/// Scale a page down so that its longest edge is at most `longest_edge`, as the official client
/// does before sending it: Lanczos, with each side rounded half to even. Smaller pages are kept.
pub fn fit_page(image: &RgbImage, longest_edge: u32) -> Result<RgbImage, Error> {
    let (width, height) = image.dimensions();
    let scale = f64::from(longest_edge) / f64::from(width.max(height));
    if longest_edge == 0 || width == 0 || height == 0 || scale >= 1.0 {
        return Ok(image.clone());
    }
    let side = |value: u32| ((f64::from(value) * scale).round_ties_even() as u32).max(1);
    crate::runtime::image::pil_lanczos_resize(image, side(width), side(height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_fit_the_longest_edge_with_python_rounding() {
        let page = |w, h| fit_page(&RgbImage::new(w, h), 2048).unwrap().dimensions();
        assert_eq!(page(1700, 2200), (1583, 2048));
        assert_eq!(page(4000, 3000), (2048, 1536));
        assert_eq!(page(2000, 1500), (2000, 1500));
        assert_eq!(
            fit_page(&RgbImage::new(2200, 1700), 1540)
                .unwrap()
                .dimensions(),
            (1540, 1190)
        );
    }
}
