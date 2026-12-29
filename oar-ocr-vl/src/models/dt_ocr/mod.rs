//! DT-OCR-1.0 region recognition and PP-DocLayout page parsing.
//!
//! [`DtOcr::generate`] returns the model response, including OTSL for tables.
//! [`DtOcr::recognize_element`] renders a standalone crop. Compose the model
//! with [`crate::LayoutPageParser`] for documents.

use crate::backbones::qwen3_5::vlm::{Qwen35Vlm, RequestOptions};
use crate::backbones::qwen3_5::vlm_processing::Qwen35VlPipeline;
use crate::{Error, RuntimeConfig};
use candle_core::Device;
use image::RgbImage;
use std::{borrow::Cow, path::Path};

// Each call site compiles its literal just once.
macro_rules! re {
    ($pattern:literal) => {{
        static RE: std::sync::LazyLock<regex::Regex> =
            std::sync::LazyLock::new(|| regex::Regex::new($pattern).unwrap());
        &*RE
    }};
}

mod adapter;
mod code;
mod formula;
mod page_rules;
mod region;
mod repetition;
mod table;

const FORMULA_RETRY: &str = r"Return only one complete LaTeX expression. Do not include nested math delimiters or standalone prose. Put words within the formula in \text{...}.";

/// Recognition task for one cropped image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DtOcrTask {
    /// Plain text transcription.
    #[default]
    Text,
    /// Table structure in OTSL.
    Table,
    /// LaTeX expression.
    Formula,
}

impl DtOcrTask {
    /// Official instruction, placed before the image.
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Text => "Extract the text in the image.",
            Self::Table => "Parse the table in the image into OTSL.",
            Self::Formula => {
                "Identify the formula in the image and represent it using LATEX format."
            }
        }
    }
}

/// Greedy decoding parameters for each region.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct DtOcrGenerationOptions {
    /// Completion budget per attempt.
    pub max_new_tokens: usize,
    /// Allow one correction attempt for malformed formulas or suspicious repetition.
    pub retry: bool,
    /// Additive penalty per distinct generated token.
    pub presence_penalty: f32,
    /// Penalty used only on the repetition retry.
    pub retry_presence_penalty: f32,
}
impl Default for DtOcrGenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 16384,
            retry: true,
            presence_penalty: 0.,
            retry_presence_penalty: 1.5,
        }
    }
}
impl DtOcrGenerationOptions {
    /// Set the token limit per attempt.
    pub fn with_max_new_tokens(mut self, limit: usize) -> Self {
        self.max_new_tokens = limit;
        self
    }
    /// Toggle bounded retries.
    pub fn with_retry(mut self, enabled: bool) -> Self {
        self.retry = enabled;
        self
    }
    /// Set the penalty for primary and formula requests.
    pub fn with_presence_penalty(mut self, value: f32) -> Self {
        self.presence_penalty = value;
        self
    }
    /// Set the penalty for a repetition retry.
    pub fn with_retry_presence_penalty(mut self, value: f32) -> Self {
        self.retry_presence_penalty = value;
        self
    }
}

/// Defaults for standalone elements and layout-composed parsing.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct DtOcrParseOptions {
    /// Generation settings for each crop.
    pub generation: DtOcrGenerationOptions,
    /// Apply the final page-level Markdown refinements.
    pub page_rules: bool,
}
impl Default for DtOcrParseOptions {
    fn default() -> Self {
        Self {
            generation: Default::default(),
            page_rules: true,
        }
    }
}
impl DtOcrParseOptions {
    /// Set per-region generation options.
    pub fn with_generation(mut self, options: DtOcrGenerationOptions) -> Self {
        self.generation = options;
        self
    }
    /// Toggle final page rules while retaining region formatting.
    pub fn with_page_rules(mut self, enabled: bool) -> Self {
        self.page_rules = enabled;
        self
    }
}

/// InclusionAI's Qwen3.5-based 0.8B recognizer.
pub struct DtOcr {
    engine: Qwen35Vlm,
    options: DtOcrParseOptions,
}

impl DtOcr {
    /// Load the Hugging Face checkpoint.
    pub fn from_dir(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(dir, RuntimeConfig::new(device))
    }
    /// Load with explicit compute and storage settings.
    pub fn from_dir_with_runtime(
        dir: impl AsRef<Path>,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        Ok(Self {
            engine: Qwen35Vlm::load(dir, runtime, "DT-OCR-1.0", Qwen35VlPipeline::Torchvision)?,
            options: Default::default(),
        })
    }
    /// Set recognition and Markdown defaults.
    pub fn with_options(mut self, options: DtOcrParseOptions) -> Self {
        self.options = options;
        self
    }
    /// Enable or disable CUDA graph replay.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.engine.set_cuda_graphs(enabled);
        self
    }

    /// Generate a raw response with the configured retry policy.
    pub fn generate(
        &self,
        image: &RgbImage,
        task: DtOcrTask,
        options: &DtOcrGenerationOptions,
    ) -> Result<String, Error> {
        if !options.presence_penalty.is_finite() || !options.retry_presence_penalty.is_finite() {
            return Err(Error::invalid_input(
                "DT-OCR presence penalties must be finite",
            ));
        }
        let image = fit_image(image)?;
        recognize_with_retry(task, options, |instruction, presence_penalty| {
            let tokens = self.engine.generate_with_options(
                std::slice::from_ref(image.as_ref()),
                None,
                instruction,
                options.max_new_tokens,
                RequestOptions {
                    text_first: true,
                    presence_penalty,
                },
                None,
            )?;
            Ok((
                self.engine.decode_tokens_raw(&tokens)?,
                tokens.len() == options.max_new_tokens,
            ))
        })
    }

    /// Recognize and render one element as Markdown, including table and formula formatting.
    pub fn recognize_element(&self, image: &RgbImage, task: DtOcrTask) -> Result<String, Error> {
        let raw = self.generate(image, task, &self.options.generation)?;
        let label = match task {
            DtOcrTask::Text => "text",
            DtOcrTask::Formula => "display_formula",
            DtOcrTask::Table => "table",
        };
        let element = crate::LayoutElement::new(
            crate::BoundingBox::from_coords(0., 0., image.width() as f32, image.height() as f32),
            crate::LayoutElementType::from_label(label),
            1.,
        )
        .with_label(label)
        .with_text(if task == DtOcrTask::Table {
            table::to_html(&raw)
        } else {
            raw
        });
        Ok(region::markdown(
            &[element],
            image.dimensions(),
            &[],
            crate::api::recognition::FormulaNumberComposition::None,
            self.options.page_rules,
        ))
    }
}

fn fit_image(image: &RgbImage) -> Result<Cow<'_, RgbImage>, Error> {
    const EDGE: u32 = 2048;
    let (w, h) = image.dimensions();
    if w.min(h) == 0 {
        return Err(Error::invalid_input("DT-OCR requires a nonempty image"));
    }
    if w.max(h) <= EDGE {
        return Ok(Cow::Borrowed(image));
    }
    // Pillow thumbnail chooses the neighboring integer with the closest aspect ratio.
    let aspect = f64::from(w) / f64::from(h);
    let edge = f64::from(EDGE);
    let ideal = if w > h { edge / aspect } else { edge * aspect };
    let side = [ideal.floor().max(1.), ideal.ceil()]
        .into_iter()
        .min_by(|a, b| {
            let error = |s: f64| ((if w > h { edge / s } else { s / edge }) - aspect).abs();
            error(*a).total_cmp(&error(*b))
        })
        .unwrap() as u32;
    let (w, h) = if w > h { (EDGE, side) } else { (side, EDGE) };
    crate::runtime::image::pil_lanczos_resize(image, w, h).map(Cow::Owned)
}

fn recognize_with_retry(
    task: DtOcrTask,
    options: &DtOcrGenerationOptions,
    mut generate: impl FnMut(&str, f32) -> Result<(String, bool), Error>,
) -> Result<String, Error> {
    let prompt = task.prompt();
    let (primary, length) = generate(prompt, options.presence_penalty)?;
    if primary.is_empty() || !options.retry {
        return Ok(primary);
    }
    let malformed = |s: &str| task == DtOcrTask::Formula && formula::syntax_issue(s);
    let retry = if malformed(&primary) {
        generate(
            &format!("{prompt}\n{FORMULA_RETRY}"),
            options.presence_penalty,
        )
    } else if repetition::suspicious(&primary, length) {
        generate(prompt, options.retry_presence_penalty)
    } else {
        return Ok(primary);
    };
    match retry {
        Ok((text, length))
            if !text.is_empty() && !malformed(&text) && !repetition::suspicious(&text, length) =>
        {
            Ok(text)
        }
        Err(error) => {
            tracing::warn!("DT-OCR retry failed, keeping primary output: {error}");
            Ok(primary)
        }
        _ => Ok(primary),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitting_borrows_small_crops_and_preserves_aspect_ratio() {
        let small = RgbImage::new(2048, 8);
        assert!(matches!(fit_image(&small), Ok(Cow::Borrowed(_))));
        assert!(fit_image(&RgbImage::new(0, 10)).is_err());
        for (w, h, expected) in [(3000, 13, (2048, 9)), (13, 3000, (9, 2048))] {
            let image = RgbImage::from_pixel(w, h, image::Rgb([17, 26, 31]));
            let fitted = fit_image(&image).unwrap();
            assert_eq!(fitted.dimensions(), expected);
            assert!(fitted.pixels().all(|p| p.0 == [17, 26, 31]));
        }
    }

    #[test]
    fn disabled_retries_keep_truncated_formulas() {
        let options = DtOcrGenerationOptions::default().with_retry(false);
        let mut calls = 0;
        let got = recognize_with_retry(DtOcrTask::Formula, &options, |_, _| {
            calls += 1;
            Ok(("{x".to_owned(), true))
        })
        .unwrap();
        assert_eq!((calls, got.as_str()), (1, "{x"));
    }

    #[test]
    fn formula_retry_takes_priority_and_rejects_truncation() {
        let mut calls = 0;
        let result = recognize_with_retry(
            DtOcrTask::Formula,
            &Default::default(),
            |prompt, penalty| {
                calls += 1;
                assert_eq!(penalty, 0.);
                if calls == 1 {
                    Ok(("{x".into(), true))
                } else {
                    assert!(prompt.ends_with(&format!("\n{FORMULA_RETRY}")));
                    Ok(("x".into(), true))
                }
            },
        )
        .unwrap();
        assert_eq!((calls, result.as_str()), (2, "{x"));
    }
    #[test]
    fn repetition_retries_once_and_only_adopts_a_clean_result() {
        for (retry, expected) in [("ok", "ok"), ("", "primary"), ("{x", "primary")] {
            let mut penalties = vec![];
            let output =
                recognize_with_retry(DtOcrTask::Formula, &Default::default(), |_, penalty| {
                    penalties.push(penalty);
                    if penalties.len() == 1 {
                        Ok(("primary".into(), true))
                    } else {
                        Ok((retry.into(), false))
                    }
                })
                .unwrap();
            assert_eq!(penalties, [0., 1.5]);
            assert_eq!(output, expected);
        }
    }
}
