use super::config::{XiaomiOcrConfig, XiaomiOcrProcessorConfig};
use crate::backbones::qwen3_5::vlm::Qwen35Vlm;
use crate::backbones::qwen3_5::vlm_processing::Qwen35VlPipeline;
use crate::error::Error;
use crate::render::table::convert_otsl_to_html;
use crate::render::text::clean_truncated_repeats;
pub use crate::runtime::trace::GenerationTrace;
use candle_core::Device;
use image::RgbImage;
use regex::Regex;
use std::path::Path;
use std::sync::LazyLock;
use tokenizers::Tokenizer;

const MODEL_NAME: &str = "Xiaomi-OCR-0";

/// Official Xiaomi-OCR-0 whole-page document parsing instruction.
pub const DEFAULT_PROMPT: &str = "Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the document should be represented using LATEX format, and the parsing should be organized according to the reading order.";

/// Official text-region instruction.
pub const TEXT_REGION_PROMPT: &str = "Extract the text in the image.";

/// Official table-region instruction (the output is OTSL; the pipeline's
/// `table_output_is_otsl` capability converts it to HTML).
pub const TABLE_REGION_PROMPT: &str = "Parse the table in the image into OTSL.";

/// Official formula-region instruction.
pub const FORMULA_REGION_PROMPT: &str =
    "Identify the formula in the image and represent it using LATEX format.";

/// Official key-information-extraction instruction prefix; a JSON schema
/// follows it (see [`key_information_extraction_prompt`]).
pub const KIE_PROMPT: &str = "Extract key information in the image";

/// Generation limit used by the official Xiaomi-OCR-0 example.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 4_096;

/// Blank-line separator between Markdown blocks (the official post-processing
/// splits on `\n\s*\n` with capture-preserving splits).
static MARKDOWN_BLOCK_SEP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n\s*\n").expect("static regex"));

/// Build the official key-information-extraction prompt: the instruction
/// followed by the caller's JSON schema.
///
/// The model card pairs the fixed instruction with a schema such as
/// `Please output the key information in JSON format according to the
/// following schema: {...}`.
pub fn key_information_extraction_prompt(schema: &str) -> String {
    format!("{KIE_PROMPT}\n\n{}", schema.trim())
}

/// End-to-end Xiaomi-OCR-0 page parser backed by Qwen3.5-0.8B.
pub struct XiaomiOcr {
    engine: Qwen35Vlm,
}

impl XiaomiOcr {
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.engine.set_cuda_graphs(enabled);
        self
    }

    /// Load a Xiaomi-OCR-0 Hugging Face model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        Ok(Self {
            engine: Qwen35Vlm::load(model_dir, runtime, MODEL_NAME, Qwen35VlPipeline::Pillow)?,
        })
    }

    /// Generate raw token ids for each input page using the official
    /// whole-page instruction.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<Vec<u32>> {
        Ok(images
            .iter()
            .map(|image| self.generate_one(image, DEFAULT_PROMPT, max_new_tokens, None))
            .collect())
    }

    /// Generate text with the official whole-page instruction, applying the
    /// shared truncated-tail cleanup to each decode.
    pub fn generate(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_tokens(images, max_new_tokens)?
            .into_iter()
            .map(|result| result.and_then(|tokens| self.decode_tokens(&tokens)))
            .collect())
    }

    /// Parse pages using the official whole-page post-processing: collapse
    /// degenerate repeated tails and convert OTSL table blocks to HTML.
    pub fn parse(
        &self,
        images: &[RgbImage],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_tokens(images, max_new_tokens)?
            .into_iter()
            .map(|result| {
                result.and_then(|tokens| {
                    self.decode_tokens(&tokens)
                        .map(|text| finalize_markdown(&text))
                })
            })
            .collect())
    }

    /// Generate raw token ids for one image under an arbitrary instruction
    /// (the official whole-page prompt or a task-region prompt).
    pub fn generate_tokens_with_prompt(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        self.generate_one(image, instruction, max_new_tokens, None)
    }

    /// Greedy generation with per-step top-3 logits, for numerical
    /// alignment against the upstream reference (see the
    /// `xiaomi_ocr_alignment` test).
    pub fn generate_traced(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        let mut step_top = Vec::new();
        let tokens = self.generate_one(image, instruction, max_new_tokens, Some(&mut step_top))?;
        Ok(GenerationTrace { tokens, step_top })
    }

    fn generate_one(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
        step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.generate_request(image, None, instruction, max_new_tokens, step_top)
    }

    /// Greedy generation for one image under a chat request: an optional
    /// system message, then a user turn holding the image and `instruction`
    /// (which may be empty).
    pub(crate) fn generate_request(
        &self,
        image: &RgbImage,
        system: Option<&str>,
        instruction: &str,
        max_new_tokens: usize,
        step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        self.engine
            .generate_request(image, system, instruction, max_new_tokens, step_top)
    }

    /// Decode generated token ids and apply the shared truncated-repeat
    /// cleanup.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        Ok(clean_truncated_repeats(&self.decode_tokens_raw(tokens)?))
    }

    /// Decode token ids without any post-processing.
    pub fn decode_tokens_raw(&self, tokens: &[u32]) -> Result<String, Error> {
        self.engine.decode_tokens_raw(tokens)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        self.engine.tokenizer()
    }

    pub fn config(&self) -> &XiaomiOcrConfig {
        self.engine.config()
    }

    pub fn processor_config(&self) -> &XiaomiOcrProcessorConfig {
        self.engine.processor_config()
    }
}

/// Official whole-page post-processing: collapse degenerate repeated tails,
/// normalize LaTeX delimiters, then convert OTSL table blocks to HTML tables.
pub fn finalize_markdown(text: &str) -> String {
    let text = crate::render::text::normalize_math_delimiters(
        &clean_truncated_repeats(text),
        &crate::render::text::DelimiterOptions {
            matching: crate::render::text::BracketMatching::Spans,
            inline: (" $ ", " $"),
            collapse_brackets: true,
            unwrap_dollar_brackets: true,
            ..Default::default()
        },
    );
    convert_markdown_otsl_tables(&text)
}

/// Convert OTSL table blocks inside whole-page Markdown to HTML tables,
/// matching the official post-processing: blank-line-separated blocks that
/// contain OTSL tags are converted; fenced code blocks and their fences pass
/// through untouched, and blocks whose conversion comes back empty keep their
/// original text.
pub fn convert_markdown_otsl_tables(markdown: &str) -> String {
    const OTSL_TAGS: [&str; 6] = ["<fcel>", "<ecel>", "<nl>", "<lcel>", "<ucel>", "<xcel>"];
    if markdown.is_empty() || !OTSL_TAGS.iter().any(|tag| markdown.contains(tag)) {
        return markdown.to_string();
    }

    // Split into alternating `[block, separator, block, ...]` slices so the
    // exact blank-line separators survive the round trip.
    let mut parts: Vec<&str> = Vec::new();
    let mut last = 0;
    for separator in MARKDOWN_BLOCK_SEP_RE.find_iter(markdown) {
        parts.push(&markdown[last..separator.start()]);
        parts.push(separator.as_str());
        last = separator.end();
    }
    parts.push(&markdown[last..]);

    let mut output = String::with_capacity(markdown.len());
    let mut in_fence = false;
    for (index, part) in parts.iter().enumerate() {
        if index % 2 == 1 {
            output.push_str(part);
            continue;
        }
        let block = part;
        let fence_count = block.matches("```").count();
        // The fence lines themselves and anything inside an open fence are
        // code, not a stray OTSL table.
        let skip = in_fence || fence_count > 0;
        if fence_count % 2 == 1 {
            in_fence = !in_fence;
        }
        if skip || !OTSL_TAGS.iter().any(|tag| block.contains(tag)) {
            output.push_str(block);
            continue;
        }
        let converted = convert_otsl_to_html(block.trim());
        if converted.trim().is_empty() {
            output.push_str(block);
        } else {
            output.push_str(&converted);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_prompts_frame_the_document_instruction() {
        assert_eq!(TEXT_REGION_PROMPT, "Extract the text in the image.");
        assert_eq!(
            TABLE_REGION_PROMPT,
            "Parse the table in the image into OTSL."
        );
        assert!(FORMULA_REGION_PROMPT.starts_with("Identify the formula"));
        assert_eq!(
            key_information_extraction_prompt(
                "Please output the key information in JSON format according to the following schema:\n{\"date\": \"\"}"
            ),
            "Extract key information in the image\n\nPlease output the key information in JSON format according to the following schema:\n{\"date\": \"\"}"
        );
    }

    #[test]
    fn otsl_blocks_in_markdown_become_html_tables() {
        assert_eq!(
            finalize_markdown(r"A \( x \) B \[ y \]"),
            "A  $ x $ B  $$ y $$ "
        );
        let otsl = "<fcel>Item<fcel>Qty<nl><fcel>Tea<fcel>2<nl>";
        let markdown = format!("# Receipt\n\n{otsl}\n\nThat is all.");
        let converted = convert_markdown_otsl_tables(&markdown);
        assert!(converted.contains("<table>"));
        assert!(converted.contains("Tea"));
        assert!(!converted.contains("<fcel>"));
        // The non-table prose survives with its separators.
        assert!(converted.contains("# Receipt\n\n"));
        assert!(converted.ends_with("That is all."));
    }

    #[test]
    fn fenced_otsl_passes_through_untouched() {
        let markdown = "```text\n<fcel>a<nl>\n```\n\n<fcel>b<nl>";
        let converted = convert_markdown_otsl_tables(markdown);
        assert!(converted.contains("```text\n<fcel>a<nl>\n```"));
        assert!(converted.contains("<table>"));
    }

    #[test]
    fn markdown_without_otsl_tags_is_untouched() {
        let markdown = "# Doc\n\n| a | b |\n|---|---|\n\n```rust\nfn main() {}\n```";
        assert_eq!(convert_markdown_otsl_tables(markdown), markdown);
    }

    #[test]
    fn otsl_conversion_keeps_surrounding_prose() {
        let markdown = "intro\n\n<fcel>keep<nl>\n\noutro";
        let converted = convert_markdown_otsl_tables(markdown);
        assert!(converted.contains("<table>"));
        assert!(converted.contains("intro"));
        assert!(converted.contains("outro"));
    }

    #[test]
    fn otsl_conversion_preserves_separator_shapes() {
        let markdown = "<fcel>a<nl>\n\n\n<fcel>b<nl>";
        let converted = convert_markdown_otsl_tables(markdown);
        // Each block becomes its own table; the triple-newline separator
        // survives between them.
        assert_eq!(converted.matches("<table>").count(), 2);
        assert!(converted.contains("\n\n\n"));
    }
}
