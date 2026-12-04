//! Formula Recognition Predictor
//!
//! Recognizes mathematical formulas as LaTeX using PP-FormulaNet or UniMERNet.

use std::path::{Path, PathBuf};
use std::time::Instant;

use image::RgbImage;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::recognition::{
    PPFormulaNetModel, PPFormulaNetModelBuilder, UniMERNetModel, UniMERNetModelBuilder,
    pp_formulanet::PPFormulaNetPostprocessConfig, unimernet::UniMERNetPostprocessConfig,
};
use crate::processors::normalize_latex;

/// Formula recognition model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormulaModelKind {
    /// UniMERNet formula recognition model
    UniMERNet,
    /// PP-FormulaNet formula recognition model
    PPFormulaNet,
}

impl FormulaModelKind {
    /// Stable configuration spelling for this model family.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UniMERNet => "unimernet",
            Self::PPFormulaNet => "pp_formulanet",
        }
    }

    /// Infer model kind from a known model name or naming pattern.
    pub fn from_model_name(name: &str) -> Option<Self> {
        match name {
            "UniMERNet" => Some(Self::UniMERNet),
            "PP-FormulaNet-S"
            | "PP-FormulaNet-L"
            | "PP-FormulaNet_plus-S"
            | "PP-FormulaNet_plus-M"
            | "PP-FormulaNet_plus-L" => Some(Self::PPFormulaNet),
            _ => {
                let lower = name.to_lowercase().replace('_', "-");
                if lower.contains("unimernet") {
                    Some(Self::UniMERNet)
                } else if lower.contains("pp-formulanet") || lower.contains("ppformulanet") {
                    Some(Self::PPFormulaNet)
                } else {
                    None
                }
            }
        }
    }
}

impl AsRef<str> for FormulaModelKind {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::str::FromStr for FormulaModelKind {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "pp_formulanet" => Ok(Self::PPFormulaNet),
            "unimernet" => Ok(Self::UniMERNet),
            _ => Err(format!(
                "unknown formula model kind {value:?}; expected 'pp_formulanet' or 'unimernet'"
            )),
        }
    }
}

/// Configuration for formula recognition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaRecognitionConfig {
    /// Minimum confidence score threshold (default: 0.0)
    pub score_threshold: f32,
    /// Maximum formula length in tokens (default: 1536)
    pub max_length: usize,
    /// Recommended batch size for formula inference (default: 8)
    pub batch_size: usize,
}

impl Default for FormulaRecognitionConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.0,
            max_length: 1536,
            batch_size: 8,
        }
    }
}

impl FormulaRecognitionConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("max_length", self.max_length, 1)?;
        super::validate_min_usize("batch_size", self.batch_size, 1)
    }
}

/// Formula recognition prediction result.
#[derive(Debug, Clone)]
pub struct FormulaRecognitionResult {
    /// Recognized LaTeX formulas for each input image
    pub formulas: Vec<String>,
    /// Confidence scores for each formula (if available)
    pub scores: Vec<Option<f32>>,
}

#[derive(Debug)]
enum FormulaModel {
    PPFormulaNet(PPFormulaNetModel),
    UniMERNet(UniMERNetModel),
}

impl FormulaModel {
    fn preprocess(&self, images: Vec<RgbImage>) -> OcrResult<ndarray::Array4<f32>> {
        match self {
            Self::PPFormulaNet(m) => m.preprocess(images),
            Self::UniMERNet(m) => m.preprocess(images),
        }
    }

    fn infer(&self, batch: &ndarray::Array4<f32>) -> OcrResult<ndarray::Array2<i64>> {
        match self {
            Self::PPFormulaNet(m) => m.infer(batch),
            Self::UniMERNet(m) => m.infer(batch),
        }
    }

    fn filter_tokens(
        &self,
        token_ids: &ndarray::Array2<i64>,
        sos_token_id: i64,
        eos_token_id: i64,
        vocab_size: i64,
    ) -> Vec<Vec<u32>> {
        match self {
            Self::PPFormulaNet(_) => PPFormulaNetModel::filter_tokens(
                token_ids,
                &PPFormulaNetPostprocessConfig {
                    sos_token_id,
                    eos_token_id,
                    vocab_size,
                },
            ),
            Self::UniMERNet(_) => UniMERNetModel::filter_tokens(
                token_ids,
                &UniMERNetPostprocessConfig {
                    sos_token_id,
                    eos_token_id,
                    vocab_size,
                },
            ),
        }
    }
}

fn extract_special_token_ids(tokenizer: &Tokenizer) -> (i64, i64) {
    let sos = ["<s>", "[BOS]", "<bos>", "[CLS]"]
        .iter()
        .find_map(|&tok| tokenizer.token_to_id(tok))
        .map(i64::from)
        .unwrap_or_else(|| {
            tracing::warn!("BOS token not found in tokenizer vocabulary, using default value 0.");
            0
        });
    let eos = ["</s>", "[EOS]", "<eos>", "[SEP]"]
        .iter()
        .find_map(|&tok| tokenizer.token_to_id(tok))
        .map(i64::from)
        .unwrap_or_else(|| {
            tracing::warn!("EOS token not found in tokenizer vocabulary, using default value 2.");
            2
        });
    (sos, eos)
}

/// Formula recognition predictor backed by PP-FormulaNet or UniMERNet.
#[derive(Debug)]
pub struct FormulaRecognitionPredictor {
    model: FormulaModel,
    tokenizer: Tokenizer,
    sos_token_id: i64,
    eos_token_id: i64,
    config: FormulaRecognitionConfig,
}

impl FormulaRecognitionPredictor {
    pub fn builder() -> FormulaRecognitionPredictorBuilder {
        FormulaRecognitionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        self.config.batch_size
    }

    /// Predict LaTeX formulas in the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<FormulaRecognitionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict LaTeX formulas for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<FormulaRecognitionResult> {
        super::ensure_non_empty(images, "formula recognition")?;
        let batch_len = images.len();
        let owned: Vec<RgbImage> = images.iter().map(|&img| img.clone()).collect();

        let t_preprocess = Instant::now();
        let batch_tensor = self.model.preprocess(owned).map_err(|e| {
            OCRError::adapter_execution_error(
                "FormulaRecognitionPredictor",
                format!("preprocess (batch_size={batch_len})"),
                e,
            )
        })?;
        let preprocess_dur = t_preprocess.elapsed();
        let batch_shape = batch_tensor.shape().to_vec();

        let t_infer = Instant::now();
        let token_ids = self.model.infer(&batch_tensor).map_err(|e| {
            OCRError::adapter_execution_error(
                "FormulaRecognitionPredictor",
                format!("infer (batch_size={batch_len})"),
                e,
            )
        })?;
        let infer_dur = t_infer.elapsed();

        let t_decode = Instant::now();
        let vocab_size = self.tokenizer.get_vocab_size(true);
        let filtered_tokens = self.model.filter_tokens(
            &token_ids,
            self.sos_token_id,
            self.eos_token_id,
            vocab_size as i64,
        );

        let mut formulas = Vec::with_capacity(filtered_tokens.len());
        let mut scores = Vec::with_capacity(filtered_tokens.len());

        for (batch_idx, tokens) in filtered_tokens.iter().enumerate() {
            let slice = if tokens.len() > self.config.max_length {
                &tokens[..self.config.max_length]
            } else {
                tokens.as_slice()
            };

            if slice.iter().any(|&id| id >= vocab_size as u32) {
                tracing::warn!(
                    "Token id exceeds tokenizer vocab (vocab_size={vocab_size}); skipping formula."
                );
                formulas.push(String::new());
                scores.push(None);
                continue;
            }

            let latex = match self.tokenizer.decode(slice, true) {
                Ok(text) => normalize_latex(&text),
                Err(err) => {
                    tracing::warn!("Failed to decode tokens for batch {batch_idx}: {err}");
                    String::new()
                }
            };
            formulas.push(latex);
            scores.push(None);
        }

        if tracing::enabled!(tracing::Level::DEBUG) {
            let token_lens: Vec<usize> = filtered_tokens.iter().map(Vec::len).collect();
            tracing::debug!(
                "formula predictor: batch={}, tensor_shape={:?}, output_shape={:?}, token_lens={:?}, preprocess={:.1} ms, infer={:.1} ms, decode={:.1} ms",
                batch_len,
                batch_shape,
                token_ids.shape(),
                token_lens,
                preprocess_dur.as_secs_f64() * 1000.0,
                infer_dur.as_secs_f64() * 1000.0,
                t_decode.elapsed().as_secs_f64() * 1000.0,
            );
        }

        Ok(FormulaRecognitionResult { formulas, scores })
    }
}

/// Builder for [`FormulaRecognitionPredictor`].
#[derive(Debug, Clone)]
pub struct FormulaRecognitionPredictorBuilder {
    config: FormulaRecognitionConfig,
    ort_config: Option<OrtSessionConfig>,
    model_name: String,
    tokenizer_path: Option<PathBuf>,
    target_size: Option<(u32, u32)>,
    model_kind: Option<FormulaModelKind>,
}

impl FormulaRecognitionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: FormulaRecognitionConfig::default(),
            ort_config: None,
            model_name: "UniMERNet".to_string(),
            tokenizer_path: None,
            target_size: None,
            model_kind: None,
        }
    }

    pub fn with_config(mut self, config: FormulaRecognitionConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_ort_config(mut self, config: OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.config.score_threshold = threshold;
        self
    }

    pub fn max_length(mut self, max: usize) -> Self {
        self.config.max_length = max;
        self
    }

    pub fn batch_size(mut self, size: usize) -> Self {
        self.config.batch_size = size;
        self
    }

    pub fn model_name(mut self, name: &str) -> Self {
        self.model_name = name.to_string();
        self
    }

    pub fn tokenizer_path<P: AsRef<Path>>(mut self, path: P) -> Self {
        self.tokenizer_path = Some(path.as_ref().to_path_buf());
        self
    }

    pub fn target_size(mut self, width: u32, height: u32) -> Self {
        self.target_size = Some((width, height));
        self
    }

    pub fn model_kind(mut self, kind: FormulaModelKind) -> Self {
        self.model_kind = Some(kind);
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<FormulaRecognitionPredictor> {
        self.config.validate()?;
        let tokenizer_path = self.tokenizer_path.ok_or_else(|| {
            OCRError::missing_field("tokenizer_path", "FormulaRecognitionPredictor")
        })?;
        let tokenizer_path = super::resolve_asset_path(&tokenizer_path)?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let model_kind = match self.model_kind {
            Some(kind) => kind,
            None => FormulaModelKind::from_model_name(&self.model_name).ok_or_else(|| {
                OCRError::config_error_detailed(
                    "formula_recognition",
                    format!(
                        "Cannot infer formula model kind from '{}'; call model_kind() with FormulaModelKind::PPFormulaNet or FormulaModelKind::UniMERNet",
                        self.model_name
                    ),
                )
            })?,
        };

        let model = match model_kind {
            FormulaModelKind::PPFormulaNet => {
                let mut builder = PPFormulaNetModelBuilder::new();
                if let Some((w, h)) = self.target_size {
                    builder = builder.target_size(w, h);
                }
                if let Some(ort_cfg) = self.ort_config {
                    builder = builder.with_ort_config(ort_cfg);
                }
                FormulaModel::PPFormulaNet(builder.build(model_source)?)
            }
            FormulaModelKind::UniMERNet => {
                let mut builder = UniMERNetModelBuilder::new();
                if let Some((w, h)) = self.target_size {
                    builder = builder.target_size(w, h);
                }
                if let Some(ort_cfg) = self.ort_config {
                    builder = builder.with_ort_config(ort_cfg);
                }
                FormulaModel::UniMERNet(builder.build(model_source)?)
            }
        };

        let tokenizer =
            Tokenizer::from_file(&tokenizer_path).map_err(|err| OCRError::InvalidInput {
                message: format!(
                    "Failed to load tokenizer from {:?}: {}",
                    tokenizer_path, err
                ),
            })?;
        let (sos_token_id, eos_token_id) = extract_special_token_ids(&tokenizer);

        Ok(FormulaRecognitionPredictor {
            model,
            tokenizer,
            sos_token_id,
            eos_token_id,
            config: self.config,
        })
    }
}

impl Default for FormulaRecognitionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{FormulaModelKind, FormulaRecognitionPredictorBuilder};

    #[test]
    fn formula_model_kind_inference_rejects_unknown_names() {
        let builder = FormulaRecognitionPredictorBuilder::new();
        assert_eq!(builder.model_name, "UniMERNet");
        assert_eq!(
            FormulaModelKind::from_model_name("UniMERNet"),
            Some(FormulaModelKind::UniMERNet)
        );
        assert_eq!(
            FormulaModelKind::from_model_name("PP-FormulaNet_plus-L"),
            Some(FormulaModelKind::PPFormulaNet)
        );
        assert_eq!(FormulaModelKind::from_model_name("formula.onnx"), None);
        assert_eq!("pp_formulanet".parse(), Ok(FormulaModelKind::PPFormulaNet));
        assert!("mystery".parse::<FormulaModelKind>().is_err());
    }
}
