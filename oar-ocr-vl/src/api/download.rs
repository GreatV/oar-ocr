//! Snapshot download of VL model checkpoints (feature `auto-download`).
//!
//! Built on [`oar_ocr_core::core::download::snapshot`], adding VL-specific
//! mirror routing (`resolve_remote`), layout checkpoint defaults, and
//! [`AnyPageParserPretrainedOptions`].

use crate::api::error::Error;
pub use oar_ocr_core::core::download::DownloadSource;
use std::path::PathBuf;

/// Default layout checkpoint downloaded for layout-composed models.
pub const DEFAULT_LAYOUT_REPO: &str = DEFAULT_LAYOUT_V4_REPO;

/// PP-DocLayoutV4 checkpoint repository.
pub const DEFAULT_LAYOUT_V4_REPO: &str = "PaddlePaddle/PP-DocLayoutV4_safetensors";

pub(super) const QWEN35_FILES: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "model.safetensors",
];

/// Download options for [`AnyPageParser::from_pretrained`](crate::AnyPageParser::from_pretrained).
///
/// Defaults download from ModelScope at the source's default revision, and
/// layout-composed models use [`DEFAULT_LAYOUT_REPO`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AnyPageParserPretrainedOptions {
    /// Decoder weight storage policy.
    pub quantization: crate::Quantization,
    /// Decoder KV cache storage policy.
    pub kv_cache_quantization: crate::KvCacheQuantization,
    /// Granite Docling acceleration options.
    pub granite_docling: crate::GraniteDoclingLoadOptions,
    /// GLM-OCR load options.
    pub glm: crate::GlmOcrLoadOptions,
    /// Jina OCR load options.
    pub jina: crate::jina_ocr::JinaOcrLoadOptions,
    /// DT-OCR region and page settings.
    pub dt_ocr: crate::DtOcrParseOptions,
    /// OpenOCRv2 checkpoint selection.
    pub openocrv2: crate::OpenOcrV2LoadOptions,
    /// Checkpoint source. OpenThai Markdown, Nemotron Parse, OCRia-1, OpenOCRv2, DT-OCR-1.0, VenusOCR, LightOnOCR-3, Infinity-Parser2-Flash, Typhoon OCR V2 and Chandra OCR 2 default to Hugging Face, and other models default to ModelScope.
    pub source: Option<DownloadSource>,
    /// Override the model revision. The Hugging Face defaults pin their release commits.
    pub revision: Option<String>,
    /// Layout checkpoint repo downloaded for layout-composed models. `None`
    /// means [`DEFAULT_LAYOUT_REPO`].
    pub layout: Option<String>,
    /// Use a local PP-DocLayout directory instead of downloading one.
    pub layout_dir: Option<PathBuf>,
    /// Compute dtype policy forwarded to model loading.
    pub dtype: crate::DTypePolicy,
}

impl AnyPageParserPretrainedOptions {
    /// Select decoder weight quantization when loading the model.
    pub fn with_quantization(mut self, quantization: crate::Quantization) -> Self {
        self.quantization = quantization;
        self
    }

    /// Select KV storage for supported single-sequence CUDA or Metal decoders.
    pub fn with_kv_cache_quantization(mut self, kv_quant: crate::KvCacheQuantization) -> Self {
        self.kv_cache_quantization = kv_quant;
        self
    }

    /// Set the Granite Docling acceleration options.
    pub fn with_granite_docling_options(
        mut self,
        options: crate::GraniteDoclingLoadOptions,
    ) -> Self {
        self.granite_docling = options;
        self
    }

    /// Set the GLM-OCR load options.
    pub fn with_glm_options(mut self, options: crate::GlmOcrLoadOptions) -> Self {
        self.glm = options;
        self
    }

    /// Set the DT-OCR region and page defaults.
    pub fn with_dt_ocr_options(mut self, options: crate::DtOcrParseOptions) -> Self {
        self.dt_ocr = options;
        self
    }

    /// Set the OpenOCRv2 load options.
    pub fn with_openocrv2_options(mut self, options: crate::OpenOcrV2LoadOptions) -> Self {
        self.openocrv2 = options;
        self
    }

    /// Set the Jina OCR load options.
    pub fn with_jina_options(mut self, options: crate::jina_ocr::JinaOcrLoadOptions) -> Self {
        self.jina = options;
        self
    }

    /// Download from a specific source.
    pub fn with_source(mut self, source: DownloadSource) -> Self {
        self.source = Some(source);
        self
    }

    /// Pin a specific revision for the model repos; the layout checkpoint
    /// always downloads at its source's default revision.
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = Some(revision.into());
        self
    }

    /// Download a different layout checkpoint repo for layout-composed models.
    pub fn with_layout(mut self, repo: impl Into<String>) -> Self {
        self.layout = Some(repo.into());
        self
    }

    /// Use a local layout directory instead of downloading one.
    pub fn with_layout_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.layout_dir = Some(dir.into());
        self
    }

    /// Require an explicit compute dtype when loading the model.
    pub fn with_dtype(mut self, dtype: candle_core::DType) -> Self {
        self.dtype = crate::DTypePolicy::Fixed(dtype);
        self
    }

    /// Set the compute dtype policy forwarded to model loading.
    pub fn with_dtype_policy(mut self, policy: crate::DTypePolicy) -> Self {
        self.dtype = policy;
        self
    }

    pub(crate) fn source(&self) -> DownloadSource {
        self.source.unwrap_or_default()
    }

    /// Directory-loading options carrying every model option set here. The
    /// pattern names every field, so a new option cannot be left out unnoticed.
    /// The caller resolves the layout directory.
    pub(crate) fn load_options(&self) -> super::any_page_parser::AnyPageParserLoadOptions {
        let Self {
            quantization,
            kv_cache_quantization,
            granite_docling,
            glm,
            jina,
            dt_ocr,
            openocrv2,
            dtype,
            source: _,
            revision: _,
            layout: _,
            layout_dir: _,
        } = self;
        super::any_page_parser::AnyPageParserLoadOptions::default()
            .with_quantization(*quantization)
            .with_kv_cache_quantization(*kv_cache_quantization)
            .with_granite_docling_options(granite_docling.clone())
            .with_glm_options(glm.clone())
            .with_jina_options(jina.clone())
            .with_dt_ocr_options(*dt_ocr)
            .with_openocrv2_options(*openocrv2)
            .with_dtype_policy(*dtype)
    }

    pub(crate) fn layout_repo(&self) -> &str {
        self.layout.as_deref().unwrap_or(DEFAULT_LAYOUT_REPO)
    }
}

/// Resolves which source and remote repo a download actually uses: ModelScope
/// aliases point at their verified mirror, and repos ModelScope lacks fall
/// back to Hugging Face with a log line.
fn resolve_remote(source: DownloadSource, repo: &str) -> (DownloadSource, String) {
    if source == DownloadSource::HuggingFace {
        return (source, repo.to_string());
    }
    // Arbitrary snapshot IDs are accepted; mirror rules apply to exact canonical IDs.
    if let Some(model) = super::any_page_parser::model_for_repo(repo) {
        if let Some(alias) = model.mirror() {
            return (source, alias.to_owned());
        }
        if model.huggingface_only() {
            tracing::info!("{repo} is not published on ModelScope; downloading from Hugging Face");
            return (DownloadSource::HuggingFace, repo.to_owned());
        }
    }
    (source, repo.to_string())
}

/// Download a model repository snapshot without loading its models.
///
/// Available with `auto-download`. All repository files are cached using the
/// same verification and immutable snapshots as VL checkpoints. `revision: None`
/// selects the source's default branch (`main` for Hugging Face, `master` for
/// ModelScope). If revision resolution fails, a previously cached snapshot for
/// that revision can be reused. No repository code is executed.
pub fn download_snapshot(
    source: DownloadSource,
    repo: &str,
    revision: Option<&str>,
) -> Result<PathBuf, Error> {
    snapshot(source, repo, revision)
}

/// Downloads (or reuses) the snapshot of `repo` at `revision` and returns
/// its directory in the cache.
pub(crate) fn snapshot(
    source: DownloadSource,
    repo: &str,
    revision: Option<&str>,
) -> Result<PathBuf, Error> {
    snapshot_with_files(source, repo, revision, &[])
}

/// Publish the model's inference assets in a separate cache directory. A complete
/// snapshot of the pinned commit can satisfy the same request.
pub(crate) fn snapshot_with_files(
    source: DownloadSource,
    repo: &str,
    revision: Option<&str>,
    required: &[&str],
) -> Result<PathBuf, Error> {
    let (source, remote) = resolve_remote(source, repo);
    oar_ocr_core::core::download::download_snapshot_from(source, repo, &remote, revision, required)
        .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretrained_options_forward_model_options_to_loading() {
        let load = AnyPageParserPretrainedOptions::default()
            .with_dtype(candle_core::DType::F16)
            .with_quantization(crate::Quantization::Q4)
            .with_kv_cache_quantization(crate::KvCacheQuantization::Q8)
            .with_layout_dir("layout")
            .with_dt_ocr_options(
                crate::DtOcrParseOptions::default()
                    .with_page_rules(false)
                    .with_generation(crate::DtOcrGenerationOptions::default().with_retry(false)),
            )
            .with_openocrv2_options(
                crate::OpenOcrV2LoadOptions::default()
                    .with_recognizer(crate::OpenOcrV2Recognizer::Ar),
            )
            .load_options();
        assert!(!load.dt_ocr.page_rules);
        assert!(!load.dt_ocr.generation.retry);
        assert_eq!(load.openocrv2.recognizer, crate::OpenOcrV2Recognizer::Ar);
        assert_eq!(
            load.dtype,
            crate::DTypePolicy::Fixed(candle_core::DType::F16)
        );
        assert_eq!(load.quantization, crate::Quantization::Q4);
        assert_eq!(load.kv_cache_quantization, crate::KvCacheQuantization::Q8);
        // `from_pretrained` resolves the layout directory itself.
        assert_eq!(load.layout_dir, None);
    }

    #[test]
    fn layout_repo_defaults_to_v4_and_accepts_an_override() {
        let options = AnyPageParserPretrainedOptions::default();
        assert_eq!(
            options.layout_repo(),
            "PaddlePaddle/PP-DocLayoutV4_safetensors"
        );
        assert_eq!(
            options.with_layout("custom/layout").layout_repo(),
            "custom/layout"
        );
    }

    #[test]
    fn modelscope_selection_resolves_aliases_and_falls_back() {
        // The verified mirror is used for the aliased repo.
        assert_eq!(
            resolve_remote(DownloadSource::ModelScope, "zai-org/GLM-OCR"),
            (DownloadSource::ModelScope, "ZhipuAI/GLM-OCR".to_string())
        );
        assert_eq!(
            resolve_remote(DownloadSource::ModelScope, "tencent/Youtu-Parsing-Omni"),
            (
                DownloadSource::ModelScope,
                "tencent-community/Youtu-Parsing-Omni".to_string()
            )
        );
        // Repos ModelScope lacks download from Hugging Face instead.
        for repo in [
            "inclusionAI/DT-OCR-1.0",
            "SoMarkAI/OXR-1.0",
            "tencent/HunyuanOCR",
            "tencent/WeVisDoc-2B",
            "tencent/WeVisDoc-4B",
        ] {
            assert_eq!(
                resolve_remote(DownloadSource::ModelScope, repo),
                (DownloadSource::HuggingFace, repo.to_string())
            );
        }
        // Everything else passes through, as does an explicit HF choice.
        assert_eq!(
            resolve_remote(DownloadSource::ModelScope, "PaddlePaddle/HPD-Parsing"),
            (
                DownloadSource::ModelScope,
                "PaddlePaddle/HPD-Parsing".to_string()
            )
        );
        assert_eq!(
            resolve_remote(DownloadSource::HuggingFace, "zai-org/GLM-OCR"),
            (DownloadSource::HuggingFace, "zai-org/GLM-OCR".to_string())
        );
    }
}
