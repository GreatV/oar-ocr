//! Model-agnostic complete-page parsing and model-directory loading.

#[cfg(feature = "auto-download")]
use crate::api::download::AnyPageParserPretrainedOptions;
use crate::api::error::Error;
use crate::api::page_parser::PageParser;
use crate::api::recognition::{DocParserOptions, RecognitionBackend};
use crate::chandra_ocr::{ChandraOcr2, ChandraOcr2ParseOptions};
use crate::document::page::PageDocument;
use crate::dt_ocr::DtOcr;
use crate::glmocr::GlmOcr;
use crate::hpd_parsing::{HpdGenerationConfig, HpdParsing};
use crate::hunyuanocr::{HunyuanOcr, HunyuanOcrParseOptions};
use crate::infinity_parser2::{InfinityParser2, InfinityParser2ParseOptions};
use crate::jina_ocr::{JinaOcr, JinaOcrParseOptions};
use crate::layout::LayoutSource;
use crate::lighton_ocr::{LightOnOcr3, LightOnOcr3ParseOptions, LightOnOcr3Variant};
use crate::mineru::{MinerU, MinerUParseOptions};
use crate::mineru_diffusion::{MinerUDiffusion, MinerUDiffusionParseOptions};
use crate::minicpm_ocr::MiniCpmOcr;
use crate::monkeyocrv2::{MonkeyOcrV2, MonkeyOcrV2ParseOptions};
use crate::nemotron_parse::NemotronParse;
use crate::ocria::{Ocria, OcriaParseOptions};
use crate::openocrv2::OpenOcrV2;
use crate::ovisocr2::{OvisOcr2, OvisOcr2ParseOptions};
use crate::ovisocr3::{OvisOcr3, OvisOcr3ParseOptions};
use crate::oxr::Oxr;
use crate::paddleocr_vl::PaddleOcrVl;
use crate::pipeline::page_parser::{LayoutPageParser, LayoutPageParserOptions};
use crate::pp_doclayout::PpDocLayoutSource;
use crate::teleocr::TeleOcr;
use crate::typhoon_ocr::{TyphoonOcr2, TyphoonOcr2ParseOptions};
use crate::unlimited_ocr::{UnlimitedOcr, UnlimitedOcrParseOptions};
use crate::venusocr::VenusOcr;
use crate::wevisdoc::{WeVisDoc, WeVisDocParseOptions};
use crate::xiaomi_ocr::{XiaomiOcr, XiaomiOcrParseOptions};
use crate::youtu_parsing_omni::{YoutuParsingOmni, YoutuParsingOmniParseOptions};
use crate::{GraniteDocling, GraniteDoclingParseOptions};
use candle_core::Device;
use image::RgbImage;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Per-page knobs shared by every parser behind [`AnyPageParser`].
///
/// Each knob is optional: `None` keeps the wrapped parser's own default, and
/// `Some` overrides only that knob, leaving every model-specific option at its
/// default. `doc_parser` overrides apply to the layout-composed parsers.
///
/// - `max_new_tokens` maps to each model's generation budget:
///   `HpdGenerationConfig::max_new_tokens`, the `max_new_tokens` fields of the
///   model-native `*ParseOptions`, `MinerUParseOptions::max_tokens`, the
///   block-diffusion analog `MinerUDiffusionParseOptions::generation.gen_length`,
///   and `DocParserOptions::max_tokens` for the layout-composed models.
/// - `region_batch_size` overrides region batching where the parser
///   has it (`MinerUParseOptions::region_batch_size` and
///   [`LayoutPageParserOptions::region_batch_size`], zero treated as one) and
///   is ignored by parsers without region batching.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AnyPageParserOptions {
    /// Maximum number of tokens generated per page or region. `None` keeps the
    /// model default.
    pub max_new_tokens: Option<usize>,
    /// Maximum concurrent region batch size. `None` keeps the model default;
    /// parsers without region batching ignore this knob.
    pub region_batch_size: Option<usize>,
    /// Document overrides for layout-composed parsers. `max_new_tokens` takes
    /// precedence over the document token limit.
    pub doc_parser: DocParserOptions,
}

impl AnyPageParserOptions {
    /// Set document overrides for layout-composed parsers.
    pub fn with_doc_parser_options(mut self, options: DocParserOptions) -> Self {
        self.doc_parser = options;
        self
    }

    /// Override the generation budget for this page.
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = Some(max_new_tokens);
        self
    }

    /// Override the concurrent region batch size. Zero is treated as one.
    pub fn with_region_batch_size(mut self, size: usize) -> Self {
        self.region_batch_size = Some(size);
        self
    }
}

/// The checkpoint repository a model directory holds, one variant per
/// supported repo.
///
/// The [`as_str`](Self::as_str) IDs are the Hugging Face repo IDs exactly as
/// published; a new protocol version gets a new ID only when it ships as a
/// new repo. The same IDs drive auto-download. Loading from a directory
/// always names the model explicitly, because most of these models
/// are fine-tunes whose checkpoint configs match their public base models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnyPageParserModel {
    /// PaddlePaddle/HPD-Parsing.
    HpdParsing,
    /// tencent/HunyuanOCR (1.5 and 1.0 revisions).
    HunyuanOcr,
    /// jinaai/jina-ocr-v1.
    JinaOcr,
    /// opendatalab/MinerU2.5-2509-1.2B.
    MinerU2509,
    /// opendatalab/MinerU2.5-Pro-2605-1.2B.
    MinerUPro,
    /// opendatalab/MinerU-Diffusion-V1-0320-2.5B.
    MinerUDiffusion,
    /// openbmb/MiniCPM-OCR-1.0, with PP-DocLayout regions and reading order.
    MiniCpmOcr,
    /// zenosai/MonkeyOCRv2-S-Parsing.
    MonkeyOcrV2S,
    /// zenosai/MonkeyOCRv2-B-Parsing.
    MonkeyOcrV2B,
    /// nvidia/Nemotron-3.5-Parse.
    Nemotron35Parse,
    /// iapp/OpenThai2.0-OCR-Markdown.
    OpenThaiMarkdown,
    /// ATH-MaaS/OvisOCR2.
    OvisOcr2,
    /// ATH-MaaS/OvisOCR3, using its Markdown page protocol by default.
    OvisOcr3,
    /// SoMarkAI/OXR-1.0, with PP-DocLayout regions and OXR reading order.
    /// Weights are subject to SoMark's OXR License.
    Oxr,
    /// baidu/Unlimited-OCR-2.
    UnlimitedOcr2,
    /// tencent/WeVisDoc-2B.
    WeVisDoc2B,
    /// tencent/WeVisDoc-4B.
    WeVisDoc4B,
    /// SeerRay-Lab/Xiaomi-OCR-0.
    XiaomiOcr,
    /// PaddlePaddle/PaddleOCR-VL.
    PaddleOcrVl,
    /// PaddlePaddle/PaddleOCR-VL-1.5.
    PaddleOcrVl1_5,
    /// PaddlePaddle/PaddleOCR-VL-1.6.
    PaddleOcrVl1_6,
    /// zai-org/GLM-OCR.
    GlmOcr,
    /// XingChen-AGI/TeleOCR.
    TeleOcr,
    /// tencent/Youtu-Parsing-Omni (image and document parsing).
    YoutuParsingOmni,
    /// llamaindex/OCRia-1. Weights and system prompt are subject to the OCRia-1 Model and Code License.
    Ocria,
    /// inclusionAI/DT-OCR-1.0.
    DtOcr,
    /// flow3rdown/VenusOCR (VenusOCR 2.0).
    VenusOcr,
    /// iapp/OpenThai2.2-OCR-Markdown-20261127, with the OpenThai package's Markdown conventions.
    OpenThai22Markdown,
    /// lightonai/LightOnOCR-3-0.8B, in transcription mode.
    LightOnOcr3_0_8B,
    /// lightonai/LightOnOCR-3-1B, in transcription mode.
    LightOnOcr3_1B,
    /// lightonai/LightOnOCR-3-4B, in transcription mode.
    LightOnOcr3_4B,
    /// infly/Infinity-Parser2-Flash, with the doc2json prompt.
    InfinityParser2Flash,
    /// typhoon-ai/typhoon-ocr2-0.8b, full-page parsing. The weights are also subject to the OpenTyphoon
    /// Terms and Conditions (<https://opentyphoon.ai/tac>).
    TyphoonOcr2_0_8B,
    /// typhoon-ai/typhoon-ocr2-2b, full-page parsing. The weights are also subject to the OpenTyphoon
    /// Terms and Conditions (<https://opentyphoon.ai/tac>).
    TyphoonOcr2_2B,
    /// datalab-to/chandra-ocr-2, with the layout prompt. The weights are under a modified OpenRAIL-M license
    /// (research, personal use, and organizations under $2M in revenue or funding; no competitors of Datalab),
    /// whose terms also apply to the output; see [`ChandraOcr2`].
    ChandraOcr2,
    /// PaddlePaddle/PaddleOCR-VL-1.8, composed with PP-DocLayoutV4 by default.
    PaddleOcrVl1_8,
    /// ibm-granite/granite-docling-v2-2b.
    GraniteDoclingV2_2B,
    /// Yesianrohn/OpenOCRv2 with CTC (default) or autoregressive line recognition.
    OpenOcrV2,
}

/// Metadata for explicit Hub IDs. Pinned file sets apply only to the publisher's revision.
struct ModelSpec {
    repo: &'static str,
    #[cfg(feature = "auto-download")]
    download: DownloadSpec,
}

#[derive(Default)]
#[cfg(feature = "auto-download")]
struct DownloadSpec {
    layout: bool,
    mirror: Option<&'static str>,
    huggingface_only: bool,
    pinned: Option<(&'static str, &'static [&'static str])>,
}

macro_rules! model_specs {
    ($($model:ident => $repo:expr $(, $field:ident = $value:expr)*;)*) => {
        const MODELS: &[AnyPageParserModel] = &[$(AnyPageParserModel::$model),*];
        impl AnyPageParserModel {
            /// Every supported page parser model in canonical listing order.
            pub const ALL: &'static [Self] = MODELS;

            fn spec(self) -> ModelSpec {
                match self {
                    $(Self::$model => ModelSpec {
                        repo: $repo,
                        #[cfg(feature = "auto-download")]
                        download: DownloadSpec { $($field: $value,)* ..Default::default() },
                    },)*
                }
            }
        }
    };
}

model_specs! {
    HpdParsing => "PaddlePaddle/HPD-Parsing";
    HunyuanOcr => "tencent/HunyuanOCR", huggingface_only = true;
    JinaOcr => "jinaai/jina-ocr-v1";
    MinerU2509 => "opendatalab/MinerU2.5-2509-1.2B";
    MinerUPro => "opendatalab/MinerU2.5-Pro-2605-1.2B";
    MinerUDiffusion => "opendatalab/MinerU-Diffusion-V1-0320-2.5B";
    MiniCpmOcr => "openbmb/MiniCPM-OCR-1.0", layout = true;
    MonkeyOcrV2S => "zenosai/MonkeyOCRv2-S-Parsing";
    MonkeyOcrV2B => "zenosai/MonkeyOCRv2-B-Parsing";
    Nemotron35Parse => "nvidia/Nemotron-3.5-Parse",
        pinned = Some(("ea2e1fe486bea3e7d0d505df9bafa4ad562407a0", crate::nemotron_parse::INFERENCE_FILES));
    OpenThaiMarkdown => "iapp/OpenThai2.0-OCR-Markdown",
        pinned = Some(("b6d9c95c9542de44ab03744d56b841ed212035e3", crate::nemotron_parse::INFERENCE_FILES));
    OpenThai22Markdown => "iapp/OpenThai2.2-OCR-Markdown-20261127",
        pinned = Some(("a9357989091e4d70310d6fb29de5527b9febe825", crate::nemotron_parse::INFERENCE_FILES));
    Ocria => "llamaindex/OCRia-1",
        pinned = Some(("489f5fa8f63858545368b9aff44256bbea6e46bc", crate::ocria::INFERENCE_FILES));
    OpenOcrV2 => "Yesianrohn/OpenOCRv2",
        pinned = Some((crate::openocrv2::RELEASE, crate::openocrv2::INFERENCE_FILES));
    OvisOcr2 => "ATH-MaaS/OvisOCR2";
    OvisOcr3 => "ATH-MaaS/OvisOCR3";
    Oxr => "SoMarkAI/OXR-1.0", layout = true, huggingface_only = true;
    UnlimitedOcr2 => "baidu/Unlimited-OCR-2", mirror = Some("PaddlePaddle/Unlimited-OCR-2");
    GraniteDoclingV2_2B => "ibm-granite/granite-docling-v2-2b";
    WeVisDoc2B => "tencent/WeVisDoc-2B", huggingface_only = true;
    WeVisDoc4B => "tencent/WeVisDoc-4B", huggingface_only = true;
    XiaomiOcr => "SeerRay-Lab/Xiaomi-OCR-0";
    PaddleOcrVl => "PaddlePaddle/PaddleOCR-VL", layout = true;
    PaddleOcrVl1_5 => "PaddlePaddle/PaddleOCR-VL-1.5", layout = true;
    PaddleOcrVl1_6 => "PaddlePaddle/PaddleOCR-VL-1.6", layout = true;
    PaddleOcrVl1_8 => "PaddlePaddle/PaddleOCR-VL-1.8", layout = true;
    GlmOcr => "zai-org/GLM-OCR", layout = true, mirror = Some("ZhipuAI/GLM-OCR");
    TeleOcr => "XingChen-AGI/TeleOCR", layout = true;
    YoutuParsingOmni => "tencent/Youtu-Parsing-Omni", mirror = Some("tencent-community/Youtu-Parsing-Omni");
    DtOcr => "inclusionAI/DT-OCR-1.0", layout = true, huggingface_only = true,
        pinned = Some(("5013ff115d34528a2b99fe664cc7c03041f9bb15", crate::api::download::QWEN35_FILES));
    VenusOcr => "flow3rdown/VenusOCR", layout = true,
        pinned = Some(("bbbb04c4ef100513f3663a9553baf5045ee3a607", crate::venusocr::INFERENCE_FILES));
    LightOnOcr3_0_8B => LightOnOcr3Variant::V0_8B.repo_id(),
        pinned = Some(("36d8636925327c671bd8e479c517a004f7566bd9", crate::api::download::QWEN35_FILES));
    LightOnOcr3_1B => LightOnOcr3Variant::V1B.repo_id(),
        pinned = Some(("23d544085c886bbdace647bcfab91203299417e2", crate::lighton_ocr::PIXTRAL_INFERENCE_FILES));
    LightOnOcr3_4B => LightOnOcr3Variant::V4B.repo_id(),
        pinned = Some(("b71010f095dc3735de7ee6b9969bff8f8f50b39a", crate::api::download::QWEN35_FILES));
    InfinityParser2Flash => crate::infinity_parser2::REPO_ID,
        pinned = Some(("fd86b0c3ef936b483184c8fb25b4aa75d0c3fdb3", crate::api::download::QWEN35_FILES));
    TyphoonOcr2_0_8B => "typhoon-ai/typhoon-ocr2-0.8b",
        pinned = Some(("199b7b41f6ac6a65bdcc1c560d277f8a2c6e84d7", crate::api::download::QWEN35_FILES));
    TyphoonOcr2_2B => "typhoon-ai/typhoon-ocr2-2b",
        pinned = Some(("ed9f6e3e85c4737e6b6c67f932522afda6b927aa", crate::api::download::QWEN35_FILES));
    ChandraOcr2 => crate::chandra_ocr::REPO_ID,
        pinned = Some(("af93b47dba1b47b6640c86ccf487ed2260ab9a09", crate::chandra_ocr::INFERENCE_FILES));
}

impl AnyPageParserModel {
    /// Pages to send per `parse_document` request: 10 for Unlimited-OCR-2, its
    /// official SGLang page window, and 1 for models that parse pages independently.
    pub fn pages_per_request(&self) -> usize {
        match self {
            Self::UnlimitedOcr2 => 10,
            _ => 1,
        }
    }

    /// The canonical Hugging Face repo ID, for manifests and CLIs.
    pub fn as_str(self) -> &'static str {
        self.spec().repo
    }

    #[cfg(feature = "auto-download")]
    pub(super) fn mirror(self) -> Option<&'static str> {
        self.spec().download.mirror
    }
    #[cfg(feature = "auto-download")]
    pub(super) fn huggingface_only(self) -> bool {
        self.spec().download.huggingface_only
    }
}

#[cfg(feature = "auto-download")]
pub(super) fn model_for_repo(repo: &str) -> Option<AnyPageParserModel> {
    MODELS.iter().copied().find(|model| model.as_str() == repo)
}

impl fmt::Display for AnyPageParserModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AnyPageParserModel {
    type Err = Error;

    /// Parses a Hugging Face repo ID. Hub IDs are case-insensitive, so the
    /// comparison is too; an unknown ID lists every supported one.
    fn from_str(id: &str) -> Result<Self, Self::Err> {
        MODELS
            .iter()
            .copied()
            .find(|model| model.as_str().eq_ignore_ascii_case(id))
            .ok_or_else(|| {
                let valid = MODELS
                    .iter()
                    .map(|model| model.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                Error::config(format!("unknown model id {id:?}; valid ids: {valid}"))
            })
    }
}

/// Directory-loading options for [`AnyPageParser::from_dir_with_options`].
///
/// PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, DT-OCR-1.0 and VenusOCR require a
/// PP-DocLayout checkpoint in `layout_dir`. The checkpoint's `model_type`
/// selects the V2, V3 or V4 detector. Other models ignore `layout_dir`.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AnyPageParserLoadOptions {
    /// Decoder weight storage policy.
    pub quantization: crate::Quantization,
    /// Decoder KV cache storage policy.
    pub kv_cache_quantization: crate::KvCacheQuantization,
    /// PP-DocLayout checkpoint directory used by the layout-composed models.
    pub layout_dir: Option<PathBuf>,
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
    /// Compute dtype policy forwarded to model loading.
    pub dtype: crate::DTypePolicy,
}

impl AnyPageParserLoadOptions {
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

    /// Runtime policy for the recognition model. The pattern names every field,
    /// so a new option cannot be left out of the forwarding unnoticed.
    fn runtime(&self, device: Device) -> crate::RuntimeConfig {
        let Self {
            quantization,
            kv_cache_quantization,
            dtype,
            layout_dir: _,
            granite_docling: _,
            glm: _,
            jina: _,
            dt_ocr: _,
            openocrv2: _,
        } = self;
        crate::RuntimeConfig::new(device)
            .with_dtype_policy(*dtype)
            .with_quantization(*quantization)
            .with_kv_cache_quantization(*kv_cache_quantization)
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

    /// Set the PP-DocLayout directory used by the layout-composed models.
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
}

/// A complete-page parser that dispatches to any of the crate's parsers.
///
/// Every supported model parses through the same [`PageParser`] contract
/// behind this enum, so callers can pick a parser at runtime — from a config
/// file, CLI flag, or benchmark manifest — without writing per-model dispatch.
/// Convert an already-loaded model with [`From`], or load one from its model
/// directory with [`from_dir`](Self::from_dir), naming its repository ID
/// explicitly. `AnyPageParserOptions` carries the knobs the parsers
/// share and leaves every other model-specific option at its default.
///
/// ```no_run
/// use oar_ocr_vl::{
///     AnyPageParser, AnyPageParserOptions, LayoutPageParser, PageParser,
///     PaddleOcrVl, PpDocLayoutV4,
/// };
/// use oar_ocr_vl::utils::{image::load_image, parse_device};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let device = parse_device("cpu")?;
/// let layout = PpDocLayoutV4::from_dir("PaddlePaddle/PP-DocLayoutV4_safetensors", device.clone())?;
/// let backend = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.8", device)?;
/// let parser = AnyPageParser::from(LayoutPageParser::new(layout, backend));
/// let image = load_image("document.jpg")?;
/// let page = parser.parse_page(&image, &AnyPageParserOptions::default())?;
/// # let _ = page;
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
pub enum AnyPageParser {
    /// HPD-Parsing model-native hierarchical full-page parsing.
    HpdParsing(Box<HpdParsing>),
    /// HunyuanOCR model-native prompt-driven parsing.
    HunyuanOcr(Box<HunyuanOcr>),
    /// jina-ocr-v1 end-to-end page parsing.
    JinaOcr(Box<JinaOcr>),
    /// MinerU2.5 / MinerU2.5-Pro two-step parsing.
    MinerU(Box<MinerU>),
    /// MinerU-Diffusion block-diffusion two-step parsing.
    MinerUDiffusion(Box<MinerUDiffusion>),
    /// MiniCPM-OCR recognition over PP-DocLayout regions.
    MiniCpmOcr(Box<LayoutPageParser<PpDocLayoutSource, MiniCpmOcr>>),
    /// MonkeyOCRv2 model-native parsing.
    MonkeyOcrV2(Box<MonkeyOcrV2>),
    /// Native visual-prefix parser for Nemotron and OpenThai Markdown.
    NemotronParse(Box<NemotronParse>),
    /// OvisOCR2 end-to-end page parsing.
    OvisOcr2(Box<OvisOcr2>),
    /// OvisOCR3 end-to-end Markdown page parsing.
    OvisOcr3(Box<OvisOcr3>),
    /// OCRia-1 end-to-end Markdown page parsing.
    Ocria(Box<Ocria>),
    /// OXR recognition over PP-DocLayout regions; the official D-FINE is not used.
    Oxr(Box<LayoutPageParser<PpDocLayoutSource, Oxr>>),
    /// Unlimited-OCR-2 end-to-end page parsing.
    UnlimitedOcr(Box<UnlimitedOcr>),
    /// WeVisDoc end-to-end page parsing.
    WeVisDoc(Box<WeVisDoc>),
    /// Xiaomi-OCR-0 end-to-end page parsing.
    XiaomiOcr(Box<XiaomiOcr>),
    /// PaddleOCR-VL over a native PP-DocLayout layout source.
    PaddleOcrVl(Box<LayoutPageParser<PpDocLayoutSource, PaddleOcrVl>>),
    /// GLM-OCR over a native PP-DocLayout layout source.
    GlmOcr(Box<LayoutPageParser<PpDocLayoutSource, GlmOcr>>),
    /// TeleOCR over a native PP-DocLayout layout source.
    TeleOcr(Box<LayoutPageParser<PpDocLayoutSource, TeleOcr>>),
    /// Youtu-Parsing-Omni model-native JSON page parsing.
    YoutuParsingOmni(Box<YoutuParsingOmni>),
    /// DT-OCR-1.0 with external layout detection.
    DtOcr(Box<LayoutPageParser<PpDocLayoutSource, DtOcr>>),
    VenusOcr(Box<LayoutPageParser<PpDocLayoutSource, VenusOcr>>),
    /// LightOnOCR-3 end-to-end page transcription.
    LightOnOcr3(Box<LightOnOcr3>),
    /// Infinity-Parser2-Flash end-to-end layout JSON page parsing.
    InfinityParser2(Box<InfinityParser2>),
    /// Typhoon OCR V2 end-to-end layout JSON page parsing.
    TyphoonOcr2(Box<TyphoonOcr2>),
    /// Chandra OCR 2 end-to-end HTML layout page parsing.
    ChandraOcr2(Box<ChandraOcr2>),
    /// Granite Docling native DocLang parsing.
    GraniteDocling(Box<GraniteDocling>),
    /// OpenOCRv2 contour detection and line recognition.
    OpenOcrV2(Box<OpenOcrV2>),
}

// Keep conversions and page dispatch together so each backend uses the same
// native options whether loaded from a directory or supplied by the caller.
macro_rules! parser_dispatch {
    (native: $($native:ident => $options:ident),*; layout: $($backend:ident),*) => {
        $(impl From<$native> for AnyPageParser {
            fn from(model: $native) -> Self { Self::$native(Box::new(model)) }
        })*
        $(impl<L: LayoutSource + Into<PpDocLayoutSource>> From<LayoutPageParser<L, $backend>> for AnyPageParser {
            fn from(model: LayoutPageParser<L, $backend>) -> Self { Self::$backend(Box::new(model.into_layout())) }
        })*
        impl PageParser for AnyPageParser {
            type Options = AnyPageParserOptions;

            fn parse_document(
                &self,
                images: &[RgbImage],
                options: &Self::Options,
            ) -> Result<crate::DocumentOutput, Error> {
                match self {
                    Self::UnlimitedOcr(model) => {
                        model.parse_document(images, &unlimited_ocr_options(options))
                    }
                    _ => images
                        .iter()
                        .map(|image| self.parse_page(image, options))
                        .collect::<Result<Vec<_>, _>>()
                        .map(crate::DocumentOutput::from_pages),
                }
            }

            fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
                match self {
                    $(Self::$native(model) => parser_dispatch!(@page model, image, options, $options),)*
                    $(Self::$backend(model) => model.parse_page(image, &layout_options(options)),)*
                }
            }
        }
    };
    (@page $model:ident, $image:ident, $options:ident, unified) => { $model.parse_page($image, $options) };
    (@page $model:ident, $image:ident, $options:ident, mineru) => {{
        let mut native = mineru_options($options);
        if $options.region_batch_size.is_none() {
            native.region_batch_size = native.region_batch_size.max($model.recommended_region_batch_size());
        }
        $model.parse_page($image, &native)
    }};
    (@page $model:ident, $image:ident, $options:ident, $native:ident) => {
        $model.parse_page($image, &$native($options))
    };
}

parser_dispatch! {
    native:
        HpdParsing => hpd_options, HunyuanOcr => hunyuan_options, JinaOcr => jina_options,
        MinerU => mineru, MinerUDiffusion => mineru_diffusion_options, MonkeyOcrV2 => monkeyocrv2_options,
        NemotronParse => unified, Ocria => ocria_options, OpenOcrV2 => unified, OvisOcr2 => ovisocr2_options,
        OvisOcr3 => ovisocr3_options, UnlimitedOcr => unlimited_ocr_options, WeVisDoc => wevisdoc_options,
        XiaomiOcr => xiaomi_options, YoutuParsingOmni => youtu_options, LightOnOcr3 => lighton_ocr_options,
        InfinityParser2 => infinity_parser2_options, TyphoonOcr2 => typhoon_ocr2_options,
        ChandraOcr2 => chandra_ocr2_options, GraniteDocling => granite_options;
    layout: MiniCpmOcr, Oxr, PaddleOcrVl, GlmOcr, TeleOcr, DtOcr, VenusOcr
}

impl AnyPageParser {
    /// Loads the named parser from a model directory.
    ///
    /// The model is always named explicitly by its Hugging Face repo ID (see
    /// [`AnyPageParserModel`]) — most supported models are fine-tunes whose
    /// checkpoint configs match their public base models, so the directory
    /// cannot be identified reliably on its own. The parser loads through its own
    /// `from_dir` with its own defaults. Layout-composed models (PaddleOCR-VL,
    /// GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, DT-OCR-1.0 and VenusOCR) additionally need a PP-DocLayout directory, which
    /// [`from_dir_with_options`](Self::from_dir_with_options) accepts.
    pub fn from_dir(
        model: AnyPageParserModel,
        model_dir: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Error> {
        Self::from_dir_with_options(
            model,
            model_dir,
            device,
            &AnyPageParserLoadOptions::default(),
        )
    }

    /// Loads the named parser from a model directory with loading options.
    ///
    /// See [`from_dir`](Self::from_dir); the options carry the PP-DocLayout
    /// directory required by the layout-composed models.
    ///
    /// ```no_run
    /// use candle_core::Device;
    /// use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // PaddleOCR-VL composes an external PP-DocLayout detector.
    /// let options = AnyPageParserLoadOptions::default()
    ///     .with_layout_dir("PaddlePaddle/PP-DocLayoutV4_safetensors");
    /// let parser = AnyPageParser::from_dir_with_options(
    ///     AnyPageParserModel::PaddleOcrVl1_8,
    ///     "PaddlePaddle/PaddleOCR-VL-1.8",
    ///     Device::Cpu,
    ///     &options,
    /// )?;
    /// # let _ = parser;
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_dir_with_options(
        model: AnyPageParserModel,
        model_dir: impl AsRef<Path>,
        device: Device,
        options: &AnyPageParserLoadOptions,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        let runtime = options.runtime(device.clone());
        let load_layout = || {
            PpDocLayoutSource::from_dir_with_runtime(
                required_layout_dir(options, model)?,
                crate::RuntimeConfig::new(device.clone()).with_dtype_policy(options.dtype),
            )
        };
        // Sibling variants of one family share its loader; the loaders tell
        // revisions apart from the directory's own config structure, which the
        // ID has already vouched for.
        use AnyPageParserModel as Id;
        Ok(match model {
            Id::HpdParsing => HpdParsing::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::HunyuanOcr => HunyuanOcr::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::JinaOcr => {
                JinaOcr::from_dir_with_options(model_dir, runtime, options.jina.clone())?.into()
            }
            Id::MinerU2509 | Id::MinerUPro => {
                MinerU::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::MinerUDiffusion => {
                MinerUDiffusion::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::MiniCpmOcr => LayoutPageParser::new(
                load_layout()?,
                MiniCpmOcr::from_dir_with_runtime(model_dir, runtime)?,
            )
            .into(),
            Id::MonkeyOcrV2S | Id::MonkeyOcrV2B => {
                MonkeyOcrV2::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::Nemotron35Parse | Id::OpenThaiMarkdown => {
                NemotronParse::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::OpenThai22Markdown => NemotronParse::from_dir_with_runtime(model_dir, runtime)?
                .with_output(crate::nemotron_parse::NemotronParseOutput::OpenThai)
                .into(),
            Id::Ocria => Ocria::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::OpenOcrV2 => {
                OpenOcrV2::from_dir_with_options(model_dir, runtime, options.openocrv2)?.into()
            }
            Id::OvisOcr2 => OvisOcr2::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::OvisOcr3 => OvisOcr3::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::Oxr => LayoutPageParser::new(
                load_layout()?,
                Oxr::from_dir_with_runtime(model_dir, runtime)?,
            )
            .into(),
            Id::UnlimitedOcr2 => UnlimitedOcr::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::GraniteDoclingV2_2B => GraniteDocling::from_dir_with_options(
                model_dir,
                runtime,
                options.granite_docling.clone(),
            )?
            .into(),
            Id::WeVisDoc2B | Id::WeVisDoc4B => {
                WeVisDoc::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::XiaomiOcr => XiaomiOcr::from_dir_with_runtime(model_dir, runtime)?.into(),
            Id::YoutuParsingOmni => {
                YoutuParsingOmni::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::PaddleOcrVl | Id::PaddleOcrVl1_5 | Id::PaddleOcrVl1_6 | Id::PaddleOcrVl1_8 => {
                LayoutPageParser::new(
                    load_layout()?,
                    PaddleOcrVl::from_dir_with_runtime(model_dir, runtime)?,
                )
                .into()
            }
            Id::GlmOcr => LayoutPageParser::new(
                load_layout()?,
                GlmOcr::from_dir_with_options(model_dir, runtime, options.glm.clone())?,
            )
            .into(),
            Id::TeleOcr => LayoutPageParser::new(
                load_layout()?,
                TeleOcr::from_dir_with_runtime(model_dir, runtime)?,
            )
            .into(),
            Id::DtOcr => LayoutPageParser::new(
                load_layout()?,
                DtOcr::from_dir_with_runtime(model_dir, runtime)?.with_options(options.dt_ocr),
            )
            .into(),
            Id::VenusOcr => LayoutPageParser::new(
                load_layout()?,
                VenusOcr::from_dir_with_runtime(model_dir, runtime)?,
            )
            .into(),
            Id::LightOnOcr3_0_8B => {
                LightOnOcr3::from_dir_with_runtime(model_dir, LightOnOcr3Variant::V0_8B, runtime)?
                    .into()
            }
            Id::LightOnOcr3_1B => {
                LightOnOcr3::from_dir_with_runtime(model_dir, LightOnOcr3Variant::V1B, runtime)?
                    .into()
            }
            Id::LightOnOcr3_4B => {
                LightOnOcr3::from_dir_with_runtime(model_dir, LightOnOcr3Variant::V4B, runtime)?
                    .into()
            }
            Id::InfinityParser2Flash => {
                InfinityParser2::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::TyphoonOcr2_0_8B | Id::TyphoonOcr2_2B => {
                TyphoonOcr2::from_dir_with_runtime(model_dir, runtime)?.into()
            }
            Id::ChandraOcr2 => ChandraOcr2::from_dir_with_runtime(model_dir, runtime)?.into(),
        })
    }
}

#[cfg(feature = "auto-download")]
impl AnyPageParser {
    /// Downloads the named model's checkpoint and loads it.
    ///
    /// The checkpoint repo — named by the model's Hugging Face ID — is
    /// downloaded into the cache under `$OAR_HOME/models/<org>/<name>/<commit>`
    /// (default `~/.oar`) when it is not already there: the requested
    /// revision resolves to an immutable commit, every file is verified
    /// against the hashes the source API publishes, and the snapshot is
    /// published only once complete. The layout checkpoint uses its source's
    /// default revision.
    /// OpenThai Markdown, Nemotron Parse, OCRia-1, OpenOCRv2, DT-OCR-1.0, VenusOCR, LightOnOCR-3, Infinity-Parser2-Flash, Typhoon OCR V2 and Chandra OCR 2 default to pinned Hugging Face releases. Other models default to ModelScope. The
    /// layout-composed models (PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, DT-OCR-1.0, VenusOCR) also download
    /// PP-DocLayoutV4 ([`crate::DEFAULT_LAYOUT_REPO`]) unless the options name another layout repo or point at a local layout directory. Loading then goes
    /// through [`from_dir`](Self::from_dir) with each model's own defaults.
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use candle_core::Device;
    /// use oar_ocr_vl::{AnyPageParser, AnyPageParserModel, AnyPageParserPretrainedOptions};
    ///
    /// let parser = AnyPageParser::from_pretrained(
    ///     AnyPageParserModel::PaddleOcrVl1_8,
    ///     Device::Cpu,
    ///     &AnyPageParserPretrainedOptions::default(),
    /// )?;
    /// # let _ = parser;
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "auto-download")]
    pub fn from_pretrained(
        model: AnyPageParserModel,
        device: Device,
        options: &AnyPageParserPretrainedOptions,
    ) -> Result<Self, Error> {
        use crate::api::download::DownloadSource;
        // A pinned release comes from its publisher's Hugging Face repository with the files inference reads.
        let pinned = model.spec().download.pinned;
        let release = pinned.map(|(commit, _)| commit);
        let source = match (options.source, release) {
            (None, Some(_)) => DownloadSource::HuggingFace,
            _ => options.source(),
        };
        let revision = match source {
            DownloadSource::HuggingFace => options.revision.as_deref().or(release),
            _ => options.revision.as_deref(),
        };
        let mut load_options = options.load_options();
        let model_dir = match pinned {
            _ if model == AnyPageParserModel::OpenOcrV2 => {
                OpenOcrV2::validate_runtime(&load_options.runtime(device.clone()))?;
                crate::api::download::snapshot_with_files(
                    source,
                    model.as_str(),
                    revision,
                    options.openocrv2.recognizer.inference_files(),
                )?
            }
            Some((_, files)) if revision == release && source == DownloadSource::HuggingFace => {
                crate::api::download::snapshot_with_files(source, model.as_str(), revision, files)?
            }
            _ => crate::api::download::snapshot(source, model.as_str(), revision)?,
        };
        if model.spec().download.layout {
            // The layout checkpoint always uses its source's default
            // revision; a pinned model revision never applies to it.
            let layout_dir = match &options.layout_dir {
                Some(dir) => dir.clone(),
                None => crate::api::download::snapshot(source, options.layout_repo(), None)?,
            };
            load_options = load_options.with_layout_dir(layout_dir);
        }
        Self::from_dir_with_options(model, &model_dir, device, &load_options)
    }
}

/// Returns the configured layout directory for a layout-composed model,
/// before any weights load, or explains how to provide one.
fn required_layout_dir(
    options: &AnyPageParserLoadOptions,
    model: AnyPageParserModel,
) -> Result<&Path, Error> {
    options.layout_dir.as_deref().ok_or_else(|| {
        Error::config(format!(
            "{model} parses with an external layout detector; pass a PP-DocLayout directory \
             with AnyPageParserLoadOptions::with_layout_dir"
        ))
    })
}

macro_rules! token_limit_options {
    ($($name:ident => $options:ty),* $(,)?) => {
        $(fn $name(unified: &AnyPageParserOptions) -> $options {
            let mut options = <$options>::default();
            if let Some(limit) = unified.max_new_tokens { options.max_new_tokens = limit; }
            options
        })*
    };
}

token_limit_options! {
    hpd_options => HpdGenerationConfig,
    hunyuan_options => HunyuanOcrParseOptions,
    jina_options => JinaOcrParseOptions,
    monkeyocrv2_options => MonkeyOcrV2ParseOptions,
    ovisocr2_options => OvisOcr2ParseOptions,
    ovisocr3_options => OvisOcr3ParseOptions,
    ocria_options => OcriaParseOptions,
    lighton_ocr_options => LightOnOcr3ParseOptions,
    infinity_parser2_options => InfinityParser2ParseOptions,
    typhoon_ocr2_options => TyphoonOcr2ParseOptions,
    chandra_ocr2_options => ChandraOcr2ParseOptions,
    wevisdoc_options => WeVisDocParseOptions,
    xiaomi_options => XiaomiOcrParseOptions,
    granite_options => GraniteDoclingParseOptions,
    youtu_options => YoutuParsingOmniParseOptions,
}

fn mineru_options(options: &AnyPageParserOptions) -> MinerUParseOptions {
    let mut model_options = MinerUParseOptions::default();
    if let Some(max_new_tokens) = options.max_new_tokens {
        model_options.max_tokens = max_new_tokens;
    }
    if let Some(region_batch_size) = options.region_batch_size {
        model_options.region_batch_size = region_batch_size;
    }
    model_options
}

fn mineru_diffusion_options(options: &AnyPageParserOptions) -> MinerUDiffusionParseOptions {
    let mut model_options = MinerUDiffusionParseOptions::default();
    if let Some(max_new_tokens) = options.max_new_tokens {
        let block = model_options.generation.block_length.max(1);
        model_options.generation.gen_length = if max_new_tokens == 0 {
            0
        } else {
            max_new_tokens.div_ceil(block).saturating_mul(block)
        };
    }
    model_options
}

fn unlimited_ocr_options(options: &AnyPageParserOptions) -> UnlimitedOcrParseOptions {
    let mut model_options = UnlimitedOcrParseOptions::default();
    if let Some(max_new_tokens) = options.max_new_tokens {
        model_options.generation = model_options.generation.with_max_new_tokens(max_new_tokens);
    }
    model_options
}

/// Pass explicit unified overrides to the composed parser.
fn layout_options(options: &AnyPageParserOptions) -> LayoutPageParserOptions {
    let mut document = options.doc_parser.clone();
    if let Some(max_new_tokens) = options.max_new_tokens {
        document = document.with_max_tokens(max_new_tokens);
    }
    let mut model_options = LayoutPageParserOptions::default().with_doc_parser_options(document);
    if let Some(region_batch_size) = options.region_batch_size {
        model_options = model_options.with_region_batch_size(region_batch_size);
    }
    model_options
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::generation::GenerationOptions;
    use crate::api::recognition::RecognitionTask;
    use crate::doc_parser::DocParserConfig;
    use crate::layout::LayoutDetections;
    use std::cell::Cell;

    #[test]
    fn layout_composed_models_load_the_selected_layout_before_recognition() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"unknown_layout"}"#,
        )
        .unwrap();
        let options = AnyPageParserLoadOptions::default().with_layout_dir(dir.path());
        for model in [
            AnyPageParserModel::PaddleOcrVl,
            AnyPageParserModel::PaddleOcrVl1_5,
            AnyPageParserModel::PaddleOcrVl1_6,
            AnyPageParserModel::PaddleOcrVl1_8,
            AnyPageParserModel::GlmOcr,
            AnyPageParserModel::TeleOcr,
            AnyPageParserModel::MiniCpmOcr,
            AnyPageParserModel::Oxr,
            AnyPageParserModel::DtOcr,
            AnyPageParserModel::VenusOcr,
        ] {
            let missing = AnyPageParser::from_dir(model, dir.path(), Device::Cpu)
                .err()
                .unwrap()
                .to_string();
            assert!(
                missing.contains(model.as_str()) && missing.contains("with_layout_dir"),
                "{missing}"
            );
            let unsupported =
                AnyPageParser::from_dir_with_options(model, dir.path(), Device::Cpu, &options)
                    .err()
                    .unwrap()
                    .to_string();
            assert!(
                unsupported.contains("unsupported PP-DocLayout model_type")
                    && unsupported.contains("unknown_layout")
            );
        }
    }

    #[test]
    fn model_ids_round_trip_and_unknown_ids_list_the_valid_ones() {
        assert_eq!(
            "inclusionai/dt-ocr-1.0"
                .parse::<AnyPageParserModel>()
                .unwrap(),
            AnyPageParserModel::DtOcr
        );
        assert_eq!(AnyPageParserModel::DtOcr.as_str(), "inclusionAI/DT-OCR-1.0");
        for model in MODELS {
            let id = model.as_str();
            assert_eq!(model.to_string(), id);
            assert_eq!(&id.parse::<AnyPageParserModel>().unwrap(), model);
        }
        assert_eq!(
            "tencent/wevisdoc-4b".parse::<AnyPageParserModel>().unwrap(),
            AnyPageParserModel::WeVisDoc4B
        );
        let error = "a/b".parse::<AnyPageParserModel>().unwrap_err().to_string();
        assert!(error.contains("unknown model id \"a/b\""));
        assert!(MODELS.iter().all(|m| error.contains(m.as_str())));
    }

    #[test]
    fn unified_knobs_preserve_defaults_and_override_mapped_fields() {
        let default = AnyPageParserOptions::default();
        assert_eq!(
            hpd_options(&default).max_new_tokens,
            HpdGenerationConfig::default().max_new_tokens
        );
        assert_eq!(
            mineru_options(&default).max_tokens,
            MinerUParseOptions::default().max_tokens
        );
        assert_eq!(
            mineru_diffusion_options(&default).generation.gen_length,
            MinerUDiffusionParseOptions::default().generation.gen_length
        );
        assert_eq!(
            unlimited_ocr_options(&default).generation.max_new_tokens,
            None
        );

        let custom = AnyPageParserOptions::default()
            .with_max_new_tokens(777)
            .with_region_batch_size(5);
        assert_eq!(hpd_options(&custom).max_new_tokens, 777);
        assert_eq!(
            hpd_options(&custom).use_mtp,
            HpdGenerationConfig::default().use_mtp
        );
        assert_eq!(hunyuan_options(&custom).max_new_tokens, 777);
        assert_eq!(ocria_options(&custom).max_new_tokens, 777);
        let mineru = mineru_options(&custom);
        assert_eq!((mineru.max_tokens, mineru.region_batch_size), (777, 5));
        assert_eq!(mineru_diffusion_options(&custom).generation.gen_length, 800);
        assert_eq!(
            unlimited_ocr_options(&custom).generation.max_new_tokens,
            Some(777)
        );
    }

    #[test]
    fn layout_options_forward_defaults_and_overrides_to_real_parse() {
        struct EmptyLayout;
        impl LayoutSource for EmptyLayout {
            fn detect(&self, _: &RgbImage) -> Result<LayoutDetections, Error> {
                Ok(LayoutDetections::new(Vec::new()))
            }
        }
        #[derive(Default)]
        struct RecordingBackend {
            max_new_tokens: Cell<usize>,
        }
        impl RecognitionBackend for RecordingBackend {
            fn recognize(
                &self,
                _: RgbImage,
                _: RecognitionTask,
                _: usize,
            ) -> Result<String, Error> {
                Ok(String::new())
            }
            fn recognize_with_options(
                &self,
                _: RgbImage,
                _: RecognitionTask,
                options: &GenerationOptions,
            ) -> Result<String, Error> {
                self.max_new_tokens.set(options.max_new_tokens);
                Ok("whole page".into())
            }
        }
        let parser = LayoutPageParser::with_config(
            EmptyLayout,
            RecordingBackend::default(),
            DocParserConfig {
                max_tokens: 1234,
                ..Default::default()
            },
        )
        .with_region_batch_size(3);

        let def = layout_options(&AnyPageParserOptions::default());
        assert!(
            def.config.is_none()
                && def.doc_parser.max_tokens.is_none()
                && def.region_batch_size.is_none()
        );
        let custom = layout_options(
            &AnyPageParserOptions::default()
                .with_doc_parser_options(
                    DocParserOptions::default()
                        .with_max_tokens(333)
                        .with_skip_auxiliary_regions(false)
                        .with_auxiliary_labels(Vec::new())
                        .with_markdown_ignore_labels(Vec::new()),
                )
                .with_max_new_tokens(555)
                .with_region_batch_size(5),
        );
        assert_eq!(
            (
                custom.doc_parser.max_tokens,
                custom.doc_parser.skip_auxiliary_regions,
                custom.region_batch_size
            ),
            (Some(555), Some(false), Some(5))
        );
        assert!(
            custom
                .doc_parser
                .auxiliary_labels
                .as_ref()
                .unwrap()
                .is_empty()
        );

        let image = RgbImage::new(100, 100);
        assert_eq!(parser.parse_page(&image, &def).unwrap().blocks.len(), 1);
        assert_eq!(parser.backend().max_new_tokens.get(), 1234);
        parser.parse_page(&image, &custom).unwrap();
        assert_eq!(parser.backend().max_new_tokens.get(), 555);
    }

    #[test]
    fn load_options_forward_every_runtime_policy() {
        let options = AnyPageParserLoadOptions::default()
            .with_dtype(candle_core::DType::F16)
            .with_quantization(crate::Quantization::Q8)
            .with_kv_cache_quantization(crate::KvCacheQuantization::Q8);
        let runtime = options.runtime(Device::Cpu);
        assert_eq!(
            runtime.dtype,
            crate::DTypePolicy::Fixed(candle_core::DType::F16)
        );
        assert_eq!(runtime.quantization, crate::Quantization::Q8);
        assert_eq!(
            runtime.kv_cache_quantization,
            crate::KvCacheQuantization::Q8
        );

        let default = AnyPageParserLoadOptions::default().runtime(Device::Cpu);
        assert_eq!(default.quantization, crate::Quantization::None);
        assert_eq!(
            default.kv_cache_quantization,
            crate::KvCacheQuantization::None
        );
    }

    #[test]
    fn load_options_carry_dtype_policy() {
        let default = AnyPageParserLoadOptions::default();
        assert_eq!(default.dtype, crate::DTypePolicy::Auto);
        let fixed = default.with_dtype(candle_core::DType::F32);
        assert_eq!(
            fixed.dtype,
            crate::DTypePolicy::Fixed(candle_core::DType::F32)
        );
        assert_eq!(
            fixed.with_dtype_policy(crate::DTypePolicy::Auto).dtype,
            crate::DTypePolicy::Auto
        );
    }
}
