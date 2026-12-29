//! # OAR OCR VL
//!
//! Vision-Language models for document understanding, integrating with oar-ocr-core.
//!
//! ## Modules
//!
//! - `paddleocr_vl` - PaddleOCR-VL, 1.5, 1.6, and 1.8 for OCR, table, formula,
//!   chart, spotting, and seal recognition
//! - `hunyuanocr` - HunyuanOCR 1.5 / 1.0 OCR expert VLM
//! - `hpd_parsing` - HPD-Parsing hierarchical parallel document parser
//! - `dt_ocr` - DT-OCR-1.0 region recognition and PP-DocLayout page parsing
//! - `glmocr` - GLM-OCR OCR expert VLM
//! - `granite_docling` - Granite Docling v2 document parser (DocLang)
//! - `mineru` - MinerU2.5 and MinerU2.5-Pro document parsing VLMs (Qwen2-VL
//!   backbone)
//! - `mineru_diffusion` - MinerU-Diffusion-V1 block-diffusion document OCR
//!   (Qwen2-VL vision + SDAR decoder)
//! - `minicpm_ocr` - MiniCPM-OCR 1.0 region recognition and PP-DocLayout
//!   page parsing (SigLIP vision + Qwen3.5)
//! - `monkeyocrv2` - MonkeyOCRv2-S/B-Parsing full-page and region parsing
//! - `nemotron_parse` - Nemotron-3.5-Parse and OpenThai Markdown visual-prefix page parsers
//! - `chandra_ocr` - Chandra OCR 2 page OCR to HTML layout blocks and Markdown (Qwen3.5; modified OpenRAIL-M
//!   weights license)
//! - `infinity_parser2` - Infinity-Parser2-Flash end-to-end layout JSON and Markdown page parsing (Qwen3.5)
//! - `jina_ocr` - jina-ocr-v1 end-to-end page-to-Markdown parser (SAM+CLIP
//!   DeepEncoder over a DeepSeek-V2 MoE decoder)
//! - `lighton_ocr` - LightOnOCR-3 (0.8B, 1B, 4B) end-to-end page transcription and grounded layout blocks
//!   (Qwen3.5, or Pixtral vision + Qwen3 for the 1B)
//! - `teleocr` - TeleOCR document parsing VLM (Qwen2.5-VL backbone
//!   with a windowed vision tower)
//! - `typhoon_ocr` - Typhoon OCR V2 (0.8B, 2B) Thai and English layout JSON page parsing, key-information
//!   extraction and questions (Qwen3.5)
//! - `ocria` - OCRia-1 end-to-end page-to-Markdown parser (Qwen3.5-4B, on the Xiaomi-OCR-0 engine)
//! - `openocrv2` - OpenOCRv2 contour detection and CTC or autoregressive line recognition
//! - `ovisocr2` - OvisOCR2 end-to-end page-to-Markdown parser (Qwen3.5)
//! - `ovisocr3` - OvisOCR3 Markdown, structured-page, and region recognition (Qwen3.5)
//! - `oxr` - SoMark OXR-1.0 region recognition and PP-DocLayout page parsing
//! - `venusocr` - VenusOCR 2.0 region recognition with optional PTPv2 speculative decoding, and PP-DocLayout page
//!   parsing (SigLIP NaViT vision + Qwen3)
//! - `unlimited_ocr` - Unlimited-OCR-2 single- and multi-page parsing
//!   (DeepEncoder + DeepSeek-V2 MoE with DASH block-sparse attention)
//! - `wevisdoc` - WeVisDoc end-to-end page-to-Markdown parser (Qwen3-VL
//!   backbone with DeepStack)
//! - `xiaomi_ocr` - Xiaomi-OCR-0 end-to-end page-to-Markdown parser
//!   (Qwen3.5, sharing its text tower with OvisOCR2)
//! - `youtu_parsing_omni` - Youtu-Parsing-Omni image-to-JSON document parser
//! - `doc_parser` - Unified document parsing with pluggable recognition backends
//! - `pp_doclayout` - Native PP-DocLayoutV2/V3/V4 layout detection and reading
//!   order, plus V4 quadrilaterals and page deformation
//! - `layout` - Backend-agnostic [`LayoutSource`] trait feeding `doc_parser`
//! - `api` - Stable recognition, page parsing, generation, and runtime
//!   contracts, plus the model-agnostic [`AnyPageParser`]
//! - `document` - Standalone VL page and structure types
//! - `pipeline` - Layout-first and model-native parsing orchestration
//! - `render` - Markdown, text, and table output normalization
//! - `attention` - Compatibility path for shared runtime attention
//!
//! [`AnyPageParser`]: crate::AnyPageParser
//! [`LayoutSource`]: layout::LayoutSource
//!
//! ## Candle only
//!
//! Everything here runs on Candle, including layout detection via
//! [`PpDocLayout`] and [`PpDocLayoutV4`], so `ort` never enters the dependency tree. To source layout
//! from somewhere else, implement [`LayoutSource`].
//!
//! The default CLI parser pairs [`AnyPageParserModel::PaddleOcrVl1_8`] with
//! `PaddlePaddle/PP-DocLayoutV4_safetensors`.
//!
//! GPU acceleration is gated behind the `cuda` feature. Parse device strings
//! with [`utils::parse_device`]:
//!
//! ```no_run
//! use oar_ocr_vl::utils::parse_device;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let device = parse_device("cuda:0")?;
//! # let _ = device;
//! # Ok(())
//! # }
//! ```

// Stable architectural layers.
pub mod api;
pub(crate) mod backbones;
pub mod document;
pub mod pipeline;
pub mod render;
pub(crate) mod runtime;

// Core model modules
#[path = "models/chandra_ocr/mod.rs"]
pub mod chandra_ocr;
pub mod crop;
pub mod doc_parser;
#[path = "models/dt_ocr/mod.rs"]
pub mod dt_ocr;
pub mod error;
pub mod geometry;
#[path = "models/glmocr/mod.rs"]
pub mod glmocr;
#[path = "models/granite_docling/mod.rs"]
pub mod granite_docling;
#[path = "models/hpd_parsing/mod.rs"]
pub mod hpd_parsing;
#[path = "models/hunyuanocr/mod.rs"]
pub mod hunyuanocr;
#[path = "models/infinity_parser2/mod.rs"]
pub mod infinity_parser2;
#[path = "models/jina_ocr/mod.rs"]
pub mod jina_ocr;
pub mod layout;
#[path = "models/lighton_ocr/mod.rs"]
pub mod lighton_ocr;
#[path = "models/mineru/mod.rs"]
pub mod mineru;
#[path = "models/mineru_diffusion/mod.rs"]
pub mod mineru_diffusion;
#[path = "models/minicpm_ocr/mod.rs"]
pub mod minicpm_ocr;
#[path = "models/monkeyocrv2/mod.rs"]
pub mod monkeyocrv2;
#[path = "models/nemotron_parse/mod.rs"]
pub mod nemotron_parse;
#[path = "models/ocria/mod.rs"]
pub mod ocria;
#[path = "models/openocrv2/mod.rs"]
pub mod openocrv2;
#[path = "models/ovisocr2/mod.rs"]
pub mod ovisocr2;
#[path = "models/ovisocr3/mod.rs"]
pub mod ovisocr3;
#[path = "models/oxr/mod.rs"]
pub mod oxr;
#[path = "models/paddleocr_vl/mod.rs"]
pub mod paddleocr_vl;
#[path = "models/pp_doclayout/mod.rs"]
pub mod pp_doclayout;
pub mod structure;
#[path = "models/teleocr/mod.rs"]
pub mod teleocr;
#[path = "models/typhoon_ocr/mod.rs"]
pub mod typhoon_ocr;
#[path = "models/unlimited_ocr/mod.rs"]
pub mod unlimited_ocr;
pub mod utils;
#[path = "models/venusocr/mod.rs"]
pub mod venusocr;
#[path = "models/wevisdoc/mod.rs"]
pub mod wevisdoc;
#[path = "models/xiaomi_ocr/mod.rs"]
pub mod xiaomi_ocr;
#[path = "models/youtu_parsing_omni/mod.rs"]
pub mod youtu_parsing_omni;

// Backwards-compatible shared attention path.
pub mod attention;

// Re-exports for convenience
pub use paddleocr_vl::{
    PaddleOcrVl, PaddleOcrVlConfig, PaddleOcrVlImageProcessorConfig, PaddleOcrVlTask,
};

pub use chandra_ocr::{ChandraOcr2, ChandraOcr2ParseOptions, ChandraOcr2Task};
pub use dt_ocr::{DtOcr, DtOcrGenerationOptions, DtOcrParseOptions, DtOcrTask};
pub use glmocr::{GlmOcr, GlmOcrLoadOptions};
pub use granite_docling::{
    GraniteDocling, GraniteDoclingLoadOptions, GraniteDoclingParseOptions, GraniteDoclingTask,
};
pub use hpd_parsing::{HpdGenerationConfig, HpdOutput, HpdParsing, HpdRuntimeStats};
pub use hunyuanocr::{
    DFlashConfig, DFlashTargetConfig, HunyuanOcr, HunyuanOcrParseOptions, HunyuanOcrVersion,
};
pub use infinity_parser2::{InfinityParser2, InfinityParser2ParseOptions, InfinityParser2Task};
pub use jina_ocr::{JinaOcr, JinaOcrLoadOptions, JinaOcrParseOptions};
pub use lighton_ocr::{LightOnOcr3, LightOnOcr3Mode, LightOnOcr3ParseOptions, LightOnOcr3Variant};
pub use mineru::{MinerU, MinerUParseOptions};
pub use mineru_diffusion::{
    DiffusionGenerationConfig, MinerUDiffusion, MinerUDiffusionParseOptions,
};
pub use minicpm_ocr::{MiniCpmOcr, MiniCpmOcrGenerationOptions, MiniCpmOcrTask};
pub use monkeyocrv2::{MonkeyOcrV2, MonkeyOcrV2ParseOptions, MonkeyOcrV2Task};
pub use nemotron_parse::{NemotronParse, NemotronParseOutput};
pub use ocria::{Ocria, OcriaParseOptions};
pub use openocrv2::{OpenOcrV2, OpenOcrV2LoadOptions, OpenOcrV2Recognizer};
pub use ovisocr2::{OvisOcr2, OvisOcr2ParseOptions};
pub use ovisocr3::{OvisOcr3, OvisOcr3ParseMode, OvisOcr3ParseOptions};
pub use oxr::{Oxr, OxrGenerationOptions, OxrTask};
pub use teleocr::{TeleOcr, TeleOcrTask};
pub use typhoon_ocr::{TyphoonOcr2, TyphoonOcr2ParseOptions, TyphoonOcr2Task};
pub use unlimited_ocr::{
    UnlimitedOcr, UnlimitedOcrGenerationOptions, UnlimitedOcrParseOptions, UnlimitedOcrViewMode,
};
pub use venusocr::{VenusOcr, VenusOcrTask};
pub use wevisdoc::{WeVisDoc, WeVisDocParseOptions};
pub use xiaomi_ocr::{XiaomiOcr, XiaomiOcrParseOptions};
pub use youtu_parsing_omni::{YoutuParsingOmni, YoutuParsingOmniParseOptions};

pub use api::any_page_parser::{
    AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, AnyPageParserOptions,
};
#[cfg(feature = "auto-download")]
pub use api::download::{
    AnyPageParserPretrainedOptions, DEFAULT_LAYOUT_REPO, DEFAULT_LAYOUT_V4_REPO, DownloadSource,
    download_snapshot,
};
pub use api::generation::GenerationOptions;
pub use api::page_parser::PageParser;
pub use api::recognition::{BackendCapabilities, RecognitionBackend, RecognitionTask};
pub use api::runtime::{DTypePolicy, KvCacheQuantization, Quantization, RuntimeConfig};
pub use candle_core::DType;
pub use doc_parser::{DocParser, DocParserConfig, DocParserOptions, DocParserProfile};
pub use document::dpp::{DppBlockOptions, DppOptions, DppOutput, DppPageContext};
pub use document::page::{DocumentBlock, DocumentOutput, PageDocument, ParseDiagnostic};
pub use error::{BatchResult, Error, ProcessingStage, Result};
pub use geometry::{BoundingBox, Point};
pub use layout::{
    ContainmentMode, ContainmentRule, LayoutDeformOptions, LayoutDetectionElement,
    LayoutDetections, LayoutPostprocessOptions, LayoutPrediction, LayoutShapeMode, LayoutSource,
    PageDeformation, ScoreComparison, StaticLayout,
};
pub use pipeline::page_parser::{LayoutPageParser, LayoutPageParserOptions};
pub use pipeline::page_preprocessing::PagePreprocessor;
pub use pp_doclayout::{
    PpDocLayout, PpDocLayoutSource, PpDocLayoutV2, PpDocLayoutV3, PpDocLayoutV4,
    PpDocLayoutV4Config, PpDocLayoutVersion,
};
pub use runtime::device::auto_device;
pub use structure::{LayoutElement, LayoutElementType, StructureResult, TableResult, TableType};
