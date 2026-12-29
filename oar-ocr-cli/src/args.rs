use clap::{Args, Parser, Subcommand, ValueEnum};
use oar_ocr::oarocr::PpOcrV6Size;
use oar_ocr_vl::AnyPageParserModel;
use std::path::PathBuf;

use crate::pdf::PageRanges;

#[derive(Parser)]
#[command(
    name = "oar",
    version,
    about = "OCR and document parsing with automatic model downloads"
)]
pub(crate) struct Cli {
    #[command(flatten)]
    pub(crate) common: Common,
    /// Show model loading and inference progress
    #[arg(short, long, global = true)]
    pub(crate) verbose: bool,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Args)]
pub(crate) struct Common {
    /// Device for inference (auto, cpu, cuda:N, metal, or coreml). On macOS, use coreml
    /// for ONNX-only pipelines or metal for Candle and mixed pipelines. A comma-separated list of cpu or
    /// cuda:N entries runs one replica per entry (duplicates allowed).
    #[arg(
        long,
        global = true,
        default_value = "auto",
        value_parser = device_list
    )]
    pub(crate) device: String,
    /// Write one .md, .doclang or .json per image or PDF page; use a fresh directory
    #[arg(short, long, global = true, value_name = "DIR")]
    pub(crate) output: Option<PathBuf>,
    /// PDF pages to process, e.g. 1-3,5 (1-based; default: all)
    #[arg(long, global = true, value_name = "RANGES")]
    pub(crate) pages: Option<PageRanges>,
    /// PDF rendering resolution in dots per inch
    #[arg(long, global = true, default_value = "144", value_parser = dpi)]
    pub(crate) dpi: f32,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Recognize text with PP-OCRv6, OpenOCRv2 or a language preset
    Ocr(Ocr),
    /// Parse layout, text, and tables with the PP-StructureV3 preset
    Structure(Structure),
    /// Read lines, layout blocks, and Markdown with Indra OCR
    Indra(Indra),
    /// Parse pages with a supported vision-language model
    Parse(Parse),
}

#[derive(Args)]
pub(crate) struct ClassicModels {
    /// Custom detection model; also requires --rec and --dict
    #[arg(long, requires_all = ["rec", "dict"])]
    pub(crate) det: Option<PathBuf>,
    /// Custom recognition model; also requires --det and --dict
    #[arg(long, requires_all = ["det", "dict"])]
    pub(crate) rec: Option<PathBuf>,
    /// Custom character dictionary; also requires --det and --rec
    #[arg(long, requires_all = ["det", "rec"])]
    pub(crate) dict: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OcrFormat {
    Text,
    Json,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PageFormat {
    Doclang,
    Markdown,
    Json,
}

#[derive(Args)]
pub(crate) struct Ocr {
    /// Select a complete OCR pipeline. OpenOCRv2 defaults to CTC
    #[arg(long, visible_alias="model", value_enum, conflicts_with_all=["size","det","rec","dict","detector"])]
    pub(crate) preset: Option<OcrPreset>,
    /// Select the detector (default pp-ocrv6)
    #[arg(long, value_enum, conflicts_with_all=["det","rec","dict"])]
    pub(crate) detector: Option<OcrDetector>,
    /// Select a line reader. ctc and ar use OpenOCRv2. By default the reader matches the detector
    #[arg(long, value_enum, conflicts_with_all=["det","rec","dict"])]
    pub(crate) recognizer: Option<OcrRecognizer>,
    /// Local preset directory or OpenOCRv2 root for mixed pipelines
    #[arg(long, value_name = "DIR", conflicts_with_all=["det","rec","dict"])]
    pub(crate) model_dir: Option<PathBuf>,
    /// PP-OCRv6 preset size (default tiny)
    #[arg(long, value_enum, conflicts_with_all = ["det", "rec", "dict"])]
    pub(crate) size: Option<OcrSize>,
    #[command(flatten)]
    pub(crate) models: ClassicModels,
    /// Detect text on overlapping 960-pixel tiles of the resized page, which bounds detector memory on large pages but is slower on CPU
    #[arg(long, conflicts_with_all = ["preset", "det", "rec", "dict"])]
    pub(crate) tile_detection: bool,
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: OcrFormat,
    #[arg(required = true, value_name = "INPUTS", num_args = 1..)]
    pub(crate) images: Vec<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OcrDetector {
    #[value(name = "pp-ocrv6")]
    PpOcrV6,
    #[value(name = "openocrv2")]
    OpenOcrV2,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OcrRecognizer {
    #[value(name = "pp-ocrv6")]
    PpOcrV6,
    Ctc,
    Ar,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OcrPreset {
    #[value(name = "openocrv2", alias = "Yesianrohn/OpenOCRv2")]
    OpenOcrV2,
    Openthai,
    OcriaNano,
    Openthai22,
}

#[derive(Clone, Copy, ValueEnum, Default)]
pub(crate) enum OcrSize {
    #[default]
    Tiny,
    Small,
    Medium,
}

impl From<OcrSize> for PpOcrV6Size {
    fn from(size: OcrSize) -> Self {
        match size {
            OcrSize::Tiny => Self::Tiny,
            OcrSize::Small => Self::Small,
            OcrSize::Medium => Self::Medium,
        }
    }
}

#[derive(Args)]
pub(crate) struct Structure {
    /// Read lines with OCRia-nano-1 and group them with LayoutNet
    #[arg(long, value_enum, group = "ocr_source", conflicts_with_all = ["det", "rec", "dict"])]
    pub(crate) preset: Option<StructurePreset>,
    /// Replace the PP-StructureV3 line reader with OpenOCRv2
    #[arg(long, value_name = "ctc|ar", group = "ocr_source", conflicts_with_all = ["det", "rec", "dict"])]
    pub(crate) recognizer: Option<oar_ocr_vl::OpenOcrV2Recognizer>,
    /// Local preset directory or OpenOCRv2 root containing rec_ctc or rec_ar
    #[arg(long, requires = "ocr_source", value_name = "DIR", conflicts_with_all = ["det", "rec", "dict"])]
    pub(crate) model_dir: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) models: ClassicModels,
    /// Detect text on overlapping 960-pixel tiles of the resized page, which bounds detector memory on large pages but is slower on CPU
    #[arg(long, conflicts_with = "preset")]
    pub(crate) tile_detection: bool,
    #[arg(long, value_enum, default_value = "markdown")]
    pub(crate) format: PageFormat,
    #[arg(required = true, value_name = "INPUTS", num_args = 1..)]
    pub(crate) images: Vec<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum StructurePreset {
    OcriaNano,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum IndraFormat {
    Doclang,
    Markdown,
    Json,
    Text,
}

#[derive(Args)]
pub(crate) struct Indra {
    /// Local Indra checkpoint; otherwise download datalab-to/indra-ocr from Hugging Face
    #[arg(long, value_name = "DIR")]
    pub(crate) model_dir: Option<PathBuf>,
    /// CPU page workers per device entry; accelerators require one worker
    #[arg(long, default_value = "1", value_parser = positive)]
    pub(crate) workers: usize,
    /// Pages per batch per replica (default: max(8, 4 * workers))
    #[arg(long, value_parser = positive)]
    pub(crate) batch_size: Option<usize>,
    #[arg(long, value_enum, default_value = "markdown")]
    pub(crate) format: IndraFormat,
    /// Read math lines as inline LaTeX; requires the optional math models
    #[arg(long)]
    pub(crate) math: bool,
    /// Reread quarter-turned text such as axis labels and vertical table headers
    #[arg(long)]
    pub(crate) rot_gate: bool,
    /// Keep page headers and footers in Markdown
    #[arg(long)]
    pub(crate) keep_furniture: bool,
    /// Build tables using the reading-order model's table heads
    #[arg(long)]
    pub(crate) table_heads: bool,
    #[arg(required = true, value_name = "INPUTS", num_args = 1..)]
    pub(crate) images: Vec<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum Source {
    Modelscope,
    Huggingface,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum Quantization {
    #[default]
    None,
    Q8,
    Q4,
}

impl From<Quantization> for oar_ocr_vl::Quantization {
    fn from(value: Quantization) -> Self {
        match value {
            Quantization::None => Self::None,
            Quantization::Q8 => Self::Q8,
            Quantization::Q4 => Self::Q4,
        }
    }
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(crate) enum Dtype {
    Auto,
    Bf16,
    F16,
    F32,
}

impl From<Dtype> for oar_ocr_vl::DTypePolicy {
    fn from(value: Dtype) -> Self {
        use oar_ocr_vl::DType;
        match value {
            Dtype::Auto => Self::Auto,
            Dtype::Bf16 => Self::Fixed(DType::BF16),
            Dtype::F16 => Self::Fixed(DType::F16),
            Dtype::F32 => Self::Fixed(DType::F32),
        }
    }
}

#[derive(Args)]
pub(crate) struct Parse {
    /// Hugging Face model ID (default: PaddlePaddle/PaddleOCR-VL-1.8). See --list-models
    #[arg(long, value_parser = model)]
    pub(crate) model: Option<AnyPageParserModel>,
    /// OpenOCRv2 line checkpoint (default ctc)
    #[arg(long, value_name = "ctc|ar")]
    pub(crate) recognizer: Option<oar_ocr_vl::OpenOcrV2Recognizer>,
    /// Load the model from a local checkpoint directory
    #[arg(long, value_name = "DIR")]
    pub(crate) model_dir: Option<PathBuf>,
    /// Load PP-DocLayout from a local directory for layout-composed models
    #[arg(long, value_name = "DIR")]
    pub(crate) layout_dir: Option<PathBuf>,
    /// Override the model's default download source.
    #[arg(long, value_enum)]
    pub(crate) source: Option<Source>,
    /// Compute dtype for the parser and its layout detector.
    #[arg(long, value_enum, default_value = "auto")]
    pub(crate) dtype: Dtype,
    /// Decoder weight quantization
    #[arg(long, value_enum, default_value = "none")]
    pub(crate) quantization: Quantization,
    /// KV cache storage for supported single-sequence CUDA or Metal decoders
    #[arg(long, default_value = "none", value_name = "none|q8")]
    pub(crate) kv_cache_quantization: oar_ocr_vl::KvCacheQuantization,
    /// Disable DT-OCR formula and repetition retries
    #[arg(long)]
    pub(crate) no_retry: bool,
    /// Skip DT-OCR final Markdown page rules
    #[arg(long)]
    pub(crate) no_page_rules: bool,
    /// Maximum generated tokens per page or region
    #[arg(long, value_parser = positive)]
    pub(crate) max_tokens: Option<usize>,
    /// Maximum number of regions decoding concurrently. Omit to use the backend recommendation.
    #[arg(long, value_parser = positive)]
    pub(crate) region_batch_size: Option<usize>,
    /// Print supported model IDs without loading models
    #[arg(long, conflicts_with_all = ["model", "recognizer", "images", "model_dir", "layout_dir", "source", "no_retry", "no_page_rules", "max_tokens", "region_batch_size", "quantization", "kv_cache_quantization", "dtype"])]
    pub(crate) list_models: bool,
    #[arg(long, value_enum, default_value = "markdown")]
    pub(crate) format: PageFormat,
    #[arg(required_unless_present = "list_models", value_name = "INPUTS", num_args = 1..)]
    pub(crate) images: Vec<PathBuf>,
}

fn positive(value: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| "must be a positive integer".into())
}

fn dpi(value: &str) -> Result<f32, String> {
    value
        .parse::<f32>()
        .ok()
        .filter(|dpi| dpi.is_finite() && *dpi > 0.0)
        .ok_or_else(|| "DPI must be a finite positive number".into())
}

fn model(value: &str) -> Result<AnyPageParserModel, String> {
    value.parse().map_err(|_| {
        format!("unknown model ID {value:?}; run `oar parse --list-models` to see supported IDs")
    })
}

fn device(value: &str) -> Result<String, String> {
    let normalized = value.to_ascii_lowercase();
    if matches!(normalized.as_str(), "auto" | "cpu" | "metal" | "coreml") {
        return Ok(normalized);
    }
    if let Some(index) = normalized.strip_prefix("cuda:")
        && let Ok(index) = index.parse::<i32>()
        && index >= 0
    {
        return Ok(format!("cuda:{index}"));
    }
    Err("device must be auto, cpu, cuda:N (non-negative N), metal, or coreml".into())
}

/// Parse a comma-separated device list into validated device specs.
/// CPU and CUDA entries can be combined or repeated. Auto, Metal, and CoreML
/// each require a single entry.
pub(crate) fn device_list(value: &str) -> Result<String, String> {
    let normalized = value
        .split(',')
        .map(|part| device(part.trim()))
        .collect::<Result<Vec<_>, _>>()?;
    if normalized.len() > 1
        && let Some(exclusive) = normalized
            .iter()
            .find(|d| d.as_str() != "cpu" && !d.starts_with("cuda:"))
    {
        return Err(format!("{exclusive} cannot be combined with other devices"));
    }
    Ok(normalized.join(","))
}

/// Split a validated device list into individual device specs.
pub(crate) fn split_devices(devices: &str) -> Vec<String> {
    devices.split(',').map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structure_selects_one_ocr_source_for_local_weights() {
        use clap::error::ErrorKind;
        use oar_ocr_vl::OpenOcrV2Recognizer::{Ar, Ctc};

        let parse = |flags: &[&str]| {
            Cli::try_parse_from(
                ["oar", "structure", "page.png"]
                    .into_iter()
                    .chain(flags.iter().copied()),
            )
            .map(|cli| cli.command)
            .map_err(|error| error.kind())
        };
        for (name, variant) in [("ctc", Ctc), ("ar", Ar)] {
            let Command::Structure(args) = parse(&[
                "--recognizer",
                name,
                "--model-dir",
                "weights",
                "--tile-detection",
            ])
            .unwrap() else {
                unreachable!()
            };
            assert_eq!(args.recognizer, Some(variant));
            assert_eq!(args.model_dir, Some("weights".into()));
        }
        assert!(parse(&["--recognizer", "ar"]).is_ok());
        assert!(parse(&["--preset", "ocria-nano", "--model-dir", "weights"]).is_ok());
        assert_eq!(
            parse(&["--model-dir", "weights"]).err(),
            Some(ErrorKind::MissingRequiredArgument)
        );
        assert!(parse(&["--recognizer", "pp-ocrv6"]).is_err());
        for flag in ["--preset", "--det", "--rec", "--dict"] {
            assert_eq!(
                parse(&["--recognizer", "ctc", flag, "ocria-nano"]).err(),
                Some(ErrorKind::ArgumentConflict),
                "{flag}"
            );
        }
    }

    #[test]
    fn parse_compute_dtype() {
        use oar_ocr_vl::{DType, DTypePolicy};
        for (name, expected) in [
            (None, DTypePolicy::Auto),
            (Some("auto"), DTypePolicy::Auto),
            (Some("bf16"), DTypePolicy::Fixed(DType::BF16)),
            (Some("f16"), DTypePolicy::Fixed(DType::F16)),
            (Some("f32"), DTypePolicy::Fixed(DType::F32)),
        ] {
            let mut args = vec!["oar", "parse", "page.png", "--quantization", "q8"];
            if let Some(name) = name {
                args.extend(["--dtype", name]);
            }
            let Command::Parse(parse) = Cli::try_parse_from(args).unwrap().command else {
                panic!("expected parse");
            };
            assert_eq!(DTypePolicy::from(parse.dtype), expected);
            assert_eq!(
                oar_ocr_vl::Quantization::from(parse.quantization),
                oar_ocr_vl::Quantization::Q8
            );
        }
        assert!(Cli::try_parse_from(["oar", "parse", "page.png", "--dtype", "u8"]).is_err());
        assert!(Cli::try_parse_from(["oar", "parse", "--list-models", "--dtype", "auto"]).is_err());
    }

    #[test]
    fn parse_quantization_is_opt_in() {
        use oar_ocr_vl::Quantization;
        for (args, expected) in [
            (vec![], Quantization::None),
            (vec!["--quantization", "none"], Quantization::None),
            (vec!["--quantization", "q8"], Quantization::Q8),
            (vec!["--quantization", "q4"], Quantization::Q4),
        ] {
            let cli =
                Cli::try_parse_from(["oar", "parse", "page.png"].into_iter().chain(args)).unwrap();
            let Command::Parse(parse) = cli.command else {
                panic!("expected parse")
            };
            assert_eq!(Quantization::from(parse.quantization), expected);
        }
        assert!(Cli::try_parse_from(["oar", "parse", "page.png", "--quantization", "q3"]).is_err());
        let cli = Cli::try_parse_from([
            "oar",
            "parse",
            "page.png",
            "--quantization",
            "q4",
            "--kv-cache-quantization",
            "q8",
        ])
        .unwrap();
        let Command::Parse(parse) = cli.command else {
            unreachable!()
        };
        assert_eq!(
            parse.kv_cache_quantization,
            oar_ocr_vl::KvCacheQuantization::Q8
        );
        assert_eq!(Quantization::from(parse.quantization), Quantization::Q4);
        assert!(
            Cli::try_parse_from(["oar", "parse", "page.png", "--kv-cache-quantization", "q4"])
                .is_err()
        );
        for (flag, value) in [
            ("--quantization", "none"),
            ("--kv-cache-quantization", "q8"),
            ("--source", "huggingface"),
        ] {
            let error = Cli::try_parse_from(["oar", "parse", "--list-models", flag, value])
                .err()
                .expect("listing must be offline");
            assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
        }
    }

    #[test]
    fn parsing_commands_accept_doclang() {
        for command in ["structure", "indra"] {
            assert!(
                Cli::try_parse_from(["oar", command, "--format", "doclang", "page.png"]).is_ok()
            );
        }
        assert!(
            Cli::try_parse_from([
                "oar",
                "parse",
                "--model",
                "ibm-granite/granite-docling-v2-2b",
                "--format",
                "doclang",
                "page.png"
            ])
            .is_ok()
        );
    }

    #[test]
    fn auto_metal_and_coreml_require_a_single_device_regardless_of_case() {
        for (input, normalized) in [("AUTO", "auto"), ("Metal", "metal"), ("CoreML", "coreml")] {
            let cli = Cli::try_parse_from(["oar", "ocr", "page.png", "--device", input]).unwrap();
            assert_eq!(cli.common.device, normalized);
            for list in [
                format!("{input},cpu"),
                format!("cuda:0, {input}"),
                format!("{input},{input}"),
            ] {
                assert_eq!(
                    device_list(&list).unwrap_err(),
                    format!("{normalized} cannot be combined with other devices")
                );
            }
        }
    }

    #[test]
    fn parses_formats_overrides_and_offline_model_listing() {
        let cli = Cli::try_parse_from([
            "oar",
            "ocr",
            "page.png",
            "--format",
            "json",
            "--device",
            "CUDA:2",
            "--rec",
            "custom.onnx",
            "--det",
            "det.onnx",
            "--dict",
            "dict.txt",
            "-o",
            "outputs",
        ])
        .unwrap();
        assert_eq!(cli.common.device, "cuda:2");
        assert_eq!(cli.common.output, Some("outputs".into()));
        let Command::Ocr(args) = cli.command else {
            panic!("expected OCR")
        };
        assert!(args.format == OcrFormat::Json);
        assert_eq!(args.models.rec, Some(PathBuf::from("custom.onnx")));
        assert_eq!(device_list("cuda:0,cuda:1").unwrap(), "cuda:0,cuda:1");
        assert_eq!(device_list("CUDA:0, cuda:0").unwrap(), "cuda:0,cuda:0");
        assert_eq!(device_list("cpu,cuda:0").unwrap(), "cpu,cuda:0");
        assert!(device_list("cuda:0,gpu").is_err());
        let listed =
            Cli::try_parse_from(["oar", "ocr", "page.png", "--device", "cuda:0,cuda:0"]).unwrap();
        assert_eq!(listed.common.device, "cuda:0,cuda:0");
        assert_eq!(split_devices(&listed.common.device).len(), 2);
        for (extra, expected) in [
            (vec![], PpOcrV6Size::Tiny),
            (vec!["--size", "small"], PpOcrV6Size::Small),
            (vec!["--size", "medium"], PpOcrV6Size::Medium),
        ] {
            let cli =
                Cli::try_parse_from(["oar", "ocr", "page.png"].into_iter().chain(extra)).unwrap();
            let Command::Ocr(args) = cli.command else {
                panic!("expected OCR")
            };
            assert_eq!(PpOcrV6Size::from(args.size.unwrap_or_default()), expected);
        }
        let cli = Cli::try_parse_from(["oar", "parse", "page.png"]).unwrap();
        let Command::Parse(args) = cli.command else {
            panic!("expected parsing")
        };
        assert_eq!(args.model, None);
        assert_eq!(args.region_batch_size, None);
        let cli =
            Cli::try_parse_from(["oar", "parse", "--region-batch-size", "1", "page.png"]).unwrap();
        assert!(matches!(cli.command, Command::Parse(args) if args.region_batch_size == Some(1)));
        assert!(
            Cli::try_parse_from(["oar", "parse", "--region-batch-size", "0", "page.png"]).is_err()
        );
        assert!(
            Cli::try_parse_from(["oar", "parse", "--region-batch-size", "1", "--list-models"])
                .is_err()
        );
        let cli = Cli::try_parse_from(["oar", "parse", "--list-models"]).unwrap();
        let Command::Parse(args) = cli.command else {
            panic!("expected parsing")
        };
        assert!(args.list_models && args.images.is_empty() && args.model.is_none());
        assert_eq!(cli.common.device, "auto");
    }

    #[test]
    fn dt_ocr_accepts_layout_and_correction_switches() {
        let cli = Cli::try_parse_from([
            "oar",
            "parse",
            "--model",
            "inclusionAI/DT-OCR-1.0",
            "--layout-dir",
            "layout",
            "--no-retry",
            "--no-page-rules",
            "page.png",
        ])
        .unwrap();
        let Command::Parse(args) = cli.command else {
            panic!("expected parse");
        };
        assert_eq!(args.model, Some(AnyPageParserModel::DtOcr));
        assert!(args.no_retry && args.no_page_rules);
    }

    #[test]
    fn rejects_invalid_devices_formats_and_missing_parse_inputs() {
        for device in ["cuda:-1", "cuda:2147483648", "gpu", "cuda:x"] {
            assert!(Cli::try_parse_from(["oar", "ocr", "page.png", "--device", device]).is_err());
        }
        assert!(Cli::try_parse_from(["oar", "ocr", "page.png", "--format", "yaml"]).is_err());
        assert!(Cli::try_parse_from(["oar", "ocr", "page.png", "--size", "large"]).is_err());
        assert!(Cli::try_parse_from(["oar", "ocr", "page.png", "--det", "det.onnx"]).is_err());
        assert!(Cli::try_parse_from(["oar", "parse"]).is_err());
        assert!(
            Cli::try_parse_from([
                "oar",
                "parse",
                "--model",
                "PaddlePaddle/PaddleOCR-VL-1.8",
                "--list-models"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from(["oar", "parse", "--model", "unknown/model", "page.png"]).is_err()
        );
        assert!(
            Cli::try_parse_from([
                "oar",
                "parse",
                "--model",
                "jinaai/jina-ocr-v1",
                "page.png",
                "--max-tokens",
                "0"
            ])
            .is_err()
        );
    }
}
