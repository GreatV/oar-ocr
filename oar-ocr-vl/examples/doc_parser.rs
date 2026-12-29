//! Unified Document Parser Example
//!
//! This example demonstrates the PageParser API for external
//! layout-first document parsing (layout detection + region recognition).
//!
//! HunyuanOCR and the MinerU models are intentionally not exposed here: their
//! reference-quality usage is full-page prompt-driven parsing or a model-native
//! two-step pipeline, not forced external layout crops.
//!
//! # Usage
//!
//! ```bash
//! # Default PaddleOCR-VL-1.8 model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name paddleocr-vl-1.8 \
//!     --model-dir PaddlePaddle/PaddleOCR-VL-1.8 \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//!
//! # Using PaddleOCR-VL-1.5 model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name paddleocr-vl-1.5 \
//!     --model-dir PaddlePaddle/PaddleOCR-VL-1.5 \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//!
//! # Using PaddleOCR-VL-1.6 model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name paddleocr-vl-1.6 \
//!     --model-dir PaddlePaddle/PaddleOCR-VL-1.6 \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//!
//! # Using PaddleOCR-VL-1.8 with PP-DocLayoutV4, rectifying crops of
//! # photographed or skewed pages with the predicted page deformation
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name paddleocr-vl-1.8 \
//!     --model-dir PaddlePaddle/PaddleOCR-VL-1.8 \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     --use-layout-deform \
//!     document.jpg
//!
//! # Using GLM-OCR model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name glmocr \
//!     --model-dir zai-org/GLM-OCR \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//!
//! # Using TeleOCR model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name teleocr \
//!     --model-dir XingChen-AGI/TeleOCR \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//!
//! # Using WeVisDoc model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name wevisdoc \
//!     --model-dir Tencent/WeVisDoc-2B \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//!
//! # Using jina-ocr-v1 model
//! cargo run -p oar-ocr-vl --example doc_parser -- \
//!     --model-name jina-ocr \
//!     --model-dir jinaai/jina-ocr-v1 \
//!     --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
//!     document.jpg
//! ```
//!
//! Each layout checkpoint identifies its detector in `config.json`.

mod utils;

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;

use tracing::{error, info};

use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{
    DocParserOptions, LayoutDeformOptions, LayoutPageParser, LayoutSource, PageParser,
    PpDocLayoutSource, RecognitionBackend,
};

/// Recognition model type
#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModelName {
    /// PaddleOCR-VL 0.9B: VLM with task prompts
    #[value(name = "paddleocr-vl")]
    PaddleOcrVl,
    /// PaddleOCR-VL 1.5 (0.9B): spotting and seal recognition
    #[value(name = "paddleocr-vl-1.5")]
    PaddleOcrVl15,
    /// PaddleOCR-VL 1.6 (0.9B): region-aware enhanced recognition
    #[value(name = "paddleocr-vl-1.6")]
    PaddleOcrVl16,
    /// PaddleOCR-VL 1.8 (0.9B): pairs with PP-DocLayoutV4
    #[value(name = "paddleocr-vl-1.8")]
    PaddleOcrVl18,
    /// GLM-OCR: OCR expert VLM (GLM-V)
    #[value(name = "glmocr")]
    GlmOcr,
    /// TeleOCR: document parsing VLM (Qwen2.5-VL backbone)
    #[value(name = "teleocr")]
    TeleOcr,
    /// jina-ocr-v1: end-to-end page-to-Markdown parser (SAM+CLIP over a
    /// DeepSeek-V2 MoE decoder)
    #[value(name = "jina-ocr")]
    JinaOcr,
    /// WeVisDoc: document parsing VLM (Qwen3-VL backbone)
    #[value(name = "wevisdoc")]
    WeVisDoc,
    /// DT-OCR-1.0 region recognition with native Markdown assembly
    #[value(name = "dt-ocr", alias = "dt-ocr-1.0")]
    DtOcr,
    /// VenusOCR 2.0: region recognizer (SigLIP NaViT + Qwen3)
    #[value(name = "venusocr")]
    VenusOcr,
}

/// Command-line arguments
#[derive(Parser)]
#[command(name = "doc_parser")]
#[command(
    about = "Unified external-layout DocParser - supports PaddleOCR-VL, PaddleOCR-VL-1.5/1.6/1.8, GLM-OCR, TeleOCR, jina-ocr-v1, WeVisDoc, DT-OCR-1.0, and VenusOCR"
)]
struct Args {
    /// Compute dtype for inference.
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    /// Decoder weight quantization (none, q8 or q4).
    #[arg(long, default_value = "none")]
    quantization: oar_ocr_vl::Quantization,

    /// Disable the GLM-OCR MTP draft head.
    #[arg(long)]
    no_mtp: bool,

    /// Recognition model to use
    #[arg(short = 'n', long, value_enum, default_value = "paddleocr-vl-1.8")]
    model_name: ModelName,

    /// Path to the model directory
    #[arg(short, long)]
    model_dir: PathBuf,

    /// Path to a PP-DocLayoutV2/V3/V4 checkpoint directory
    #[arg(short, long)]
    layout_dir: PathBuf,

    /// Paths to input document images
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Directory to save markdown output
    #[arg(short, long)]
    output_dir: Option<PathBuf>,

    /// Generation limit per region; omitted uses the backend default.
    #[arg(long)]
    max_tokens: Option<usize>,

    /// Maximum number of regions decoding concurrently. Omit to use the backend recommendation.
    #[arg(long)]
    region_batch_size: Option<usize>,

    /// Rectify region crops with the page deformation PP-DocLayoutV4
    /// predicts (roll, shear, keystone); other layout models ignore it.
    #[arg(long)]
    use_layout_deform: bool,

    /// Enable verbose output
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();

    info!("Unified Document Parser Example");
    info!("Model: {:?}", args.model_name);

    // Verify files exist
    if !args.model_dir.exists() {
        error!("Model directory not found: {}", args.model_dir.display());
        return Err("Model directory not found".into());
    }
    if !args.layout_dir.exists() {
        error!(
            "Layout checkpoint not found: {}. Use the hunyuanocr/mineru examples for \
             model-native full-page parsing.",
            args.layout_dir.display()
        );
        return Err("Layout checkpoint not found".into());
    }

    // Filter valid images
    let existing_images: Vec<PathBuf> =
        args.images.iter().filter(|p| p.exists()).cloned().collect();

    if existing_images.is_empty() {
        return Err("No valid image files found".into());
    }

    // Create output directory if needed
    if let Some(ref dir) = args.output_dir {
        std::fs::create_dir_all(dir)?;
    }

    let device = parse_device(&args.device)?;
    info!("Device: {:?}", device);

    let mut options = DocParserOptions::default();
    if let Some(limit) = args.max_tokens {
        options = options.with_max_tokens(limit);
    }
    if args.use_layout_deform {
        options = options.with_layout_deform(LayoutDeformOptions::default().with_enabled(true));
    }

    info!("Loading PP-DocLayout...");
    let runtime = oar_ocr_vl::RuntimeConfig::new(device)
        .with_dtype_policy(args.dtype.into())
        .with_quantization(args.quantization);
    let layout = PpDocLayoutSource::from_dir_with_runtime(&args.layout_dir, runtime.clone())?;
    run_model(layout, runtime, options, &existing_images, &args)
}

fn run_model<L: LayoutSource>(
    layout: L,
    runtime: oar_ocr_vl::RuntimeConfig,
    options: DocParserOptions,
    existing_images: &[PathBuf],
    args: &Args,
) -> Result<(), Box<dyn std::error::Error>> {
    use oar_ocr_vl::{GlmOcr, JinaOcr, PaddleOcrVl, TeleOcr, VenusOcr, WeVisDoc};

    // Process images with the selected model
    match args.model_name {
        ModelName::PaddleOcrVl
        | ModelName::PaddleOcrVl15
        | ModelName::PaddleOcrVl16
        | ModelName::PaddleOcrVl18 => {
            info!("Loading PaddleOCR-VL model...");
            let load_start = Instant::now();
            let vl = PaddleOcrVl::from_dir_with_runtime(&args.model_dir, runtime)?;
            info!(
                "PaddleOCR-VL loaded in {:.2}ms",
                load_start.elapsed().as_secs_f64() * 1000.0
            );

            let parser = LayoutPageParser::new(layout, vl).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
        ModelName::GlmOcr => {
            info!("Loading GLM-OCR model...");
            let load_start = Instant::now();
            let model = GlmOcr::from_dir_with_options(
                &args.model_dir,
                runtime,
                oar_ocr_vl::GlmOcrLoadOptions::default().with_mtp(!args.no_mtp),
            )?;
            info!(
                "GLM-OCR loaded in {:.2}ms",
                load_start.elapsed().as_secs_f64() * 1000.0
            );

            let parser = LayoutPageParser::new(layout, model).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
        ModelName::TeleOcr => {
            info!("Loading TeleOCR model...");
            let load_start = Instant::now();
            let model = TeleOcr::from_dir_with_runtime(&args.model_dir, runtime)?;
            info!(
                "TeleOCR loaded in {:.2}ms",
                load_start.elapsed().as_secs_f64() * 1000.0
            );

            let parser = LayoutPageParser::new(layout, model).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
        ModelName::JinaOcr => {
            info!("Loading jina-ocr-v1 model...");
            let load_start = Instant::now();
            let model = JinaOcr::from_dir_with_runtime(&args.model_dir, runtime)?;
            info!(
                "jina-ocr-v1 loaded in {:.2}ms",
                load_start.elapsed().as_secs_f64() * 1000.0
            );

            let parser = LayoutPageParser::new(layout, model).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
        ModelName::WeVisDoc => {
            info!("Loading WeVisDoc model...");
            let load_start = Instant::now();
            let model = WeVisDoc::from_dir_with_runtime(&args.model_dir, runtime)?;
            info!(
                "WeVisDoc loaded in {:.2}ms",
                load_start.elapsed().as_secs_f64() * 1000.0
            );

            let parser = LayoutPageParser::new(layout, model).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
        ModelName::DtOcr => {
            let model = oar_ocr_vl::DtOcr::from_dir_with_runtime(&args.model_dir, runtime)?;
            let parser = LayoutPageParser::new(layout, model).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
        ModelName::VenusOcr => {
            info!("Loading VenusOCR model...");
            let load_start = Instant::now();
            let model = VenusOcr::from_dir_with_runtime(&args.model_dir, runtime)?;
            info!(
                "VenusOCR loaded in {:.2}ms",
                load_start.elapsed().as_secs_f64() * 1000.0
            );

            let parser = LayoutPageParser::new(layout, model).with_options(options);
            process_images(&parser, existing_images, args)?;
        }
    }
    Ok(())
}

fn process_images<L: LayoutSource, B: RecognitionBackend>(
    parser: &LayoutPageParser<L, B>,
    images: &[PathBuf],
    args: &Args,
) -> Result<(), Box<dyn std::error::Error>> {
    info!("\n=== Processing {} images ===", images.len());

    for image_path in images {
        info!("\nProcessing: {}", image_path.display());

        let rgb_img = match load_image(image_path) {
            Ok(img) => {
                if args.verbose {
                    info!("  Image size: {}x{}", img.width(), img.height());
                }
                img
            }
            Err(e) => {
                error!("  Failed to load: {}", e);
                continue;
            }
        };

        let start = Instant::now();
        let mut options = oar_ocr_vl::LayoutPageParserOptions::default();
        if let Some(size) = args.region_batch_size {
            options = options.with_region_batch_size(size);
        }
        let result = parser.parse_page(&rgb_img, &options);
        match result {
            Ok(result) => {
                info!("  Parsed in {:.2}s", start.elapsed().as_secs_f64());
                info!("  Elements: {}", result.blocks.len());

                let markdown = result.markdown.unwrap_or_default();

                // Save or print
                if let Some(ref dir) = args.output_dir {
                    let name = image_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("out");
                    let path = dir.join(format!("{}.md", name));
                    std::fs::write(&path, &markdown)?;
                    info!("  Saved: {}", path.display());
                } else {
                    println!("\n--- Markdown ---\n{}\n--- End ---", markdown);
                }

                if args.verbose {
                    for (i, el) in result.blocks.iter().enumerate() {
                        let preview = el
                            .content
                            .as_ref()
                            .map(|t| {
                                if t.chars().count() > 40 {
                                    format!("{}...", t.chars().take(40).collect::<String>())
                                } else {
                                    t.clone()
                                }
                            })
                            .unwrap_or_default();
                        info!("  [{}] {:?}: {}", i, el.block_type, preview);
                    }
                }
            }
            Err(e) => error!("  Failed: {}", e),
        }
    }

    Ok(())
}
