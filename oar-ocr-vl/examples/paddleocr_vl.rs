//! PaddleOCR-VL Recognition Example (Candle-based)
//!
//! This example runs PaddleOCR-VL, PaddleOCR-VL-1.5, 1.6, or 1.8 for
//! task-specific recognition using the Candle ML framework. All variants
//! support text, formula, table, and chart recognition. Versions 1.5, 1.6 and
//! 1.8 also support text spotting and seal recognition. 1.8 keeps the 1.5/1.6
//! recognition architecture with new weights; its page pipeline pairs it with
//! PP-DocLayoutV4 (see the `doc_parser` example).
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- [OPTIONS] <IMAGES>...
//! ```
//!
//! # Arguments
//!
//! * `-m, --model-dir` - Path to the PaddleOCR-VL model directory
//! * `-t, --task` - Recognition task: ocr, table, formula, chart, spotting, seal (default: ocr)
//! * `-d, --device` - Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
//! * `--max-tokens` - Maximum number of tokens to generate (default: 512)
//! * `<IMAGES>...` - Paths to input images to process
//!
//! # Examples
//!
//! ```bash
//! # OCR text recognition
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL --task ocr document.jpg
//!
//! # Table recognition
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL --task table table.jpg
//!
//! # Formula recognition
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL --task formula formula.jpg
//!
//! # Chart recognition
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL --task chart chart.jpg
//!
//! # Text spotting with PaddleOCR-VL-1.5, 1.6 or 1.8
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL-1.5 --task spotting spotting.jpg
//!
//! # Seal recognition with PaddleOCR-VL-1.5, 1.6 or 1.8
//! cargo run -p oar-ocr-vl --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL-1.8 --task seal seal.jpg
//!
//! # Run on CUDA GPU
//! cargo run -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
//!     -m PaddlePaddle/PaddleOCR-VL -d cuda --task ocr document.jpg
//! ```

mod utils;

use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

use tracing::{error, info};

use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{PaddleOcrVl, PaddleOcrVlTask};
use utils::token_fingerprint;

/// Command-line arguments for the PaddleOCR-VL example
#[derive(Parser)]
#[command(name = "paddleocr_vl")]
#[command(about = "PaddleOCR-VL Recognition Example - task-specific recognition using Candle")]
struct Args {
    /// Compute dtype for inference.
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    /// Decoder weight quantization (none, q8 or q4).
    #[arg(long, default_value = "none")]
    quantization: oar_ocr_vl::Quantization,

    /// Path to the PaddleOCR-VL model directory
    #[arg(short, long, default_value = "PaddlePaddle/PaddleOCR-VL")]
    model_dir: PathBuf,

    /// Paths to input images to process
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Recognition task: ocr, table, formula, chart, spotting, seal
    #[arg(short, long, default_value = "ocr")]
    task: String,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Maximum number of tokens to generate (default: 512)
    #[arg(long, default_value = "512")]
    max_tokens: usize,

    /// Repeat inference to expose Metal warm-up and steady-state latency.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    repeat: u32,
}

fn parse_task(task_str: &str) -> Result<PaddleOcrVlTask, Box<dyn std::error::Error>> {
    match task_str.to_lowercase().as_str() {
        "ocr" => Ok(PaddleOcrVlTask::Ocr),
        "table" => Ok(PaddleOcrVlTask::Table),
        "formula" => Ok(PaddleOcrVlTask::Formula),
        "chart" => Ok(PaddleOcrVlTask::Chart),
        "spotting" => Ok(PaddleOcrVlTask::Spotting),
        "seal" => Ok(PaddleOcrVlTask::Seal),
        _ => Err(format!(
            "Unknown task: {}. Use 'ocr', 'table', 'formula', 'chart', 'spotting', or 'seal'",
            task_str
        )
        .into()),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();

    let args = Args::parse();

    info!("PaddleOCR-VL Recognition Example (Candle-based)");

    // Parse task
    let task = parse_task(&args.task)?;
    info!("Task: {:?}", task);

    // Verify model directory exists
    if !args.model_dir.exists() {
        error!("Model directory not found: {}", args.model_dir.display());
        return Err("Model directory not found".into());
    }

    // Filter valid images
    let existing_images: Vec<PathBuf> = args
        .images
        .iter()
        .filter(|path| {
            let exists = path.exists();
            if !exists {
                error!("Image file not found: {}", path.display());
            }
            exists
        })
        .cloned()
        .collect();

    if existing_images.is_empty() {
        error!("No valid image files found");
        return Err("No valid image files found".into());
    }

    // Determine device
    let device = parse_device(&args.device)?;
    info!("Using device: {:?}", device);

    // Load model
    info!(
        "Loading PaddleOCR-VL model from: {}",
        args.model_dir.display()
    );
    let load_start = Instant::now();
    let model = PaddleOcrVl::from_dir_with_runtime(
        &args.model_dir,
        oar_ocr_vl::RuntimeConfig::new(device)
            .with_dtype_policy(args.dtype.into())
            .with_quantization(args.quantization),
    )?;
    let load_duration = load_start.elapsed();
    info!(
        "Model loaded in {:.2}ms",
        load_duration.as_secs_f64() * 1000.0
    );

    // Process each image
    info!("\n=== Processing {} images ===", existing_images.len());

    for image_path in &existing_images {
        info!("\nProcessing: {}", image_path.display());
        let rgb_img = match load_image(image_path) {
            Ok(image) => image,
            Err(e) => {
                error!("  Failed to load image: {}", e);
                continue;
            }
        };

        let mut last_tokens = None;
        for iteration in 1..=args.repeat {
            let infer_start = Instant::now();
            let result = model
                .generate_tokens(std::slice::from_ref(&rgb_img), &[task], args.max_tokens)?
                .pop()
                .ok_or("single-image request returned no result")?;
            let infer_duration = infer_start.elapsed();
            info!(
                "  Inference time (run {}/{}): {:.2}ms, tokens: {}, {:.2} tokens/s, fingerprint: {:016x}",
                iteration,
                args.repeat,
                infer_duration.as_secs_f64() * 1000.0,
                result.len(),
                result.len() as f64 / infer_duration.as_secs_f64(),
                token_fingerprint(&result)
            );
            last_tokens = Some(result);
        }
        if let Some(tokens) = last_tokens {
            println!("{}", model.decode_tokens(&tokens, task)?.1);
        }
    }
    Ok(())
}
