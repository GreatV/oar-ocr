//! LightOnOCR-3 Page OCR Example (Candle-based)
//!
//! Transcribes pages to Markdown with a LightOnOCR-3 checkpoint, or, with `--mode grounding`, lists
//! every block with its layout label and pixel box before the page Markdown. Pages are scaled down
//! to the variant's training size first, as the official client does.
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example lighton_ocr -- [OPTIONS] --variant <VARIANT> <IMAGES>...
//! ```
//!
//! # Example
//!
//! ```bash
//! cargo run -p oar-ocr-vl --features cuda --release --example lighton_ocr -- \
//!     --variant 1b --model-dir lightonai/LightOnOCR-3-1B \
//!     --device cuda:0 --mode grounding \
//!     page.png
//! ```

mod utils;

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tracing::{error, info};

use oar_ocr_vl::RuntimeConfig;
use oar_ocr_vl::lighton_ocr::{
    LightOnOcr3, LightOnOcr3Mode, LightOnOcr3Variant, fit_page, fix_escaped_dollars,
    grounding_markdown, parse_grounding,
};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use utils::token_fingerprint;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Variant {
    #[value(name = "0.8b")]
    V0_8B,
    #[value(name = "1b")]
    V1B,
    #[value(name = "4b")]
    V4B,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Mode {
    /// Page Markdown (empty prompt)
    Transcription,
    /// Labeled blocks with boxes (the `grounding` prompt)
    Grounding,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Dtype {
    /// BF16 on CUDA, F32 elsewhere
    Auto,
    F32,
    Bf16,
}

#[derive(Parser)]
#[command(name = "lighton_ocr")]
#[command(about = "LightOnOCR-3 page OCR - transcription and grounding")]
struct Args {
    /// Checkpoint variant
    #[arg(long, value_enum)]
    variant: Variant,

    /// Path to the model directory (default: the variant's repository ID)
    #[arg(short, long)]
    model_dir: Option<PathBuf>,

    /// Paths to page images
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Prompt mode (default: transcription)
    #[arg(long, value_enum, default_value = "transcription")]
    mode: Mode,

    /// Model dtype (default: auto)
    #[arg(long, value_enum, default_value = "auto")]
    dtype: Dtype,

    /// Maximum number of tokens to generate per page
    #[arg(long, default_value_t = oar_ocr_vl::lighton_ocr::DEFAULT_MAX_NEW_TOKENS)]
    max_tokens: usize,

    /// Run the first page once before timing
    #[arg(long, default_value_t = false)]
    warmup: bool,

    /// Print the model output as generated, without the dollar repair or block parsing
    #[arg(long, default_value_t = false)]
    raw: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();
    let variant = match args.variant {
        Variant::V0_8B => LightOnOcr3Variant::V0_8B,
        Variant::V1B => LightOnOcr3Variant::V1B,
        Variant::V4B => LightOnOcr3Variant::V4B,
    };
    let mode = match args.mode {
        Mode::Transcription => LightOnOcr3Mode::Transcription,
        Mode::Grounding => LightOnOcr3Mode::Grounding,
    };
    let mut runtime = RuntimeConfig::new(parse_device(&args.device)?);
    match args.dtype {
        Dtype::Auto => {}
        Dtype::F32 => runtime = runtime.with_dtype(candle_core::DType::F32),
        Dtype::Bf16 => runtime = runtime.with_dtype(candle_core::DType::BF16),
    }
    let model_dir = args
        .model_dir
        .unwrap_or_else(|| PathBuf::from(variant.repo_id()));

    info!(
        "Loading {} from: {}",
        variant.repo_id(),
        model_dir.display()
    );
    let load_start = Instant::now();
    let model = LightOnOcr3::from_dir_with_runtime(&model_dir, variant, runtime)?;
    info!(
        "Model loaded in {:.2}ms",
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    if args.warmup
        && let Some(first) = args.images.first()
    {
        let page = fit_page(&load_image(first)?, variant.longest_edge())?;
        model.generate_tokens(&[page], mode, args.max_tokens)?;
    }

    let mut total_time = Duration::ZERO;
    let mut total_tokens = 0usize;
    for image_path in &args.images {
        let page = match load_image(image_path)
            .map_err(|e| e.to_string())
            .and_then(|image| fit_page(&image, variant.longest_edge()).map_err(|e| e.to_string()))
        {
            Ok(page) => page,
            Err(e) => {
                error!("Failed to load {}: {e}", image_path.display());
                continue;
            }
        };
        let start = Instant::now();
        let tokens = model
            .generate_tokens(std::slice::from_ref(&page), mode, args.max_tokens)?
            .remove(0)?;
        let elapsed = start.elapsed();
        total_time += elapsed;
        total_tokens += tokens.len();
        info!(
            "{}: {:.2}ms, tokens: {}, fingerprint: {:016x}",
            image_path.display(),
            elapsed.as_secs_f64() * 1000.0,
            tokens.len(),
            token_fingerprint(&tokens)
        );
        let raw = model.decode_tokens(&tokens)?;
        if args.raw {
            println!("{raw}");
            continue;
        }
        let text = fix_escaped_dollars(&raw);
        match mode {
            LightOnOcr3Mode::Grounding => {
                let blocks = parse_grounding(&text);
                let (width, height) = (page.width() as f32, page.height() as f32);
                for block in &blocks {
                    let [x1, y1, x2, y2] = block.bbox.map(|v| v as f32 / 1000.0);
                    println!(
                        "[{}{}] ({:.0}, {:.0}, {:.0}, {:.0})",
                        block.label,
                        if block.continues { "+" } else { "" },
                        x1 * width,
                        y1 * height,
                        x2 * width,
                        y2 * height
                    );
                }
                println!("\n{}", grounding_markdown(&blocks));
            }
            _ => println!("{}", text.trim()),
        }
    }
    info!(
        "Summary: images={}, total={:.2}ms, tokens={}, throughput={:.2} tokens/s",
        args.images.len(),
        total_time.as_secs_f64() * 1000.0,
        total_tokens,
        total_tokens as f64 / total_time.as_secs_f64().max(f64::EPSILON)
    );
    Ok(())
}
