//! Chandra OCR 2 Page OCR Example (Candle-based)
//!
//! OCRs pages to HTML layout blocks with the official `ocr_layout` prompt, listing every block with
//! its label and pixel box before the page Markdown; `--task ocr` asks for HTML without blocks.
//! The weights are under a modified OpenRAIL-M license (research, personal use, and organizations
//! under $2M in revenue or funding; no competitors of Datalab) whose terms also apply to the output.
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example chandra_ocr -- [OPTIONS] <IMAGES>...
//! ```
//!
//! # Example
//!
//! ```bash
//! cargo run -p oar-ocr-vl --features cuda --release --example chandra_ocr -- \
//!     --model-dir datalab-to/chandra-ocr-2 --device cuda:0 \
//!     page.png
//! ```

mod utils;

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tracing::{error, info};

use oar_ocr_vl::RuntimeConfig;
use oar_ocr_vl::chandra_ocr::{
    ChandraOcr2, ChandraOcr2ParseOptions, ChandraOcr2Task, REPO_ID, parse_output,
};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use utils::token_fingerprint;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Task {
    /// HTML layout blocks with labels and boxes
    Layout,
    /// HTML without layout blocks
    Ocr,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Dtype {
    /// BF16 on CUDA, F32 elsewhere
    Auto,
    F32,
    Bf16,
}

#[derive(Parser)]
#[command(name = "chandra_ocr")]
#[command(about = "Chandra OCR 2 page OCR - HTML layout blocks and Markdown")]
struct Args {
    /// Path to the model directory (default: the repository ID)
    #[arg(short, long)]
    model_dir: Option<PathBuf>,

    /// Paths to page images
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Prompt (default: layout)
    #[arg(long, value_enum, default_value = "layout")]
    task: Task,

    /// Keep page headers and footers in the Markdown
    #[arg(long, default_value_t = false)]
    include_headers_footers: bool,

    /// Model dtype (default: auto)
    #[arg(long, value_enum, default_value = "auto")]
    dtype: Dtype,

    /// Maximum number of tokens to generate per page
    #[arg(long, default_value_t = oar_ocr_vl::chandra_ocr::DEFAULT_MAX_NEW_TOKENS)]
    max_tokens: usize,

    /// Run the first page once before timing
    #[arg(long, default_value_t = false)]
    warmup: bool,

    /// Print the model output as generated, without post-processing
    #[arg(long, default_value_t = false)]
    raw: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();
    let task = match args.task {
        Task::Layout => ChandraOcr2Task::OcrLayout,
        Task::Ocr => ChandraOcr2Task::Ocr,
    };
    let options = ChandraOcr2ParseOptions::default()
        .with_task(task)
        .with_include_headers_footers(args.include_headers_footers);
    let mut runtime = RuntimeConfig::new(parse_device(&args.device)?);
    match args.dtype {
        Dtype::Auto => {}
        Dtype::F32 => runtime = runtime.with_dtype(candle_core::DType::F32),
        Dtype::Bf16 => runtime = runtime.with_dtype(candle_core::DType::BF16),
    }
    let model_dir = args.model_dir.unwrap_or_else(|| PathBuf::from(REPO_ID));

    info!("Loading {REPO_ID} from: {}", model_dir.display());
    let load_start = Instant::now();
    let model = ChandraOcr2::from_dir_with_runtime(&model_dir, runtime)?;
    info!(
        "Model loaded in {:.2}ms",
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    if args.warmup
        && let Some(first) = args.images.first()
    {
        model.generate_tokens(&[load_image(first)?], task, args.max_tokens)?;
    }

    let mut total_time = Duration::ZERO;
    let mut total_tokens = 0usize;
    for image_path in &args.images {
        let page = match load_image(image_path) {
            Ok(page) => page,
            Err(e) => {
                error!("Failed to load {}: {e}", image_path.display());
                continue;
            }
        };
        let start = Instant::now();
        let tokens = model
            .generate_tokens(std::slice::from_ref(&page), task, args.max_tokens)?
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
        let document = parse_output(&raw, &options);
        let (width, height) = (page.width() as f32, page.height() as f32);
        for block in &document.blocks {
            let [x1, y1, x2, y2] = block.bbox;
            println!(
                "[{}] ({:.0}, {:.0}, {:.0}, {:.0})",
                block.block_type,
                x1 * width,
                y1 * height,
                x2 * width,
                y2 * height
            );
        }
        for diagnostic in &document.diagnostics {
            println!("! {}", diagnostic.message);
        }
        if !document.blocks.is_empty() {
            println!();
        }
        println!("{}", document.markdown.unwrap_or_default());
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
