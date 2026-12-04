//! VenusOCR 2.0 Region Recognition Example (Candle-based)
//!
//! Recognizes cropped document regions with the 1B VenusOCR checkpoint: text, formula (LaTeX) or table (OTSL,
//! printed as HTML unless `--raw`). `--ptp2` loads the checkpoint's PTPv2 draft for lossless speculative decoding.
//! With `--layout-dir`, parses full pages to Markdown with PP-DocLayout regions instead.
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example venusocr -- [OPTIONS] <IMAGES>...
//! ```
//!
//! # Example
//!
//! ```bash
//! cargo run -p oar-ocr-vl --features cuda --release --example venusocr -- \
//!     --model-dir flow3rdown/VenusOCR \
//!     --device cuda:0 \
//!     --task table --ptp2 \
//!     table.png
//! ```

mod utils;

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tracing::{error, info};

use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::{convert_otsl_to_html, parse_device};
use oar_ocr_vl::{
    LayoutPageParser, PageParser, PpDocLayoutSource, RuntimeConfig, VenusOcr, VenusOcrTask,
};
use utils::token_fingerprint;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Task {
    /// Text recognition
    Text,
    /// Formula recognition (LaTeX)
    Formula,
    /// Table recognition; OTSL is converted to HTML unless --raw
    Table,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Dtype {
    /// BF16 on CUDA, F32 elsewhere
    Auto,
    F32,
    Bf16,
}

#[derive(Parser)]
#[command(name = "venusocr")]
#[command(about = "VenusOCR 2.0 region recognition - text, formula, and table")]
struct Args {
    /// Path to a VenusOCR model directory
    #[arg(short, long, default_value = "flow3rdown/VenusOCR")]
    model_dir: PathBuf,

    /// Paths to cropped region images
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Recognition task (default: text)
    #[arg(short, long, value_enum, default_value = "text")]
    task: Task,

    /// Model dtype (default: auto)
    #[arg(long, value_enum, default_value = "auto")]
    dtype: Dtype,

    /// Load the PTPv2 draft from <model-dir>/ptp2 for speculative decoding
    #[arg(long, default_value_t = false)]
    ptp2: bool,

    /// Maximum number of tokens to generate (default: 2048, as the checkpoint's script)
    #[arg(long, default_value = "2048")]
    max_tokens: usize,

    /// Recognize the first image once before timing
    #[arg(long, default_value_t = false)]
    warmup: bool,

    /// Print raw model output without OTSL conversion
    #[arg(long, default_value_t = false)]
    raw: bool,

    /// Parse full pages with this PP-DocLayoutV2/V3/V4 checkpoint instead of recognizing crops
    #[arg(long)]
    layout_dir: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();
    let task = match args.task {
        Task::Text => VenusOcrTask::Text,
        Task::Formula => VenusOcrTask::Formula,
        Task::Table => VenusOcrTask::Table,
    };
    let device = parse_device(&args.device)?;
    let mut runtime = RuntimeConfig::new(device.clone());
    match args.dtype {
        Dtype::Auto => {}
        Dtype::F32 => runtime = runtime.with_dtype(candle_core::DType::F32),
        Dtype::Bf16 => runtime = runtime.with_dtype(candle_core::DType::BF16),
    }

    info!("Loading VenusOCR from: {}", args.model_dir.display());
    let load_start = Instant::now();
    let model = if args.ptp2 {
        VenusOcr::from_dir_with_ptp2_runtime(&args.model_dir, runtime)?
    } else {
        VenusOcr::from_dir_with_runtime(&args.model_dir, runtime)?
    };
    info!(
        "Model loaded in {:.2}ms{}",
        load_start.elapsed().as_secs_f64() * 1000.0,
        model
            .ptp2_num_speculative_tokens()
            .map(|n| format!(", PTPv2 enabled ({n} speculative tokens)"))
            .unwrap_or_default()
    );

    if let Some(layout_dir) = &args.layout_dir {
        let parser = LayoutPageParser::new(PpDocLayoutSource::from_dir(layout_dir, device)?, model);
        if args.warmup
            && let Some(first) = args.images.first()
        {
            parser.parse_page(&load_image(first)?, &Default::default())?;
        }
        for image_path in &args.images {
            let start = Instant::now();
            let page = parser.parse_page(&load_image(image_path)?, &Default::default())?;
            info!(
                "{}: {:.2}ms, blocks: {}",
                image_path.display(),
                start.elapsed().as_secs_f64() * 1000.0,
                page.blocks.len()
            );
            for block in &page.blocks {
                tracing::debug!("{} {:?}", block.block_type, block.bbox);
            }
            println!("{}", page.markdown.unwrap_or_default());
        }
        return Ok(());
    }

    if args.warmup
        && let Some(first) = args.images.first()
    {
        model.generate_tokens(&[load_image(first)?], &[task], args.max_tokens)?;
    }

    let mut total_time = Duration::ZERO;
    let mut total_tokens = 0usize;
    for image_path in &args.images {
        let image = match load_image(image_path) {
            Ok(image) => image,
            Err(e) => {
                error!("Failed to load {}: {e}", image_path.display());
                continue;
            }
        };
        let start = Instant::now();
        let tokens = model
            .generate_tokens(&[image], &[task], args.max_tokens)?
            .remove(0);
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
        let text = model.decode_tokens(&tokens)?;
        if matches!(args.task, Task::Table) && !args.raw {
            println!("{}", convert_otsl_to_html(&text));
        } else {
            println!("{text}");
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
