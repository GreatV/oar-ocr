//! Infinity-Parser2-Flash Document Parsing Example (Candle-based)
//!
//! Parses pages with the official doc2json prompt, listing every layout element with its category
//! and pixel box before the page Markdown, or with `--task doc2md`, writes the Markdown directly.
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example infinity_parser2 -- [OPTIONS] <IMAGES>...
//! ```
//!
//! # Example
//!
//! ```bash
//! cargo run -p oar-ocr-vl --features cuda --release --example infinity_parser2 -- \
//!     --model-dir infly/Infinity-Parser2-Flash --device cuda:0 \
//!     page.png
//! ```

mod utils;

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tracing::{error, info};

use oar_ocr_vl::RuntimeConfig;
use oar_ocr_vl::infinity_parser2::{InfinityParser2, InfinityParser2Task, REPO_ID, parse_output};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use utils::token_fingerprint;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Task {
    /// Layout elements as JSON, rendered to Markdown
    Doc2json,
    /// Markdown directly
    Doc2md,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Dtype {
    /// BF16 on CUDA, F32 elsewhere
    Auto,
    F32,
    Bf16,
}

#[derive(Parser)]
#[command(name = "infinity_parser2")]
#[command(about = "Infinity-Parser2-Flash document parsing - layout JSON and Markdown")]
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

    /// Prompt (default: doc2json)
    #[arg(long, value_enum, default_value = "doc2json")]
    task: Task,

    /// Model dtype (default: auto)
    #[arg(long, value_enum, default_value = "auto")]
    dtype: Dtype,

    /// Maximum number of tokens to generate per page
    #[arg(long, default_value_t = oar_ocr_vl::infinity_parser2::DEFAULT_MAX_NEW_TOKENS)]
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
        Task::Doc2json => InfinityParser2Task::Doc2Json,
        Task::Doc2md => InfinityParser2Task::Doc2Md,
    };
    let mut runtime = RuntimeConfig::new(parse_device(&args.device)?);
    match args.dtype {
        Dtype::Auto => {}
        Dtype::F32 => runtime = runtime.with_dtype(candle_core::DType::F32),
        Dtype::Bf16 => runtime = runtime.with_dtype(candle_core::DType::BF16),
    }
    let model_dir = args.model_dir.unwrap_or_else(|| PathBuf::from(REPO_ID));

    info!("Loading {REPO_ID} from: {}", model_dir.display());
    let load_start = Instant::now();
    let model = InfinityParser2::from_dir_with_runtime(&model_dir, runtime)?;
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
        let document = parse_output(task, &raw);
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
