//! Typhoon OCR V2 Document Parsing Example (Candle-based)
//!
//! Parses pages with the official prompt, listing every layout element with its category and pixel
//! box before the page Markdown. `--extract` asks for key information as JSON (all fields, or the
//! ones named with `--fields`), and `--question` asks a question about the page; both are meant for
//! the 2B model. The weights are also subject to the OpenTyphoon Terms and Conditions
//! (https://opentyphoon.ai/tac).
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example typhoon_ocr -- [OPTIONS] --model-dir <DIR> <IMAGES>...
//! ```
//!
//! # Example
//!
//! ```bash
//! cargo run -p oar-ocr-vl --features cuda --release --example typhoon_ocr -- \
//!     --model-dir typhoon-ai/typhoon-ocr2-2b --device cuda:0 \
//!     page.png
//! ```

mod utils;

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tracing::{error, info};

use oar_ocr_vl::RuntimeConfig;
use oar_ocr_vl::typhoon_ocr::{
    TyphoonOcr2, TyphoonOcr2ParseOptions, TyphoonOcr2Task, parse_output,
};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use utils::token_fingerprint;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Dtype {
    /// BF16 on CUDA, F32 elsewhere
    Auto,
    F32,
    Bf16,
}

#[derive(Parser)]
#[command(name = "typhoon_ocr")]
#[command(about = "Typhoon OCR V2 document parsing - layout JSON, key information and questions")]
struct Args {
    /// Path to the model directory (typhoon-ai/typhoon-ocr2-0.8b or typhoon-ai/typhoon-ocr2-2b)
    #[arg(short, long)]
    model_dir: PathBuf,

    /// Paths to page images
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Extract key information as JSON instead of parsing the page
    #[arg(long, default_value_t = false, conflicts_with = "question")]
    extract: bool,

    /// Fields to extract with --extract, separated by commas (default: every printed label)
    #[arg(long, requires = "extract", value_delimiter = ',')]
    fields: Vec<String>,

    /// Ask this question about the page instead of parsing it
    #[arg(long)]
    question: Option<String>,

    /// Keep header, footer and page-footnote text in the Markdown
    #[arg(long, default_value_t = false)]
    keep_header_footer: bool,

    /// Model dtype (default: auto)
    #[arg(long, value_enum, default_value = "auto")]
    dtype: Dtype,

    /// Maximum number of tokens to generate per page
    #[arg(long, default_value_t = oar_ocr_vl::typhoon_ocr::DEFAULT_MAX_NEW_TOKENS)]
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
    let task = match (&args.question, args.extract) {
        (Some(question), _) => TyphoonOcr2Task::Ask(question.clone()),
        (None, true) => TyphoonOcr2Task::ExtractFields(args.fields.clone()),
        (None, false) => TyphoonOcr2Task::Parse,
    };
    let options = TyphoonOcr2ParseOptions::default()
        .with_task(task.clone())
        .with_keep_header_footer(args.keep_header_footer);
    let mut runtime = RuntimeConfig::new(parse_device(&args.device)?);
    match args.dtype {
        Dtype::Auto => {}
        Dtype::F32 => runtime = runtime.with_dtype(candle_core::DType::F32),
        Dtype::Bf16 => runtime = runtime.with_dtype(candle_core::DType::BF16),
    }

    info!("Loading Typhoon OCR V2 from: {}", args.model_dir.display());
    let load_start = Instant::now();
    let model = TyphoonOcr2::from_dir_with_runtime(&args.model_dir, runtime)?;
    info!(
        "Model loaded in {:.2}ms",
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    if args.warmup
        && let Some(first) = args.images.first()
    {
        model.generate_tokens(&[load_image(first)?], &task, args.max_tokens)?;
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
            .generate_tokens(std::slice::from_ref(&page), &task, args.max_tokens)?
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
