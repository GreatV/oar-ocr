//! Nemotron Parse family page parsing example (Candle-based).
//!
//! Runs Nemotron-3.5-Parse or an OpenThai Markdown checkpoint on whole pages and prints the
//! rendered Markdown. `--dflash-dir` adds the DFlash2 draft for speculative decoding; the output
//! is the same as without it.
//!
//! # Example
//!
//! ```bash
//! cargo run -p oar-ocr-vl --release --features cuda --example nemotron_parse -- \
//!     --model-dir nvidia/Nemotron-3.5-Parse \
//!     --dflash-dir nvidia/Nemotron-3.5-Parse/dflash2 \
//!     --device cuda:0 \
//!     page.png
//! ```

mod utils;

use clap::Parser;
use oar_ocr_vl::nemotron_parse::NemotronParse;
use oar_ocr_vl::utils::{image::load_image, parse_device};
use oar_ocr_vl::{AnyPageParserOptions, PageParser};
use std::path::PathBuf;
use std::time::Instant;
use tracing::info;

#[derive(Parser)]
#[command(name = "nemotron_parse")]
#[command(about = "Nemotron Parse family single-pass page parsing")]
struct Args {
    /// Path to the checkpoint directory
    #[arg(short, long)]
    model_dir: PathBuf,

    /// Optional DFlash2 draft directory (official checkpoints: <model-dir>/dflash2)
    #[arg(long)]
    dflash_dir: Option<PathBuf>,

    /// Paths to one or more page images
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Maximum number of tokens to generate (default: the checkpoint's limit)
    #[arg(long)]
    max_tokens: Option<usize>,

    /// Print the raw model output instead of Markdown
    #[arg(long, default_value_t = false)]
    raw: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();
    let device = parse_device(&args.device)?;
    let start = Instant::now();
    let model = match &args.dflash_dir {
        Some(dir) => NemotronParse::from_dirs(&args.model_dir, dir, device)?,
        None => NemotronParse::from_dir(&args.model_dir, device)?,
    };
    info!(
        "Loaded in {:.2?}{}",
        start.elapsed(),
        model
            .dflash_num_speculative_tokens()
            .map(|n| format!(", DFlash2 enabled ({n} speculative tokens)"))
            .unwrap_or_default()
    );
    let mut options = AnyPageParserOptions::default();
    if let Some(max_tokens) = args.max_tokens {
        options = options.with_max_new_tokens(max_tokens);
    }
    for path in &args.images {
        let image = load_image(path)?;
        let start = Instant::now();
        let page = model.parse_page(&image, &options)?;
        info!("{}: parsed in {:.2?}", path.display(), start.elapsed());
        let text = if args.raw {
            page.raw_output
        } else {
            page.markdown
        };
        println!("{}", text.unwrap_or_default());
    }
    Ok(())
}
