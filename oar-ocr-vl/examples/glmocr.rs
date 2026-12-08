//! GLM-OCR Recognition Example (Candle-based)
//!
//! This example demonstrates how to run `zai-org/GLM-OCR` in Rust.
//!
//! # Usage
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example glmocr -- [OPTIONS] <IMAGES>...
//! ```
//!
//! # Examples
//!
//! ```bash
//! cargo run -p oar-ocr-vl --example glmocr -- \
//!     --model-dir zai-org/GLM-OCR \
//!     --prompt "Text Recognition:" \
//!     document.jpg
//! ```

mod utils;

use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;
use tracing::{error, info};

use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{GlmOcr, GlmOcrLoadOptions};
use utils::token_fingerprint;

#[derive(Parser)]
#[command(name = "glmocr")]
#[command(about = "GLM-OCR Recognition Example - image-to-text using Candle")]
struct Args {
    /// Compute dtype for inference.
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    /// Decoder weight quantization (none, q8 or q4).
    #[arg(long, default_value = "none")]
    quantization: oar_ocr_vl::Quantization,

    /// Path to the GLM-OCR model directory
    #[arg(short, long)]
    model_dir: PathBuf,

    /// Paths to input images to process
    #[arg(required = true)]
    images: Vec<PathBuf>,

    /// Device to run on: auto, cpu, cuda, cuda:N, or metal (default: auto)
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Maximum number of tokens to generate (default: 4096)
    #[arg(long, default_value = "4096")]
    max_tokens: usize,

    /// Disable the MTP draft head and use autoregressive decoding.
    #[arg(long)]
    no_mtp: bool,

    /// Instruction prompt (default: Text Recognition)
    #[arg(long, default_value = "Text Recognition:")]
    prompt: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();

    if !args.model_dir.exists() {
        error!("Model directory not found: {}", args.model_dir.display());
        return Err("Model directory not found".into());
    }

    let existing_images: Vec<PathBuf> = args
        .images
        .into_iter()
        .filter(|path| {
            if path.exists() {
                true
            } else {
                error!("Image file not found: {}", path.display());
                false
            }
        })
        .collect();
    if existing_images.is_empty() {
        return Err("No valid image files found".into());
    }

    let device = parse_device(&args.device)?;
    info!("Using device: {:?}", device);

    info!("Loading GLM-OCR model from: {}", args.model_dir.display());
    let load_start = Instant::now();
    let model = GlmOcr::from_dir_with_options(
        &args.model_dir,
        oar_ocr_vl::RuntimeConfig::new(device)
            .with_dtype_policy(args.dtype.into())
            .with_quantization(args.quantization),
        GlmOcrLoadOptions::default().with_mtp(!args.no_mtp),
    )?;
    info!(
        "Model loaded in {:.2}ms",
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    info!("\n=== Processing {} images ===", existing_images.len());
    for image_path in &existing_images {
        info!("\nProcessing: {}", image_path.display());
        let rgb_img = match load_image(image_path) {
            Ok(img) => img,
            Err(e) => {
                error!("  Failed to load image: {}", e);
                continue;
            }
        };

        let infer_start = Instant::now();
        match model.generate_tokens(&[rgb_img], &[args.prompt.as_str()], args.max_tokens) {
            Ok(mut results) if !results.is_empty() => {
                let tokens = results.remove(0);
                tracing::debug!(?tokens, "Generated token IDs");
                info!(
                    "  Inference time: {:.2}ms, tokens: {}, fingerprint: {:016x}",
                    infer_start.elapsed().as_secs_f64() * 1000.0,
                    tokens.len(),
                    token_fingerprint(&tokens)
                );
                println!("{}", model.decode_tokens(&tokens)?);
            }
            Ok(_) => error!("  No result returned from model"),
            Err(e) => error!("  Inference failed: {}", e),
        }
    }

    Ok(())
}
