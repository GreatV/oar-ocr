//! Full-page Markdown parsing with the OvisOCR3 checkpoint.
mod utils;

use clap::Parser;
use oar_ocr_vl::ovisocr3::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::utils::{image::load_image, parse_device};
use oar_ocr_vl::{OvisOcr3, Quantization, RuntimeConfig};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Parse documents with OvisOCR3")]
struct Args {
    /// Local OvisOCR3 checkpoint directory.
    #[arg(short, long)]
    model_dir: PathBuf,
    #[arg(short, long, default_value = "auto")]
    device: String,
    /// Compute dtype for inference.
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    /// Decoder weight quantization (none, q8 or q4).
    #[arg(long, default_value = "none")]
    quantization: Quantization,
    #[arg(long, default_value_t = DEFAULT_MAX_NEW_TOKENS)]
    max_tokens: usize,
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();
    let runtime = RuntimeConfig::new(parse_device(&args.device)?)
        .with_dtype_policy(args.dtype.into())
        .with_quantization(args.quantization);
    let model = OvisOcr3::from_dir_with_runtime(&args.model_dir, runtime)?;
    let images = args
        .images
        .iter()
        .map(load_image)
        .collect::<Result<Vec<_>, _>>()?;
    for (path, text) in args
        .images
        .iter()
        .zip(model.parse(&images, args.max_tokens)?)
    {
        println!("{}\n{}", path.display(), text?);
    }
    Ok(())
}
