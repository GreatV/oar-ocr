//! Detect page regions in reading order with a local PP-DocLayout checkpoint.
mod utils;

use clap::Parser;
use oar_ocr_vl::utils::{image::load_image, parse_device};
use oar_ocr_vl::{LayoutSource, PpDocLayoutSource, RuntimeConfig};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Detect document layout with PP-DocLayoutV2, V3 or V4")]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "auto")]
    device: String,
    /// Compute dtype. Auto uses F32 for PP-DocLayout.
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let runtime =
        RuntimeConfig::new(parse_device(&args.device)?).with_dtype_policy(args.dtype.into());
    let model = PpDocLayoutSource::from_dir_with_runtime(args.model_dir, runtime)?;
    for path in args.images {
        let regions = model.detect(&load_image(&path)?)?;
        println!(
            "{}",
            serde_json::json!({"image": path, "regions": regions.elements})
        );
    }
    Ok(())
}
