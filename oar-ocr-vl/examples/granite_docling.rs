//! Generate native DocLang for a page using a local Granite Docling checkpoint.
use clap::Parser;
use oar_ocr_vl::{
    GraniteDocling, GraniteDoclingLoadOptions, GraniteDoclingTask, RuntimeConfig,
    utils::{image::load_image, parse_device},
};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "auto")]
    device: String,
    /// Full model-card task prompt, e.g. "<doclang> [<table>, <formula>]".
    #[arg(long, default_value = "<doclang>")]
    prompt: String,
    #[arg(long, default_value_t = 16_384)]
    max_new_tokens: usize,
    /// Run the target alone for comparison with speculative generation.
    #[arg(long)]
    no_mtp: bool,
    /// Use eager decoding in place of CUDA graph capture and replay.
    #[arg(long)]
    no_cuda_graphs: bool,
    image: PathBuf,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let model = GraniteDocling::from_dir_with_options(
        args.model_dir,
        RuntimeConfig::new(parse_device(&args.device)?),
        GraniteDoclingLoadOptions::default()
            .with_mtp(!args.no_mtp)
            .with_cuda_graphs(!args.no_cuda_graphs),
    )?;
    println!(
        "{}",
        model.generate(
            &load_image(args.image)?,
            &GraniteDoclingTask::Custom(args.prompt),
            args.max_new_tokens
        )?
    );
    Ok(())
}
