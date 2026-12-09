//! Generate native DocLang for a page using a local Granite Docling checkpoint.
mod utils;

use clap::Parser;
use oar_ocr_vl::{
    GraniteDocling, GraniteDoclingLoadOptions, GraniteDoclingTask, Quantization, RuntimeConfig,
    utils::{image::load_image, parse_device},
};
use std::path::PathBuf;
use std::time::Instant;
use tracing::info;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "auto")]
    device: String,
    /// Compute dtype for inference.
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    /// Decoder weight quantization (none, q8 or q4).
    #[arg(long, default_value = "none")]
    quantization: Quantization,
    /// Metal decoder KV cache storage (none or q8).
    #[arg(long, default_value = "none")]
    kv_quant: oar_ocr_vl::KvCacheQuantization,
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
    utils::init_tracing();
    let args = Args::parse();
    let load_start = Instant::now();
    let model = GraniteDocling::from_dir_with_options(
        args.model_dir,
        RuntimeConfig::new(parse_device(&args.device)?)
            .with_dtype_policy(args.dtype.into())
            .with_kv_cache_quantization(args.kv_quant)
            .with_quantization(args.quantization),
        GraniteDoclingLoadOptions::default()
            .with_mtp(!args.no_mtp)
            .with_cuda_graphs(!args.no_cuda_graphs),
    )?;
    info!(
        "Model loaded in {:.2}ms",
        load_start.elapsed().as_secs_f64() * 1000.0
    );
    let image = load_image(args.image)?;
    let start = Instant::now();
    let tokens = model
        .generate_tokens(
            &image,
            &GraniteDoclingTask::Custom(args.prompt),
            args.max_new_tokens,
        )
        .map_err(|e| oar_ocr_vl::utils::error_chain_message("Granite Docling generation", &e))?;
    info!(
        "Inference time: {:.2}ms, tokens: {}, fingerprint: {:016x}",
        start.elapsed().as_secs_f64() * 1000.0,
        tokens.len(),
        utils::token_fingerprint(&tokens)
    );
    tracing::debug!(?tokens, "Generated token IDs");
    println!("{}", model.decode_tokens(&tokens)?);
    Ok(())
}
