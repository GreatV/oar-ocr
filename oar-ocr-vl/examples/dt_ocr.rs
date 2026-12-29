//! DT-OCR-1.0 element recognition or layout-guided page parsing.
mod utils;

use clap::{Parser, ValueEnum};
use oar_ocr_vl::utils::{image::load_image, parse_device};
use oar_ocr_vl::{
    DtOcr, DtOcrGenerationOptions, DtOcrParseOptions, DtOcrTask, LayoutPageParser, PageParser,
    PpDocLayoutSource, RuntimeConfig,
};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    Text,
    Table,
    Formula,
}

#[derive(Parser)]
#[command(about = "Read a DT-OCR-1.0 crop or parse pages with --layout-dir")]
struct Args {
    #[arg(short, long, default_value = "inclusionAI/DT-OCR-1.0")]
    model_dir: PathBuf,
    /// Parse full pages using a PP-DocLayout checkpoint.
    #[arg(short, long, conflicts_with_all = ["task", "raw"])]
    layout_dir: Option<PathBuf>,
    /// Crop task, defaults to text.
    #[arg(short, long, value_enum)]
    task: Option<Task>,
    /// Print the raw crop response, including OTSL for tables.
    #[arg(long)]
    raw: bool,
    #[arg(short, long, default_value = "auto")]
    device: String,
    #[arg(long, value_enum, default_value = "auto")]
    dtype: utils::Dtype,
    #[arg(long, default_value = "none")]
    quantization: oar_ocr_vl::Quantization,
    /// Completion budget per region and attempt.
    #[arg(long, default_value_t = 16384)]
    max_tokens: usize,
    /// Disable formula and repetition retries.
    #[arg(long)]
    no_retry: bool,
    /// Disable final Markdown page rules.
    #[arg(long)]
    no_page_rules: bool,
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    utils::init_tracing();
    let args = Args::parse();
    let runtime =
        RuntimeConfig::new(parse_device(&args.device)?).with_dtype_policy(args.dtype.into());
    let generation = DtOcrGenerationOptions::default()
        .with_max_new_tokens(args.max_tokens)
        .with_retry(!args.no_retry);
    let options = DtOcrParseOptions::default()
        .with_generation(generation)
        .with_page_rules(!args.no_page_rules);
    let model = DtOcr::from_dir_with_runtime(
        &args.model_dir,
        runtime.clone().with_quantization(args.quantization),
    )?
    .with_options(options);
    let parser = args
        .layout_dir
        .map(|dir| PpDocLayoutSource::from_dir_with_runtime(dir, runtime))
        .transpose()?
        .map(|layout| LayoutPageParser::new(layout, &model));
    let task = match args.task.unwrap_or(Task::Text) {
        Task::Text => DtOcrTask::Text,
        Task::Table => DtOcrTask::Table,
        Task::Formula => DtOcrTask::Formula,
    };
    for path in &args.images {
        let image = load_image(path)?;
        let output = if let Some(parser) = &parser {
            parser
                .parse_page(&image, &Default::default())?
                .markdown
                .unwrap_or_default()
        } else if args.raw {
            model.generate(&image, task, &generation)?
        } else {
            model.recognize_element(&image, task)?
        };
        println!("{output}");
    }
    Ok(())
}
