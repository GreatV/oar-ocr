mod args;
mod indra;
mod ocria;
mod openthai;
mod parallel;
mod pdf;

use anyhow::{Context, Result, bail, ensure};
use args::{Cli, Command, Common, IndraFormat, OcrFormat, OcrPreset, PageFormat, StructurePreset};
use clap::Parser;
use image::RgbImage;
use oar_ocr::{
    core::config::{OrtExecutionProvider, OrtSessionConfig},
    indra::IndraOcrBuilder,
    oarocr::{DetectionTiling, OAROCR, OAROCRBuilder, OARStructure, OARStructureBuilder},
};
use oar_ocr_vl::{
    AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, AnyPageParserOptions, PageParser,
};
use pdf::Input;
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Write},
    ops::Range,
    path::PathBuf,
    process::ExitCode,
    sync::Arc,
    sync::atomic::{AtomicUsize, Ordering},
};

// Match the largest default image batch while bounding rendered page memory.
const PAGE_BATCH_SIZE: usize = 8;

struct Document {
    text: String,
    json: Value,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    // Candle reads this on every CPU matmul and otherwise re-reads /proc/cpuinfo.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let threads = default_cpu_threads();
        // SAFETY: The process is still single-threaded.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", threads.to_string()) };
    }
    tracing_subscriber::fmt()
        .with_max_level(if cli.verbose {
            tracing::Level::INFO
        } else {
            tracing::Level::WARN
        })
        .with_writer(io::stderr)
        .without_time()
        .init();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    if matches!(&cli.command, Command::Parse(args) if args.list_models) {
        for model in AnyPageParserModel::ALL {
            println!("{model}");
        }
        return Ok(());
    }
    rayon::ThreadPoolBuilder::new().build_global()?;
    let (paths, format) = match &cli.command {
        Command::Ocr(args) => (
            &args.images,
            match args.format {
                OcrFormat::Json => PageFormat::Json,
                OcrFormat::Text => PageFormat::Markdown,
            },
        ),
        Command::Structure(args) => (&args.images, args.format),
        Command::Indra(args) => (
            &args.images,
            match args.format {
                IndraFormat::Json => PageFormat::Json,
                IndraFormat::Doclang => PageFormat::Doclang,
                IndraFormat::Markdown | IndraFormat::Text => PageFormat::Markdown,
            },
        ),
        Command::Parse(args) => (&args.images, args.format),
    };
    let doclang = format == PageFormat::Doclang;
    let inputs = paths
        .iter()
        .map(|path| {
            Input::open(path, cli.common.pages.as_ref())
                .with_context(|| format!("could not open {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let destinations = output_paths(&inputs, &cli.common, format)?;
    let devices = args::split_devices(&cli.common.device);
    let multi = devices.len() > 1;
    let inputs = inputs
        .into_iter()
        .map(std::sync::Arc::new)
        .collect::<Vec<_>>();
    let inputs = &inputs;
    let mode = OutputMode {
        format,
        array: (format == PageFormat::Json && inputs.iter().any(|input| input.is_pdf()))
            || inputs.iter().map(|input| input.pages.len()).sum::<usize>() != 1,
    };
    let total_pages: usize = inputs.iter().map(|input| input.pages.len()).sum();
    match &cli.command {
        Command::Indra(args) => {
            let configs = indra::devices(&devices, args.workers, cli.verbose)?;
            let model_dir = indra::model_dir(args.model_dir.as_deref(), args.math)?;
            let next = AtomicUsize::new(0);
            let make_replica = || {
                let index = next.fetch_add(1, Ordering::SeqCst);
                IndraOcrBuilder::new(&model_dir)
                    .workers(args.workers)
                    .math(args.math)
                    .keep_furniture(args.keep_furniture)
                    .table_heads(args.table_heads)
                    .ort_session(configs[index].clone())
                    .build()
                    .with_context(|| {
                        format!("could not load Indra models from {}", model_dir.display())
                    })
            };
            let format = args.format;
            tracing::info!(
                "Indra models loading on {} device(s), {} worker(s) each; reading {total_pages} page(s)",
                devices.len(),
                args.workers
            );
            process_inputs_parallel(
                inputs.to_vec(),
                ParallelRun {
                    dpi: cli.common.dpi,
                    destinations,
                    mode,
                    batch_size: args
                        .batch_size
                        .unwrap_or_else(|| args.workers.saturating_mul(4).max(8)),
                    per_input: false,
                    replica_count: devices.len(),
                },
                make_replica,
                move |model, images, _, _| indra::recognize(model, images, format),
            )
        }
        Command::Ocr(args) => {
            let build = |device: &str| -> Result<_> {
                let builder = match (&args.models.det, &args.models.rec, &args.models.dict) {
                    (Some(det), Some(rec), Some(dict)) => OAROCRBuilder::new(det, rec, dict),
                    (None, None, None) => match (args.preset, &args.model_dir) {
                        (Some(OcrPreset::Openthai), Some(dir)) => {
                            OAROCRBuilder::openthai_from_dir(dir)
                        }
                        (Some(OcrPreset::Openthai), None) => OAROCRBuilder::openthai(),
                        (Some(OcrPreset::Openthai22), dir) => OAROCRBuilder::openthai_2_2_from_dir(
                            openthai::model_dir(dir.as_deref())?,
                        ),
                        (Some(OcrPreset::OcriaNano), dir) => {
                            OAROCRBuilder::ocria_nano_from_dir(ocria::model_dir(dir.as_deref())?)
                        }
                        (None, _) => OAROCRBuilder::pp_ocrv6(args.size.into()),
                    },
                    _ => bail!("custom OCR models require --det, --rec, and --dict together"),
                };
                let builder = if args.tile_detection {
                    builder.detection_tiling(DetectionTiling::default())
                } else {
                    builder
                };
                builder
                    .ort_session(classic_device(device, cli.verbose)?)
                    .build().context("could not load OCR models; check the network or provide local --det, --rec, and --dict files")
            };
            if multi {
                let make_replica = replica_factory(&devices, build);
                tracing::info!(
                    "OCR models loading on {} device(s); recognizing {total_pages} page(s)",
                    devices.len()
                );
                return process_inputs_parallel(
                    inputs.to_vec(),
                    ParallelRun {
                        dpi: cli.common.dpi,
                        destinations,
                        mode,
                        batch_size: PAGE_BATCH_SIZE,
                        per_input: false,
                        replica_count: devices.len(),
                    },
                    make_replica,
                    |model: &mut OAROCR,
                     images: Vec<RgbImage>,
                     pages: &[(Arc<Input>, usize)],
                     first_index: usize|
                     -> Result<Vec<Document>> {
                        model
                            .predict_with_rows(&images)?
                            .into_iter()
                            .zip(pages.iter().map(|(input, number)| (&**input, *number)))
                            .enumerate()
                            .map(|(offset, (prediction, (input, _)))| {
                                let mut page = prediction.page;
                                page.input_path = input.path.to_string_lossy().into_owned().into();
                                page.index = first_index + offset;
                                Ok(Document {
                                    text: page.text_by_rows(&prediction.row_ids)?,
                                    json: serde_json::to_value(page)?,
                                })
                            })
                            .collect()
                    },
                );
            }
            let model = build(&devices[0])?;
            tracing::info!("OCR models loaded; recognizing {total_pages} page(s)");
            process_inputs(
                inputs,
                &cli.common,
                destinations,
                mode,
                PAGE_BATCH_SIZE,
                false,
                |images, pages, first_index| {
                    model
                        .predict_with_rows(&images)?
                        .into_iter()
                        .zip(pages)
                        .enumerate()
                        .map(|(offset, (prediction, (input, _)))| {
                            let mut page = prediction.page;
                            page.input_path = input.path.to_string_lossy().into_owned().into();
                            page.index = first_index + offset;
                            Ok(Document {
                                text: page.text_by_rows(&prediction.row_ids)?,
                                json: serde_json::to_value(page)?,
                            })
                        })
                        .collect()
                },
            )
        }
        Command::Structure(args) => {
            let build = |device: &str| -> Result<_> {
                let builder = OARStructureBuilder::pp_structurev3();
                let builder = match (&args.models.det, &args.models.rec, &args.models.dict) {
                    (Some(det), Some(rec), Some(dict)) => builder.with_ocr(det, rec, dict),
                    (None, None, None) => match (args.preset, &args.model_dir) {
                        (Some(StructurePreset::OcriaNano), dir) => {
                            OARStructureBuilder::ocria_nano_from_dir(ocria::model_dir(
                                dir.as_deref(),
                            )?)
                        }
                        (None, _) => builder,
                    },
                    _ => bail!("custom OCR models require --det, --rec, and --dict together"),
                };
                let builder = if args.tile_detection {
                    builder.text_detection_tiling(DetectionTiling::default())
                } else {
                    builder
                };
                builder
                    .ort_session(classic_device(device, cli.verbose)?)
                    .build().context("could not load structure models; check model-download connectivity and try again")
            };
            if multi {
                let make_replica = replica_factory(&devices, build);
                tracing::info!(
                    "Structure models loading on {} device(s); parsing {total_pages} page(s)",
                    devices.len()
                );
                return process_inputs_parallel(
                    inputs.to_vec(),
                    ParallelRun {
                        dpi: cli.common.dpi,
                        destinations,
                        mode,
                        batch_size: PAGE_BATCH_SIZE,
                        per_input: false,
                        replica_count: devices.len(),
                    },
                    make_replica,
                    move |model: &mut OARStructure,
                          images: Vec<RgbImage>,
                          pages: &[(Arc<Input>, usize)],
                          first_index: usize|
                          -> Result<Vec<Document>> {
                        model
                            .predict_images(&images)
                            .into_iter()
                            .zip(pages.iter().map(|(input, number)| (&**input, *number)))
                            .enumerate()
                            .map(|(offset, (page, (input, _)))| {
                                let mut page = page?;
                                page.input_path = input.path.to_string_lossy().into_owned().into();
                                page.index = first_index + offset;
                                Ok(Document {
                                    text: if doclang {
                                        page.to_doclang()
                                    } else {
                                        page.to_markdown()
                                    },
                                    json: page.to_json(),
                                })
                            })
                            .collect()
                    },
                );
            }
            let model = build(&devices[0])?;
            tracing::info!("Structure models loaded; parsing {total_pages} page(s)");
            process_inputs(
                inputs,
                &cli.common,
                destinations,
                mode,
                PAGE_BATCH_SIZE,
                false,
                |images, pages, first_index| {
                    model
                        .predict_images(&images)
                        .into_iter()
                        .zip(pages)
                        .enumerate()
                        .map(|(offset, (page, (input, _)))| {
                            let mut page = page?;
                            page.input_path = input.path.to_string_lossy().into_owned().into();
                            page.index = first_index + offset;
                            Ok(Document {
                                text: if doclang {
                                    page.to_doclang()
                                } else {
                                    page.to_markdown()
                                },
                                json: page.to_json(),
                            })
                        })
                        .collect()
                },
            )
        }
        Command::Parse(args) => {
            let model = args.model.unwrap_or(AnyPageParserModel::PaddleOcrVl1_8);
            let batch_size = model.pages_per_request();
            let mut options = AnyPageParserOptions::default();
            if let Some(size) = args.region_batch_size {
                options = options.with_region_batch_size(size);
            }
            if let Some(tokens) = args.max_tokens {
                options = options.with_max_new_tokens(tokens);
            }
            if multi {
                let make_replica =
                    replica_factory(&devices, |device: &str| load_parser(args, model, device));
                tracing::info!(
                    "Page parsers loading on {} device(s); parsing {total_pages} page(s)",
                    devices.len()
                );
                return process_inputs_parallel(
                    inputs.to_vec(),
                    ParallelRun {
                        dpi: cli.common.dpi,
                        destinations,
                        mode,
                        batch_size,
                        per_input: true,
                        replica_count: devices.len(),
                    },
                    make_replica,
                    move |parser, images, pages, _| {
                        parse_documents(parser, &images, &options, &pages[0].0, doclang)
                    },
                );
            }
            let parser = load_parser(args, model, &devices[0])?;
            tracing::info!("Page parser loaded; parsing {total_pages} page(s)");
            process_inputs(
                inputs,
                &cli.common,
                destinations,
                mode,
                batch_size,
                true,
                |images, pages, _| parse_documents(&parser, &images, &options, pages[0].0, doclang),
            )
        }
    }
}

fn parse_documents(
    parser: &AnyPageParser,
    images: &[RgbImage],
    options: &AnyPageParserOptions,
    input: &Input,
    doclang: bool,
) -> Result<Vec<Document>> {
    let document = parser
        .parse_document(images, options)
        .with_context(|| format!("could not parse {}", input.path.display()))?;
    ensure!(
        document.pages.len() == images.len(),
        "parser returned an unexpected number of pages"
    );
    Ok(document
        .pages
        .into_iter()
        .map(|page| {
            for diagnostic in &page.diagnostics {
                tracing::warn!("{}: {}", input.path.display(), diagnostic.message);
            }
            let text = if doclang {
                page.to_doclang()
            } else {
                page.markdown.clone().unwrap_or_else(|| {
                    let blocks = page
                        .blocks
                        .iter()
                        .filter_map(|b| b.content.as_deref())
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    if blocks.is_empty() {
                        page.raw_output.clone().unwrap_or_default()
                    } else {
                        blocks
                    }
                })
            };
            Document {
                text,
                json: page.to_json(),
            }
        })
        .collect())
}

/// Hand each worker one of the requested devices, in order.
fn replica_factory<M, B>(devices: &[String], build: B) -> impl Fn() -> Result<M> + Send + Sync
where
    B: Fn(&str) -> Result<M> + Send + Sync,
{
    let devices = devices.to_vec();
    let next = AtomicUsize::new(0);
    move || {
        let index = next.fetch_add(1, Ordering::SeqCst);
        build(&devices[index % devices.len()])
    }
}

fn default_cpu_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |count| count.get().min(8))
}

fn classic_device(device: &str, verbose: bool) -> Result<OrtSessionConfig> {
    let config = ort_device(device, verbose)?;
    // Intra-op scaling flattens out around eight threads on CPU.
    let threads = if config.has_accelerator_provider() {
        4
    } else {
        default_cpu_threads()
    };
    Ok(config.with_intra_threads(threads))
}

// Shared provider selection; each pipeline retains its own thread defaults.
fn ort_device(device: &str, verbose: bool) -> Result<OrtSessionConfig> {
    let config = match device {
        "auto" => OrtSessionConfig::auto().resolve_auto(),
        "cpu" => OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU]),
        "coreml" | "metal" => {
            ensure!(
                cfg!(all(
                    target_os = "macos",
                    any(feature = "metal", feature = "coreml")
                )),
                "CoreML requires macOS and a build with --features coreml or --features metal"
            );
            OrtSessionConfig::new()
                .with_execution_providers(vec![
                    OrtExecutionProvider::CoreML {
                        ane_only: None,
                        subgraphs: None,
                    },
                    OrtExecutionProvider::CPU,
                ])
                .with_coreml_config(
                    oar_ocr::core::config::OrtCoreMLConfig::default().with_persistent_model_cache(),
                )
        }
        cuda if cuda.starts_with("cuda:") => {
            ensure!(
                cfg!(feature = "cuda"),
                "CUDA support is missing; reinstall with `cargo install oar-ocr-cli --features cuda --force`, or use --device cpu"
            );
            OrtSessionConfig::new().with_execution_providers(vec![
                OrtExecutionProvider::CUDA {
                    device_id: Some(cuda[5..].parse()?),
                    gpu_mem_limit: None,
                    arena_extend_strategy: None,
                    cudnn_conv_algo_search: None,
                    cudnn_conv_use_max_workspace: None,
                },
                OrtExecutionProvider::CPU,
            ])
        }
        _ => bail!("unsupported device. Use auto, cpu, cuda:N, metal, or coreml"),
    };
    if device != "auto" && device != "cpu" {
        config
            .verify_execution_providers()
            .context("could not initialize the requested accelerator; verify its driver/runtime installation or use --device cpu")?;
    }
    Ok(if verbose {
        config.with_log_severity_level(1)
    } else {
        config
    })
}

fn validate_candle_inputs(device: &str, model_dir: Option<&std::path::Path>) -> Result<()> {
    ensure!(
        device != "coreml",
        "--device coreml is for ONNX pipelines. For Candle models on macOS, use --device metal with --features metal."
    );
    if device.starts_with("cuda:") {
        ensure!(
            cfg!(feature = "cuda"),
            "CUDA support is missing; reinstall with `cargo install oar-ocr-cli --features cuda --force`, or use --device cpu"
        );
    }
    if device == "metal" {
        ensure!(
            cfg!(all(target_os = "macos", feature = "metal")),
            "Metal requires macOS and a build with --features metal; use --device cpu instead"
        );
    }
    if let Some(dir) = model_dir {
        ensure!(
            dir.is_dir(),
            "model directory {} does not exist or is not a directory. Point --model-dir at an existing checkpoint directory",
            dir.display()
        );
    }
    Ok(())
}

fn load_parser(
    args: &args::Parse,
    model: AnyPageParserModel,
    device: &str,
) -> Result<AnyPageParser> {
    validate_candle_inputs(device, args.model_dir.as_deref())?;
    if let Some(dir) = &args.layout_dir {
        ensure!(
            dir.is_dir(),
            "layout directory {} does not exist; point --layout-dir at a PP-DocLayout checkpoint",
            dir.display()
        );
    }
    let device = oar_ocr_vl::utils::parse_device(device)
        .context("could not create the requested device, try --device cpu")?;
    ensure!(
        args.kv_cache_quantization == oar_ocr_vl::KvCacheQuantization::None || device.is_metal(),
        "--kv-cache-quantization q8 requires Metal on macOS and a supported decoder"
    );
    if let Some(dir) = &args.model_dir {
        let mut options = AnyPageParserLoadOptions::default()
            .with_dtype_policy(args.dtype.into())
            .with_quantization(args.quantization.into())
            .with_kv_cache_quantization(args.kv_cache_quantization);
        if let Some(layout) = &args.layout_dir {
            options = options.with_layout_dir(layout);
        }
        return AnyPageParser::from_dir_with_options(model, dir, device, &options)
            .context("could not load the local parser; check that the checkpoint matches --model, and provide --layout-dir for layout-composed models");
    }
    #[cfg(feature = "auto-download")]
    {
        use oar_ocr_vl::{AnyPageParserPretrainedOptions, DownloadSource};
        let mut options = AnyPageParserPretrainedOptions::default()
            .with_dtype_policy(args.dtype.into())
            .with_quantization(args.quantization.into())
            .with_kv_cache_quantization(args.kv_cache_quantization);
        if let Some(source) = args.source {
            options = options.with_source(match source {
                args::Source::Modelscope => DownloadSource::ModelScope,
                args::Source::Huggingface => DownloadSource::HuggingFace,
            });
        }
        if let Some(layout) = &args.layout_dir {
            options = options.with_layout_dir(layout);
        }
        if model == AnyPageParserModel::Ocria {
            tracing::warn!(
                "OCRia-1 is downloaded from llamaindex/OCRia-1 under the OCRia-1 Model and Code License, which restricts commercial use: https://huggingface.co/llamaindex/OCRia-1/blob/main/LICENSE"
            );
        }
        AnyPageParser::from_pretrained(model, device, &options)
            .context("could not download or load the parser; check connectivity, try --source huggingface, or provide --model-dir and --layout-dir for offline loading")
    }
    #[cfg(not(feature = "auto-download"))]
    bail!(
        "model downloads are disabled; reinstall with --features auto-download or provide --model-dir and, when needed, --layout-dir"
    )
}

fn output_paths(
    inputs: &[Input],
    common: &Common,
    format: PageFormat,
) -> Result<Option<Vec<PathBuf>>> {
    let Some(directory) = &common.output else {
        return Ok(None);
    };
    let extension = match format {
        PageFormat::Json => "json",
        PageFormat::Markdown => "md",
        PageFormat::Doclang => "doclang",
    };
    let outputs = inputs
        .iter()
        .map(|input| {
            let name = input.path.file_name().context("input has no filename")?;
            let stem = input.path.file_stem().context("input has no stem")?;
            Ok(input
                .pages
                .iter()
                .map(|page| {
                    if input.is_pdf() {
                        let mut name = stem.to_os_string();
                        name.push(format!("_p{page}.{extension}"));
                        directory.join(name)
                    } else {
                        directory.join(name).with_extension(extension)
                    }
                })
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    // Compare case-insensitively so names that only differ in case are caught
    // before inference on case-insensitive filesystems too.
    ensure!(
        outputs
            .iter()
            .map(|path| path.to_string_lossy().to_lowercase())
            .collect::<BTreeSet<_>>()
            .len()
            == outputs.len(),
        "input filenames collide; use unique image stems or run them separately"
    );
    for path in &outputs {
        ensure!(
            !path.exists(),
            "output {} already exists; choose a fresh --output directory",
            path.display()
        );
    }
    fs::create_dir_all(directory)
        .with_context(|| format!("could not create output directory {}", directory.display()))?;
    Ok(Some(outputs))
}

/// Ranges in flattened page order, with optional input boundaries for joint requests.
fn page_batches(
    page_counts: impl IntoIterator<Item = usize>,
    batch_size: usize,
    per_input: bool,
) -> Vec<Range<usize>> {
    let lengths: Vec<_> = page_counts.into_iter().collect();
    let lengths = if per_input {
        lengths
    } else {
        vec![lengths.iter().sum()]
    };
    let mut batches = Vec::new();
    let mut start = 0;
    for length in lengths {
        for offset in (0..length).step_by(batch_size) {
            batches.push(start + offset..start + (offset + batch_size).min(length));
        }
        start += length;
    }
    batches
}

fn process_inputs(
    inputs: &[Arc<Input>],
    common: &Common,
    destinations: Option<Vec<PathBuf>>,
    mode: OutputMode,
    batch_size: usize,
    per_input: bool,
    mut process: impl FnMut(Vec<RgbImage>, &[(&Input, usize)], usize) -> Result<Vec<Document>>,
) -> Result<()> {
    let mut out = io::stdout().lock();
    let mut index = 0;
    let mut pages = inputs
        .iter()
        .map(|input| &**input)
        .flat_map(|input| input.pages.iter().map(move |number| (input, *number)));
    let batches = page_batches(
        inputs.iter().map(|input| input.pages.len()),
        batch_size,
        per_input,
    );
    for batch in batches {
        let chunk = pages.by_ref().take(batch.len()).collect::<Vec<_>>();
        let images = chunk
            .iter()
            .map(|(input, number)| {
                input.render(*number, common.dpi).with_context(|| {
                    format!("could not render {} page {number}", input.path.display())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let documents = process(images, &chunk, index).with_context(|| {
            let (input, number) = chunk[0];
            format!(
                "could not process batch starting at {} page {number}",
                input.path.display()
            )
        })?;
        ensure!(
            documents.len() == chunk.len(),
            "pipeline returned an unexpected number of pages"
        );
        for ((input, number), mut document) in chunk.into_iter().zip(documents) {
            let path = destinations.as_ref().map(|paths| paths[index].clone());
            write_document(&mut out, &mut document, input, number, path, mode, index)?;
            index += 1;
        }
    }
    finish_output(&mut out, destinations.is_none(), mode)?;
    Ok(())
}

/// Output state shared by every page write: destination format and whether
/// multiple pages stream to stdout.
#[derive(Clone, Copy)]
struct OutputMode {
    format: PageFormat,
    array: bool,
}

/// Write one page's document: to its file under `--output`, or to stdout.
fn write_document(
    out: &mut impl Write,
    document: &mut Document,
    input: &Input,
    number: usize,
    path: Option<PathBuf>,
    mode: OutputMode,
    index: usize,
) -> Result<()> {
    let OutputMode { format, array } = mode;
    let json = format == PageFormat::Json;
    let doclang = format == PageFormat::Doclang;
    if let Some(page) = document.json.get_mut("page") {
        page["index"] = (number - 1).into();
        document.json["source"] = input.path.to_string_lossy().into_owned().into();
    } else if input.is_pdf() {
        document.json["page_number"] = number.into();
        document.json["input_path"] = input.path.to_string_lossy().into_owned().into();
    }
    if let Some(path) = path {
        let text = if json {
            serde_json::to_string_pretty(&document.json)?
        } else {
            document.text.clone()
        };
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| {
                format!(
                    "could not create {}; choose a fresh output directory",
                    path.display()
                )
            })?;
        file.write_all(text.as_bytes())?;
    } else if doclang && array {
        write!(
            out,
            "{}{}",
            if index == 0 {
                "<doclang>"
            } else {
                "<page_break/>"
            },
            oar_ocr_vl::render::doclang::page_fragment(&document.text)
                .context("invalid DocLang page")?
        )?;
    } else if json {
        if array {
            // The array opens with its first document, so a run that fails
            // before writing anything leaves no unterminated `[` behind.
            writeln!(out, "{}", if index == 0 { "[" } else { "," })?;
        }
        serde_json::to_writer_pretty(out, &document.json)?;
    } else {
        if !doclang && input.is_pdf() {
            writeln!(out, "\n<!-- {}: page {number} -->\n", input.path.display())?;
        }
        writeln!(out, "{}", document.text)?;
    }
    Ok(())
}

/// Close the document or JSON array streamed to stdout.
fn finish_output(out: &mut impl Write, stdout: bool, mode: OutputMode) -> Result<()> {
    let OutputMode { format, array } = mode;
    if stdout && format == PageFormat::Doclang && array {
        writeln!(out, "</doclang>")?;
    }
    if stdout && format == PageFormat::Json {
        if array {
            write!(out, "\n]")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

/// Multi-device variant of `process_inputs`: one replica per device renders
/// and processes whole chunks concurrently, and documents are written
/// strictly in input order as chunks complete. The in-flight window is
/// bounded by the parallel driver, so rendered-page memory stays
/// proportional to devices × batch regardless of input size.
/// Everything the parallel driver needs besides the inputs and pipelines.
struct ParallelRun {
    dpi: f32,
    destinations: Option<Vec<PathBuf>>,
    mode: OutputMode,
    batch_size: usize,
    per_input: bool,
    replica_count: usize,
}

fn process_inputs_parallel<M, B, F>(
    inputs: Vec<Arc<Input>>,
    run: ParallelRun,
    make_replica: B,
    process: F,
) -> Result<()>
where
    B: Fn() -> Result<M> + Send + Sync,
    F: Fn(&mut M, Vec<RgbImage>, &[(Arc<Input>, usize)], usize) -> Result<Vec<Document>>
        + Send
        + Sync
        + 'static,
{
    let ParallelRun {
        dpi,
        destinations,
        mode,
        batch_size,
        per_input,
        replica_count,
    } = run;
    let total: usize = inputs.iter().map(|input| input.pages.len()).sum();
    let _ = &total;
    let mut out = io::stdout().lock();
    let pages: Vec<(Arc<Input>, usize)> = inputs
        .iter()
        .flat_map(|input| {
            input
                .pages
                .iter()
                .map(|number| (Arc::clone(input), *number))
        })
        .collect();
    let batches = page_batches(
        inputs.iter().map(|input| input.pages.len()),
        batch_size,
        per_input,
    );
    let chunks: Vec<Vec<(Arc<Input>, usize)>> = batches
        .iter()
        .map(|batch| pages[batch.clone()].to_vec())
        .collect();
    let starts: Vec<_> = batches.iter().map(|batch| batch.start).collect();
    let render = Arc::new(
        move |chunk: &[(Arc<Input>, usize)]| -> Result<Vec<RgbImage>> {
            chunk
                .iter()
                .map(|(input, number)| {
                    input.render(*number, dpi).with_context(|| {
                        format!("could not render {} page {number}", input.path.display())
                    })
                })
                .collect()
        },
    );
    let process = Arc::new(process);
    let mut index = 0usize;
    let write_chunk = |chunk_index: usize, documents: Result<Vec<Document>>| -> Result<()> {
        let batch = &batches[chunk_index];
        let documents = documents.with_context(|| match pages.get(batch.start) {
            Some((input, number)) => format!(
                "could not process batch starting at {} page {number}",
                input.path.display()
            ),
            None => "could not process a batch".to_string(),
        })?;
        ensure!(
            documents.len() == batch.len(),
            "pipeline returned an unexpected number of pages"
        );
        for ((input, number), mut document) in pages[index..index + documents.len()]
            .iter()
            .cloned()
            .zip(documents)
        {
            let path = destinations.as_ref().map(|paths| paths[index].clone());
            write_document(&mut out, &mut document, &input, number, path, mode, index)?;
            index += 1;
        }
        Ok(())
    };
    parallel::run_parallel(
        replica_count,
        chunks,
        make_replica,
        move |replica: &mut M, chunk_index: usize, chunk: Vec<(Arc<Input>, usize)>| {
            let images = render(&chunk)?;
            process(replica, images, &chunk, starts[chunk_index])
        },
        write_chunk,
    )?;
    finish_output(&mut out, destinations.is_none(), mode)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rejects_q8_cache_on_cpu_before_loading_weights() {
        let cli = Cli::try_parse_from([
            "oar",
            "parse",
            "--kv-cache-quantization",
            "q8",
            "--model-dir",
            ".",
            "page.png",
        ])
        .unwrap();
        let Command::Parse(args) = cli.command else {
            unreachable!()
        };
        let Err(error) = load_parser(&args, AnyPageParserModel::PaddleOcrVl1_8, "cpu") else {
            panic!("expected Q8 cache to be rejected on CPU")
        };
        assert!(
            error
                .to_string()
                .contains("--kv-cache-quantization q8 requires Metal")
        );
    }

    #[test]
    fn parse_redirects_coreml_to_metal_before_loading_models() {
        let cli = Cli::try_parse_from([
            "oar",
            "parse",
            "page.png",
            "--device",
            "coreml",
            "--model-dir",
            "Cargo.toml",
        ])
        .unwrap();
        let Command::Parse(args) = cli.command else {
            panic!("expected parse")
        };
        let Err(error) = load_parser(
            &args,
            AnyPageParserModel::PaddleOcrVl1_8,
            &cli.common.device,
        ) else {
            panic!("expected CoreML to be rejected")
        };
        assert!(error.to_string().contains("--device metal"));
    }

    #[test]
    fn classic_and_vl_doclang_match_and_stream_as_one_document() {
        use oar_ocr::{
            domain::structure::{
                LayoutElement, LayoutElementType, StructureResult, TableResult, TableType,
            },
            processors::BoundingBox,
        };
        use oar_ocr_vl::{DocumentBlock, PageDocument};
        let b = BoundingBox::from_coords(0., 0., 100., 200.);
        let html = "<table><tr><th rowspan='2' colspan='2'>A &amp; B</th><td>X</td></tr><tr><th scope='row'>Y</th></tr></table>";
        let mut table = TableResult::new(b.clone(), TableType::Wired);
        table.html_structure = Some(html.into());
        let classic = StructureResult::new("table.png", 0)
            .with_size(100, 200)
            .with_layout_elements(vec![LayoutElement::new(b, LayoutElementType::Table, 1.)])
            .with_tables(vec![table]);
        let vl = PageDocument::default()
            .with_size(100, 200)
            .with_blocks(vec![DocumentBlock {
                block_type: "table".into(),
                content: Some(html.into()),
                angle: None,
                bbox: [0., 0., 1., 1.],
            }]);
        let expected = r#"<doclang><table><location value="0"/><location value="0"/><location value="511"/><location value="511"/><ched/>A &amp; B<lcel/><fcel/>X<nl/><ucel/><xcel/><rhed/>Y<nl/></table></doclang>"#;
        assert_eq!(classic.to_doclang(), expected);
        assert_eq!(vl.to_doclang(), expected);
        let input = Input::open(
            std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")),
            None,
        )
        .unwrap();
        let mode = OutputMode {
            format: PageFormat::Doclang,
            array: true,
        };
        let mut bytes = Vec::new();
        let mut document = Document {
            text: expected.into(),
            json: Value::Null,
        };
        for index in 0..2 {
            write_document(&mut bytes, &mut document, &input, 1, None, mode, index).unwrap();
        }
        finish_output(&mut bytes, true, mode).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap().trim_end(),
            oar_ocr_vl::DocumentOutput::from_pages(vec![vl.clone(), vl]).to_doclang()
        );
    }

    #[test]
    fn joint_batches_keep_input_boundaries() {
        assert_eq!(page_batches([3, 12], 10, true), vec![0..3, 3..13, 13..15]);
        assert_eq!(page_batches([3, 12], 10, false), vec![0..10, 10..15]);
    }
}
