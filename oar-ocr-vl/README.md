# oar-ocr-vl

Parse document images in Rust with [Candle](https://github.com/huggingface/candle). Choose a model that reads whole pages or combine a layout detector with a crop recognizer. The crate runs independently of ONNX Runtime and shares pure-Rust document, geometry, and download utilities from `oar-ocr-core`.

## Supported Models

Each family links to its checkpoint IDs, prompts, generation options, and weight terms in the [model reference](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md).

| Model | Params | Highlights |
|---|---:|---|
| [PaddleOCR-VL v1 / 1.5 / 1.6 / 1.8](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#paddleocr-vl) | 0.9B | Text, tables, formulas, and charts. Spotting and seals from 1.5. |
| [PP-DocLayoutV2/V3/V4](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#pp-doclayout) | 54M / 33M / 34M | Layout and reading order. V4 adds quadrilaterals and deformation. |
| [OpenOCRv2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#openocrv2) | 9.4M + 22M / 36.7M | Text contours and line recognition with CTC or autoregressive decoding. |
| [GLM-OCR](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#glm-ocr) | 0.9B | Layout-guided text, table, and formula recognition. |
| [HunyuanOCR 1.0 / 1.5](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#hunyuanocr) | 1B | Prompt-driven parsing and spotting. Optional DFlash in 1.5. |
| [Granite Docling v2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#granite-docling-v2) | 2B | Native DocLang XML with locations and picture descriptions. |
| [OvisOCR2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#ovisocr2) | 0.8B | Page Markdown with LaTeX, HTML tables, and image references. |
| [OvisOCR3](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#ovisocr3) | 0.8B | Markdown, structured blocks, and cross-page table reconstruction. |
| [MiniCPM-OCR 1.0](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#minicpm-ocr-10) | 1.3B | Layout-guided text, tables, formulas, charts, and seals. |
| [OXR-1.0](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#oxr-10) | 1.4B | Region reading order, code, and chemical structures. |
| [Xiaomi-OCR-0](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#xiaomi-ocr-0) | 0.8B | Page Markdown, crop recognition, and key-information extraction. |
| [OCRia-1](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#ocria-1) | 4B | Markdown with HTML tables, chart data, and Mermaid diagrams. |
| [LightOnOCR-3](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#lightonocr-3) | 0.8B / 1B / 4B | Page transcription or labeled blocks with boxes. |
| [Infinity-Parser2-Flash](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#infinity-parser2-flash) | 2B | Layout JSON in reading order or direct Markdown. |
| [Typhoon OCR V2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#typhoon-ocr-v2) | 0.8B / 2B | Thai and English layout JSON. Extraction and questions on 2B. |
| [Chandra OCR 2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#chandra-ocr-2) | 5B | Labeled HTML blocks, forms, charts, and Markdown. |
| [Youtu-Parsing-Omni](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#youtu-parsing-omni) | 5B | OmniSchema JSON, layout blocks, and Markdown. |
| [WeVisDoc](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#wevisdoc) | 2B / 4B | Full-page Markdown with LaTeX and HTML tables. |
| [MonkeyOCRv2 S / B](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#monkeyocrv2) | 0.6B / 0.7B | Dewarping, layout, and recognition, or one-pass parsing. |
| [HPD-Parsing](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#hpd-parsing) | 1B | Hierarchical layout and content decoding with P-MTP. |
| [MinerU2.5 / Pro](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#mineru25) | 1.2B | Two-step layout detection and crop recognition. |
| [MinerU-Diffusion V1](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#mineru-diffusion) | 2.5B | Block-diffusion layout and recognition, or single-pass OCR. |
| [TeleOCR (formerly NaviDC-OCR)](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#teleocr) | 1.2B | Layout, text, OTSL tables, formulas, and code. |
| [DT-OCR-1.0](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#dt-ocr-10) | 0.8B | Text, LaTeX formulas, OTSL tables, and PP-DocLayoutV4 page parsing. |
| [VenusOCR 2.0](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#venusocr-20) | 1B | Layout-guided recognition with optional PTPv2. |
| [jina-ocr-v1](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#jina-ocr-v1) | 3B (570M active) | Page Markdown with optional FastMTP. |
| [Unlimited-OCR-2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#unlimited-ocr-2) | 3B (570M active) | Joint multi-page parsing with text and table continuation. |
| [Nemotron-3.5-Parse](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#nemotron-35-parse) | 0.63B | Page blocks with content-normalized boxes and optional DFlash2. |
| [OpenThai OCR Markdown 2.0 / 2.2](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#openthai-ocr-markdown) | 0.63B | Printed Thai and English pages with ordered blocks and HTML tables. |

## Installation and Features

```bash
cargo add oar-ocr-vl --features auto-download
```

| Feature | Use |
|---|---|
| Default (CPU) | Load local checkpoints. Install with `cargo add oar-ocr-vl`. |
| `auto-download` | Download a named parser and its layout detector on first use. |
| `cuda` | NVIDIA GPU inference. Custom kernels require compute capability 8.0 or newer. |
| `metal` | Apple GPU inference with fused SDPA for supported shapes, including grouped-query attention without expanding K/V heads. |
| `mkl` | Intel MKL BLAS acceleration for CPU inference on x86_64. |
| `accelerate` | Apple Accelerate BLAS acceleration for CPU inference on macOS. |

CUDA builds target the oldest GPU reported by `nvidia-smi`. Set the build target explicitly for a headless or cross-machine build, e.g. `CUDA_COMPUTE_CAP=89 cargo build -p oar-ocr-vl --features cuda`.

Select the compute dtype with `RuntimeConfig::with_dtype`. F16 gave the best measured throughput on Apple Silicon. Eager attention computes softmax in F32. On models with CUDA graphs, `with_cuda_graphs(false)` selects eager decoding.

`AnyPageParserLoadOptions` and `AnyPageParserPretrainedOptions` forward `with_dtype`, `with_quantization` and `with_kv_cache_quantization` to the model's `RuntimeConfig`. `KvCacheQuantization::Q8` stores decoder keys and values in eight bits for single-sequence CUDA or Metal decoding in TeleOCR, MinerU2.5, WeVisDoc, jina-ocr-v1 and Granite Docling. Leave it at `None` on other devices and for models such as OpenOCRv2 that require an unquantized cache.

## Quick Start

### Unified page parsing

Use `AnyPageParser` to choose a model at runtime. The pretrained loader below selects the CLI default, PaddleOCR-VL-1.8 with PP-DocLayoutV4. It requires the `auto-download` feature. `auto_device()` tries CUDA device 0, Metal device 0, then CPU.

```rust
use oar_ocr_vl::{AnyPageParser, AnyPageParserModel, AnyPageParserOptions, PageParser, auto_device};
use oar_ocr_vl::utils::image::load_image;

let parser = AnyPageParser::from_pretrained(
    AnyPageParserModel::PaddleOcrVl1_8,
    auto_device(),
    &Default::default(),
)?;
let image = load_image("document.jpg")?;
let page = parser.parse_page(&image, &AnyPageParserOptions::default())?;
println!("{}", page.markdown.as_deref().unwrap_or_default());
println!("{}", page.to_json());
```

`parse_page` returns normalized blocks, Markdown, and diagnostics. `parse_document(&images, &options)` returns a `DocumentOutput` with the ordered pages and document Markdown. Most models process pages independently. Unlimited-OCR-2 reads a joint request and can merge content across page breaks. HunyuanOCR 1.5 and OvisOCR3 also expose explicit joint-generation APIs; see [HunyuanOCR prompts](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#hunyuanocr) and [OvisOCR3 table reconstruction](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#ovisocr3).

`AnyPageParserOptions::with_max_new_tokens` sets the generation budget, including MinerU-Diffusion's generation length. `with_region_batch_size` applies to backends that batch crops, including MinerU. Unset options retain model defaults. Use an already-loaded native parser or supported `LayoutPageParser` composition via `AnyPageParser::from(parser)`.

### Local checkpoints

The loader takes an explicit `AnyPageParserModel` or a case-insensitive Hugging Face ID parsed into that type. Fine-tunes often share the base model's config. For native page parsers use `AnyPageParser::from_dir`. For PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, DT-OCR-1.0, and VenusOCR, also supply a layout directory.

```rust
use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, auto_device};

let options = AnyPageParserLoadOptions::default()
    .with_layout_dir("PaddlePaddle/PP-DocLayoutV4_safetensors");
let parser = AnyPageParser::from_dir_with_options(
    AnyPageParserModel::PaddleOcrVl1_8,
    "PaddlePaddle/PaddleOCR-VL-1.8",
    auto_device(),
    &options,
)?;
```

The layout checkpoint's `model_type` selects V2, V3 or V4. With pretrained loading, `with_layout` overrides the layout repository and `with_layout_dir` selects local weights. Both loaders accept model options through `with_glm_options`, `with_jina_options`, `with_granite_docling_options`, `with_openocrv2_options`, and `with_dt_ocr_options`.

ModelScope defaults to `master`. Select Hugging Face (`main`) with `with_source(DownloadSource::HuggingFace)` or pin a revision with `with_revision`. The loader resolves revisions to commits, verifies published SHA-256 hashes (LFS files on Hugging Face), and atomically publishes each snapshot under `$OAR_HOME/models/<org>/<name>/<commit>`. A cached immutable commit needs no network listing.

ModelScope routes aliased checkpoints such as GLM-OCR (`ZhipuAI/GLM-OCR`), Unlimited-OCR-2 (`PaddlePaddle/Unlimited-OCR-2`), and Youtu-Parsing-Omni (`tencent-community/Youtu-Parsing-Omni`) to their verified mirrors. Hugging Face-only checkpoints such as HunyuanOCR, OXR-1.0, WeVisDoc, and DT-OCR-1.0 fall back to Hugging Face and log the redirect. The cache uses the public model ID across sources. The model reference identifies other publisher-specific sources.

### Document parsing pipeline

`LayoutPageParser` accepts owned or borrowed models. A `LayoutSource` supplies ordered regions and a `RecognitionBackend` reads each crop with its original label. Use the same traits to plug in a custom detector or recognizer.

```rust
use oar_ocr_vl::{DocParser, LayoutPageParser, PaddleOcrVl, PageParser, PpDocLayoutV4, auto_device};
use oar_ocr_vl::utils::image::load_image;

let device = auto_device();
let layout = PpDocLayoutV4::from_dir("PaddlePaddle/PP-DocLayoutV4_safetensors", device.clone())?;
let backend = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.8", device)?;
let image = load_image("document.jpg")?;
let parser = LayoutPageParser::new(&layout, &backend).with_region_batch_size(2);
let page = parser.parse_page(&image, &Default::default())?;
println!("{}", page.markdown.as_deref().unwrap_or_default());

// Supply layout per call to inspect the structured regions or render with the backend profile.
let parser = DocParser::new(&backend);
let structure = parser.parse(&layout, image)?;
println!("{}", parser.render_markdown(&structure));
```

`LayoutPageParser::parse_structure` retains pixel coordinates, confidence, reading order, source metadata, tables, and formulas. Use `LayoutPageParserOptions::with_doc_parser_options` or `with_region_batch_size` for one page. `DocParserOptions::with_region_errors` can propagate a failed crop or keep the region with a diagnostic. See [DocParser backend profiles and rendering](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md#docparser).

### JSON, DocLang, and DPP export

`PageDocument::to_json()` converts normalized boxes to pixels of the parsed image, whose size every parser records in `width` and `height`, in the shared page schema. `to_doclang()` exports a page or document as DocLang XML. See the [page format and export rules](https://github.com/GreatV/oar-ocr/blob/main/docs/page-format.md).

`PageDocument::to_dpp(&context, &options)` and `DocumentOutput::to_dpp(&contexts, &options)` implement Document Parsing Protocol draft `a9c49e2` (see the [protocol guide](https://www.parseprotocol.com/guide)). `DppOutput` contains Markdown, a JSON sidecar (one page object or an array), and a report of unmet rules.

Supply the prepared canvas dimensions via `DppPageContext::default().with_dimensions(width, height)`. The default coordinate space is input pixels. Select `document::dpp::DppCoordinateSpace::PdfPoints` with `with_coordinate_space` when supplying PDF-point dimensions. Set table continuation flags with `DppBlockOptions` in the page context.

To retain headers, footers, and footnotes, pass `DocParserOptions::default().with_skip_auxiliary_regions(false).with_auxiliary_labels(Vec::new()).with_markdown_ignore_labels(Vec::new())` through `AnyPageParserOptions::with_doc_parser_options`.

## Running Examples

From the repository root, substitute an example name from [`oar-ocr-vl/examples`](https://github.com/GreatV/oar-ocr/tree/main/oar-ocr-vl/examples) and its arguments. Use `--help` for the flags, omit `--features cuda` for CPU, or select `--features metal` on macOS.

```text
cargo run --release --features cuda -p oar-ocr-vl --example <name> -- ...
```

| Example | Task and controls |
|---|---|
| `doc_parser` | Pair layout with PaddleOCR-VL, GLM-OCR, TeleOCR, jina, WeVisDoc, DT-OCR-1.0 or VenusOCR using `--model-name`, `--model-dir` and `--layout-dir`. Use `--use-layout-deform` for V4 crop rectification. |
| `pp_doclayout` | Detect reading-order layout regions with a local PP-DocLayoutV2, V3, or V4 checkpoint and print JSON. |
| `paddleocr_vl` | Run a crop task such as `--task ocr` or `table`. Versions 1.5 onward also accept `spotting` and `seal`. |
| `openocrv2` | Read pages with polygons and confidence scores. Pass `--ar` for autoregressive recognition or `--lines` for pre-cropped lines. |
| `glmocr`, `hunyuanocr` | Pass a task instruction with `--prompt`. HunyuanOCR 1.5 accepts `--dflash-dir`. |
| `granite_docling` | Generate native XML or select content with `--prompt '<doclang> [<table>]'`. |
| `ovisocr2`, `ovisocr3`, `xiaomi_ocr` | Transcribe one or more pages. OvisOCR2's `--keep-image-tags` retains visual references, and Xiaomi-OCR-0 also accepts `--task` and `--schema`. |
| `lighton_ocr` | Select `--variant 0.8b`, `1b` or `4b`. Use `--mode grounding` for labels and pixel boxes or `--raw` for generated text. |
| `infinity_parser2` | Print categories and pixel boxes, select `--task doc2md` for direct Markdown, or inspect `--raw` output. |
| `typhoon_ocr` | Parse pages with boxes. On 2B use `--extract`, optionally with `--fields`, or `--question`. Use `--raw` for model output. |
| `chandra_ocr` | Print labels and pixel boxes, `--task ocr` for plain HTML, `--include-headers-footers` for furniture, or `--raw` for native HTML. |
| `youtu_parsing_omni`, `wevisdoc` | Read pages as native OmniSchema JSON or Markdown with Youtu, or transcribe them to Markdown with WeVisDoc. |
| `monkeyocrv2` | Select `--task end-to-end`, `layout`, `text`, `formula` or `table`, or pass a custom `--prompt`. |
| `hpd_parsing` | Inspect forked generation with `--verbose`. Set `--speculative-tokens`, `--max-active-branches`, `--prompt` or `--no-mtp`. |
| `mineru`, `mineru_diffusion` | Run two-step extraction with MinerU2.5/Pro or Diffusion. Diffusion also accepts `--single-pass` for flat text. |
| `dt_ocr` | Read crops with `--task text`, `table` or `formula`. Use `--raw` for the model response or `--layout-dir` for full pages. `--no-retry` and `--no-page-rules` disable the two correction stages independently. |
| `teleocr`, `venusocr` | Run region tasks and inspect OTSL with `--raw`. TeleOCR accepts `--prompt`. VenusOCR supports `--ptp2` and full-page `--layout-dir`. |
| `jina_ocr`, `unlimited_ocr` | Read pages with optional `--mtp` in jina, or pass ordered images jointly to Unlimited and inspect its block protocol with `--raw`. |
| `nemotron_parse` | Parse pages with optional `--dflash-dir`. |
| `metal_bench` | Measure Metal kernel timings on macOS. |
