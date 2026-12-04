# oar-ocr-vl

Vision-Language models for document understanding in Rust.

This crate provides native Rust inference for document VLMs using [Candle](https://github.com/huggingface/candle), along with a document parsing pipeline for backends that work well with external layout detection.

## Supported Models

| Model | Parameters | Inference path |
|---|---:|---|
| [Granite Docling v2](https://huggingface.co/ibm-granite/granite-docling-v2-2b) | 2B | Page parsing to native DocLang XML, including reading order, locations, tables, formulas and picture descriptions |
| [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2) | 5B | Page OCR to HTML layout blocks with labels and boxes, rendered to Markdown: tables, math, forms, image descriptions and chart data (Qwen3.5; modified OpenRAIL-M weights license) |
| [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | 0.9B | External-layout page parsing, text, table, and formula recognition |
| [HPD-Parsing](https://huggingface.co/PaddlePaddle/HPD-Parsing) | 1B | Model-native hierarchical full-page parsing with forked KV-prefix reuse and optional P-MTP |
| [HunyuanOCR 1.5 / 1.0](https://huggingface.co/tencent/HunyuanOCR) | 1B | Model-native prompt-driven parsing with optional DFlash decoding for 1.5 |
| [Infinity-Parser2-Flash](https://huggingface.co/infly/Infinity-Parser2-Flash) | 2B | Model-native page parsing to layout JSON (reading-ordered blocks with categories and boxes) rendered to Markdown, or direct page-to-Markdown (Qwen3.5) |
| [jina-ocr-v1](https://huggingface.co/jinaai/jina-ocr-v1) | 3B (570M active) | End-to-end page-to-Markdown parsing (SAM+CLIP DeepEncoder over a DeepSeek-V2 MoE decoder) |
| [LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) / [1B](https://huggingface.co/lightonai/LightOnOCR-3-1B) / [4B](https://huggingface.co/lightonai/LightOnOCR-3-4B) | 0.8B / 1B / 4B | Model-native page transcription to Markdown, or grounded layout blocks with labels, boxes, image descriptions, and chart data tables (Qwen3.5; Pixtral + Qwen3 for the 1B) |
| [MinerU-Diffusion-V1-0320](https://huggingface.co/opendatalab/MinerU-Diffusion-V1-0320-2.5B) | 2.5B | Block-diffusion OCR with two-step structured extraction or single-pass recognition |
| [MinerU2.5-2509](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B) | 1.2B | Model-native two-step layout detection and content extraction |
| [MinerU2.5-Pro-2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) | 1.2B | Newer compatible checkpoint using the MinerU2.5 two-step pipeline |
| [MiniCPM-OCR 1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) | 1.3B | PP-DocLayout page parsing and text, formula, OTSL table, chart, and seal recognition (SigLIP + Qwen3.5) |
| [MonkeyOCRv2-B-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing) | 0.7B | Higher-capacity ViT-B variant with the same parsing and recognition tasks |
| [MonkeyOCRv2-S-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-S-Parsing) | 0.6B | Model-native layout, end-to-end parsing, text, formula, and OTSL-table recognition |
| [Nemotron-3.5-Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse) | 0.63B | Visual-prefix document parsing with content-normalized boxes, with optional DFlash2 decoding |
| [OCRia-1](https://huggingface.co/llamaindex/OCRia-1) | 4B | Model-native full-page document-to-Markdown parsing: HTML tables, charts as data tables, LaTeX formulas, Mermaid diagrams (Qwen3.5-4B; restricted license) |
| [OpenThai2.0-OCR-Markdown](https://huggingface.co/iapp/OpenThai2.0-OCR-Markdown) | 0.63B | Printed Thai and English pages with ordered blocks, Markdown and HTML tables |
| [OpenThai2.2-OCR-Markdown](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127) | 0.63B | The 2.2 weights with the OpenThai package's Markdown conventions |
| [OvisOCR2](https://huggingface.co/ATH-MaaS/OvisOCR2) | 0.8B | Model-native full-page document-to-Markdown parsing |
| [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) | 0.8B | Model-native Markdown or structured page parsing, text, formula, HTML table, and chart recognition |
| [OXR-1.0](https://huggingface.co/SoMarkAI/OXR-1.0) | 1.4B | PP-DocLayout page parsing and text, formula, HTML table, code, and chemical-structure recognition |
| [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) | 0.9B | External-layout page parsing, text, table, formula, and chart recognition |
| [PaddleOCR-VL-1.5](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5) | 0.9B | PaddleOCR-VL tasks plus text spotting and seal recognition |
| [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 0.9B | Region-aware refinement, drop-in compatible with the 1.5 loader |
| [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | 0.9B | 1.5/1.6 architecture with new weights; page parsing with PP-DocLayoutV4 |
| [TeleOCR](https://huggingface.co/XingChen-AGI/TeleOCR) | 1.2B | Qwen2.5-VL document parser with text, table (OTSL), formula, code, and layout tasks (formerly NaviDC-OCR) |
| [Typhoon OCR V2 0.8B](https://huggingface.co/typhoon-ai/typhoon-ocr2-0.8b) / [2B](https://huggingface.co/typhoon-ai/typhoon-ocr2-2b) | 0.8B / 2B | Thai and English page parsing to layout JSON (reading-ordered blocks with categories and boxes) rendered to Markdown; key-information extraction and questions on the 2B (Qwen3.5; OpenTyphoon Terms and Conditions) |
| [VenusOCR 2.0](https://huggingface.co/flow3rdown/VenusOCR) | 1B | PP-DocLayoutV3 page parsing and text, formula, and OTSL table recognition (SigLIP NaViT + Qwen3), with optional PTPv2 speculative decoding |
| [Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) | 3B (570M active) | Single- and multi-page document-to-Markdown parsing (DeepEncoder over a DeepSeek-V2 MoE decoder with DASH block-sparse attention) |
| [WeVisDoc-2B](https://huggingface.co/tencent/WeVisDoc-2B) / [4B](https://huggingface.co/tencent/WeVisDoc-4B) | 2B / 4B | Model-native full-page document-to-Markdown parsing (Qwen3-VL with DeepStack) |
| [Xiaomi-OCR-0](https://huggingface.co/SeerRay-Lab/Xiaomi-OCR-0) | 0.8B | Model-native full-page document-to-Markdown parsing and text/table/formula/KIE region prompts (Qwen3.5) |
| [Youtu-Parsing-Omni](https://huggingface.co/tencent/Youtu-Parsing-Omni) | 5B | Native image/document parsing to OmniSchema JSON, layout blocks, and Markdown (Youtu omni encoder and MLA decoder) |
| [PP-DocLayoutV2](https://huggingface.co/PaddlePaddle/PP-DocLayoutV2_safetensors) / [V3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors) | 54M / 33M | Layout detection and reading-order prediction, feeding `DocParser` |
| [PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors) | 34M | Quadrilateral layout detection, D²RO reading order and page-deformation prediction, feeding `DocParser` |

See [`examples`](examples) for runnable examples.

## Document Parsing Pipeline

**DocParser** is a unified document parsing API for layout-first backends. It combines:

1. **Layout detection** to identify document regions and their reading order. `PpDocLayout` is a native Candle port of PP-DocLayoutV2/V3 and `PpDocLayoutV4` of PP-DocLayoutV4; any other detector can be plugged in through the `LayoutSource` trait.
2. **VL-based recognition** to extract content from each region

Use DocParser with PaddleOCR-VL, PaddleOCR-VL-1.5, PaddleOCR-VL-1.6, PaddleOCR-VL-1.8, GLM-OCR, TeleOCR, MiniCPM-OCR, VenusOCR, jina-ocr-v1, MonkeyOCRv2, OvisOCR2, OvisOCR3, WeVisDoc, Xiaomi-OCR-0, HunyuanOCR, MinerU2.5/Pro, or MinerU-Diffusion for externally detected crops. HPD-Parsing and Youtu-Parsing-Omni support their model-native page protocols. For complete pages, prefer each model's native path where available: MonkeyOCRv2 `Layout`/`EndToEnd`, OvisOCR2, OvisOCR3, jina-ocr-v1, WeVisDoc, Xiaomi-OCR-0, LightOnOCR-3, Infinity-Parser2-Flash, Typhoon OCR V2, Chandra OCR 2, HPD-Parsing, and Youtu-Parsing-Omni full-page parsing, HunyuanOCR full-page prompts, and the MinerU two-step extraction examples.

OXR also implements `RecognitionBackend` for text, formula, and table crops, composing with any `LayoutSource` through the shared `LayoutPageParser`/`DocParser` pipeline. Direct model inference additionally supports code and chemical-structure prompts.

`LayoutPageParser` composes an owned layout source and recognition backend into `PageParser`, the same complete-page interface used by the model-native parsers:

```rust
use oar_ocr_vl::{
    DocParserOptions, LayoutPageParser, LayoutPageParserOptions, PageParser,
    PaddleOcrVl, PpDocLayout,
};
use oar_ocr_vl::utils::{image::load_image, parse_device};

let device = parse_device("cpu")?;
let layout = PpDocLayout::from_dir("PaddlePaddle/PP-DocLayoutV3_safetensors", device.clone())?;
let backend = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.5", device)?;
let parser = LayoutPageParser::new(layout, backend).with_region_batch_size(2);
let image = load_image("document.jpg")?;
let page = parser.parse_page(&image, &LayoutPageParserOptions::default())?;
println!("{}", page.markdown.as_deref().unwrap_or_default());

// Override settings for one page; defaults use the parser's builder settings.
let options = LayoutPageParserOptions::default()
    .with_doc_parser_options(DocParserOptions::default().with_max_tokens(8192))
    .with_region_batch_size(4);
let page = parser.parse_page(&image, &options)?;

// Use the structure entry point when pixel coordinates and metadata are needed.
let structure = parser.parse_structure(&image, &options)?;
```

Pass `&layout` and `&backend` instead to borrow existing models. `DocParser` remains available for callers that supply layout on every call and need `StructureResult`. The new page output includes normalized blocks, Markdown, and crop diagnostics. Use `LayoutPageParser::parse_structure` with the same options to obtain the original pixel coordinates, confidence, reading order, source metadata, tables, and formulas. Region failures follow the backend profile; `DocParserOptions::with_region_errors` selects propagation or a retained region with a diagnostic. The `doc_parser` example uses this new entry point.

## Unified Page Parsing

`AnyPageParser` wraps any of the crate's page parsers behind one `PageParser` implementation, so the model can be chosen at runtime — from a config file, CLI flag, or benchmark manifest — without per-model dispatch:

```rust
use oar_ocr_vl::{
    AnyPageParser, AnyPageParserOptions, LayoutPageParser, PageParser,
    PaddleOcrVl, PpDocLayout,
};

let parser = AnyPageParser::from(LayoutPageParser::new(layout, backend));
let page = parser.parse_page(&image, &AnyPageParserOptions::default())?;

// Override the shared knobs for one page; `None` knobs keep each model's own
// default and every model-specific option stays untouched.
let options = AnyPageParserOptions::default().with_max_new_tokens(8192);
let page = parser.parse_page(&image, &options)?;
```

Construct it from an already-loaded model with `From`: the model-native parsers (`GraniteDocling`, `HpdParsing`, `HunyuanOcr`, `JinaOcr`, `MinerU`, `MinerUDiffusion`, `LightOnOcr3`, `InfinityParser2`, `TyphoonOcr2`, `ChandraOcr2`, `MonkeyOcrV2`, `Ocria`, `OvisOcr2`, `UnlimitedOcr`, `WeVisDoc`, `XiaomiOcr`, `YoutuParsingOmni`) and `LayoutPageParser` compositions over `PpDocLayout` (`PaddleOcrVl`, `GlmOcr`, `TeleOcr`, `MiniCpmOcr`, `Oxr`) or `PpDocLayoutV4` (`PaddleOcrVl`). `AnyPageParserOptions` carries the knobs every parser shares: `max_new_tokens` maps to each model's generation budget (including `MinerUDiffusion`'s `gen_length`), and `region_batch_size` applies to the region-batching parsers (`MinerU` and the layout-composed models); parsers without a matching concept ignore the knob. OXR handles regions one at a time and first predicts their reading order with its own page request; `Oxr::with_reading_order(false)` keeps the detector order instead. Code and chemical-structure regions use OXR's dedicated prompts. The layout detector is any `LayoutSource`; the built-in loader uses PP-DocLayout.

`AnyPageParser::from_dir` loads a named parser from a model directory. The model is always named explicitly by its Hugging Face repo ID (`tencent/HunyuanOCR`, `PaddlePaddle/PaddleOCR-VL-1.5`, …) — most supported models are fine-tunes whose checkpoint configs match their public base models, so the directory cannot identify the model reliably on its own. Each model then loads through its own `from_dir` with its own defaults:

```rust
use candle_core::Device;
use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel};

// PaddleOCR-VL composes an external PP-DocLayout detector.
let options = AnyPageParserLoadOptions::default()
    .with_layout_dir("PaddlePaddle/PP-DocLayoutV3_safetensors");
let parser = AnyPageParser::from_dir_with_options(
    AnyPageParserModel::PaddleOcrVl1_5,
    "PaddlePaddle/PaddleOCR-VL-1.5",
    Device::Cpu,
    &options,
)?;

// Model-native parsers need no options; IDs also parse from strings
// (case-insensitively, like the Hub) for manifests and CLIs.
let parser = AnyPageParser::from_dir(AnyPageParserModel::HunyuanOcr, "tencent/HunyuanOCR", Device::Cpu)?;
let model: AnyPageParserModel = "tencent/hunyuanocr".parse()?;
```

The layout-composed models (PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, VenusOCR) require a PP-DocLayout directory in the load options; loading fails with a clear error when it is missing. PaddleOCR-VL loads a PP-DocLayoutV4 directory (its `config.json` says `pp_doclayout_v4`) with `PpDocLayoutV4` and any other with `PpDocLayout`, whichever PaddleOCR-VL revision it is.

With the `auto-download` feature, `AnyPageParser::from_pretrained` downloads the checkpoint named by the model ID when it is not cached, then loads it through the same path:

```rust
use candle_core::Device;
use oar_ocr_vl::{
    AnyPageParser, AnyPageParserModel, AnyPageParserPretrainedOptions, DownloadSource,
};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let parser = AnyPageParser::from_pretrained(
    AnyPageParserModel::PaddleOcrVl1_5,
    Device::Cpu,
    &AnyPageParserPretrainedOptions::default(),
)?;
# let _ = parser;
# Ok(())
# }
```

ModelScope is the default source and Hugging Face is selectable with `with_source(DownloadSource::HuggingFace)`; `with_revision` pins a revision (the sources' defaults are `master` and `main`), which resolves to an immutable commit before anything downloads. Snapshots land under `$OAR_HOME/models/<org>/<name>/<commit>` (`$OAR_HOME` defaults to `~/.oar`, shared with oar-ocr-core): each file is verified against the SHA-256 the source API publishes (Hugging Face publishes it for LFS files), a snapshot is staged and published atomically, and published snapshots are never modified — a cached commit is reused without any network listing. The layout-composed models also download a PP-DocLayout checkpoint — `PaddlePaddle/PP-DocLayoutV4_safetensors` (`DEFAULT_LAYOUT_V4_REPO`) for PaddleOCR-VL-1.8 and `PaddlePaddle/PP-DocLayoutV3_safetensors` (`DEFAULT_LAYOUT_REPO`) for the others, overridable with `with_layout` or replaced by a local directory with `with_layout_dir`. ModelScope publishes GLM-OCR under `ZhipuAI/GLM-OCR` and that mirror is used automatically; HunyuanOCR and WeVisDoc are not on ModelScope and download from Hugging Face instead (logged once via `tracing`), with the cache still keyed by the model ID.

`PageParser::parse_document(&images, &options)` returns a `DocumentOutput` with the parsed pages and the document Markdown. Most backends parse each page separately. Unlimited-OCR-2, also through `AnyPageParser`, reads all pages in one request: text and tables that cross a page break are merged in the document Markdown, and `pages` keeps each page's own fragments. Pages left unparsed when generation hits its limit get a diagnostic, and a request longer than the model's context window returns an error.

HunyuanOCR 1.5's `generate_joint(&images, instruction, max_new_tokens)` and OvisOCR3's `generate_joint_with_prompt(&images, prompt, max_new_tokens)` generate one response from several images; the batch APIs still answer each image separately. OvisOCR3's `reconstruct_tables(&two_images, &two_page_markdowns, max_new_tokens)` rebuilds tables that span two adjacent pages and returns them as HTML with their source pages, or an empty vector when no table crosses the break. When the Markdown uses document-level `page_N/images/` references, call `reconstruct_tables_with_page_numbers(&two_images, &two_page_markdowns, [first_page, second_page], max_new_tokens)` so image references map to the right pages. To merge tables across more pages, apply the results pairwise from the last page backwards, re-rendering each page in between, as the official flow does.

HPD-Parsing and MonkeyOCRv2 page results include the raw model output alongside the parsed blocks and Markdown. The two MinerU parsers share layout and equation post-processing. Layout-composed backends receive each region's original label, so MiniCPM-OCR uses its seal and inline-formula prompts and per-label token budgets, capped by the caller's limit.

### DPP export

`PageDocument::to_dpp(&context, &options)` and `DocumentOutput::to_dpp(&contexts, &options)` export [Document Parsing Protocol](https://www.parseprotocol.com/guide), pinned to draft `a9c49e2`. `DppOutput` holds the Markdown, the JSON sidecar (one page object, or an array of pages for a document) and a report of the rules the output could not meet.

Supply dimensions with `DppPageContext::default().with_dimensions(width, height)`. `DppOptions::default()` uses input-image pixels; select `document::dpp::DppCoordinateSpace::PdfPoints` with `with_coordinate_space` for PDF-point dimensions. With page preprocessing, use the prepared canvas dimensions.

To retain headers, footers and footnotes in layout-composed input, pass `DocParserOptions::default().with_skip_auxiliary_regions(false).with_auxiliary_labels(Vec::new()).with_markdown_ignore_labels(Vec::new())` through `AnyPageParserOptions::with_doc_parser_options`. Supply table continuation flags through `DppBlockOptions` in each page context.

## Installation

This crate is self-contained: everything runs on Candle, it does not depend on `oar-ocr-core`, and **no build of it links ONNX Runtime**.

```bash
cargo add oar-ocr-vl
```

To enable GPU acceleration (CUDA), add the feature flag:

```bash
cargo add oar-ocr-vl --features cuda
```

To download checkpoints by model ID instead of managing local directories, enable `auto-download` (see [Unified Page Parsing](#unified-page-parsing)):

```bash
cargo add oar-ocr-vl --features auto-download
```

On macOS, enable Metal instead:

```bash
cargo add oar-ocr-vl --features metal
```

Metal inference uses Candle's fused SDPA kernels for supported attention shapes, including GQA without expanding K/V heads. Select F16 with `RuntimeConfig::with_dtype(DType::F16)` for the best measured Apple Silicon throughput. Eager attention computes softmax in F32.

The crate's custom CUDA kernels compile to PTX for the oldest GPU detected by `nvidia-smi` at build time. For headless, container, or cross-machine builds, set the target explicitly, for example `CUDA_COMPUTE_CAP=89 cargo build -p oar-ocr-vl --features cuda`. These kernels require compute capability 8.0 or newer.

Runtime settings are code options, not environment variables. `RuntimeConfig::with_dtype` picks the compute dtype, and `with_cuda_graphs(false)` on a model switches decoding to eager mode. GLM-OCR loads its MTP head on CUDA by default; `GlmOcrLoadOptions::default().with_mtp(false)` turns it off. jina-ocr-v1 loads FastMTP only with `JinaOcrLoadOptions::default().with_mtp(true)`. `AnyPageParserLoadOptions` and `AnyPageParserPretrainedOptions` pass both through `with_glm_options` and `with_jina_options`.

## Usage

The snippets below use canonical model repository IDs for the checkpoints.

Examples default to `--device auto`: compiled CUDA(0), then Metal(0), then CPU, falling back on initialization failure. Library callers opt in with `auto_device()` or `utils::parse_device("auto")`; the existing dtype probe is unchanged. See [Automatic Device Selection](../docs/usage.md#automatic-device-selection) for details; use `--device cpu` to require CPU.

### PaddleOCR-VL

Use PaddleOCR-VL to recognize a specific aspect of an image (e.g., just the table or text).

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{PaddleOcrVl, PaddleOcrVlTask};
use oar_ocr_vl::utils::parse_device;

let image = load_image("document.png")?;
let device = parse_device("cpu")?; // Or "cuda", "cuda:0", or "metal"

// Initialize model
let model = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL", device)?;

// Perform OCR. The API is batch-oriented, so pass one task per image.
let result = model
    .generate(&[image], &[PaddleOcrVlTask::Ocr], 256)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("Result: {}", result);
```

PaddleOCR-VL-1.5, PaddleOCR-VL-1.6 and PaddleOCR-VL-1.8 are loaded the same way, with additional tasks. PaddleOCR-VL-1.6 and 1.8 are plug-compatible with the 1.5 loader; point the same API at their checkpoint directories. PaddleOCR-VL-1.8 changes only the recognition weights; its official page pipeline swaps the layout model for PP-DocLayoutV4, which `AnyPageParser::from_pretrained` downloads for it by default.

Region recognition uses the PaddleX pipeline's pixel bounds (112,896–1,003,520, or up to 1,605,632 for spotting); standalone generation uses the checkpoint's processor settings. Charts are skipped by default; `PaddleOcrVl::with_chart_recognition(true)` recognizes them and formats the result as an HTML table. Region text gets the pipeline's math-delimiter rewrites and repetition cleanup (above 50 characters, or 5000 for tables), and formulas keep their line breaks. `paddleocr_vl::postprocess_spotting_output(raw, width, height)` turns raw spotting output into texts, pixel quadrilaterals and Markdown.

Decoding stops at `</s>` or `<|end_of_sentence|>`, while the official generation configuration lists only `</s>`. Direct `PaddleOcrVlTask::Formula` generation trims math wrappers, while the PaddleX element-mode path also crops margins and rewrites delimiters.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{PaddleOcrVl, PaddleOcrVlTask};
use oar_ocr_vl::utils::parse_device;

let image = load_image("seal.png")?;
let device = parse_device("cpu")?;
let model = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.5", device)?;
let result = model
    .generate(&[image], &[PaddleOcrVlTask::Seal], 256)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("Result: {}", result);
```

### PP-DocLayout

`PpDocLayout` detects layout regions and predicts their reading order, and implements `LayoutSource`, so it plugs straight into `DocParser` (see below). PP-DocLayoutV2 and PP-DocLayoutV3 load through the same API; the generation is read from `config.json`. Use the `_safetensors` repositories, which carry the `model.safetensors` weights this port loads.

PP-DocLayoutV2 applies the per-class thresholds from its `config.json`; PP-DocLayoutV3 uses a single threshold, adjustable with `with_score_threshold`. Shared post-processing applies strict score thresholds, same/cross-class NMS, large-image filtering and class-specific containment. V3 masks select rectangular, quadrilateral or polygon crops through `LayoutShapeMode`; `Auto` follows the PaddleX geometry rules. `LayoutSource::detect_with_options` returns the rectangles, aligned crop polygons and trace in `LayoutPrediction`. The default cap is 100 regions after detector filtering; `with_max_elements` changes it, and `with_postprocess_options` selects the shared parameters.

`PpDocLayoutV4` loads `PaddlePaddle/PP-DocLayoutV4_safetensors` with the same builder methods (default threshold 0.3). It shares the V3 backbone, encoder and decoder, regresses a quadrilateral per region and orders regions with D²RO: positive successor logits form a graph whose cycles are broken at the weakest edge, each component is sorted topologically with Borda-count tie-breaking on the relative-order scores, and components follow their mean vote, as in PaddleX 3.8. Outside `LayoutShapeMode::Rect`, NMS, the large-image filter, containment and the document overlap filter compare the quadrilaterals, which are also the crop polygons (`LayoutPrediction::quad_polygons`); `Rect` falls back to the enclosing rectangles. The checkpoint's deformation head reports `LayoutPrediction::page_deformation` (roll, quarter-turn confidence, shear and keystone). `DocParserOptions::with_layout_deform(LayoutDeformOptions::default().with_enabled(true))` uses it to rectify each region crop, as PaddleOCR-VL-1.8's `use_layout_deform`: a confident quarter turn alone is undone losslessly, and a residual roll, shear or keystone of at least 2 degrees selects the page homography, applied per region with equal-area scaling. It is off by default, so undeformed pages parse unchanged.

### OvisOCR2

OvisOCR2 performs model-native full-page parsing without an external layout detector. `parse` applies the official prompt, image resizing, and post-processing and returns one Markdown document per page.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::ovisocr2::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::OvisOcr2;

let image = load_image("document.png")?;
let model = OvisOcr2::from_dir("ATH-MaaS/OvisOCR2", parse_device("cpu")?)?;
let markdown = model
    .parse(&[image], DEFAULT_MAX_NEW_TOKENS)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{markdown}");
```

The official runtime resizes RGB input with bicubic antialiasing to a 32-pixel-aligned area between `448²` and `2880²` pixels. Its fixed prompt requests reading-order Markdown, LaTeX formulas, HTML tables, and bounding-box `<img>` tags for visual regions. `parse` removes those visual-region blocks by default before applying truncated-repeat cleanup; call `parse_with_image_tags(..., true)` or `generate` to retain the references. The library does not create the referenced bounding-box crop files.

### OvisOCR3

Select `ATH-MaaS/OvisOCR3` through `AnyPageParser` or load `OvisOcr3` directly. The v3 wrapper reuses the OvisOCR2 image processor and Qwen3.5 engine, with the same `448²`–`2880²` pixel profile, greedy decoding, EOS IDs `[248044, 248046]`, and disabled thinking. Version selection is explicit; the loader does not infer it from configuration. OvisOCR2's leading prompt newline comes from its upstream example and remains unchanged; v3 uses `document_markdown.txt` verbatim, without that newline.

```rust
use candle_core::Device;
use oar_ocr_vl::{OvisOcr3, OvisOcr3ParseMode, OvisOcr3ParseOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

let image = load_image("document.png")?;
let model = OvisOcr3::from_dir("ATH-MaaS/OvisOCR3", Device::Cpu)?;
let options = OvisOcr3ParseOptions::default().with_mode(OvisOcr3ParseMode::Structured);
let page = model.parse_page(&image, &options)?;
println!("{}", page.to_json(image.width(), image.height()));
```

Markdown is the default mode, including through `AnyPageParser`. It trims the output, drops image-tag blocks unless `with_keep_image_tags(true)` is set, and cleans repeated tails. Structured mode strips JSON code fences and recovers the complete objects of a truncated response; content with an invalid box gets a full-page box and a diagnostic, and missing or unknown categories are diagnosed. Its Markdown applies the crate's default label exclusions, so use raw generation or keep image tags when preparing input for cross-page table reconstruction. In structured mode `raw_output` is the original response; in Markdown mode it is the cleaned Markdown. `PageDocument` stores normalized boxes, and `to_json(width, height)` converts them to pixels.

For `RecognitionBackend` crops, `Ocr` uses `plain_ocr`, `Formula` uses `formula_recognition`, and `Chart` uses `chart_parsing`. `Table` uses `document_markdown` on the crop because there is no table-only prompt; tables are requested as HTML. All region tasks use the OvisOCR2 adapter cleanup: repeated-tail cleanup everywhere, keeping image-tag blocks only for charts. The 18 upstream task prompts ship inside the crate under `ovisocr3/prompts/` and are exposed as `ovisocr3::prompts` constants. Use literal replacement, for example `prompts::REGION_OCR.replace("{target_region}", "[0,0,999,999]")`, before calling `generate_with_prompt`; JSON and LaTeX braces are left intact. Use `reconstruct_tables` for the adjacent-page table request and `reconstruct_tables_with_page_numbers` to remap document-qualified crop references. `parse_page` handles one image per request.

### MiniCPM-OCR 1.0

MiniCPM-OCR 1.0 combines a SigLIP vision tower and a 2x2 merger MLP with a tied Qwen3.5 text decoder (1.3B parameters in total). Use the explicit repository ID `openbmb/MiniCPM-OCR-1.0`. As in the official `minicpmvocr` SDK, pages are parsed region by region: PP-DocLayout supplies the regions and their reading order, and the model reads each crop with the SDK's prompts. The weights and the reference code are Apache-2.0.

```rust
use candle_core::Device;
use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, AnyPageParserOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

let parser = AnyPageParser::from_dir_with_options(
    AnyPageParserModel::MiniCpmOcr,
    "openbmb/MiniCPM-OCR-1.0",
    Device::Cpu,
    &AnyPageParserLoadOptions::default()
        .with_layout_dir("PaddlePaddle/PP-DocLayoutV3_safetensors"),
)?;
let page = parser.parse_page(&load_image("document.png")?, &AnyPageParserOptions::default())?;
```

For direct inference, `MiniCpmOcr::generate` accepts `MiniCpmOcrTask::{Text, Table, Formula, Chart, Seal}` (`Text Recognition:`, `Table Recognition:`, `Formula Recognition:`, `Chart to Table:`, `Seal Recognition:`) and returns raw decoded text; `generate_with_prompt` takes any instruction, such as the SDK's key-information-extraction prompt. Preprocessing matches the Transformers `MiniCPMOcrImageProcessor` defaults: an overview image plus up to nine 448-pixel slices (`MiniCpmOcrGenerationOptions::with_max_slice_nums`), small crops upscaled to the slice budget, and 4x visual-token downsampling. Decoding is greedy and stops on `<|endoftext|>` or `<|im_end|>`; on CUDA it uses the shared Qwen3.5 decode graph.

The composed parser uses the SDK's label budgets, including 8192 tokens for tables and 256 for seals and formula numbers, within an explicit caller cap. Tables and chart data share the HTML OTSL converter. Seal and auxiliary text are recognized; the SDK's margin labels are hidden in Markdown, while vision footnotes and formula numbers remain. Display math follows the SDK's ordered repairs, mixed inline math keeps its surrounding prose, and paragraph splitting preserves code, tables and math. Recognition uses the checkpoint's 4x image path and fixed-scale crops.

### OXR-1.0

OXR combines a SigLIP2 NaViT visual tokenizer with a tied Qwen3-0.6B decoder. Use the explicit repository ID `SoMarkAI/OXR-1.0`. Page parsing uses PP-DocLayout for regions and OXR for reading order, in place of the official D-FINE layout model.

OXR-1.0 weights are under [SoMark's OXR License](https://huggingface.co/SoMarkAI/OXR-1.0/blob/main/LICENSE): Apache 2.0 plus additional terms covering commercial thresholds, an attribution duty, and a ban on competing hosted APIs. Users must accept these terms before using the weights. Load a local directory as below, or use `AnyPageParser::from_pretrained` with the `auto-download` feature to fetch weights from SoMark's public Hugging Face repo and compose them with PP-DocLayout.

```rust
use candle_core::Device;
use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, AnyPageParserOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

let parser = AnyPageParser::from_dir_with_options(
    AnyPageParserModel::Oxr,
    "SoMarkAI/OXR-1.0",
    Device::Cpu,
    &AnyPageParserLoadOptions::default()
        .with_layout_dir("PaddlePaddle/PP-DocLayoutV3_safetensors"),
)?;
let page = parser.parse_page(&load_image("document.png")?, &AnyPageParserOptions::default())?;
```

For region inference, `Oxr::generate` accepts `OxrTask::{Text, Formula, Table, Code, ChemicalStructure, WholePage}` and returns the decoded text; `generate_with_options` takes `OxrGenerationOptions`, including `with_min_pixels` and `with_max_pixels`. Defaults follow the official vLLM service: a 32-pixel alignment factor, 200,704–921,600 pixel area bounds, greedy decoding, repetition penalty 1.0 and stop IDs 151643 and 151645. Images are resized with Pillow-exact bilinear filtering; the official fast processor uses torchvision, which can differ by one intensity level. Generation runs sequentially without CUDA graphs. Checkpoints with non-null `fullatt_block_indexes` are rejected.

`LayoutPageParser::new(layout, model)` combines any `LayoutSource` with an `Oxr` backend through the shared `DocParser`, which selects, crops and routes regions by label and renders Markdown. Set pixel bounds and repetition penalty with `Oxr::with_generation_options`; `DocParserConfig::max_tokens` sets the region token limit. OXR orders the regions with the official grounding-box prompt and keeps the detector order when the prediction is not a valid permutation; `Oxr::with_reading_order(false)` skips that request. Code and chemical structures use their dedicated prompts, and their formatting keeps indentation, SMILES notation and repeated lines. `WholePage` is available for direct inference.

Token-limited regions keep their first response, while the official pipeline retries tables at 0.75× scale and text-like blocks with repetition penalty at least 1.1. Fractional crop bounds truncate toward zero through the shared crop helper, while the official pipeline rounds ties to even before clipping.

### Xiaomi-OCR-0

Xiaomi-OCR-0 parses full pages natively, without an external layout detector, and shares its Qwen3.5 text tower with OvisOCR2. `parse` returns one Markdown document per page, with repeat cleanup, LaTeX delimiter normalization and OTSL-to-HTML tables. `PageParser` first shrinks pages to a 2048-pixel maximum edge with Lanczos, as the evaluation pipeline does; direct generation uses the checkpoint's image bounds. The default output limit is the quickstart's 4096 tokens; the evaluation pipeline uses 16384, which you can pass explicitly.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::xiaomi_ocr::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::XiaomiOcr;

let image = load_image("document.png")?;
let model = XiaomiOcr::from_dir("SeerRay-Lab/Xiaomi-OCR-0", parse_device("cpu")?)?;
let markdown = model
    .parse(&[image], DEFAULT_MAX_NEW_TOKENS)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{markdown}");
```

The processor resizes RGB input with bicubic antialiasing to a 32-pixel-aligned area between the advertised bounds (`256²`–`4096²` pixels). The official prompts cover whole-page parsing, text regions, OTSL tables, LaTeX formulas, and key-information extraction (see the `xiaomi_ocr` module constants); as a `RecognitionBackend`, tables come back in OTSL and are converted to HTML by the pipeline, and chart regions are left unrecognized because the model defines no chart prompt.

Requests use the model card's image-before-text chat layout, while the evaluation pipelines put the instruction before the image. Native Markdown uses the shared HTML-escaping OTSL converter, while the evaluation pipelines use their own unescaped converter and two-stage region assembly.

### OCRia-1

OCRia-1 is a Qwen3.5-4B fine-tune that reads one page image and writes Markdown, with tables as HTML, charts as HTML data tables, formulas as LaTeX and diagrams as Mermaid. Use the explicit repository ID `llamaindex/OCRia-1`. The checkpoint is a plain `Qwen3_5ForConditionalGeneration`, so it runs on the Xiaomi-OCR-0 engine; the protocol follows the model card: the system prompt in the model directory's `prompt.txt`, an image-only user turn, thinking off and greedy decoding up to 24,576 tokens.

OCRia-1 weights and `prompt.txt` are under the [OCRia-1 Model and Code License](https://huggingface.co/llamaindex/OCRia-1/blob/main/LICENSE): free for research and personal use and for organizations under $2M in annual revenue and in total funding; a commercial license is needed above that and for any document parsing, OCR or extraction product that competes with LlamaParse or LlamaCloud. Users must accept these terms before using the weights. Nothing from the model repository is embedded or mirrored here: load a local directory as below, or use `AnyPageParser::from_pretrained` with the `auto-download` feature to fetch the pinned release from LlamaIndex's Hugging Face repository.

```rust
use oar_ocr_vl::ocria::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::Ocria;

let image = load_image("document.png")?;
let model = Ocria::from_dir("llamaindex/OCRia-1", parse_device("cuda:0")?)?;
let markdown = model
    .parse(&[image], DEFAULT_MAX_NEW_TOKENS)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{markdown}");
```

`generate` returns the raw answer, which the model wraps in a `markdown` code fence; `parse` and `PageParser` remove that outer fence and keep everything else, including the `<page_header>`, `<page_footer>`, `<page_number>` and `<watermark>` tags and the `![label: description]` image markers. `PageParser` first downscales a page above 4.1 megapixels (about 210 dpi for a letter page) with Lanczos, the budget of the published benchmark numbers; `OcriaParseOptions::with_max_pixels` changes or removes it. Direct generation uses the checkpoint's image bounds (`256²`–`4096²` pixels), so a 300-dpi page costs about twice the image tokens.

The layout-box code shipped in the model repository (`ocria_grounding`) is not ported, and neither is the benchmark provider's scoring clean-up, which drops image markers, diagrams and page furniture.

### LightOnOCR-3

LightOnOCR-3 reads whole pages without an external layout detector. Name the checkpoint explicitly with `LightOnOcr3Variant`: the 0.8B and 4B (`lightonai/LightOnOCR-3-0.8B`, `lightonai/LightOnOCR-3-4B`) are `Qwen3_5ForConditionalGeneration` checkpoints and run on the Qwen3.5 engine shared with Xiaomi-OCR-0 and OCRia-1, while the 1B (`lightonai/LightOnOCR-3-1B`) keeps the LightOnOCR-2 architecture, a Pixtral vision encoder with a Qwen3 decoder. Every variant has two prompt modes. Transcription (the image alone) returns the page as Markdown. Grounding (the `grounding` prompt) prefixes each block with `![label](x1,y1,x2,y2)`, a layout label and a box normalized to 0–1000, describes images in a sentence, and turns charts into HTML data tables.

```rust
use oar_ocr_vl::lighton_ocr::{LightOnOcr3Mode, LightOnOcr3ParseOptions, LightOnOcr3Variant};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{LightOnOcr3, PageParser};

let model = LightOnOcr3::from_dir(
    "lightonai/LightOnOCR-3-1B",
    LightOnOcr3Variant::V1B,
    parse_device("cuda:0")?,
)?;
let options = LightOnOcr3ParseOptions::default().with_mode(LightOnOcr3Mode::Grounding);
let page = model.parse_page(&load_image("page.png")?, &options)?;
for block in &page.blocks {
    println!("{} {:?}", block.block_type, block.bbox);
}
println!("{}", page.markdown.unwrap_or_default());
```

`PageParser` follows the official client. It scales the page down to the variant's training size with Lanczos (a 2048-pixel longest edge for the 0.8B and 4B, 1540 for the 1B), decodes greedily up to 4,096 tokens, and repairs escaped math dollars (`\$x\$` becomes `$x$`) with a port of the client's `fix_escaped_dollars`. In grounding mode each marker becomes a page block with the label the model wrote and its box normalized to `[0, 1]` (`PageDocument::to_json` gives pixels). A `+` after a label marks a block that continues the previous one, such as a paragraph flowing into the next column; the page Markdown appends it to that paragraph, as the client's `to_markdown` does. `parse_grounding` and `grounding_markdown` apply the same parsing to raw output, and `raw_output` keeps the text as generated. `AnyPageParser` and `oar parse` use transcription mode.

Images go through the processors Transformers uses by default. The Qwen3.5 checkpoints resize with torchvision's bicubic filter to a 32-pixel-aligned area within their advertised bounds. The 1B's Pixtral processor rounds each side up to whole 14-pixel patches. The model card samples at temperature 0.2; decoding here is greedy.

### Infinity-Parser2-Flash

Infinity-Parser2-Flash (`infly/Infinity-Parser2-Flash`) reads whole pages without an external layout detector. It is a `Qwen3_5ForConditionalGeneration` checkpoint and runs on the Qwen3.5 engine shared with Xiaomi-OCR-0, OCRia-1 and LightOnOCR-3. It answers the two prompts of the official `infinity_parser2` package, selected with `InfinityParser2Task`. doc2json, the default, lists the page's layout elements in reading order as JSON records with a box normalized to 0–1000, one of 13 categories (`header`, `title`, `text`, `figure`, `table`, `formula`, the caption and footnote kinds, `footer`), and the element text: Markdown for text, HTML for tables, LaTeX for formulas, and nothing for figures. doc2md writes the page as Markdown directly.

```rust
use oar_ocr_vl::infinity_parser2::InfinityParser2ParseOptions;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{InfinityParser2, PageParser};

let model = InfinityParser2::from_dir("infly/Infinity-Parser2-Flash", parse_device("cuda:0")?)?;
let page = model.parse_page(&load_image("page.png")?, &InfinityParser2ParseOptions::default())?;
for block in &page.blocks {
    println!("{} {:?}", block.block_type, block.bbox);
}
println!("{}", page.markdown.unwrap_or_default());
```

`PageParser` follows the package's Transformers backend. The page is resized with Pillow's bicubic filter to 32-pixel multiples within 2,048 to 16,777,216 pixels, as `qwen_vl_utils` does, so pages keep about their own size; `with_max_pixels` lowers the cap for large scans. Decoding is greedy up to 32,768 tokens, like the package. A doc2json answer then goes through the package's post-processing: the `json` code fence is removed, an answer cut off mid-element keeps its complete elements, and every element becomes a page block with its category and its box normalized to `[0, 1]` (`PageDocument::to_json` gives pixels). The Markdown joins the element texts with blank lines and leaves out headers, footers and page footnotes. An answer that is not a JSON array becomes the Markdown as is, with a diagnostic, as in the package. doc2md answers lose their `markdown` code fence. `parse_output` applies the same post-processing to raw output, and `raw_output` keeps the text as generated.

### Typhoon OCR V2

Typhoon OCR V2 reads Thai and English pages without an external layout detector. `typhoon-ai/typhoon-ocr2-0.8b` is a fine-tune of OvisOCR2 and `typhoon-ai/typhoon-ocr2-2b` a fine-tune of Infinity-Parser2-Flash; both are `Qwen3_5ForConditionalGeneration` checkpoints on the shared Qwen3.5 engine, and `TyphoonOcr2::from_dir` loads either. Full-page parsing, the default `TyphoonOcr2Task::Parse`, uses Infinity-Parser2's doc2json prompt and lists the page's layout elements in reading order with a category, a box and the text (Markdown, HTML tables, LaTeX formulas). The 2B model also extracts key information as JSON (`ExtractAll`, or `ExtractFields` with named fields) and answers questions about a page (`Ask`), with the official package's prompts.

```rust
use oar_ocr_vl::typhoon_ocr::TyphoonOcr2ParseOptions;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{PageParser, TyphoonOcr2};

let model = TyphoonOcr2::from_dir("typhoon-ai/typhoon-ocr2-2b", parse_device("cuda:0")?)?;
let page = model.parse_page(&load_image("page.png")?, &TyphoonOcr2ParseOptions::default())?;
for block in &page.blocks {
    println!("{} {:?}", block.block_type, block.bbox);
}
println!("{}", page.markdown.unwrap_or_default());
```

`PageParser` follows the official `typhoon-ocr2` package and the model card's Transformers recipe. A page whose long side is under 1,600 pixels is first enlarged to it with Pillow's Lanczos filter, which the model card calls required (`with_upscale_min_long(None)` turns it off). The Transformers processor then resizes the page with torchvision's bicubic filter to 32-pixel multiples within 2,048 to 16,777,216 pixels; the model was trained up to 4 megapixels, and the card reports more accurate text at the larger cap. Decoding is greedy up to 16,384 tokens. The answer goes through a port of the package's `output.py`: text after the JSON is ignored, an answer cut off mid-element keeps its complete elements, and every element becomes a page block with its category and its box normalized to `[0, 1]` (`PageDocument::to_json` gives pixels). The Markdown joins the element texts with blank lines and leaves out headers, footers and page footnotes unless `with_keep_header_footer(true)`. When no element can be recovered, the Markdown is empty and a diagnostic says why, as in the package. Extraction answers become the Markdown as JSON text, and question answers as plain text. `parse_output` applies the same post-processing to raw output, and `raw_output` keeps the text as generated.

The weights are Apache-2.0 and also subject to the [OpenTyphoon Terms and Conditions](https://opentyphoon.ai/tac), which among other things forbid using the output to train or fine-tune models.

### Granite Docling v2

`ibm-granite/granite-docling-v2-2b` reads a whole page with a tiled vision encoder and a Granite decoder. The default `GraniteDoclingTask::DocLang` generates native DocLang with a budget of 16,384 tokens. Use `Detailed` for picture descriptions, `Table` or `Formula` for selected content, and `OcrLayout` for located text. Use `Custom` for a model-card combination such as `<doclang> [<table>, <formula>]`.

`PageParser::parse_page` returns the XML in `raw_output`, normalized blocks, Markdown, and diagnostics for incomplete pages. `GraniteDoclingParseOptions::with_include_headers_footers(true)` keeps page furniture in Markdown. Greedy generation uses the checkpoint's MTP heads when present. Use `GraniteDoclingLoadOptions::with_mtp(false)` for target-only decoding and `with_cuda_graphs(false)` for eager execution.

```bash
cargo run --release -p oar-ocr-vl --example granite_docling -- --model-dir ibm-granite/granite-docling-v2-2b --prompt '<doclang> [<table>]' page.png
```

### Chandra OCR 2

Chandra OCR 2 (`datalab-to/chandra-ocr-2`) reads whole pages without an external layout detector. It is a `Qwen3_5ForConditionalGeneration` checkpoint and runs on the shared Qwen3.5 engine. With the default `ChandraOcr2Task::OcrLayout` prompt it writes the page as HTML layout blocks, one `<div>` per block with a `data-label` (19 labels such as `Text`, `Section-Header`, `Table`, `Image` and `Page-Footer`) and a `data-bbox` box on a 0–1000 grid, holding paragraphs, HTML tables, `<math>` formulas, form checkboxes, image descriptions and chart data. `ChandraOcr2Task::Ocr` asks for HTML without blocks.

The weights are under a modified OpenRAIL-M license, the `LICENSE` file that the auto-download fetches with them. Free use is limited to research, personal use, and organizations under $2M in revenue and under $2M in funding; organizations whose products compete with Datalab may not use it. Its use restrictions, share-alike and attribution terms also apply to the output. Broader licenses are offered at https://www.datalab.to/pricing.

```rust
use oar_ocr_vl::chandra_ocr::ChandraOcr2ParseOptions;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{ChandraOcr2, PageParser};

let model = ChandraOcr2::from_dir("datalab-to/chandra-ocr-2", parse_device("cuda:0")?)?;
let page = model.parse_page(&load_image("page.png")?, &ChandraOcr2ParseOptions::default())?;
for block in &page.blocks {
    println!("{} {:?}", block.block_type, block.bbox);
}
println!("{}", page.markdown.unwrap_or_default());
```

`PageParser` follows the official `chandra` package's Transformers backend. A page whose short side is under 1,536 pixels is first enlarged to it with Pillow's Lanczos filter, as the package does for image files (`with_min_image_dim(None)` keeps the page, as the package does for PDF pages, which it renders at 192 DPI). The page is then fitted with Lanczos to a 28-pixel grid within 1792×28 to 3072×2048 pixels, and the Transformers processor resizes it to the 32-pixel grid with torchvision's bicubic filter. Decoding is greedy up to 12,384 tokens; the package's vLLM backend instead retries pages that repeat themselves with sampling, which is not reproduced. The answer goes through ports of the package's `chandra/output.py` and of the `markdownify` converter it uses. Each top-level block becomes a page block with its label, its box normalized to `[0, 1]` (`PageDocument::to_json` gives pixels) and its inner HTML. Blank-page blocks are dropped, and a block without a readable box covers the whole page. The Markdown leaves out page headers and footers unless `with_include_headers_footers(true)`, keeps tables as HTML, writes math as `$...$` and `$$...$$`, and references image and figure blocks as `![description](<md5>_<n>_img.webp)`, the names the package gives its crops of those blocks; `with_include_images(false)` drops them. `parse_output` applies the same post-processing to raw output, and `raw_output` keeps the HTML as generated.

### Youtu-Parsing-Omni

Youtu-Parsing-Omni parses document images directly with its shared omni encoder and MLA decoder, using the official document prompt and greedy decoding. `PageParser` returns layout blocks in reading order and Markdown with LaTeX formulas and HTML tables; `raw_output` retains the native OmniSchema JSON, including special box-coordinate and table tokens. Input preprocessing preserves aspect ratio and pads the right and bottom edges; block coordinates are mapped from the padded canvas back to the input image. Audio and video inputs are outside this image-based API.

```rust,no_run
use candle_core::Device;
use oar_ocr_vl::{PageParser, YoutuParsingOmni, YoutuParsingOmniParseOptions};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let model = YoutuParsingOmni::from_dir("tencent/Youtu-Parsing-Omni", Device::Cpu)?;
let options = YoutuParsingOmniParseOptions::default()
    .with_max_new_tokens(8192)
    .with_max_pixels(1_048_576);
let image = image::open("document.jpg")?.to_rgb8();
let page = model.parse_page(&image, &options)?;
println!("{}", page.markdown.unwrap_or_default());
# Ok(())
# }
```

The checkpoint's default image ceiling is retained unless `with_max_pixels` overrides it. Greedy decoding suppresses stop tokens for the first 16 generated tokens, bounded by the requested generation budget. `with_prompt` accepts another image-based task instruction; chart notes, captions, Mermaid diagrams, and geometric expressions are preserved together in block content. Natural-image tasks also append a full-image `global_description` block containing the caption, narrative, and scene. `generate` returns the native output without document post-processing. The model is also available as `AnyPageParserModel::YoutuParsingOmni`, with the explicit ID `tencent/Youtu-Parsing-Omni`; it needs no external layout model. Automatic ModelScope downloads use its verified `tencent-community/Youtu-Parsing-Omni` mirror while keeping the public model ID unchanged.

Document JSON parsing takes the first complete JSON value, strips trailing protocol tokens, trims repeated tails and repairs malformed escapes, recovering category and content records with diagnostics when needed; the raw output stays available. Boxes are read as relative to the padded image canvas (not yet checked on padded inputs). The image-token ceiling defaults to the HF configuration's 32768; the published vLLM benchmark used 16384.

Document Markdown keeps visual blocks, wraps bare formulas in `$$` and prefers OTSL tables, while the official converter drops visual blocks, keeps raw LaTeX and tries HTML then Markdown before OTSL.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example youtu_parsing_omni -- \
    --model-dir tencent/Youtu-Parsing-Omni --device cuda:0 document.jpg
```

### WeVisDoc

WeVisDoc (2B/4B) performs model-native full-page parsing on a Qwen3-VL backbone: the vision tower's intermediate features are injected into the decoder's first layers (DeepStack), and generation follows the official `wevisdoc/local.py` recipe — greedy decoding with the WeDocKit system prompt and a plain "Convert this document image to Markdown." instruction.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::wevisdoc::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::WeVisDoc;

let image = load_image("document.png")?;
let model = WeVisDoc::from_dir("Tencent/WeVisDoc-2B", parse_device("cpu")?)?;
let markdown = model
    .generate(&[image], DEFAULT_MAX_NEW_TOKENS)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{markdown}");
```

Pages are resized with the Qwen2-VL smart-resize rule to a 32-pixel-aligned area between `256²` and `4096²` pixels. Output is Markdown with LaTeX (`\\(...\\)`, `\\[...\\]`) formulas and HTML tables; the same `generate` path serves `DocParser` region crops.

`PageParser` retains token-limited output with a diagnostic, while the official local recipe raises an error when generation reaches its limit before EOS.

### MonkeyOCRv2-S/B-Parsing

MonkeyOCRv2-S-Parsing and MonkeyOCRv2-B-Parsing use native Monkey ViT-S and ViT-B encoders, respectively, with the same Qwen3-0.6B decoder. The API reads either checkpoint's dimensions from its configuration and exposes the official full-page layout and end-to-end prompts as well as cropped text, formula, and OTSL-table recognition.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{MonkeyOcrV2, MonkeyOcrV2ParseOptions, PageParser};

let image = load_image("document.png")?;
let model = MonkeyOcrV2::from_dir(
    "zenosai/MonkeyOCRv2-S-Parsing",
    parse_device("cuda:0")?,
)?;
let parsed = model.parse_page(&image, &MonkeyOcrV2ParseOptions::default())?;
println!("{}", parsed.markdown.as_deref().unwrap_or_default());
```

`PageParser` runs the native layout pass through `LayoutSource` (4096 tokens), then the shared `DocParser` recognizes rounded crops with label-specific prompts (5000 tokens), within the caller's cap. Pictures keep their boxes, failed regions get a diagnostic, and `raw_output` holds the layout reply. `with_two_stage_parsing(false)` selects one-pass parsing; explicit `generate` calls run the requested task. Images are capped at 1,003,520 pixels with Lanczos, and layout requests upscale small pages first. The shared OTSL parser selects ragged rows, spans and embedded HTML; formulas keep their equation numbers.

`EndToEnd` generation emits a reading-order list of `bbox`, `label` and `content` records; `Layout` emits boxes and labels only. `Text`, `Formula` and `Table` also work through `RecognitionBackend`.

`from_dir` enables full-page dewarp when `preprocessor1.pth` and `preprocessor2.pth` are present. The shared `PagePreprocessor` stage runs the mask and point-grid networks once before layout or one-pass page generation. `with_dewarp(false)` releases the networks; `with_dewarp(true)` loads the pair from the model directory. `monkeyocrv2::MonkeyOcrV2Dewarp` also provides standalone `from_dir` and `preprocess` methods. Boxes describe the rectified canvas, which keeps the input dimensions. Both S and B snapshots include the two files, and `from_pretrained` downloads them with the rest of the snapshot.

One-pass `EndToEnd` Markdown uses shared label mapping, headings and exclusions, while the official END2END path joins nonempty content with table conversion and page-margin exclusions. Generation uses one greedy attempt, while the official `--retry-repeat` option retries loops with rising temperature up to 0.8 and `top_p=0.95`.

### HPD-Parsing

HPD-Parsing performs full-page parsing with the official dynamic 448-pixel InternVL tiling path. Its parent branch emits layout and `<FORK>` markers; every marker immediately starts a content child from the matching parent KV prefix, and the child result is spliced back as `<CHILD>...`. The runtime advances all admitted parent/child requests as a continuous batch. Forked caches retain reference-counted, read-only prefix views and private writable tails; segmented attention consumes those views without copying the prefix K/V. P-MTP is enabled by default and drafts and verifies six future tokens in every active branch.

This is a model/runtime contract, not a training-free switch for arbitrary VLM checkpoints. A compatible model must have been trained to emit the `<FORK>`/`<CHILD>` protocol and must provide the matching P-MTP head. The decoder batching and fork-safe cache machinery is shared with the Qwen3-family text implementation, but other OCR VLMs do not acquire hierarchical outputs merely by loading HPD's head.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{HpdGenerationConfig, HpdParsing};

let image = load_image("document.png")?;
let model = HpdParsing::from_dir(
    "PaddlePaddle/HPD-Parsing",
    parse_device("cuda:0")?,
)?;
let parsed = model
    .parse(&[image], &HpdGenerationConfig::default())?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{parsed}");
```

The returned text is the model-native reading-order `<BLOCK>type [bbox]<CHILD>content` stream. Set `use_mtp: false` in `HpdGenerationConfig` for ordinary greedy decoding. The native path uses the P-MTP weights embedded in the main checkpoint; the duplicate `P-MTP/model.safetensors` bundle is not required.

Prompts keep the InternVL system turn used by the Transformers demo, while the official vLLM benchmark sends user-only requests. Branches stop at protocol terminators or their token budget, while the official vLLM benchmark also stops 64–128-token patterns after ten repeats.

Page parsing follows the official converter's formula formatting by default; `.with_reference_inline_formulas(false)` on `HpdParsing` keeps the model's display-math delimiters.

### DocParser

Parse an entire page into Markdown. This path is intended for external layout-first backends such as PaddleOCR-VL, PaddleOCR-VL-1.5, PaddleOCR-VL-1.6, PaddleOCR-VL-1.8, and GLM-OCR.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{DocParser, PaddleOcrVl, PpDocLayout};

let device = parse_device("cpu")?;

let layout = PpDocLayout::from_dir("PaddlePaddle/PP-DocLayoutV3_safetensors", device.clone())?;
let vl = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.5", device)?;
let parser = DocParser::new(&vl);

let result = parser.parse(&layout, load_image("page.jpg")?)?;
println!("{}", parser.render_markdown(&result));
```

Document settings resolve in three levels: the backend's `DocParserProfile`, an explicitly supplied `DocParserConfig`, then `DocParserOptions`. Per-call options override parser options. Use `with_options` on either parser and `LayoutPageParserOptions::with_doc_parser_options` for individual overrides. `StructureResult::to_markdown` uses the shared renderer; `DocParser::render_markdown` and the cached page Markdown use the selected profile.

| Backend | Region budget | Assembly |
| --- | --- | --- |
| PaddleOCR-VL | 4096 | Recognize margins and hide them in Markdown; centered captions/tables; optional following formula number through `FormulaNumberComposition::FollowingStarTag` |
| GLM-OCR | 8192 | Separate crops, SDK label map and thousandth-grid bounds; adjacent formula numbers with `\tag`; plain tables and fixed section headings |
| MiniCPM-OCR | SDK label budgets, up to 8192 | Text/vertical-text crop merging, repaired math, italic figure captions and separate formula-number paragraphs |
| OXR | 8192 | Separate crops, retained body footnotes as Markdown definitions, native code and chemistry formatting |
| MonkeyOCRv2 | 5000 | Separate crops, per-line titles, retained region errors and its formula/table dialects |

Custom backends use the default profile. Empty layouts return empty pages for PaddleOCR-VL, GLM-OCR, MiniCPM-OCR and MonkeyOCRv2; OXR retains full-page OCR fallback. `RenderStyle` carries title, caption, table, prose, footnote and image-template parameters. GLM hyphen joins use the SDK's dependency-free word-shape rule, and its resized crops use lossless RGB transport.

`PagePreprocessor` transforms a page once before layout. Supply it with `DocParser::with_page_preprocessor` or an owned `Arc` through `LayoutPageParser::with_page_preprocessor`; region coordinates follow the prepared canvas. Images remain structured regions, and callers supply their Markdown asset references. PaddleOCR-VL follows the official pipeline for figures inside tables: it paints `[F#]` tokens over them in the table crop and replaces the tokens in the reply with `<img src="image_{index}.png" alt="Image" />`, where `index` is the one-based region index. The figure regions stay in the structured output, and Markdown shows them only inside the table.

### MinerU2.5 / MinerU2.5-Pro

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{MinerU, MinerUParseOptions, PageParser};
use oar_ocr_vl::utils::parse_device;

let image = load_image("document.png")?;
let device = parse_device("cpu")?;
let model = MinerU::from_dir("opendatalab/MinerU2.5-2509-1.2B", device)?;
// For full documents, prefer the `mineru` example, which follows the
// model-native two-step pipeline: layout detection, then crop recognition.
let document = model.parse_page(&image, &MinerUParseOptions::default())?;
println!("{:#?}", document.blocks);
```

The MinerU 2.5/Pro parser removes near-duplicate regions, accepts the extended layout labels, drops image captions inside images and text inside tables, repairs equations and inline math, and merges `txt_contd_tgt` text continuations. Its shared OTSL dialect pads rows to the widest row and handles empty `fcel` cells. Image Analysis is enabled by default for eligible image and chart regions, following MinerU main; `MinerU::with_image_analysis(false)` turns it off. As in MinerU, a reply can turn the region into a table or equation, charts keep their data table, natural images use their caption, and flowcharts get Mermaid repairs. `raw_output` holds the layout reply followed by each Image Analysis reply. A reply without a class tag leaves an image region with an empty caption, as in MinerU, and adds a diagnostic; On chart pages MinerU2.5-2509 answers this prompt with untagged tables, so pass `with_image_analysis(false)` to skip the extra decoding on that checkpoint. Sampling follows the Transformers recipe: greedy with a 100-token no-repeat n-gram guard and a 16,384-token limit.

Pro table crops keep their original image pixels, while the official Pro extractor masks in-table images with tokens and restores `<img>` references. Text, table and equation crops use shared repetition truncation, while the official MinerU postprocessor keeps their repeated content. Markdown uses shared heading and auxiliary-label policies, while official `json2md` joins every nonempty block without adding headings.

MinerU-Diffusion uses its own rules: 2048-token budgets for layout and tables and 1024 for text and formulas, capped by `MinerUDiffusionParseOptions::generation.gen_length` (default 2048; standalone `DiffusionGenerationConfig` defaults to 1024). Crops use floor/ceil bounds, small crops are upscaled with round-to-even sizes, and lists and unknown labels are recognized as text. Equations are wrapped as generated, without MinerU 2.5's repairs, and tables select the diffusion dialect of the shared OTSL parser. The sampler is seeded, so runs are reproducible, though not identical to PyTorch's random stream.

Diffusion block content also uses shared repetition truncation, while the official end-to-end script keeps repeated content.

### TeleOCR

```rust
use oar_ocr_vl::utils::convert_otsl_to_html;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{TeleOcr, TeleOcrTask};

let image = load_image("table.png")?;
let device = parse_device("cpu")?;
let model = TeleOcr::from_dir("XingChen-AGI/TeleOCR", device)?;
// Tables come back as OTSL; formulas need `TeleOcrTask::postprocess`.
let raw = model
    .generate(&[image], &[TeleOcrTask::Table.prompt()], 4096)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{}", convert_otsl_to_html(raw.trim()));
```

TeleOCR's region adapter uses the pipeline's newline-prefixed prompts, including seal recognition and the scientific-figure prompt for charts, and converts chart OTSL to HTML. `TeleOcrTask` prompts keep the model-card wording, and decoding uses the model card's repetition penalty of 1.05.

Formula output uses the model-card unwrap/rewrap helper, while the official pipeline applies its seven-step LaTeX repair chain. `AnyPageParser` uses PP-DocLayout for regions, while the official pipeline asks TeleOCR for its own layout pass.

### VenusOCR 2.0

VenusOCR 2.0 pairs a SigLIP NaViT vision tower, shared with PaddleOCR-VL, with a Qwen3 decoder. It reads one cropped region per prompt (`Text Recognition:`, `Formula Recognition:` or `Table Recognition:`) and decodes greedily, as the checkpoint's Transformers script does. Images are resized with the checkpoint processor's torchvision bicubic filter.

```rust
use oar_ocr_vl::utils::convert_otsl_to_html;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{VenusOcr, VenusOcrTask};

let model = VenusOcr::from_dir_with_ptp2("flow3rdown/VenusOCR", parse_device("cuda:0")?)?;
let otsl = model
    .generate(&[load_image("table.png")?], &[VenusOcrTask::Table], 2048)?
    .remove(0)?;
println!("{}", convert_otsl_to_html(&otsl));
```

`from_dir_with_ptp2` loads the checkpoint's PTPv2 draft from `ptp2/` (`from_dirs` takes it from elsewhere). Each step, the draft reads four target layers' hidden states and proposes five tokens from the last verified token and four mask tokens. The target verifies them in one pass and keeps the longest greedy-matching prefix, so the output is token-for-token the plain greedy output. Images then decode one at a time; without the draft, prompts of equal length decode as a batch.

`AnyPageParser` and `oar parse` pair VenusOCR with PP-DocLayoutV3 and follow the VenusOCR SDK, which keeps the PaddleX 3.6 PaddleOCR-VL pipeline: regions are resized within 112,896 to 1,003,520 pixels, tables convert from OTSL to HTML, and charts and seals are kept as images rather than recognized. Markdown follows the SDK's defaults: plain HTML tables, with page numbers, headers and footers kept. Three things differ from the SDK. Layout post-processing follows PaddleX, the SDK's `paddlex` layout backend, so region polygons can differ by a pixel from its default Transformers backend. The SDK sends crops to its vLLM server as JPEG, while regions here are passed as decoded pixels. Image regions are not written out as files and linked from the Markdown.

### jina-ocr-v1

jina-ocr-v1 performs end-to-end page-to-Markdown parsing on a DeepSeek-OCR backbone: a SAM ViT-B + CLIP-L DeepEncoder produces visual tokens for a padded 1024px global view plus up to nine 640px dynamic tiles, and a 12-layer DeepSeek-V2 MoE decoder (64 routed + 2 shared experts, top-6, ~570M active parameters) generates greedily under the official sliding-window no-repeat-ngram guard.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::jina_ocr::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::JinaOcr;

let image = load_image("document.png")?;
let model = JinaOcr::from_dir("jinaai/jina-ocr-v1", parse_device("cpu")?)?;
let markdown = model
    .generate(&[image], DEFAULT_MAX_NEW_TOKENS)?
    .into_iter()
    .next()
    .expect("one result")?;
println!("{markdown}");
```

Output is Markdown with LaTeX formulas and HTML tables; the same `generate` path serves `DocParser` region crops. On CUDA the single-token decode step runs as a CUDA graph. The checkpoint's FastMTP head can add speculative decoding that is token-identical to plain autoregressive decoding in exact arithmetic (greedy verification plus the host-side no-repeat-ngram guard; in bf16 the verification block's kernel batching can flip near-tie picks, measured max |Δlogit| ≈ 0.25-0.56 on identical KV state), but it is **opt-in**: measured on the OmniDocBench demo pages (RTX 4090, bf16), adaptive MTP won on no page (median 3.7% slower than graphed plain decoding, +0.7% in total). Enable it with `JinaOcrLoadOptions::with_mtp(true)` (`--mtp` in the example). Multi-image calls use a padded batch prefill and decode.

The loader rejects `crop_mode=false` (the 640-pixel single-view mode). Region recognition uses the page prompt and keeps the first table for table crops. Decoding follows the Transformers recipe with its sliding n-gram guard.

### Unlimited-OCR-2

Unlimited-OCR-2 (MIT) parses one or several pages in a single request. It shares jina-ocr-v1's DeepSeek-OCR backbone, a SAM ViT-B + CLIP-L DeepEncoder over a 12-layer DeepSeek-V2 MoE decoder, but replaces the decoder's dense attention with DASH block-sparse attention: every query sees a 128-token local window plus up to 12 routed 32-token blocks of its own page's image tokens, chosen by a learned router, under a two-axis (page, token) RoPE. Direct `generate` with `UnlimitedOcrViewMode::Auto` follows the reference `infer`: one page uses up to 16 dynamic 640px tiles plus a letterboxed 1024px view, and several pages use global views. Multi-page `PageParser::parse_document` resolves `Auto` to `Tiled`, following the [official evaluation/serving recipe](https://huggingface.co/baidu/Unlimited-OCR-2/blob/c14071b549f4fcab10909f3c4acc6a2edb366947/README.md), which selects `crop_mode=True`. Explicit `Global` selects global views for joint parsing. `AnyPageParserModel::pages_per_request` returns 10 for this model, the official SGLang page window, and `oar parse` sends that many pages of one input per request.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::unlimited_ocr::to_markdown;
use oar_ocr_vl::{UnlimitedOcr, UnlimitedOcrGenerationOptions};

let pages = [load_image("page-1.png")?, load_image("page-2.png")?];
let model = UnlimitedOcr::from_dir("baidu/Unlimited-OCR-2", parse_device("cpu")?)?;
let raw = model.generate(&pages, &UnlimitedOcrGenerationOptions::default())?;
println!("{}", to_markdown(&raw, false));
```

The model does not emit Markdown. Its raw output is a layout-block protocol: each page starts with `<PAGE>`, and each block is declared as `<BLOCK>label<LEVELn>[x1,y1,x2,y2]<FORK>content` with boxes on a 0-1000 grid, `cross_`/`append_` label prefixes that continue a text or table across pages, and `<MERGE>` between same-page columns. `to_markdown` ports the official converter: it groups the continued blocks, merges cross-page tables without their repeated header rows, turns titles into headings, and joins all pages into one document. With `keep_image_refs` it emits the official `![](page{N}_x1_y1_x2_y2.jpg)` figure references; otherwise figures keep only their captions. Decoding is greedy under two guards. The reference page-count guard forces the next `<PAGE>` (or the end, on the last page) after `max_page_tokens` (20,000) tokens on one page, and holds back the end token until every page has begun. The no-repeat n-gram guard from the official serving setup bans the 35-token repeats within the last 128 generated tokens for one page, or 1024 for several (`no_repeat_ngram_size`, `ngram_window`). `max_new_tokens` caps the whole request and defaults to the rest of the 131,072-token context. `AnyPageParserModel::UnlimitedOcr2` returns converted Markdown, normalized layout blocks and raw output. `parse_page` sends one page, and `parse_document` sends the ordered pages in one joint request. Each decode step gathers only the routed blocks and the local window, so its attention cost does not grow with the document; it does not use a CUDA graph because the routed blocks change at every step.

The page-count guard follows SGLang by banning `<PAGE>` after the last expected page begins, while the Hugging Face guard permits it and forces EOS after a surplus marker.

## Running Examples

The `oar-ocr-vl` crate includes several examples demonstrating its capabilities.

### DocParser

This example combines layout detection with a VLM for recognition. It supports PaddleOCR-VL, PaddleOCR-VL-1.5, PaddleOCR-VL-1.6, PaddleOCR-VL-1.8, GLM-OCR, TeleOCR, jina-ocr-v1, WeVisDoc, and VenusOCR. The layout directory's `config.json` selects `PpDocLayoutV4` or `PpDocLayout`, and `--use-layout-deform` rectifies crops with the page deformation PP-DocLayoutV4 predicts.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name paddleocr-vl-1.5 \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.5 \
    --layout-dir PaddlePaddle/PP-DocLayoutV3_safetensors \
    --device cuda \
    document.jpg

cargo run --release -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name paddleocr-vl-1.8 \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.8 \
    --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
    --use-layout-deform \
    --device cuda \
    photographed_page.jpg
```

The CLI example exposes the layout-first PaddleOCR-VL, GLM-OCR, TeleOCR, and jina-ocr-v1 paths. MonkeyOCRv2, OvisOCR2, OvisOCR3, Xiaomi-OCR-0, HunyuanOCR, and the MinerU models also implement `RecognitionBackend`; their model-native parsers remain the preferred complete-page paths. HPD-Parsing uses its model-native full-page protocol instead of `RecognitionBackend`.

### PaddleOCR-VL Direct Inference

Run the PaddleOCR-VL model directly on an image with a specific task prompt.

```bash
# OCR task
cargo run --release -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    --model-dir PaddlePaddle/PaddleOCR-VL \
    --device cuda \
    --task ocr \
    document.jpg

# Table task
cargo run --release -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    --model-dir PaddlePaddle/PaddleOCR-VL \
    --device cuda \
    --task table \
    table.jpg

# Text spotting with PaddleOCR-VL-1.5, 1.6 or 1.8
cargo run --release -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.5 \
    --device cuda \
    --task spotting \
    spotting.jpg

# Seal recognition with PaddleOCR-VL-1.5, 1.6 or 1.8
cargo run --release -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.6 \
    --device cuda \
    --task seal \
    seal.jpg
```

### HunyuanOCR 1.5 Direct Inference

```bash
cargo run --release -p oar-ocr-vl --features cuda --example hunyuanocr -- \
    --model-dir tencent/HunyuanOCR \
    --dflash-dir tencent/HunyuanOCR/dflash \
    --device cuda \
    --prompt "Detect and recognize text in the image, and output the text coordinates in a formatted manner." \
    document.jpg
```

The model repository root contains HunyuanOCR 1.5, which the loader detects automatically. To use the archived 1.0 checkpoint, pass its directory to `--model-dir`. `--dflash-dir` enables the official 15-token parallel draft path for 1.5. Omit it for ordinary autoregressive decoding. Library callers can use `HunyuanOcr::from_dirs(target_dir, dflash_dir, device)` or `HunyuanOcr::from_dir_with_dflash(model_dir, device)` when the draft is stored in the official `dflash/` subdirectory.

Page parsing uses the loaded version's official document prompt when `HunyuanOcrParseOptions::prompt` is empty. Version 1.5 uses the official Chinese task prompts and the benchmark's empty system turn. Region OCR asks for plain text without coordinates. Both versions use area-based smart resizing and the +0.1 positional interpolation from training and vLLM. Repeated suffixes are cleaned once output passes 2000 characters (1.5) or 8000 (1.0). The default output limit is 16,384 tokens.

Page Markdown keeps the model's task formatting after repetition cleanup, while the official document benchmark also applies `normalize_doc_parse_markdown` for OmniDocBench. Generation stops at EOS or the token budget and then cleans repeated suffixes, while the official streaming clients also stop repeated tails during decoding.

### Nemotron Parse with DFlash2

```bash
cargo run --release -p oar-ocr-vl --features cuda --example nemotron_parse -- \
    --model-dir nvidia/Nemotron-3.5-Parse \
    --dflash-dir nvidia/Nemotron-3.5-Parse/dflash2 \
    --device cuda \
    document.jpg
```

Nemotron-3.5-Parse ships an 89M-parameter DFlash2 draft in its `dflash2/` subdirectory, and checkpoints derived from it, such as OpenThai2.2-OCR-Markdown, carry their own. Each step the draft proposes 32 tokens from three intermediate target layers, and the target checks them in one pass with the same repetition penalty as ordinary decoding. Only proposals that match the target's own greedy choice are kept, so the output is the same as without the draft. Omit `--dflash-dir` for ordinary autoregressive decoding. Library callers use `NemotronParse::from_dirs(model_dir, dflash_dir, device)`, or `NemotronParse::from_dir_with_dflash(model_dir, device)` when the draft is in `dflash2/`.

### GLM-OCR Direct Inference

Generation uses the SDK's repetition penalty of 1.1 over prompt and generated tokens, including MTP verification; `with_repetition_penalty(1.0)` gives plain greedy decoding. Region crops get the SDK's preliminary smart resize. Repetition cleanup starts at 2048 characters and leaves complete HTML tables alone, and formulas keep their line breaks.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example glmocr -- \
    --model-dir zai-org/GLM-OCR \
    --device cuda \
    --prompt "Text Recognition:" \
    document.jpg
```

### OvisOCR2 Full-Page Parsing

The example accepts multiple page images. It uses the official prompt and defaults to 16,384 generated tokens per page. Add `--keep-image-tags` to retain the model's visual-region `<img>` blocks.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example ovisocr2 -- \
    --model-dir ATH-MaaS/OvisOCR2 \
    --device cuda:0 \
    document-1.jpg document-2.jpg
```

### OvisOCR3 Full-Page Parsing

The shared CLI selects the v3 Markdown protocol by its explicit model ID. Use the library's `OvisOcr3ParseOptions` for structured mode.

```bash
oar parse --model ATH-MaaS/OvisOCR3 --device cpu document.png
```

### Xiaomi-OCR-0 Full-Page Parsing

The example accepts multiple page images. It uses the official prompt and defaults to 4,096 generated tokens per page; tables are converted from OTSL to HTML by the official post-processing.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example xiaomi_ocr -- \
    --model-dir SeerRay-Lab/Xiaomi-OCR-0 \
    --device cuda:0 \
    document-1.jpg document-2.jpg
```

### LightOnOCR-3 Page OCR

Pick the checkpoint with `--variant 0.8b`, `1b`, or `4b`. `--mode grounding` prints each block's label and pixel box before the page Markdown, and `--raw` prints the output as generated.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example lighton_ocr -- \
    --variant 4b --model-dir lightonai/LightOnOCR-3-4B \
    --device cuda:0 --mode grounding \
    page.png
```

### Infinity-Parser2-Flash Page Parsing

The default doc2json prompt prints each layout element's category and pixel box before the page Markdown; `--task doc2md` asks for Markdown directly, and `--raw` prints the output as generated.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example infinity_parser2 -- \
    --model-dir infly/Infinity-Parser2-Flash \
    --device cuda:0 \
    page.png
```

### Typhoon OCR V2 Page Parsing

The default prints each layout element's category and pixel box before the page Markdown. `--extract` asks for key information as JSON (`--fields` names the fields), `--question` asks about the page, and `--raw` prints the output as generated.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example typhoon_ocr -- \
    --model-dir typhoon-ai/typhoon-ocr2-2b \
    --device cuda:0 \
    page.png
```

### Chandra OCR 2 Page OCR

The default layout prompt prints each block's label and pixel box before the page Markdown; `--task ocr` asks for HTML without blocks, `--include-headers-footers` keeps page headers and footers, and `--raw` prints the HTML as generated. The weights' modified OpenRAIL-M license limits who may use them; see the [Chandra OCR 2 guide](#chandra-ocr-2).

```bash
cargo run --release -p oar-ocr-vl --features cuda --example chandra_ocr -- \
    --model-dir datalab-to/chandra-ocr-2 \
    --device cuda:0 \
    page.png
```

### Unlimited-OCR-2 Multi-Page Parsing

The example sends all page images to the model in one request, in order, and prints the official converter's Markdown for the whole document; `--raw` prints the layout-block output instead. A single page uses dynamic tiles, several pages the global view.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example unlimited_ocr -- \
    --model-dir baidu/Unlimited-OCR-2 \
    --device cuda:0 \
    page-1.png page-2.png
```

### MonkeyOCRv2-S/B-Parsing Direct Inference

Run the official end-to-end prompt over a complete page:

```bash
cargo run --release -p oar-ocr-vl --features cuda --example monkeyocrv2 -- \
    --model-dir zenosai/MonkeyOCRv2-S-Parsing \
    --device cuda:0 \
    --task end-to-end \
    document.jpg
```

Pass the ViT-B checkpoint directory to `--model-dir` to use that variant. Other task values are `layout`, `text`, `formula`, and `table`. Use `--prompt` to supply a custom instruction.

### HPD-Parsing Direct Inference

```bash
cargo run --release -p oar-ocr-vl --features cuda --example hpd_parsing -- \
    --model-dir PaddlePaddle/HPD-Parsing \
    --device cuda:0 \
    document.jpg
```

Use `--no-mtp` to compare with ordinary greedy decoding, `--speculative-tokens` to change the P-MTP draft length, `--max-active-branches` to bound the continuous batch, and `--prompt` to override `document parsing with fork.`. `--verbose` reports scheduler rounds, peak active branches, shared-prefix tokens, and P-MTP acceptance.

### MinerU2.5 and MinerU2.5-Pro Direct Inference

Model-native two-step document extraction (layout prompt + content extraction):

```bash
cargo run --release -p oar-ocr-vl --features cuda --example mineru -- \
    --model-dir opendatalab/MinerU2.5-2509-1.2B \
    --device cuda:0 \
    document.jpg
```

`MinerU2.5-Pro-2605` uses the same loader and example:

```bash
cargo run --release -p oar-ocr-vl --features cuda --example mineru -- \
    --model-dir opendatalab/MinerU2.5-Pro-2605-1.2B \
    --device cuda:0 \
    document.jpg
```

### MinerU-Diffusion-V1 Direct Inference

The default mode performs two-step structured extraction with block-diffusion decoding. Add `--single-pass` for flat full-page text recognition.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example mineru_diffusion -- \
    --model-dir opendatalab/MinerU-Diffusion-V1-0320-2.5B \
    --device cuda:0 \
    document.jpg
```

### VenusOCR Direct Inference

Recognize cropped regions with `--task text`, `formula`, or `table`; `--ptp2` enables speculative decoding and `--raw` prints table OTSL as generated. `--layout-dir` parses full pages to Markdown with PP-DocLayoutV3 regions instead.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example venusocr -- \
    --model-dir flow3rdown/VenusOCR \
    --device cuda:0 \
    --task table --ptp2 \
    table.png
```

### TeleOCR Direct Inference

Run the official per-task prompts; the layout tasks resize the input to 1036×1036 automatically. Pass `--raw` to skip OTSL/formula post-processing, or `--prompt` for a free-form instruction.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example teleocr -- \
    --model-dir XingChen-AGI/TeleOCR \
    --device cuda:0 \
    --task table \
    XingChen-AGI/TeleOCR/assets/table.png
```
