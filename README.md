# OAR-OCR

[![Crates.io Version](https://img.shields.io/crates/v/oar-ocr)](https://crates.io/crates/oar-ocr) ![Crates.io Downloads (recent)](https://img.shields.io/crates/dr/oar-ocr) [![dependency status](https://deps.rs/repo/github/GreatV/oar-ocr/status.svg)](https://deps.rs/repo/github/GreatV/oar-ocr) ![GitHub License](https://img.shields.io/github/license/GreatV/oar-ocr)

A Rust toolkit for text recognition, document layout analysis, and vision-language page parsing.

## Highlights

- Detect and recognize text with PP-OCRv6 in three model sizes.
- Analyze layout and tables with PP-StructureV3 and PP-DocLayoutV4. Add formulas, seals, orientation, or rectification as needed.
- Parse pages with native Candle models in `oar-ocr-vl`. The CLI defaults to PaddleOCR-VL-1.8.
- Export classic structure and vision-language results as Markdown, shared page JSON, or DocLang XML.
- Run on CPU or GPU, download models on first use, or load embedded ONNX bytes.
- Process images and selected PDF pages from the shell with `oar`.

## Quick Start

### Command line

Install with `cargo install oar-ocr-cli`. Models download on first use, and `auto` selects an available compiled device. See the [CLI guide](https://github.com/GreatV/oar-ocr/blob/main/oar-ocr-cli/README.md) for installation, presets, and output formats.

```bash
oar ocr page.png
oar parse page.png
oar indra page.png --device cpu
oar structure report.pdf --pages 1-3 --format json
```

### Rust library

Install with `cargo add oar-ocr` for ONNX Runtime binaries and SIMD, or `cargo add oar-ocr --features cuda,auto-download` to also enable CUDA and fetch registered models. Without auto-download, model names resolve as local paths.

```rust
use oar_ocr::prelude::*;
let ocr = OAROCRBuilder::pp_ocrv6(PpOcrV6Size::Small).build()?;
let pages = ocr.predict(&[load_image("page.png")?])?;
println!("{}", pages[0].concatenated_text("\n"));
```

Choose `Tiny` for the fastest pair and its reduced dictionary, or `Small` or `Medium` for the larger dictionary. The preset uses the detection parameters of the PaddleOCR general OCR pipeline for every size. Seal detection and explicit detection settings can override the preset.

```rust
use oar_ocr::prelude::*;
let structure = OARStructureBuilder::pp_structurev3().build()?;
println!("{}", structure.predict_path("page.png")?.to_markdown());
```

For vision-language parsing, install `cargo add oar-ocr-vl --features auto-download`. Select a checkpoint by its model ID on CPU, CUDA, or Metal.

```rust
use oar_ocr_vl::{AnyPageParser, AnyPageParserModel, PageParser, auto_device};
use oar_ocr_vl::utils::image::load_image;
let parser = AnyPageParser::from_pretrained(
    AnyPageParserModel::PaddleOcrVl1_8, auto_device(), &Default::default(),
)?;
let page = parser.parse_page(&load_image("page.png")?, &Default::default())?;
println!("{}", page.markdown.as_deref().unwrap_or_default());
```

Structure and vision-language results both provide `to_json()` and `to_doclang()`.

## Supported Models

| Classic ONNX task | Supported model families |
|---|---|
| Text detection | PP-OCRv4, PP-OCRv5, and PP-OCRv6 DB detectors |
| Text recognition | PP-OCRv3, PP-OCRv4, PP-OCRv5, PP-OCRv6, SVTRv2, and RepSVTR CTC recognizers |
| Document preprocessing | PP-LCNet document orientation, PP-LCNet text-line orientation, and UVDoc rectification |
| Layout detection | PicoDet, RT-DETR-H, PP-DocLayout S/M/L, PP-DocLayout Plus-L, PP-DocLayoutV2/V3/V4, and PP-DocBlockLayout |
| Table analysis | PP-LCNet table classification, RT-DETR-L cell detection, and SLANet, SLANet+, and SLANeXt structure recognition |
| Formula recognition | PP-FormulaNet, PP-FormulaNet Plus, and UniMERNet |
| Seal text detection | PP-OCRv4 mobile and server seal detectors |

OpenThai Text handles printed Thai and English, OCRia-nano-1 adds multilingual OCR and LayoutNet, and Indra reads 80+ languages with optional inline math. See the [usage guide](https://github.com/GreatV/oar-ocr/blob/main/docs/usage.md) and [pre-trained model guide](https://github.com/GreatV/oar-ocr/blob/main/docs/models.md) for checkpoints, dictionaries, and licenses.

Choose a full-page parser or pair a layout detector with a region recognizer. See the [VL quick start](https://github.com/GreatV/oar-ocr/blob/main/oar-ocr-vl/README.md) and [VL model reference](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md) for model options and licenses.

<details><summary>Supported Vision-Language Models (30+)</summary>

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

</details>

## Documentation

- [Usage and builder options](https://github.com/GreatV/oar-ocr/blob/main/docs/usage.md), including [loading models from memory](https://github.com/GreatV/oar-ocr/blob/main/docs/usage.md#loading-models-from-memory)
- [Classic checkpoints and dictionaries](https://github.com/GreatV/oar-ocr/blob/main/docs/models.md) and [vision-language model reference](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md)
- [Page JSON and DocLang XML](https://github.com/GreatV/oar-ocr/blob/main/docs/page-format.md)
- [Cargo features](https://github.com/GreatV/oar-ocr/blob/main/docs/features.md) and [environment variables](https://github.com/GreatV/oar-ocr/blob/main/docs/environment-variables.md)
- [Migrating from 0.11 to 0.12](https://github.com/GreatV/oar-ocr/blob/main/docs/migration.md)
- [Benchmarking](https://github.com/GreatV/oar-ocr/blob/main/docs/benchmarking.md) and [FAQ](https://github.com/GreatV/oar-ocr/blob/main/docs/FAQ.md)
- [Classic examples](https://github.com/GreatV/oar-ocr/tree/main/examples) and [vision-language examples](https://github.com/GreatV/oar-ocr/tree/main/oar-ocr-vl/examples)

## Projects Using OAR-OCR

| Project | Stars | How it uses OAR-OCR |
| --- | --- | --- |
| [PDF Inspector](https://github.com/firecrawl/pdf-inspector) | [![PDF Inspector GitHub stars](https://img.shields.io/github/stars/firecrawl/pdf-inspector?style=social)](https://github.com/firecrawl/pdf-inspector) | Inspects PDFs and extracts text from page images. |
| [LiteParse](https://github.com/run-llama/liteparse) | [![LiteParse GitHub stars](https://img.shields.io/github/stars/run-llama/liteparse?style=social)](https://github.com/run-llama/liteparse) | Parses documents with an optional OCR backend. |
| [DonSeTch](https://github.com/dondai44423/donsetch) | [![DonSeTch GitHub stars](https://img.shields.io/github/stars/dondai44423/donsetch?style=social)](https://github.com/dondai44423/donsetch) | Extracts text from scanned PDFs for AI agents. |
| [AnyMD](https://github.com/SylphxAI/anymd) | [![AnyMD GitHub stars](https://img.shields.io/github/stars/SylphxAI/anymd?style=social)](https://github.com/SylphxAI/anymd) | Converts documents to Markdown using `oar-ocr-vl` for visual document parsing. |
| [ADK-Rust](https://github.com/zavora-ai/adk-rust) | [![ADK-Rust GitHub stars](https://img.shields.io/github/stars/zavora-ai/adk-rust?style=social)](https://github.com/zavora-ai/adk-rust) | Provides OCR tools for AI agents in Rust. |
| [Kivio](https://github.com/kivio-app/kivio) | [![Kivio GitHub stars](https://img.shields.io/github/stars/kivio-app/kivio?style=social)](https://github.com/kivio-app/kivio) | Provides offline OCR for scanned documents and screen translation in a desktop coding workspace. |
| [SocAI](https://github.com/socai-io/socai) | [![SocAI GitHub stars](https://img.shields.io/github/stars/socai-io/socai?style=social)](https://github.com/socai-io/socai) | Extracts text from images for media processing. |
| [Knovum](https://github.com/madebyzan/knovum) | [![Knovum GitHub stars](https://img.shields.io/github/stars/madebyzan/knovum?style=social)](https://github.com/madebyzan/knovum) | Indexes scanned pages and images for local search and source-linked answers. |
| [LumineCapture](https://github.com/Netflate/LumineCapture) | [![LumineCapture GitHub stars](https://img.shields.io/github/stars/Netflate/LumineCapture?style=social)](https://github.com/Netflate/LumineCapture) | Recognizes text in screenshots. |
| [ProtonSearch](https://github.com/PranshulSoni/protonsearch) | [![ProtonSearch GitHub stars](https://img.shields.io/github/stars/PranshulSoni/protonsearch?style=social)](https://github.com/PranshulSoni/protonsearch) | Extracts text from images for search indexing. |
| [Compass](https://github.com/crabbuild/compass) | [![Compass GitHub stars](https://img.shields.io/github/stars/crabbuild/compass?style=social)](https://github.com/crabbuild/compass) | Reads text from images for codebase analysis. |
| [Super ScreenShot](https://github.com/SergioRibera/sss) | [![Super ScreenShot GitHub stars](https://img.shields.io/github/stars/SergioRibera/sss?style=social)](https://github.com/SergioRibera/sss) | Adds text recognition to cross-platform screenshot tools. |
| [AutoRename-PDF](https://github.com/realspqrk/autorename-pdf) | [![AutoRename-PDF GitHub stars](https://img.shields.io/github/stars/realspqrk/autorename-pdf?style=social)](https://github.com/realspqrk/autorename-pdf) | Reads scanned documents to suggest descriptive PDF filenames. |
| [RawMangaReader](https://github.com/SunDoge/RawMangaReader) | [![RawMangaReader GitHub stars](https://img.shields.io/github/stars/SunDoge/RawMangaReader?style=social)](https://github.com/SunDoge/RawMangaReader) | Recognizes Japanese manga text, including vertical writing. |

Using OAR-OCR in your project? [Open an issue](https://github.com/GreatV/oar-ocr/issues/new) or submit a pull request to add it here.

## Acknowledgments

- [ort](https://github.com/pykeio/ort) provides the Rust bindings for ONNX Runtime.
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) provides pretrained OCR and document analysis models.
- [Candle](https://github.com/huggingface/candle) powers native Rust vision-language inference.
