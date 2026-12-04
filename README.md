# OAR-OCR

[![Crates.io Version](https://img.shields.io/crates/v/oar-ocr)](https://crates.io/crates/oar-ocr)
![Crates.io Downloads (recent)](https://img.shields.io/crates/dr/oar-ocr)
[![dependency status](https://deps.rs/repo/github/GreatV/oar-ocr/status.svg)](https://deps.rs/repo/github/GreatV/oar-ocr)
![GitHub License](https://img.shields.io/github/license/GreatV/oar-ocr)

A native Rust toolkit for OCR, document layout analysis, and vision-language document understanding.

## Highlights

- End-to-end text detection and recognition with PP-OCR models, including PP-OCRv6.
- Document structure analysis for layout, tables, formulas, seals, orientation, and rectification.
- Native Candle inference for compact document VLMs through the `oar-ocr-vl` crate.
- CPU and GPU execution, model auto-download, and in-memory ONNX model loading.
- Any supported VLM loads by its Hugging Face model ID and downloads on first use.
- One documented [page JSON format](docs/page-format.md) from both the classic and vision-language pipelines.
- The `oar` command-line tool for OCR, structure analysis, and VLM parsing of images and PDFs.

## Quick Start

### Command line

Install the standalone tool with `cargo install oar-ocr-cli` (or add `--features cuda`). Inputs can be images or PDFs. Models download automatically; `auto` selects an available compiled device.

```bash
oar ocr page.png
oar ocr --preset openthai22 thai-page.png --device cpu
oar ocr --preset ocria-nano page.png --device cpu
oar indra page.png --device cpu
oar structure page.png -o documents
oar parse --model PaddlePaddle/PaddleOCR-VL-1.5 page.png
oar structure report.pdf --pages 1-3 --format json
```

See the [CLI guide](https://github.com/GreatV/oar-ocr/blob/main/oar-ocr-cli/README.md) for JSON output, model overrides, and local checkpoints.

### Installation

```bash
cargo add oar-ocr
```

The default build enables ONNX Runtime binary downloads and SIMD acceleration. Add only the optional capabilities needed by your application. For example:

```bash
cargo add oar-ocr --features cuda,auto-download
```

This keeps the default `download-binaries` and `simd` features enabled, makes the ONNX Runtime CUDA execution provider available for selection, and downloads missing registered model files from ModelScope into `$OAR_HOME` when they are first used.

See the [Cargo feature guide](docs/features.md) for all available features and the [model guide](docs/models.md#auto-download) for model download and cache behavior.

Builders also accept raw ONNX bytes such as `include_bytes!`, allowing models to be embedded in a single binary. See [Loading Models from Memory](docs/usage.md#loading-models-from-memory).

### OCR Pipeline

The `pp_ocrv6` preset configures a PP-OCRv6 pipeline by model size, filling in the model names, the matching dictionary, and the official detection thresholds. With `auto-download`, the names resolve through the model registry; without it they resolve as local paths, so nothing changes for offline setups.

```rust
use oar_ocr::prelude::*;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ocr = OAROCRBuilder::pp_ocrv6(PpOcrV6Size::Small).build()?;

    let image = load_image(Path::new("document.jpg"))?;
    let results = ocr.predict(vec![image])?;

    for region in &results[0].text_regions {
        if let Some((text, confidence)) = region.text_with_confidence() {
            println!("{text} ({confidence:.2})");
        }
    }

    Ok(())
}
```

The preset's detection thresholds are defaults, so a `text_type` like `seal` still applies its own detection settings, and an explicit `text_detection_config` overrides everything. Sizes pick the models, the dictionary, and PaddleOCR's per-size box threshold (0.4 for Tiny, 0.45 for Small and Medium): `PpOcrV6Size::Tiny` runs the fastest pair over its reduced dictionary.

```rust
use oar_ocr::prelude::*;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ocr = OAROCRBuilder::pp_ocrv6(PpOcrV6Size::Tiny).build()?;

    let image = load_image(Path::new("document.jpg"))?;
    let results = ocr.predict(vec![image])?;
    for region in &results[0].text_regions {
        if let Some((text, confidence)) = region.text_with_confidence() {
            println!("{text} ({confidence:.2})");
        }
    }

    Ok(())
}
```

### Document Structure Analysis

The `pp_structurev3` preset configures the PP-StructureV3-style stack: PP-DocLayoutV3 layout, PP-OCRv6 Tiny text recognition, table classification, SLANeXt wired and SLANet+ wireless table structure, wired cell detection, and the table dictionary.

```rust
use oar_ocr::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let structure = OARStructureBuilder::pp_structurev3().build()?;

    let result = structure.predict("document.jpg")?;
    println!("{}", result.to_markdown());

    Ok(())
}
```

The exact chain the preset expands to, for swapping individual models:

```rust
use oar_ocr::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let structure = OARStructureBuilder::new("pp-doclayoutv3.onnx")
        .layout_model_name("PP-DocLayoutV3")
        .with_ocr(
            "pp-ocrv6_tiny_det.onnx",
            "pp-ocrv6_tiny_rec.onnx",
            "ppocrv6_tiny_dict.txt",
        )
        .with_table_classification("pp-lcnet_x1_0_table_cls.onnx")
        .with_wired_table_structure("slanext_wired.onnx")
        .with_wireless_table_structure("slanet_plus.onnx")
        .with_wired_table_cell_detection("rt-detr-l_wired_table_cell_det.onnx")
        .table_structure_dict_path("table_structure_dict_ch.txt")
        .build()?;

    let result = structure.predict("document.jpg")?;
    println!("{}", result.to_markdown());

    Ok(())
}
```

PP-DocLayoutV4 also runs in this pipeline: pass the `inference.onnx` from [`PaddlePaddle/PP-DocLayoutV4_onnx`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx) with `.layout_model_name("PP-DocLayoutV4")`. Its regions are filtered by their predicted quadrilaterals and returned in the reading order the model decodes, as axis-aligned boxes. `OARStructure::predict_detailed()` and `LayoutDetectionPredictor::predict_detailed()` also return the page deformation the model estimates (`PageDeformation`, PaddleX's `warp_params`). The file is not in the auto-download registry.

### Vision-Language Page Parsing

With `cargo add oar-ocr-vl --features auto-download` (plus `cargo add image` for decoding), any supported VLM loads by its Hugging Face model ID; the checkpoint downloads from ModelScope (or Hugging Face) on first use and is cached under `~/.oar`.

```rust
use oar_ocr_vl::{
    AnyPageParser, AnyPageParserModel, AnyPageParserOptions, AnyPageParserPretrainedOptions,
    PageParser, auto_device,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parser = AnyPageParser::from_pretrained(
        AnyPageParserModel::PaddleOcrVl1_5,
        auto_device(),
        &AnyPageParserPretrainedOptions::default(),
    )?;

    let image = image::open("document.jpg")?.to_rgb8();
    let page = parser.parse_page(&image, &AnyPageParserOptions::default())?;
    println!("{}", page.markdown.unwrap_or_default());

    Ok(())
}
```

Both pipelines export the same [page JSON](docs/page-format.md): `page.to_json(width, height)` here, and `StructureResult::to_json(width, height)` for the classic structure pipeline.

## Supported Models

OpenThai Text reads printed Thai and English into ordered lines and word boxes. Its second recognizer handles Latin look-alikes in loopless Thai fonts, and the 2.2 preset adds a classifier that tells the ๙ of typewriters and old letterpress from ๕. [OpenThai usage guide](docs/usage.md#openthai-text)

OCRia-nano-1 reads Latin, CJK, right-to-left and about 17 other scripts on CPU with a line detector, a script router and four recognizers. Its LayoutNet model turns the recognized lines into layout blocks and tables for the structure pipeline. The weights are under the OCRia-nano-1 Model License. The CLI downloads them from LlamaIndex's Hugging Face repository, and the library reads a directory you provide. [OCRia-nano-1 usage guide](docs/usage.md#ocria-nano-1)

The classic pipeline runs ONNX models through ONNX Runtime and supports the following model families. See the [pre-trained model guide](docs/models.md) for exact checkpoints, dictionaries, download links, and auto-download names.

### Classic ONNX Models

| Task | Supported model families |
|---|---|
| Text detection | PP-OCRv4, PP-OCRv5, and PP-OCRv6 DB detectors |
| Text recognition | PP-OCRv3, PP-OCRv4, PP-OCRv5, PP-OCRv6, SVTRv2, and RepSVTR CTC recognizers |
| Document preprocessing | PP-LCNet document orientation, PP-LCNet text-line orientation, and UVDoc rectification |
| Layout detection | PicoDet, RT-DETR-H, PP-DocLayout S/M/L, PP-DocLayout Plus-L, PP-DocLayoutV2/V3/V4, and PP-DocBlockLayout |
| Table analysis | PP-LCNet table classification, RT-DETR-L cell detection, and SLANet, SLANet+, and SLANeXt structure recognition |
| Formula recognition | PP-FormulaNet, PP-FormulaNet Plus, and UniMERNet |
| Seal text detection | PP-OCRv4 mobile and server seal detectors |

Available text-recognition checkpoints cover Chinese, Traditional Chinese, English, Arabic, Cyrillic, Devanagari, Greek, Eastern Slavic, Japanese, Georgian, Korean, Latin, Tamil, Telugu, and Thai scripts or languages.

[Indra OCR](https://huggingface.co/datalab-to/indra-ocr) runs as its own ONNX pipeline (`oar_ocr::indra`): small CPU-first models that read a page in 80+ languages into lines, layout blocks in reading order, and Markdown with HTML tables, with n-gram language models for unsure lines and optional inline LaTeX for math lines. See the [usage guide](docs/usage.md#indraocrbuilder---indra-ocr).

### Vision-Language Models

The [`oar-ocr-vl`](oar-ocr-vl/README.md) crate provides native [Candle](https://github.com/huggingface/candle) inference for compact document VLMs on CPU, CUDA, and Metal.

| Model | Parameters | Capabilities |
|---|---:|---|
| [Granite Docling v2](https://huggingface.co/ibm-granite/granite-docling-v2-2b) | 2B | Page parsing to native DocLang XML, including reading order, locations, tables, formulas and picture descriptions |
| [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2) | 5B | Page OCR to HTML layout blocks with labels and boxes, rendered to Markdown: tables, math, forms, image descriptions and chart data (Qwen3.5; modified OpenRAIL-M weights license) |
| [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | 0.9B | Page parsing, text, table, and formula recognition |
| [HPD-Parsing](https://huggingface.co/PaddlePaddle/HPD-Parsing) | 1B | Hierarchical full-page parsing with continuously batched content branches, zero-copy shared-prefix KV, and per-branch P-MTP |
| [HunyuanOCR 1.5 / 1.0](https://huggingface.co/tencent/HunyuanOCR) | 1B | Prompt-driven full-page parsing, text spotting, table, formula, and chart recognition, with optional DFlash decoding for 1.5 |
| [Infinity-Parser2-Flash](https://huggingface.co/infly/Infinity-Parser2-Flash) | 2B | Model-native page parsing to layout JSON (reading-ordered blocks with categories and boxes) rendered to Markdown, or direct page-to-Markdown (Qwen3.5) |
| [jina-ocr-v1](https://huggingface.co/jinaai/jina-ocr-v1) | 3B (570M active) | End-to-end page-to-Markdown parsing (SAM+CLIP DeepEncoder over a DeepSeek-V2 MoE decoder) |
| [LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) / [1B](https://huggingface.co/lightonai/LightOnOCR-3-1B) / [4B](https://huggingface.co/lightonai/LightOnOCR-3-4B) | 0.8B / 1B / 4B | Model-native page transcription to Markdown, or grounded layout blocks with labels, boxes, image descriptions, and chart data tables (Qwen3.5; Pixtral + Qwen3 for the 1B) |
| [MinerU-Diffusion-V1-0320](https://huggingface.co/opendatalab/MinerU-Diffusion-V1-0320-2.5B) | 2.5B | Block-diffusion OCR with structured two-step extraction or single-pass text recognition |
| [MinerU2.5-2509](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B) | 1.2B | Model-native two-step layout detection and content extraction |
| [MinerU2.5-Pro-2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) | 1.2B | Newer MinerU2.5 checkpoint using the same two-step pipeline |
| [MiniCPM-OCR 1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) | 1.3B | PP-DocLayout page parsing and text, formula, OTSL table, chart, and seal recognition (SigLIP + Qwen3.5) |
| [MonkeyOCRv2-B-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing) | 0.7B | Higher-capacity ViT-B variant with the same parsing and recognition tasks |
| [MonkeyOCRv2-S-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-S-Parsing) | 0.6B | Two-stage page parsing, dewarp, layout, text, formula, and OTSL-table recognition |
| [Nemotron-3.5-Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse) | 0.63B | Visual-prefix document parsing with content-normalized boxes, with optional DFlash2 decoding |
| [OCRia-1](https://huggingface.co/llamaindex/OCRia-1) | 4B | Model-native full-page document-to-Markdown parsing: HTML tables, charts as data tables, LaTeX formulas, Mermaid diagrams (Qwen3.5-4B; restricted license) |
| [OpenThai2.0-OCR-Markdown](https://huggingface.co/iapp/OpenThai2.0-OCR-Markdown) | 0.63B | Printed Thai and English pages with ordered blocks, Markdown and HTML tables |
| [OpenThai2.2-OCR-Markdown](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127) | 0.63B | The 2.2 weights with the OpenThai package's Markdown conventions |
| [OvisOCR2](https://huggingface.co/ATH-MaaS/OvisOCR2) | 0.8B | Model-native full-page document-to-Markdown parsing |
| [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) | 0.8B | Model-native Markdown or structured page parsing, text, formula, HTML table, and chart recognition |
| [OXR-1.0](https://huggingface.co/SoMarkAI/OXR-1.0) | 1.4B | PP-DocLayout page parsing and text, formula, HTML table, code, and chemical-structure recognition |
| [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) | 0.9B | Page parsing, text, table, formula, and chart recognition |
| [PaddleOCR-VL-1.5](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5) | 0.9B | PaddleOCR-VL tasks plus text spotting and seal recognition |
| [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 0.9B | Region-aware page parsing and task-specific recognition |
| [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | 0.9B | Page parsing with PP-DocLayoutV4 quadrilaterals, D²RO reading order and optional crop rectification |
| [TeleOCR](https://huggingface.co/XingChen-AGI/TeleOCR) | 1.2B | Text, table (OTSL), formula, code, and layout recognition for digital and camera-captured documents (formerly NaviDC-OCR) |
| [Typhoon OCR V2 0.8B](https://huggingface.co/typhoon-ai/typhoon-ocr2-0.8b) / [2B](https://huggingface.co/typhoon-ai/typhoon-ocr2-2b) | 0.8B / 2B | Thai and English page parsing to layout JSON (reading-ordered blocks with categories and boxes) rendered to Markdown; key-information extraction and questions on the 2B (Qwen3.5; OpenTyphoon Terms and Conditions) |
| [VenusOCR 2.0](https://huggingface.co/flow3rdown/VenusOCR) | 1B | PP-DocLayoutV3 page parsing and text, formula, and OTSL table recognition (SigLIP NaViT + Qwen3), with optional PTPv2 decoding |
| [Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) | 3B (570M active) | Single- and multi-page document-to-Markdown parsing (DeepEncoder over a DeepSeek-V2 MoE decoder with DASH block-sparse attention) |
| [WeVisDoc-2B](https://huggingface.co/tencent/WeVisDoc-2B) / [4B](https://huggingface.co/tencent/WeVisDoc-4B) | 2B / 4B | Model-native full-page document-to-Markdown parsing (Qwen3-VL with DeepStack) |
| [Xiaomi-OCR-0](https://huggingface.co/SeerRay-Lab/Xiaomi-OCR-0) | 0.8B | Model-native full-page document-to-Markdown parsing (Qwen3.5; tables as OTSL converted to HTML) |
| [Youtu-Parsing-Omni](https://huggingface.co/tencent/Youtu-Parsing-Omni) | 5B | Native image/document parsing to structured JSON, layout blocks, and Markdown (Youtu omni encoder and MLA decoder) |

PaddleOCR-VL variants, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, VenusOCR, jina-ocr-v1, and WeVisDoc integrate with the external-layout [`DocParser`](oar-ocr-vl/README.md#document-parsing-pipeline). OvisOCR2, OvisOCR3, WeVisDoc, Xiaomi-OCR-0, OCRia-1, LightOnOCR-3, Infinity-Parser2-Flash, Typhoon OCR V2, Chandra OCR 2, HPD-Parsing, Youtu-Parsing-Omni, and the MonkeyOCRv2 S/B parsing models also provide model-native full-page paths. Unlimited-OCR-2 parses whole pages, alone or several per request, through its model-native path only. HunyuanOCR and the MinerU models also use their model-native parsing pipelines.

`PageParser::parse_document` returns a `DocumentOutput` with pages and document Markdown. Unlimited-OCR-2 uses one joint request with tiled views by default; HunyuanOCR 1.5 and OvisOCR3 offer explicit joint-generation methods. See the [page and document API guide](oar-ocr-vl/README.md#unified-page-parsing).

MiniCPM-OCR uses the explicit repository ID `openbmb/MiniCPM-OCR-1.0` through `AnyPageParser` and, like its official SDK, reads the regions PP-DocLayoutV3 detects; see the [MiniCPM-OCR guide](oar-ocr-vl/README.md#minicpm-ocr-10).

OXR uses the explicit repository ID `SoMarkAI/OXR-1.0` through `AnyPageParser`. PP-DocLayout supplies regions, and OXR predicts their reading order with its grounding prompt by default. `Oxr::with_reading_order(false)` selects detector order. See the [OXR guide](oar-ocr-vl/README.md#oxr-10) for details and weight-license terms.

VenusOCR uses the explicit repository ID `flow3rdown/VenusOCR` through `AnyPageParser` and, like the VenusOCR SDK, reads the text, formula, and table regions PP-DocLayoutV3 detects while keeping charts and seals as images. `VenusOcr::from_dir_with_ptp2` adds the checkpoint's PTPv2 draft for lossless speculative decoding; see the [VenusOCR guide](oar-ocr-vl/README.md#venusocr-20).

LightOnOCR-3 uses the explicit repository IDs `lightonai/LightOnOCR-3-0.8B`, `lightonai/LightOnOCR-3-1B`, and `lightonai/LightOnOCR-3-4B` through `AnyPageParser`, which transcribes pages to Markdown; `LightOnOcr3ParseOptions::with_mode(LightOnOcr3Mode::Grounding)` returns labeled blocks with boxes instead. See the [LightOnOCR-3 guide](oar-ocr-vl/README.md#lightonocr-3).

Infinity-Parser2-Flash uses the explicit repository ID `infly/Infinity-Parser2-Flash` through `AnyPageParser` with the official doc2json prompt: page blocks in reading order with categories and boxes, and Markdown without headers and footers. `InfinityParser2ParseOptions::with_task(InfinityParser2Task::Doc2Md)` asks for Markdown directly. See the [Infinity-Parser2 guide](oar-ocr-vl/README.md#infinity-parser2-flash).

Typhoon OCR V2 uses the explicit repository IDs `typhoon-ai/typhoon-ocr2-0.8b` and `typhoon-ai/typhoon-ocr2-2b` through `AnyPageParser`, which parses Thai and English pages into blocks with categories and boxes and Markdown without headers and footers. `TyphoonOcr2Task` adds key-information extraction and questions about a page on the 2B. The weights are Apache-2.0 and also subject to the [OpenTyphoon Terms and Conditions](https://opentyphoon.ai/tac). See the [Typhoon OCR V2 guide](oar-ocr-vl/README.md#typhoon-ocr-v2).

Use `oar parse --model ibm-granite/granite-docling-v2-2b --format doclang page.png` for native DocLang XML. The same output format is available for other page parsers, classic structure analysis, and Indra OCR. See the [DocLang export format](docs/page-format.md#doclang-export).

Chandra OCR 2 uses the explicit repository ID `datalab-to/chandra-ocr-2` through `AnyPageParser`, which returns HTML layout blocks with labels and boxes and their Markdown. Its weights are under a modified OpenRAIL-M license: free for research, personal use, and organizations under $2M in revenue or funding, not for competitors of Datalab, with use restrictions, share-alike and attribution terms that also cover the output. The license file is downloaded with the weights. See the [Chandra OCR 2 guide](oar-ocr-vl/README.md#chandra-ocr-2).

OCRia-1 uses the explicit repository ID `llamaindex/OCRia-1` through `AnyPageParser` and runs on the Xiaomi-OCR-0 engine with the system prompt shipped in its model directory. See the [OCRia-1 guide](oar-ocr-vl/README.md#ocria-1) for the page budget and weight-license terms.

Chart-region recognition is opt-in through `PaddleOcrVl::with_chart_recognition(true)`. GLM-OCR defaults to repetition penalty 1.1, and HunyuanOCR page parsing selects the loaded version's official prompt. See the [VL usage guide](oar-ocr-vl/README.md#usage) for model defaults and controls.

See the [`oar-ocr-vl` guide](oar-ocr-vl/README.md) for setup and [`oar-ocr-vl/examples`](oar-ocr-vl/examples) for runnable examples.

## Documentation

- [Usage guide](docs/usage.md) — APIs, builder patterns, accelerators, and model loading
- [Page JSON format](docs/page-format.md) — the shared output schema of both pipelines
- [Benchmarking](docs/benchmarking.md) — reproducible pipeline baselines and comparisons
- [Cargo features](docs/features.md) — defaults, execution providers, and feature combinations
- [Pre-trained models](docs/models.md) — model files, dictionaries, and auto-download behavior
- [Environment variables](docs/environment-variables.md) — runtime and performance overrides
- [FAQ](docs/FAQ.md) — common build and runtime issues

## Examples

See the [usage guide](docs/usage.md) for other pipeline configurations and APIs. Complete classic-pipeline examples live in [`examples`](examples), while VLM examples live in [`oar-ocr-vl/examples`](oar-ocr-vl/examples).

## Acknowledgments

This project builds upon the excellent work of several open-source projects:

- **[ort](https://github.com/pykeio/ort)**: Rust bindings for ONNX Runtime by pykeio. This crate provides the Rust interface to ONNX Runtime that powers the efficient inference engine in this OCR library.

- **[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)**: Baidu's awesome multilingual OCR toolkits based on PaddlePaddle. This project utilizes PaddleOCR's pre-trained models, which provide excellent accuracy and performance for text detection and recognition across multiple languages.

- **[Candle](https://github.com/huggingface/candle)**: A minimalist ML framework for Rust by Hugging Face. We use Candle to implement Vision-Language model inference.
