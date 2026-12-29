# Usage Guide

This guide covers the detailed usage of OAROCR for text recognition and document structure analysis.

## Basic OCR Pipeline

### Simple Usage

The `pp_ocrv6` preset selects the models and dictionary for a PP-OCRv6 size and the detection parameters of the PaddleOCR general OCR pipeline, so the pipeline is one line. With the `auto-download` feature the names resolve through the model registry; without it they resolve as local paths, like any other model source.

```rust
use oar_ocr::prelude::*;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build a PP-OCRv6 pipeline at the chosen size
    let ocr = OAROCRBuilder::pp_ocrv6(PpOcrV6Size::Small).build()?;

    // Process a single image
    let image = load_image(Path::new("document.jpg"))?;
    let results = ocr.predict(&[image])?;
    let result = &results[0];

    // Print extracted text with confidence scores
    for text_region in &result.text_regions {
        if let Some((text, confidence)) = text_region.text_with_confidence() {
            println!("Text: {} (confidence: {:.2})", text, confidence);
        }
    }

    Ok(())
}
```

The explicit form, for choosing every model yourself:

```rust
use oar_ocr::prelude::*;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build OCR pipeline with required models
    let ocr = OAROCRBuilder::new(
        "pp-ocrv6_tiny_det.onnx",
        "pp-ocrv6_tiny_rec.onnx",
        "ppocrv6_tiny_dict.txt",
    )
    .build()?;

    // Process a single image
    let image = load_image(Path::new("document.jpg"))?;
    let results = ocr.predict(&[image])?;
    let result = &results[0];

    // Print extracted text with confidence scores
    for text_region in &result.text_regions {
        if let Some((text, confidence)) = text_region.text_with_confidence() {
            println!("Text: {} (confidence: {:.2})", text, confidence);
        }
    }

    Ok(())
}
```

### Loading Images

Use `load_image(path)` for files and `load_image_from_memory(bytes)` for encoded bytes. Both detect the format from the contents, so a JPEG with a `.png` suffix still uses the JPEG decoder. The CLI and benchmark runner use the same loader for image files.

When comparing OCR results with PaddleX, use the same model size and preprocessing settings. To isolate JPEG decoding differences, decode the image once and feed both pipelines the same lossless PNG. Small differences in RGB values can change whether the detector groups adjacent marks into a single text box.

### Batch Processing

```rust
// Process multiple images at once (accepts &str paths)
let images = load_images(&[
    "document1.jpg",
    "document2.jpg",
    "document3.jpg",
])?;
let results = ocr.predict(&images)?;

for result in results {
    println!("Image {}: {} text regions found", result.index, result.text_regions.len());
    for text_region in &result.text_regions {
        if let Some((text, confidence)) = text_region.text_with_confidence() {
            println!("  Text: {} (confidence: {:.2})", text, confidence);
        }
    }
}
```

## Builder APIs

OAROCR provides two high-level builder APIs for easy pipeline construction.

### OAROCRBuilder - Text Recognition Pipeline

The `OAROCRBuilder` provides a fluent API for building OCR pipelines with optional components:

```rust
use oar_ocr::oarocr::OAROCRBuilder;

// Basic OCR pipeline
let ocr = OAROCRBuilder::new(
    "pp-ocrv6_tiny_det.onnx",
    "pp-ocrv6_tiny_rec.onnx",
    "ppocrv6_tiny_dict.txt",
)
.build()?;

// OCR with optional preprocessing
let ocr = OAROCRBuilder::new(
    "pp-ocrv6_tiny_det.onnx",
    "pp-ocrv6_tiny_rec.onnx",
    "ppocrv6_tiny_dict.txt",
)
.with_document_image_orientation_classification("pp-lcnet_x1_0_doc_ori.onnx")
.with_text_line_orientation_classification("pp-lcnet_x1_0_textline_ori.onnx")
.with_document_image_rectification("uvdoc.onnx")
.image_batch_size(4)
.region_batch_size(64)
.build()?;
```

#### Available Options

| Method | Description |
|--------|-------------|
| `.with_document_image_orientation_classification(path)` | Add document orientation detection |
| `.with_text_line_orientation_classification(path)` | Add text line orientation detection |
| `.with_document_image_rectification(path)` | Add document rectification (UVDoc) |
| `.text_type("seal")` | Optimize pipeline for curved seal/stamp text |
| `.return_word_box(true)` | Enable word-level bounding boxes |
| `.image_batch_size(n)` | Set batch size for image processing |
| `.region_batch_size(n)` | Set batch size for region processing |
| `.ort_session(config)` | Apply ONNX Runtime configuration |
| `.character_dict_content(text)` | Provide the character dictionary as an in-memory string |
| `.detection_tiling(DetectionTiling::default())` | Detect text on overlapping tiles of large pages to lower detector memory (off by default) |

#### Sliding-Window Detection

`.detection_tiling(DetectionTiling::default())` lowers the detector's peak memory on large pages. The page is still resized as configured; the PP-OCRv6 presets keep the short side at least 64 pixels and cap the long side at 4000. When the resized input is longer than 960 pixels on either side, the detector runs on 960-pixel tiles one at a time, with 192 pixels of overlap between neighbors. Each pixel of the probability map comes from the tile whose center is nearest, and the stitched map is decoded once for the whole page. Pages that fit in one tile take the usual path, and recognition crops lines from the original image.

On OmniDocBench pages, accuracy with this setting matched whole-image detection, while on CPU detection was slower for every page size and thread count measured. Enable it only when detector memory is the constraint, for example Medium on newspaper-sized scans. `OARStructureBuilder::text_detection_tiling` and the CLI's `--tile-detection` turn on the same mode. `build()` fails when tiling cannot apply: with a preset that uses another detection preprocessing (OpenThai, OCRia-nano), or with a `Max` resize limit no larger than the tile, such as the 960 `Max` default of `OAROCRBuilder::new`. Raise the limit with `TextDetectionConfig::default().with_limit_type(LimitType::Min)` and a `limit_side_len`, or use a preset.

```rust
use oar_ocr::oarocr::{DetectionTiling, OAROCRBuilder, PpOcrV6Size};

let ocr = OAROCRBuilder::pp_ocrv6(PpOcrV6Size::Medium)
    .detection_tiling(DetectionTiling::default())
    .build()?;
```

#### Recovering Dense Text Lines

For tightly spaced horizontal lines, set `.db_geometry(oar_ocr::models::detection::db::DbGeometry::DenseLines)` on `OAROCRBuilder`. This retries long contours that failed the box score check after filtering narrow connections to adjacent text. It can recover missed lines and occasionally pick up extra marks. It works with standard preprocessing and quadrilateral text detection, including sliding windows. The default stays `DbGeometry::Standard`.

#### Loading Models from Memory

Everywhere a builder accepts a model path it also accepts raw ONNX bytes (`Vec<u8>`, `&'static [u8]`, or `Arc<[u8]>`), so models can be embedded into the binary or decrypted at runtime without touching the filesystem:

```rust
use oar_ocr::oarocr::OAROCRBuilder;

static DET_MODEL: &[u8] = include_bytes!("pp-ocrv6_tiny_det.onnx");
static REC_MODEL: &[u8] = include_bytes!("pp-ocrv6_tiny_rec.onnx");
static DICT: &str = include_str!("ppocrv6_tiny_dict.txt");

let ocr = OAROCRBuilder::new(DET_MODEL, REC_MODEL, "")
    .character_dict_content(DICT)
    .build()?;
```

In-memory sources skip auto-download resolution, and models that reference external-data sidecar files cannot be loaded this way. The same applies to the per-task predictors (`TextDetectionPredictorBuilder::build(...)`, etc.) and `OARStructureBuilder` model setters.

### OARStructureBuilder - Document Structure Analysis

The `OARStructureBuilder` enables document structure analysis with layout detection, table recognition, and formula extraction. The `pp_structurev3` preset wires the full PP-StructureV3-style stack in one call — PP-DocLayoutV4 layout, PP-OCRv6 Tiny OCR, table classification, SLANeXt wired and SLANet+ wireless table structure, and the table dictionary:

```rust
use oar_ocr::oarocr::OARStructureBuilder;

// Full PP-StructureV3-style document analysis in one call
let structure = OARStructureBuilder::pp_structurev3().build()?;
```

The preset selects the registered `pp-doclayoutv4.onnx` checkpoint and its matching thresholds and merge modes from `LayoutDetectionConfig::with_pp_doclayoutv4_defaults()`. Duplicate suppression, the large-image filter and containment compare the predicted quadrilaterals, and regions come back in the reading order decoded from the model's successor and relative-order logits. Downstream stages receive each region's axis-aligned box. To get the estimated page deformation, use `OARStructure::predict_path_detailed()` for a file, `predict_image_detailed()` for one image, or `predict_images_detailed()` for a batch. These methods and `LayoutDetectionPredictor::predict_detailed()` return a `PageDeformation` (roll, quadrant confidence, shear and keystone `kx`/`ky`, PaddleX's `warp_params`) for each page when available. Models without a deformation head report `None`.

Each component can also be selected explicitly to build a custom pipeline, for example with a single wired table model:

```rust
use oar_ocr::oarocr::OARStructureBuilder;

// Basic layout detection
let structure = OARStructureBuilder::new("pp-doclayoutv4.onnx")
    .layout_model_name("PP-DocLayoutV4")
    .build()?;

// Full document structure analysis
let structure = OARStructureBuilder::new("pp-doclayoutv4.onnx")
    .layout_model_name("PP-DocLayoutV4")
    .with_table_classification("pp-lcnet_x1_0_table_cls.onnx")
    .with_table_cell_detection("rt-detr-l_wired_table_cell_det.onnx", "wired")
    .with_table_structure_recognition("slanext_wired.onnx", "wired")
    .table_structure_dict_path("table_structure_dict_ch.txt")
    .with_formula_recognition(
        "pp-formulanet-l.onnx",
        "pp-formulanet-tokenizer.json",
        "pp_formulanet",
    )
    .build()?;

// Structure analysis with integrated OCR
let structure = OARStructureBuilder::new("pp-doclayoutv4.onnx")
    .layout_model_name("PP-DocLayoutV4")
    .with_table_classification("pp-lcnet_x1_0_table_cls.onnx")
    .with_ocr("pp-ocrv6_tiny_det.onnx", "pp-ocrv6_tiny_rec.onnx", "ppocrv6_tiny_dict.txt")
    .build()?;
```

#### Available Options

| Method | Description |
|--------|-------------|
| `.with_table_classification(path)` | Add wired/wireless table classification |
| `.with_table_cell_detection(path, type)` | Add table cell detection |
| `.with_table_structure_recognition(path, type)` | Add table structure recognition |
| `.table_structure_dict_path(path)` | Set table structure dictionary |
| `.with_formula_recognition(model, tokenizer, type)` | Add formula recognition |
| `.formula_recognition_config(config)` | Set formula score threshold, max length, and batch size |
| `.formula_ort_session(config)` | Apply ONNX Runtime configuration only to formula recognition |
| `.with_ocr(det, rec, dict)` | Add integrated OCR pipeline |
| `.with_line_recognizer(reader)` | Replace the preset's recognizer and dictionary with a [`TextLineRecognizer`](vl-models.md#openocrv2) |
| `.with_text_detection(det)` | Pair a custom ONNX detector with `.with_line_recognizer(reader)` |
| `.with_seal_text_detection(path)` | Add seal/stamp text detection |
| `.image_batch_size(n)` | Set batch size for image processing |
| `.region_batch_size(n)` | Set batch size for region processing |
| `.ort_session(config)` | Apply ONNX Runtime configuration |

### IndraOcrBuilder - Indra OCR

[Indra OCR](https://huggingface.co/datalab-to/indra-ocr) turns page images into lines with boxes, layout blocks in reading order, and Markdown with HTML tables. The CPU-first ONNX pipeline follows [indra-ocr 1.3.0](https://github.com/datalab-to/indra/tree/v1.3.0) in image mode with the v1.2.0 weights. It corrects page rotation and skew, handles light text on dark backgrounds, and reads right-to-left scripts and vertical Chinese and Japanese. PDF text layers are ignored.

The v1.2.0 checkpoint adds a dedicated handwriting recognizer, image features for reading order, and word-level table reconstruction with merged cells. Optional models are discovered in the checkpoint directory. Older v1.1.0 and v3.1 directories still work with their own recognition, table and math models. Review the [weight license](https://huggingface.co/datalab-to/indra-ocr/blob/v1.2.0/LICENSE) before deployment.

The `oar_ocr::indra` module is gated behind the optional `indra` Cargo feature on `oar-ocr` (`oar-ocr-cli` enables it automatically). The [`oar indra` command](../oar-ocr-cli/README.md#indra-ocr) downloads its checkpoint directly from Hugging Face and accepts images or rasterized PDF pages. Use `--model-dir` for an existing local checkpoint.

```bash
oar indra document.pdf --device cpu --workers 4 --pages 1-8 -o pages
oar indra page.png --device cuda:0 --format json
```

```bash
hf download datalab-to/indra-ocr --revision v1.2.0 --local-dir models/datalab-to/indra-ocr
```

```rust,no_run
use oar_ocr::indra::IndraOcrBuilder;
use oar_ocr::utils::load_image;

let ocr = IndraOcrBuilder::new("models/datalab-to/indra-ocr")
    .math(true) // write lines with math as inline LaTeX
    .build()?;
let page = ocr.predict(&[load_image("page.png")?])?.remove(0);
println!("{}", page.markdown);
for block in &page.blocks {
    println!("{} {:?}", block.label, block.bbox);
}
let json = page.to_json(); // the shared page JSON, with pipeline "indra"
# Ok::<(), Box<dyn std::error::Error>>(())
```

| Method | Description |
|--------|-------------|
| `.math(bool)` | Read lines with math as text with inline LaTeX (off by default; needs the math models from the same checkpoint) |
| `.rot_gate(bool)` | Search for sideways labels after upright OCR (off by default). Uses `rotcls.onnx` when available |
| `.keep_furniture(bool)` | Keep page headers and footers in the Markdown (left out by default; always listed in `blocks`) |
| `.table_heads(bool)` | Enable the optional order-model table heads as a fallback when word-level table reconstruction is unavailable or fails (off by default). The final fallback uses line geometry |
| `.workers(usize)` | CPU page workers (default: 1); each has its own ONNX sessions and shares vocabularies and language models |
| `.ort_session(config)` | Apply ONNX Runtime configuration to every model |

Pass several images to one `predict` call to use the workers; up to the configured number of pages are read concurrently, and pages and errors retain input order. With multiple workers, unset ONNX intra/inter-op thread counts default to one. Explicit thread settings are honored; keep workers times threads within the available cores. Per-page preprocessing uses those worker threads rather than the global pool, so a small worker count also limits preprocessing parallelism. An application-configured global ONNX Runtime thread pool retains its process-wide settings. The default single-worker path is unchanged.

On an Intel Core i9-13900KF (8 performance cores and 16 efficiency cores), warmed runs with the v1.1.0 models, ONNX intra/inter-op threads set to one, and optional math and table heads disabled measured 1.62 pages/s with one worker on 48 pages. Repeating those pages six times (288 pages) measured 7.9 pages/s with 8 workers, 8.6 with 16, and 8.5 with 32. Throughput stopped rising beyond the 16 performance-core threads in this test; start with workers equal to the number of performance-core threads and measure on your own hardware.

Memory grows with the number of workers: peak RSS on the 48-page set rose from about 3 GB with 1 worker to about 5 GB with 16. Each worker owns model sessions, activation arenas, and temporary page buffers, while vocabularies and n-gram language models are shared.

For CUDA, build with `--features cuda` and select the CUDA execution provider through `.ort_session(config)`, as in [GPU Acceleration](#gpu-acceleration). Accelerator configurations require `.workers(1)`; larger values return a configuration error. The example accepts `--device cuda:0`. On an RTX 4090, the 48-page set reached 2.6 pages/s, about 1.6 times one CPU worker, with about 13 GB of VRAM; several CPU workers were faster on this workload. Recognized text matched CPU, but near-tie reading-order or table-column decisions can differ on a few pages.

```bash
cargo run --release --features indra --example indra -- --model-dir models/datalab-to/indra-ocr --workers 4 page1.png page2.png page3.png page4.png
cargo run --release --features cuda,indra --example indra -- --model-dir models/datalab-to/indra-ocr --device cuda:0 page.png
```

Boxes are in the upright page: `page.rotation` is the quarter turn that was undone and `page.width` / `page.height` its size, and `page.skew` the tilt that was straightened (boxes are mapped back across it). A page set in vertical columns has `page.vertical` set; it is read turned a quarter turn, but its boxes are on the page as it is and `page.rotation` stays 0.

## GPU Acceleration

### Automatic Device Selection

Examples default to `--device auto` (case-insensitive). Classic ONNX pipelines try compiled CUDA device 0, then compiled DirectML device 0 on Windows, and fall back to CPU. On Apple Silicon, `auto` uses CPU for classic OCR. To opt in to CoreML, build with `--features coreml` and pass `--device coreml`. CoreML can miss text detections on PP-OCRv6 and its model formats have varying operator support. TensorRT, OpenVINO, and WebGPU also require explicit configuration.

Library callers opt in to automatic selection with `OrtSessionConfig::auto()` and can resolve the configuration with `resolve_auto()`. The default library configuration uses CPU. During construction, failed registrations are skipped before the pipeline chooses batch sizes. When CUDA is compiled but no GPU is available, ONNX Runtime logs `CUDA failure 100: no CUDA-capable device is detected` during probing and selection continues.

VL tries compiled CUDA(0), then Metal(0), then CPU. Use `oar_ocr_vl::auto_device()` or `oar_ocr_vl::utils::parse_device("auto")` in library code. Device creation failures fall back automatically. For models that use automatic dtype selection, the probe selects F32 on CPU and on accelerators without BF16 support, BF16 when the device supports it and a BF16 probe succeeds, or F16 when that probe fails. Use `--device cpu` to require CPU execution in either pipeline.

### CUDA

Enable CUDA support for GPU inference:

```rust
use oar_ocr::prelude::*;
use oar_ocr::core::config::{OrtSessionConfig, OrtExecutionProvider};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Configure CUDA execution provider
    let ort_config = OrtSessionConfig::new()
        .with_execution_providers(vec![
            OrtExecutionProvider::CUDA {
                device_id: Some(0),
                gpu_mem_limit: None,
                arena_extend_strategy: None,
                cudnn_conv_algo_search: None,
                cudnn_conv_use_max_workspace: None,
            },
            OrtExecutionProvider::CPU,  // Fallback
        ]);

    // Build OCR pipeline with CUDA
    let ocr = OAROCRBuilder::new(
        "pp-ocrv6_tiny_det.onnx",
        "pp-ocrv6_tiny_rec.onnx",
        "ppocrv6_tiny_dict.txt",
    )
    .ort_session(ort_config)
    .build()?;

    // Use as normal
    let image = load_image(Path::new("document.jpg"))?;
    let results = ocr.predict(&[image])?;

    Ok(())
}
```

**Requirements:**

1. Install with CUDA feature: `cargo add oar-ocr --features cuda`
2. CUDA toolkit and cuDNN installed on your system
3. ONNX models compatible with CUDA execution

### Other Execution Providers

OAROCR supports multiple execution providers via feature flags:

See the [Cargo feature guide](features.md) for the root-crate features, default behavior, platform requirements, and recommended combinations.

| Feature | Provider | Platform |
|---------|----------|----------|
| `cuda` | NVIDIA CUDA | Linux, Windows |
| `tensorrt` | NVIDIA TensorRT | Linux, Windows |
| `directml` | DirectML | Windows |
| `coreml` | Core ML | macOS, iOS |
| `webgpu` | WebGPU | Supported ONNX Runtime targets |
| `openvino` | Intel OpenVINO | Linux, Windows |

Example with TensorRT:

```rust
let ort_config = OrtSessionConfig::new()
    .with_execution_providers(vec![
        OrtExecutionProvider::TensorRT {
            device_id: Some(0),
            max_workspace_size: None,
            min_subgraph_size: None,
            fp16_enable: None,
            timing_cache: None,
            timing_cache_path: None,
            force_timing_cache: None,
            engine_cache: None,
            engine_cache_path: None,
            dump_ep_context_model: None,
            ep_context_file_path: None,
        },
        OrtExecutionProvider::CUDA {
            device_id: Some(0),
            gpu_mem_limit: None,
            arena_extend_strategy: None,
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
        },
        OrtExecutionProvider::CPU,
    ]);
```

## Vision-Language Page and Document Parsing

`PageParser::parse_page` returns a `PageDocument` with normalized blocks, Markdown and diagnostics. `PageParser::parse_document` returns a `DocumentOutput` containing pages in input order, document Markdown and any raw joint response. Most backends parse pages independently and join the available Markdown; Unlimited-OCR-2 reads them in one joint request. See the [VL page and document API guide](../oar-ocr-vl/README.md#unified-page-parsing) for loading, options and joint-generation methods.

## PaddleOCR-VL

`oar parse page.png` downloads `PaddlePaddle/PaddleOCR-VL-1.8` and `PaddlePaddle/PP-DocLayoutV4_safetensors`. In Rust, pass `AnyPageParserModel::PaddleOcrVl1_8` to `AnyPageParser::from_pretrained` for the same pair.

[PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) is a 0.9B document Vision-Language Model from the PaddlePaddle team. It supports 109 languages and task-specific recognition for text, tables, formulas, and charts.

This functionality is available in the separate `oar-ocr-vl` crate, using [Candle](https://github.com/huggingface/candle) for native Rust inference.

PaddleOCR-VL-1.5, PaddleOCR-VL-1.6 and PaddleOCR-VL-1.8 are drop-in replacements via `PaddleOcrVl::from_dir`. All three add **text spotting** and **seal recognition** to the original model's task set. PaddleOCR-VL-1.8 keeps the 1.5/1.6 recognition architecture with new weights; its page pipeline pairs it with PP-DocLayoutV4.

Chart-region recognition in `DocParser` is opt-in through `PaddleOcrVl::with_chart_recognition(true)`. See the [PaddleOCR-VL guide](vl-models.md#paddleocr-vl) for region processing and standalone tasks.

### Installation

`oar-ocr-vl` runs on Candle, so it pulls in **no ONNX Runtime** and shares only pure-Rust core types from `oar-ocr-core`:

```bash
cargo add oar-ocr-vl
```

For GPU acceleration, enable CUDA:

```bash
cargo add oar-ocr-vl --features cuda
```

On macOS, use the `metal` feature instead. `cargo add` selects the latest published release. This guide follows the `main` branch; see the [migration guide](migration.md) when moving between releases.

Layout-first parsing with `DocParser` uses `PpDocLayout`, a native Candle port of PP-DocLayoutV2/V3, or `PpDocLayoutV4`, its PP-DocLayoutV4 counterpart, so no extra dependency is required — only the checkpoint. `from_dir` reads `config.json` and `model.safetensors`, which are published in the `_safetensors` repositories:

```bash
git lfs install
git clone https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors
# Optional V3 or V2 layouts for any layout-composed parser
git clone https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors
git clone https://huggingface.co/PaddlePaddle/PP-DocLayoutV2_safetensors
```

PP-DocLayoutV4 crops each region by its quadrilateral outside `LayoutShapeMode::Rect`. Its predicted page deformation is unused by default; `DocParserOptions::with_layout_deform(LayoutDeformOptions::default().with_enabled(true))` rectifies region crops of rotated, sheared or photographed pages, as PaddleOCR-VL-1.8's `use_layout_deform` does.

The unsuffixed `PaddlePaddle/PP-DocLayoutV3` repository ships Paddle inference weights instead and cannot be loaded here. To source layout from somewhere else, implement `oar_ocr_vl::LayoutSource` and pass it to `DocParser::parse`.

### Downloading the Model

Download the PaddleOCR-VL model from Hugging Face:

```bash
git lfs install
git clone https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8

# Or use the Hugging Face CLI
hf download PaddlePaddle/PaddleOCR-VL-1.8 --local-dir PaddleOCR-VL-1.8
```

### Basic Usage

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{PaddleOcrVl, PaddleOcrVlTask};
use oar_ocr_vl::utils::parse_device;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image(Path::new("document.png"))?;
    let device = parse_device("cpu")?; // or "cuda", "cuda:0", "metal"
    let vl = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.8", device)?;

    // Element-level OCR. The API is batch-oriented, so pass one task per image.
    let result = vl
        .generate(&[image], &[PaddleOcrVlTask::Ocr], 256)?
        .into_iter()
        .next()
        .expect("one result")?;
    println!("{result}");

    Ok(())
}
```

PaddleOCR-VL-1.5, PaddleOCR-VL-1.6 and PaddleOCR-VL-1.8 use the same API:

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{PaddleOcrVl, PaddleOcrVlTask};
use oar_ocr_vl::utils::parse_device;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image(Path::new("seal.png"))?;
    let device = parse_device("cpu")?;
    // Use "PaddlePaddle/PaddleOCR-VL-1.5" here to load the 1.5 checkpoint instead.
    let vl = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.6", device)?;

    let result = vl
        .generate(&[image], &[PaddleOcrVlTask::Seal], 256)?
        .into_iter()
        .next()
        .expect("one result")?;
    println!("{result}");

    Ok(())
}
```

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    -m PaddlePaddle/PaddleOCR-VL --device cuda --task ocr document.jpg

cargo run -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    -m PaddlePaddle/PaddleOCR-VL-1.5 --device cuda --task spotting spotting.jpg

cargo run -p oar-ocr-vl --features cuda --example paddleocr_vl -- \
    -m PaddlePaddle/PaddleOCR-VL-1.6 --device cuda --task seal seal.jpg
```

### Supported Tasks

| Task | Description | Output Format |
|------|-------------|---------------|
| `PaddleOcrVlTask::Ocr` | Text recognition | Plain text |
| `PaddleOcrVlTask::Table` | Table structure recognition | HTML |
| `PaddleOcrVlTask::Formula` | Mathematical formula recognition | LaTeX |
| `PaddleOcrVlTask::Chart` | Chart understanding | Structured text |
| `PaddleOcrVlTask::Spotting` | Text spotting (localization + recognition) | Structured text |
| `PaddleOcrVlTask::Seal` | Seal recognition | Plain text |

## OvisOCR2

[OvisOCR2](https://huggingface.co/ATH-MaaS/OvisOCR2) is a 0.8B end-to-end page parser in the `oar-ocr-vl` crate. It turns each complete page into one Markdown document using its model-native path. It also implements `RecognitionBackend` for externally detected `DocParser` crops, although the native full-page path is preferred for complete pages.

### Downloading the Model

```bash
git lfs install
git clone https://huggingface.co/ATH-MaaS/OvisOCR2

# Or using hf
hf download ATH-MaaS/OvisOCR2 --local-dir OvisOCR2
```

### Official Input and Output Contract

The library uses the official prompt internally; callers do not need to provide it. The leading newline below is part of the prompt:

```text

Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing.
```

Input pages are converted to RGB, resized with bicubic antialiasing, and aligned to the model's 32-pixel factor. The official runtime constrains image area to `448²` through `2880²` pixels. Output is reading-order Markdown with LaTeX formulas and HTML tables. Visual regions may be emitted as `<img src="images/bbox_left_top_right_bottom.jpg" />`, with coordinates scaled to `[0, 1000)`.

`OvisOcr2::parse` applies truncated-repeat cleanup and removes standalone visual-region image-tag blocks, matching the default official post-processing. Use `parse_with_image_tags(..., true)` or `generate` when those tags must be retained.

### Basic Usage

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::ovisocr2::DEFAULT_MAX_NEW_TOKENS;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::OvisOcr2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image("document.jpg")?;
    let model = OvisOcr2::from_dir("ATH-MaaS/OvisOCR2", parse_device("cpu")?)?;
    let markdown = model
        .parse(&[image], DEFAULT_MAX_NEW_TOKENS)?
        .into_iter()
        .next()
        .expect("one result")?;
    println!("{markdown}");
    Ok(())
}
```

The API is batch-oriented: pass multiple page images to `parse` and receive one result per page in the same order. The upstream generation limit, exported as `DEFAULT_MAX_NEW_TOKENS`, is 16,384.

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda --example ovisocr2 -- \
    --model-dir ATH-MaaS/OvisOCR2 \
    --device cuda:0 \
    document-1.jpg document-2.jpg
```

Add `--keep-image-tags` to retain visual-region image-tag references, or use `--max-tokens` to override the 16,384-token default. The example does not create the referenced bounding-box crop files.

## OvisOCR3

[OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) reuses the OvisOCR2 engine with its own verbatim task prompts. The explicit ID `ATH-MaaS/OvisOCR3` selects Markdown parsing through `AnyPageParser` and `oar parse --model ATH-MaaS/OvisOCR3`. Load the typed model to select structured output:

```rust,no_run
use candle_core::Device;
use oar_ocr_vl::{OvisOcr3, OvisOcr3ParseMode, OvisOcr3ParseOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OvisOcr3::from_dir("ATH-MaaS/OvisOCR3", Device::Cpu)?;
    let image = load_image("document.png")?;
    let options = OvisOcr3ParseOptions::default().with_mode(OvisOcr3ParseMode::Structured);
    let page = model.parse_page(&image, &options)?;
    println!("{}", page.to_json());
    Ok(())
}
```

Structured boxes refer to the image supplied to the model, including cropped inputs. Structured mode recovers complete objects from truncated JSON, uses full-page boxes for invalid coordinates, and records diagnostics. See the [crate guide](vl-models.md#ovisocr3) for coordinate conversion, task mappings, prompt constants, and post-processing options.

`OvisOcr3::generate_joint_with_prompt` generates one response from several images. `reconstruct_tables` rebuilds tables across two adjacent pages; see the [joint-generation guide](vl-models.md#ovisocr3) for page-number handling and multi-page reconstruction.

## MiniCPM-OCR 1.0

[MiniCPM-OCR 1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) recognizes regions supplied by PP-DocLayout through the explicit model ID `openbmb/MiniCPM-OCR-1.0`, following the official SDK's layout-then-recognize pipeline.

```rust,no_run
use candle_core::Device;
use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, AnyPageParserOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parser = AnyPageParser::from_dir_with_options(
        AnyPageParserModel::MiniCpmOcr,
        "openbmb/MiniCPM-OCR-1.0",
        Device::Cpu,
        &AnyPageParserLoadOptions::default()
            .with_layout_dir("PaddlePaddle/PP-DocLayoutV4_safetensors"),
    )?;
    let page = parser.parse_page(&load_image("document.png")?, &AnyPageParserOptions::default())?;
    println!("{}", page.markdown.unwrap_or_default());
    Ok(())
}
```

From the command line: `oar parse --model openbmb/MiniCPM-OCR-1.0 document.png`. See the [crate guide](vl-models.md#minicpm-ocr-10) for region tasks, slicing, and generation options.

## OXR-1.0

[OXR-1.0](https://huggingface.co/SoMarkAI/OXR-1.0) recognizes regions supplied by PP-DocLayout through the explicit model ID `SoMarkAI/OXR-1.0`. It predicts their reading order with its grounding prompt before recognition. `Oxr::with_reading_order(false)` selects the layout detector's order.

```rust,no_run
use candle_core::Device;
use oar_ocr_vl::{AnyPageParser, AnyPageParserLoadOptions, AnyPageParserModel, AnyPageParserOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parser = AnyPageParser::from_dir_with_options(
        AnyPageParserModel::Oxr,
        "SoMarkAI/OXR-1.0",
        Device::Cpu,
        &AnyPageParserLoadOptions::default()
            .with_layout_dir("PaddlePaddle/PP-DocLayoutV4_safetensors"),
    )?;
    let page = parser.parse_page(&load_image("document.png")?, &AnyPageParserOptions::default())?;
    println!("{}", page.markdown.unwrap_or_default());
    Ok(())
}
```

The weights are under [SoMark's OXR License](https://huggingface.co/SoMarkAI/OXR-1.0/blob/main/LICENSE), Apache 2.0 plus commercial thresholds, an attribution duty, and a ban on competing hosted APIs; users must accept these terms before using the weights.

See the [crate guide](vl-models.md#oxr-10) for OXR tasks, PP-DocLayout integration, and generation options.

## Unlimited-OCR-2

[Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) parses whole pages to Markdown without an external layout model, and can read several pages in one request. Load it through the explicit model ID `baidu/Unlimited-OCR-2`:

```rust,no_run
use candle_core::Device;
use oar_ocr_vl::{AnyPageParser, AnyPageParserModel, AnyPageParserOptions, PageParser};
use oar_ocr_vl::utils::image::load_image;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parser = AnyPageParser::from_dir(AnyPageParserModel::UnlimitedOcr2, "baidu/Unlimited-OCR-2", Device::Cpu)?;
    let page = parser.parse_page(&load_image("document.png")?, &AnyPageParserOptions::default())?;
    println!("{}", page.markdown.unwrap_or_default());
    Ok(())
}
```

From the command line: `oar parse --model baidu/Unlimited-OCR-2 document.png`. The page's layout blocks, with boxes, are in `page.blocks`. Multi-page `parse_document` uses one joint request and resolves `Auto` views to `Tiled`; explicit `Global` selects global views. Direct `generate` keeps its own `Auto` policy. See the [crate guide](vl-models.md#unlimited-ocr-2) for view modes, cross-page Markdown and decoding guards.

## MonkeyOCRv2-S/B-Parsing

[MonkeyOCRv2-S-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-S-Parsing) and [MonkeyOCRv2-B-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing) are 0.6B and 0.7B document parsers. They pair Monkey ViT-S and ViT-B vision encoders, respectively, with the same Qwen3-0.6B decoder. The native Candle implementation reads either checkpoint's dimensions from its configuration and supports the five official tasks: `Layout`, `EndToEnd`, `Text`, `Formula`, and `Table`.

`PageParser` defaults to a native layout pass followed by crop recognition through the shared `DocParser`. `with_two_stage_parsing(false)` selects one-pass page parsing; explicit `generate` calls run the requested task. `from_dir` enables full-page dewarp when both `preprocessor1.pth` and `preprocessor2.pth` are present. `with_dewarp(false)` releases the dewarp networks, and `with_dewarp(true)` loads both files. See the [MonkeyOCRv2 guide](vl-models.md#monkeyocrv2) for the default page API, budgets and standalone rectification.

### Downloading the Model

```bash
git lfs install
git clone https://huggingface.co/zenosai/MonkeyOCRv2-S-Parsing

# Or using hf
hf download zenosai/MonkeyOCRv2-S-Parsing --local-dir MonkeyOCRv2-S-Parsing

# Use MonkeyOCRv2-B-Parsing instead for the ViT-B variant
hf download zenosai/MonkeyOCRv2-B-Parsing --local-dir MonkeyOCRv2-B-Parsing
```

### Explicit Task Generation

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{MonkeyOcrV2, MonkeyOcrV2Task};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image("document.jpg")?;
    let model = MonkeyOcrV2::from_dir(
        "zenosai/MonkeyOCRv2-S-Parsing",
        parse_device("cuda:0")?,
    )?;
    let output = model
        .generate(&[image], &[MonkeyOcrV2Task::EndToEnd], 10_000)?
        .into_iter()
        .next()
        .expect("one result")?;
    println!("{output}");
    Ok(())
}
```

`EndToEnd` returns a Python/JSON-like reading-order list of `{bbox, label, content}` items; box coordinates are normalized to `[0, 1000]`. `Layout` returns `{bbox, label}` items and applies the official layout-pass minimum area of 1,003,520 pixels. `Table` emits OTSL, while `Formula` emits LaTeX. `generate_with_prompts` is available for custom instructions.

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda --example monkeyocrv2 -- \
    --model-dir zenosai/MonkeyOCRv2-S-Parsing \
    --device cuda:0 \
    --task end-to-end \
    document.jpg
```

The other `--task` values are `layout`, `text`, `formula`, and `table`. `RecognitionBackend` routes external crops to text, formula or table recognition. Use `PageParser` for the default two-stage page pipeline.

The same API and example accept `MonkeyOCRv2-B-Parsing`; select it by changing `--model-dir` to that checkpoint directory.

## HunyuanOCR 1.5

[HunyuanOCR 1.5](https://huggingface.co/tencent/HunyuanOCR) is a lightweight OCR expert VLM. It is available in the `oar-ocr-vl` crate and supports prompt-driven image-to-text OCR. `HunyuanOcr::from_dir` automatically detects 1.5 at the model repository root and remains compatible with archived 1.0 weights under `v1.0/`.

HunyuanOCR 1.5 inputs use the checkpoint's 16M-pixel budget (up to a 4K square input). The 2048 value in `vision_config.max_image_size` describes the learned positional-embedding base grid. Larger input grids are interpolated, as in the official implementation.

### Downloading the Model

```bash
git lfs install
git clone https://huggingface.co/tencent/HunyuanOCR

# Or using hf
hf download tencent/HunyuanOCR --local-dir HunyuanOCR
```

The download places 1.5 weights directly in `HunyuanOCR/` and its optional DFlash draft in `HunyuanOCR/dflash/`. To use 1.0 instead, pass `HunyuanOCR/v1.0` as the model directory.

### Basic Usage

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::HunyuanOcr;
use oar_ocr_vl::utils::parse_device;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image("document.jpg")?;
    let device = parse_device("cpu")?; // or "cuda", "cuda:0", "metal"

    // Repository root = HunyuanOCR 1.5; `HunyuanOCR/v1.0` also works.
    let model = HunyuanOcr::from_dir("tencent/HunyuanOCR", device)?;

    let prompt = "Detect and recognize text in the image, and output the text coordinates in a formatted manner.";
    let text = model
        .generate(&[image], &[prompt], 1024)?
        .into_iter()
        .next()
        .expect("one result")?;
    println!("{text}");

    Ok(())
}
```

HunyuanOCR 1.5 can load the official DFlash draft for speculative decoding:

```rust,no_run
use oar_ocr_vl::HunyuanOcr;
use oar_ocr_vl::utils::parse_device;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = HunyuanOcr::from_dir_with_dflash(
        "tencent/HunyuanOCR",
        parse_device("cuda:0")?,
    )?;
    assert!(model.dflash_enabled());
    Ok(())
}
```

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda --example hunyuanocr -- \
    --model-dir tencent/HunyuanOCR \
    --dflash-dir tencent/HunyuanOCR/dflash \
    --device cuda \
    --prompt "Detect and recognize text in the image, and output the text coordinates in a formatted manner." \
    document.jpg
```

### Prompts and Joint Requests

`PageParser` selects the loaded version's official document prompt when `HunyuanOcrParseOptions::prompt` is empty. Version 1.5 uses the official Chinese task prompts and an empty system turn; region OCR requests plain text. Explicit `generate` calls use the supplied instructions. See the [HunyuanOCR guide](vl-models.md#hunyuanocr) for prompts and defaults.

`HunyuanOcr::generate_joint` generates one response from several images with version 1.5. The batch API answers each image separately; see the [joint-generation guide](vl-models.md#hunyuanocr).

Prompts from the upstream HunyuanOCR README:

| Task | English | Chinese |
|------|---------|---------|
| **Spotting** | Detect and recognize text in the image, and output the text coordinates in a formatted manner. | 检测并识别图片中的文字，将文本坐标格式化输出。 |
| **Parsing** | • Identify the formula in the image and represent it using LaTeX format.<br><br>• Parse the table in the image into HTML.<br><br>• Parse the chart in the image; use Mermaid format for flowcharts and Markdown for other charts.<br><br>• Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using LaTeX format, and the parsing should be organized according to the reading order. | • 识别图片中的公式，用 LaTeX 格式表示。<br><br>• 把图中的表格解析为 HTML。<br><br>• 解析图中的图表，对于流程图使用 Mermaid 格式表示，其他图表使用 Markdown 格式表示。<br><br>• 提取文档图片中正文的所有信息用 markdown 格式表示，其中页眉、页脚部分忽略，表格用 html 格式表达，文档中公式用 latex 格式表示，按照阅读顺序组织进行解析。 |
| **Information Extraction** | • Output the value of Key.<br><br>• Extract the content of the fields: ['key1','key2', ...] from the image and return it in JSON format.<br><br>• Extract the subtitles from the image. | • 输出 Key 的值。<br><br>• 提取图片中的: ['key1','key2', ...] 的字段内容，并按照 JSON 格式返回。<br><br>• 提取图片中的字幕。 |
| **Translation** | First extract the text, then translate the text content into English. If it is a document, ignore the header and footer. Formulas should be represented in LaTeX format, and tables should be represented in HTML format. | 先提取文字，再将文字内容翻译为英文。若是文档，则其中页眉、页脚忽略。公式用latex格式表示，表格用html格式表示。 |

## GLM-OCR

[GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) is an OCR expert VLM in the `oar-ocr-vl` crate. It uses prompt-driven image-to-text generation and can be used directly or as a `DocParser` backend.

Generation defaults to the SDK's repetition penalty of 1.1 over prompt and generated tokens. `GlmOcr::with_repetition_penalty` sets the penalty; see the [GLM-OCR guide](vl-models.md#glm-ocr) for generation and region-processing defaults.

### Downloading the Model

```bash
git lfs install
git clone https://huggingface.co/zai-org/GLM-OCR

# Or using hf
hf download zai-org/GLM-OCR --local-dir GLM-OCR
```

### Basic Usage

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::GlmOcr;
use oar_ocr_vl::utils::parse_device;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image("document.jpg")?;
    let device = parse_device("cpu")?; // or "cuda", "cuda:0", "metal"

    let model = GlmOcr::from_dir("zai-org/GLM-OCR", device)?;
    let prompt = "Text Recognition:";
    let text = model
        .generate(&[image], &[prompt], 1024)?
        .into_iter()
        .next()
        .expect("one result")?;
    println!("{text}");

    Ok(())
}
```

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda --example glmocr -- \
    --model-dir zai-org/GLM-OCR \
    --device cuda \
    --prompt "Text Recognition:" \
    document.jpg
```

## MinerU2.5 and MinerU2.5-Pro

[MinerU2.5](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B) and [MinerU2.5-Pro](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) are document parsing VLMs supported by the same `MinerU` loader. For full-page documents, use their model-native two-step pipeline rather than forcing them through `DocParser`.

### Downloading the Model

```bash
git lfs install
git clone https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B
git clone https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B

# Or using hf
hf download opendatalab/MinerU2.5-2509-1.2B --local-dir MinerU2.5-2509-1.2B
hf download opendatalab/MinerU2.5-Pro-2605-1.2B --local-dir MinerU2.5-Pro-2605-1.2B
```

### Basic Usage

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{MinerU, MinerUParseOptions, PageParser};
use oar_ocr_vl::utils::parse_device;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image("document.jpg")?;
    let device = parse_device("cpu")?; // or "cuda", "cuda:0", "metal"

    // MinerU2.5-Pro-2605-1.2B is loaded through the same API.
    let model = MinerU::from_dir("opendatalab/MinerU2.5-2509-1.2B", device)?;
    let document = model.parse_page(&image, &MinerUParseOptions::default())?;
    println!("{:#?}", document.blocks);

    Ok(())
}
```

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda --example mineru -- \
    --model-dir opendatalab/MinerU2.5-2509-1.2B \
    --device cuda \
    document.jpg

cargo run -p oar-ocr-vl --features cuda --example mineru -- \
    --model-dir opendatalab/MinerU2.5-Pro-2605-1.2B \
    --device cuda \
    document.jpg
```

## MinerU-Diffusion-V1

[MinerU-Diffusion-V1](https://huggingface.co/opendatalab/MinerU-Diffusion-V1-0320-2.5B) replaces autoregressive text generation with block-diffusion decoding. The `mineru_diffusion` example defaults to MinerU-style two-step structured extraction and also provides `--single-pass` for flat full-page text recognition.

### Downloading the Model

```bash
git lfs install
git clone https://huggingface.co/opendatalab/MinerU-Diffusion-V1-0320-2.5B

# Or using hf
hf download opendatalab/MinerU-Diffusion-V1-0320-2.5B \
    --local-dir MinerU-Diffusion-V1-0320-2.5B
```

### Basic Usage

```rust,no_run
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::mineru_diffusion::DEFAULT_PROMPT;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{DiffusionGenerationConfig, MinerUDiffusion};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = load_image("document.jpg")?;
    let model = MinerUDiffusion::from_dir(
        "opendatalab/MinerU-Diffusion-V1-0320-2.5B",
        parse_device("cuda:0")?,
    )?;
    let text = model.generate_one(
        &image,
        DEFAULT_PROMPT,
        &DiffusionGenerationConfig::default(),
    )?;
    println!("{text}");
    Ok(())
}
```

### Running the Example

```bash
cargo run -p oar-ocr-vl --features cuda \
    --example mineru_diffusion -- \
    --model-dir opendatalab/MinerU-Diffusion-V1-0320-2.5B \
    --device cuda:0 \
    document.jpg
```

## DocParser

`DocParser` combines any `LayoutSource` with a `RecognitionBackend` for layout-first document parsing. `PpDocLayout` (PP-DocLayoutV2/V3) and `PpDocLayoutV4` supply native Candle layout detection, and `LayoutPageParser` exposes the composition through `PageParser`. Backend reading-order predictions can reorder detected regions before crop recognition; OXR uses this path by default.

Settings resolve from the backend's `DocParserProfile`, then an explicitly supplied `DocParserConfig`, then `DocParserOptions`. Per-call options override parser options. Custom backends use the default profile; use `with_options` for individual overrides.

Profiles select token budgets, crop merging, label actions, error handling and Markdown styles. `LayoutPostprocessOptions` controls NMS, containment and mask geometry. A `PagePreprocessor` transforms each page once before layout; region boxes refer to that prepared canvas.

Use `parser.render_markdown(&result)` for the selected profile's formatting. See the [crate guide](vl-models.md#docparser) for backend profiles and Markdown assembly, and the [runnable DocParser example](../oar-ocr-vl/examples/doc_parser.rs) for CLI usage.

### Basic Usage

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::utils::parse_device;
use oar_ocr_vl::{DocParser, GlmOcr, PaddleOcrVl, PpDocLayoutV4};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = parse_device("cpu")?;
    let layout = PpDocLayoutV4::from_dir("PaddlePaddle/PP-DocLayoutV4_safetensors", device.clone())?;
    let image = load_image("document.jpg")?;

    // Use the same recognition and layout models as the CLI default.
    let paddleocr_vl = PaddleOcrVl::from_dir("PaddlePaddle/PaddleOCR-VL-1.8", device.clone())?;
    let parser = DocParser::new(&paddleocr_vl);
    let result = parser.parse(&layout, image.clone())?;
    println!("{}", result.to_markdown());

    // Reuse the layout detector with GLM-OCR
    let glmocr = GlmOcr::from_dir("zai-org/GLM-OCR", device)?;
    let parser = DocParser::new(&glmocr);
    let result = parser.parse(&layout, image)?;
    println!("{}", result.to_markdown());

    Ok(())
}
```

### Running the Example

```bash
# Using PaddleOCR-VL-1.8
cargo run -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name paddleocr-vl-1.8 \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.8 \
    --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
    --device cuda \
    document.jpg

# Using PaddleOCR-VL-1.5
cargo run -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name paddleocr-vl-1.5 \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.5 \
    --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
    --device cuda \
    document.jpg

# Using PaddleOCR-VL-1.6
cargo run -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name paddleocr-vl-1.6 \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.6 \
    --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
    --device cuda \
    document.jpg

# Using PaddleOCR-VL-1.8 with PP-DocLayoutV4, rectifying crops with the
# predicted page deformation
cargo run -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name paddleocr-vl-1.8 \
    --model-dir PaddlePaddle/PaddleOCR-VL-1.8 \
    --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
    --use-layout-deform \
    --device cuda \
    document.jpg

# Using GLM-OCR with layout
cargo run -p oar-ocr-vl --features cuda --example doc_parser -- \
    --model-name glmocr \
    --model-dir zai-org/GLM-OCR \
    --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors \
    --device cuda \
    document.jpg

```

## Configuration Options

### OrtSessionConfig

Control ONNX Runtime session behavior:

```rust
use oar_ocr::core::config::{OrtSessionConfig, OrtExecutionProvider};

let config = OrtSessionConfig::new()
    .with_execution_providers(vec![OrtExecutionProvider::CPU])
    .with_intra_threads(4)
    .with_inter_threads(2);
```

Thread-count tuning is workload and CPU dependent. The OCR example exposes the relevant controls so Windows users can measure several values without changing code:

```powershell
cargo run --release --example ocr -- --intra-threads 8 <OPTIONS> <IMAGES>...
cargo run --release --example ocr -- --intra-threads 12 <OPTIONS> <IMAGES>...
cargo run --release --example ocr -- --intra-threads 16 <OPTIONS> <IMAGES>...
```

Pipelines with several ONNX models can share one process-wide worker pool instead of creating a pool for every session. Commit it before building any predictor:

```rust
use oar_ocr::core::OrtGlobalThreadPoolOptions;

OrtGlobalThreadPoolOptions::new()
    .with_intra_threads(12)
    .commit()?;

// Build OAROCR/OARStructure only after the global environment is committed.
```

The `ocr` and `structure` examples expose this as `--global-thread-pool`. Do not also set session-local thread counts when a global pool is active. Sharing mainly reduces worker creation and contention in multi-model pipelines; benchmark it for your workload rather than assuming it lowers single-request latency. See ONNX Runtime's [thread management guide](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) for the underlying process-wide pool behavior.

On Windows, examples built with `--features directml` also accept `--device directml`, `--device directml:N`, and the shorter `--device dml:N`. The selected DirectML provider keeps the accelerator-oriented batch defaults.

### ONNX Runtime logging

OAR creates one shared ONNX Runtime environment on first use and sets its log level to Error. Explicit session logging requests lower this threshold to the lowest requested severity. Applications using ort directly can call `oar_ocr::core::inference::initialize_ort_environment()?` to obtain the shared handle and pass it to `ort::session::Session::builder(&env)?`. In 0.11 the initializer returns this handle in place of the former boolean.

To supply your own logger, providers, or thread pool, build a single environment with ort 2.0.0-rc.15 and install it before resolving devices or creating OAR models. OAR keeps the handle and preserves the application's logging policy.

```rust
let env = ort::init().build()?;
env.set_log_level(ort::logging::LogLevel::Warning);
oar_ocr::core::inference::set_ort_environment(env.clone())?;
```

### Device-aware batching

The high-level OCR and Structure builders choose different defaults for CPU and accelerator execution. CPU operators already parallelize through ONNX Runtime's intra-op pool, so outer image batches default to `1` and text-recognition batches default to `4`, except PP-OCRv6 Tiny recognition uses `16` to better amortize its much smaller per-item workload. Explicitly configured accelerators retain the larger adapter defaults (`8` images for OCR detection, `4` pages for layout detection, and `64` text regions for recognition).

Explicit `.image_batch_size(...)` and `.region_batch_size(...)` values always take precedence. Model size and CPU topology still matter, so applications with fixed workloads should benchmark nearby values.

For a 4 GiB GPU, add `.gpu_memory_budget(4 * 1024 * 1024 * 1024)` to either OCR or Structure builder after selecting an accelerator. With whole GiB `g`, image batches use `clamp(2*g - 6, 1, 8)` and recognition uses `clamp(12*g - 28, 4, 64)`: 4 GiB gives 2/20, and 8 GiB or more gives 8/64. Explicit batch sizes still win. CUDA arenas are limited to half the budget per session, default to `SameAsRequested`, and release idle memory; existing smaller arena limits and explicit arena settings are retained. The budget is a tuning hint, not measured free VRAM or a device-wide memory cap: resident models, concurrent pipelines, and non-arena allocations can exceed it. DirectML gets the conservative batches but cannot use CUDA's arena controls.

### Task-Specific Configs

Each task has a configuration struct in `oar_ocr::predictors`. Pass it to the high-level builder or to the task's predictor builder. `TextDetectionConfig`, `TextRecognitionConfig` and `LayoutDetectionConfig` have `with_*` setters over their defaults:

```rust
use oar_ocr::oarocr::OAROCRBuilder;
use oar_ocr::predictors::TextDetectionConfig;

let det_config = TextDetectionConfig::default()
    .with_score_threshold(0.3)
    .with_box_threshold(0.6)
    .with_unclip_ratio(1.5)
    .with_max_candidates(1000);

let ocr = OAROCRBuilder::new(
    "pp-ocrv6_tiny_det.onnx",
    "pp-ocrv6_tiny_rec.onnx",
    "ppocrv6_tiny_dict.txt",
)
.text_detection_config(det_config)
.build()?;
```

Every task config has public fields and implements `Default`, so struct update syntax works as well: `TextDetectionConfig { box_threshold: 0.6, ..Default::default() }`.

## OpenThai Text

The OpenThai v2.1 preset reads printed Thai and English. It detects lines, corrects page orientation and skew, and orders lines by column and row. The primary and secondary recognizers share a dictionary. Use `without_secondary_recognizer()` to read with the primary recognizer alone.

```rust
use oar_ocr::{oarocr::OAROCRBuilder, utils::load_image};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reader = OAROCRBuilder::openthai_from_dir("checkpoints/OpenThai2.0-OCR-Text").build()?;
    for prediction in reader.predict_with_rows(&[load_image("thai-page.png")?])? {
        println!("{}", prediction.page.text_by_rows(&prediction.row_ids)?);
    }
    Ok(())
}
```

Use `predict` for ordinary `OAROCRResult` pages. Use `predict_with_rows` to get the row IDs needed to join neighboring cells with spaces and distinct rows with newlines. With automatic model downloads enabled, use `OAROCRBuilder::openthai()` to resolve the registered [model files](models.md#openthai-text).

`OAROCRBuilder::openthai_2_2_from_dir` loads a snapshot of OpenThai2.2-OCR-Text-20261127 and follows runtime 2.2.1. It keeps a lone Latin letter at line height, such as a timetable day code, writes a decimal point in an amount whose last comma has exactly two digits after it, and checks every ๕ in a kept line with `judge9.onnx`. That classifier reads the long-tailed ๙ of typewriters and old letterpress as ๙. The same steps are available on any builder as `text_postprocessing(TextPostprocessing::ThaiPrinted2_2)` and `thai_nine_classifier(model)`. The runtime's optional phone-photo dewarping is not included. On the command line, `oar ocr --preset openthai22` downloads the pinned snapshot from Hugging Face unless `--model-dir` is given.

## OCRia-nano-1

The OCRia-nano-1 preset reads pages in Latin, CJK, right-to-left and about 17 other scripts on CPU. It detects lines, turns sideways and upside-down pages, cuts boxes at column gutters, and routes each line to one of four recognizers. Lines come back in the detector's order, top to bottom in 8-pixel bands. Download the [model files](models.md#ocria-nano-1) first; their license restricts commercial use.

```rust
use oar_ocr::{oarocr::OAROCRBuilder, utils::load_image};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reader = OAROCRBuilder::ocria_nano_from_dir("checkpoints/OCRia-nano-1").build()?;
    let page = reader.predict(&[load_image("page.png")?])?.remove(0);
    println!("{}", page.concatenated_text("\n"));
    Ok(())
}
```

The preset is a set of ordinary builder options, so a stage can be turned off: `split_column_gutters(false)`, `read_faint_tokens(false)`, or `page_orientation(PageOrientation::Standard)` for pages known to be upright. Recognition runs 32 lines per batch, each batch padded to its widest line. A line's reading depends on that padded width, so another `region_batch_size` can change some readings. The models are built for CPU, and the Latin recognizer is int8. The preset also runs on CUDA, where 2% of the lines on 62 test pages read differently from CPU.

`OARStructureBuilder::ocria_nano_from_dir` runs the same OCR and then LayoutNet, which groups the recognized lines into headings, paragraphs, lists, captions, page headers and footers, and tables with header rows and spanning cells. The result is an ordinary `StructureResult`.

```rust
use oar_ocr::oarocr::OARStructureBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let structure = OARStructureBuilder::ocria_nano_from_dir("checkpoints/OCRia-nano-1").build()?;
    let page = structure.predict_path("page.png")?;
    println!("{}", page.to_markdown());
    Ok(())
}
```

LayoutNet does not read the OCR lines directly. As in LiteParse, which this model ships with, the lines are first projected onto the page grid: neighbours on a line are joined, lines are grouped into blocks and XY-cut regions, and each item records the alignment signals the model was trained with. LayoutNet measures the page in points, so a page image is taken to be a 150 dpi scan, as LiteParse takes images without resolution metadata. LiteParse also re-renders image inputs at 250 dpi before OCR; OAR reads the image as given, so the two can recognize different lines on the same page. On a page read sideways or upside down, OAR also turns the page image and its ruling lines upright for LayoutNet, where LiteParse leaves them as scanned; boxes are still reported in the image as given.

## OCRia-1

[OCRia-1](https://huggingface.co/llamaindex/OCRia-1) is the 4B vision-language model of the OCRia family: it reads a page image and writes Markdown with HTML tables, charts as data tables, LaTeX formulas and Mermaid diagrams. The explicit ID `llamaindex/OCRia-1` selects it through `AnyPageParser` and `oar parse --model llamaindex/OCRia-1`; a GPU is recommended.

```rust
use candle_core::Device;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{Ocria, OcriaParseOptions, PageParser};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Ocria::from_dir("llamaindex/OCRia-1", Device::new_cuda(0)?)?;
    let page = model.parse_page(&load_image("document.png")?, &OcriaParseOptions::default())?;
    println!("{}", page.markdown.unwrap_or_default());
    Ok(())
}
```

Pages above 4.1 megapixels are downscaled to that budget, and `OcriaParseOptions::with_max_pixels` changes it. The weights are under the OCRia-1 Model and Code License, which restricts commercial use. See the [crate guide](vl-models.md#ocria-1) for the protocol and the license terms.

## LightOnOCR-3

[LightOnOCR-3](https://huggingface.co/lightonai/LightOnOCR-3-4B) transcribes whole pages to Markdown, or with the `grounding` prompt labels every block with a box, describes images and extracts chart data as HTML tables. Select a checkpoint with its explicit ID, `lightonai/LightOnOCR-3-0.8B`, `lightonai/LightOnOCR-3-1B` or `lightonai/LightOnOCR-3-4B`, through `AnyPageParser` and `oar parse --model`, which transcribe; grounding is a parse option.

```rust
use candle_core::Device;
use oar_ocr_vl::lighton_ocr::{LightOnOcr3Mode, LightOnOcr3ParseOptions, LightOnOcr3Variant};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{LightOnOcr3, PageParser};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = LightOnOcr3::from_dir(
        "lightonai/LightOnOCR-3-4B",
        LightOnOcr3Variant::V4B,
        Device::new_cuda(0)?,
    )?;
    let options = LightOnOcr3ParseOptions::default().with_mode(LightOnOcr3Mode::Grounding);
    let page = model.parse_page(&load_image("page.png")?, &options)?;
    for block in &page.blocks {
        println!("{} {:?} {}", block.block_type, block.bbox, block.content.as_deref().unwrap_or(""));
    }
    Ok(())
}
```

Pages are scaled down to the variant's training size (2048 pixels on the longest edge, 1540 for the 1B) before generation, and block boxes are normalized to `[0, 1]`. See the [crate guide](vl-models.md#lightonocr-3) for the decoding and post-processing details.

## Infinity-Parser2-Flash

[Infinity-Parser2-Flash](https://huggingface.co/infly/Infinity-Parser2-Flash) parses whole pages into layout elements in reading order, each with a category, a box and its text (Markdown, HTML tables, LaTeX formulas), and renders them to Markdown without headers and footers. Select it with the explicit ID `infly/Infinity-Parser2-Flash` through `AnyPageParser` and `oar parse --model`; the official doc2md prompt, which writes Markdown directly, is a parse option.

```rust
use candle_core::Device;
use oar_ocr_vl::infinity_parser2::{InfinityParser2ParseOptions, InfinityParser2Task};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{InfinityParser2, PageParser};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = InfinityParser2::from_dir("infly/Infinity-Parser2-Flash", Device::new_cuda(0)?)?;
    let page = model.parse_page(&load_image("page.png")?, &InfinityParser2ParseOptions::default())?;
    for block in &page.blocks {
        println!("{} {:?} {}", block.block_type, block.bbox, block.content.as_deref().unwrap_or(""));
    }
    let options = InfinityParser2ParseOptions::default().with_task(InfinityParser2Task::Doc2Md);
    println!("{}", model.parse_page(&load_image("page.png")?, &options)?.markdown.unwrap_or_default());
    Ok(())
}
```

Pages keep about their own size (32-pixel multiples, at most 16.7 megapixels), and block boxes are normalized to `[0, 1]`. See the [crate guide](vl-models.md#infinity-parser2-flash) for the decoding and post-processing details.

## Typhoon OCR V2

[Typhoon OCR V2](https://huggingface.co/typhoon-ai/typhoon-ocr2-2b) parses Thai and English pages into layout elements in reading order, each with a category, a box and its text, and renders them to Markdown without headers and footers. Select `typhoon-ai/typhoon-ocr2-0.8b` or `typhoon-ai/typhoon-ocr2-2b` with its explicit ID through `AnyPageParser` and `oar parse --model`. The 2B model also extracts key information as JSON and answers questions about a page.

```rust
use candle_core::Device;
use oar_ocr_vl::typhoon_ocr::{TyphoonOcr2ParseOptions, TyphoonOcr2Task};
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{PageParser, TyphoonOcr2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = TyphoonOcr2::from_dir("typhoon-ai/typhoon-ocr2-2b", Device::new_cuda(0)?)?;
    let image = load_image("receipt.png")?;
    let page = model.parse_page(&image, &TyphoonOcr2ParseOptions::default())?;
    for block in &page.blocks {
        println!("{} {:?} {}", block.block_type, block.bbox, block.content.as_deref().unwrap_or(""));
    }
    let options = TyphoonOcr2ParseOptions::default().with_task(TyphoonOcr2Task::ExtractAll);
    println!("{}", model.parse_page(&image, &options)?.markdown.unwrap_or_default());
    Ok(())
}
```

Pages whose long side is under 1,600 pixels are enlarged to it first, as the model card requires, and pages are read at up to 16.7 megapixels; block boxes are normalized to `[0, 1]`. The weights are Apache-2.0 and also subject to the [OpenTyphoon Terms and Conditions](https://opentyphoon.ai/tac). See the [crate guide](vl-models.md#typhoon-ocr-v2) for the decoding and post-processing details.

## Granite Docling v2 and DocLang export

Select the explicit repository ID `ibm-granite/granite-docling-v2-2b` for native DocLang page parsing. The CLI downloads from ModelScope by default. Use `--source huggingface` to select the Hugging Face mirror or `--model-dir` to load a local checkpoint.

```bash
oar parse --model ibm-granite/granite-docling-v2-2b --format doclang document.pdf
oar structure --format doclang -o pages document.pdf
oar indra --format doclang page.png
```

In Rust, use `PageDocument::to_doclang()`, `DocumentOutput::to_doclang()`, `StructureResult::to_doclang()`, or `IndraPage::to_doclang()`. See the [DocLang export format](page-format.md#doclang-export).

## Chandra OCR 2

[Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2) writes whole pages as HTML layout blocks, each with a label and a box, holding paragraphs, tables, math, forms, image descriptions and chart data, and renders them to Markdown without page headers and footers. Select it with the explicit ID `datalab-to/chandra-ocr-2` through `AnyPageParser` and `oar parse --model`.

Its weights are under a modified OpenRAIL-M license: free for research, personal use, and organizations under $2M in revenue or funding, not for competitors of Datalab, and its use restrictions, share-alike and attribution terms also cover the output. The license file is downloaded with the weights; broader licenses are offered at https://www.datalab.to/pricing.

```rust
use candle_core::Device;
use oar_ocr_vl::chandra_ocr::ChandraOcr2ParseOptions;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{ChandraOcr2, PageParser};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = ChandraOcr2::from_dir("datalab-to/chandra-ocr-2", Device::new_cuda(0)?)?;
    let page = model.parse_page(&load_image("page.png")?, &ChandraOcr2ParseOptions::default())?;
    for block in &page.blocks {
        println!("{} {:?}", block.block_type, block.bbox);
    }
    println!("{}", page.markdown.unwrap_or_default());
    Ok(())
}
```

Pages whose short side is under 1,536 pixels are enlarged to it first, as the package does for image files, and every page is fitted to at most 3072×2048 pixels; block boxes are normalized to `[0, 1]`. See the [crate guide](vl-models.md#chandra-ocr-2) for the decoding and post-processing details.

## DT-OCR-1.0

[DT-OCR-1.0](https://huggingface.co/inclusionAI/DT-OCR-1.0) reads individual text, table and formula crops. Pair the same recognizer with PP-DocLayoutV4 to parse pages in reading order.

```rust
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{DtOcr, DtOcrGenerationOptions, DtOcrParseOptions, DtOcrTask, LayoutPageParser, PageParser, PpDocLayoutV4, auto_device};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = auto_device();
    let generation = DtOcrGenerationOptions::default().with_retry(true);
    let options = DtOcrParseOptions::default().with_generation(generation).with_page_rules(true);
    let model = DtOcr::from_dir("inclusionAI/DT-OCR-1.0", device.clone())?.with_options(options);
    let crop = load_image("table.png")?;
    println!("{}", model.generate(&crop, DtOcrTask::Table, &generation)?);
    println!("{}", model.recognize_element(&crop, DtOcrTask::Table)?);

    let layout = PpDocLayoutV4::from_dir("PaddlePaddle/PP-DocLayoutV4_safetensors", device)?;
    let parser = LayoutPageParser::new(layout, model);
    let page = parser.parse_page(&load_image("page.jpg")?, &Default::default())?;
    println!("{}", page.markdown.unwrap_or_default());
    Ok(())
}
```

The first two calls run recognition separately to show raw OTSL and rendered Markdown. Choose one for normal use. With `AnyPageParserModel::DtOcr`, set `with_dt_ocr_options` on local or pretrained loading options. The page Markdown uses the model's assembly rules and `page.blocks` retains the individual regions.

```bash
cargo run --release -p oar-ocr-vl --features cuda --example dt_ocr -- --task formula --raw formula.png
cargo run --release -p oar-ocr-vl --features cuda --example dt_ocr -- --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors page.jpg
cargo run --release -p oar-ocr-vl --features cuda --example doc_parser -- --model-name dt-ocr --model-dir inclusionAI/DT-OCR-1.0 --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors page.jpg
```

## VenusOCR 2.0

[VenusOCR 2.0](https://huggingface.co/flow3rdown/VenusOCR) is a 1B region recognizer for text, LaTeX formulas and OTSL tables. The explicit ID `flow3rdown/VenusOCR` selects it through `AnyPageParser` and `oar parse --model flow3rdown/VenusOCR`, which pair it with PP-DocLayoutV4 by default: text, formula and table regions are recognized, tables are converted to HTML, and charts and seals stay images.

```rust
use candle_core::Device;
use oar_ocr_vl::utils::image::load_image;
use oar_ocr_vl::{VenusOcr, VenusOcrTask};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `from_dir_with_ptp2` also loads the `ptp2/` draft for lossless speculative decoding.
    let model = VenusOcr::from_dir_with_ptp2("flow3rdown/VenusOCR", Device::new_cuda(0)?)?;
    let latex = model
        .generate(&[load_image("formula.png")?], &[VenusOcrTask::Formula], 2048)?
        .remove(0)?;
    println!("{latex}");
    Ok(())
}
```

`AnyPageParser` loads the model without the draft, and auto-download fetches only the files it reads. See the [crate guide](vl-models.md#venusocr-20) for the decoding details.

## OpenThai Markdown and Nemotron Parse

Run single-pass document parsing with the checkpoint's repository ID. Each result contains the generated token stream, ordered blocks with content-normalized boxes, rendered Markdown and table conversion diagnostics. Native tables render as HTML so merged cells retain their row and column spans.

```bash
oar parse --model iapp/OpenThai2.2-OCR-Markdown-20261127 page.png
oar parse --model iapp/OpenThai2.0-OCR-Markdown --model-dir checkpoints/openthai page.png
oar parse --model nvidia/Nemotron-3.5-Parse --model-dir checkpoints/nemotron page.png
```

Use `--source huggingface` with a model ID to resolve a snapshot. The checkpoints use f32 on every device, including CUDA, and produce layout and content in a single decoding pass.

OpenThai2.2-OCR-Markdown-20261127 has new weights; its prompt, tokenizer and image processing match 2.0. Its ID also applies the Markdown conventions of the OpenThai 2.2 package, which library callers select with `NemotronParse::with_output(NemotronParseOutput::OpenThai)`. A blank page returns empty without running the model. Page headers and footers stay out of the Markdown but remain blocks, and a Formula block becomes one `$$...$$` display formula. Sara am is written as one character, and `rowspan="1"` and `colspan="1"` are dropped. The package's optional turning and dewarping of phone photos are not included.

Nemotron-3.5-Parse can load its DFlash2 draft from the `dflash2/` subdirectory for speculative decoding. The target verifies every proposal, so the output matches ordinary greedy decoding:

```rust,no_run
use oar_ocr_vl::nemotron_parse::NemotronParse;
use oar_ocr_vl::utils::parse_device;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = NemotronParse::from_dir_with_dflash(
        "nvidia/Nemotron-3.5-Parse",
        parse_device("cuda:0")?,
    )?;
    assert!(model.dflash_enabled());
    Ok(())
}
```

`NemotronParse::from_dirs(model_dir, dflash_dir, device)` takes the draft from another directory. Snapshots resolved with `--source huggingface` contain only the files ordinary decoding needs, so download `dflash2/` separately to use the draft.
