# oar-ocr-core

ONNX Runtime predictors for text, layout, tables, formulas, and document preprocessing. Use a predictor on its own or assemble a pipeline with the higher-level [oar-ocr crate](https://crates.io/crates/oar-ocr).

Three layers connect the predictor API to inference. **Tasks** define the inputs and results, **adapters** preprocess images and decode outputs, and **models** run tensors through ONNX Runtime sessions.

## Installation and Features

```bash
cargo add oar-ocr-core
```

| Feature | Effect |
|---|---|
| `simd` (default) | Accelerate CPU image normalization and CTC argmax decoding. |
| `download-binaries` (default) | Fetch ONNX Runtime binaries at build time. |
| `auto-download` | Fetch registered model files from ModelScope at runtime. |
| `cuda`, `tensorrt` | Enable the NVIDIA CUDA or TensorRT execution provider. |
| `directml`, `coreml` | Enable DirectML on Windows or Core ML on Apple platforms. |
| `webgpu`, `openvino` | Enable WebGPU on supported targets or Intel OpenVINO. |

The higher-level crate forwards these features. See the [Cargo feature guide](https://github.com/GreatV/oar-ocr/blob/main/docs/features.md) for provider requirements and feature combinations.

## Quick Start

### Detect text on a page

Use the PP-OCRv6 Tiny detector with its DB post-processing thresholds.

```rust
use oar_ocr_core::{predictors::TextDetectionPredictor, utils::load_image};

let detector = TextDetectionPredictor::builder()
    .score_threshold(0.2)
    .box_threshold(0.4)
    .unclip_ratio(1.4)
    .max_candidates(3000)
    .build("pp-ocrv6_tiny_det.onnx")?;
let pages = detector.predict(vec![load_image("page.png")?])?;
for region in &pages.detections[0] {
    println!("{:?} ({:.2})", region.bbox, region.score);
}
```

### Recognize a cropped line

```rust
use oar_ocr_core::{predictors::TextRecognitionPredictor, utils::load_image};

let reader = TextRecognitionPredictor::builder()
    .dict_path("ppocrv6_tiny_dict.txt")
    .build("pp-ocrv6_tiny_rec.onnx")?;
let lines = reader.predict(vec![load_image("line.png")?])?;
for (text, score) in lines.texts.iter().zip(&lines.scores) {
    println!("{text} ({score:.2})");
}
```

### Detect layout in reading order

```rust
use oar_ocr_core::{domain::LayoutDetectionConfig, predictors::LayoutDetectionPredictor, utils::load_image};

let layout = LayoutDetectionPredictor::builder()
    .model_name("PP-DocLayoutV4")
    .with_config(LayoutDetectionConfig::with_pp_doclayoutv4_defaults())
    .build("pp-doclayoutv4.onnx")?;
let pages = layout.predict(vec![load_image("page.png")?])?;
for block in &pages.elements[0] {
    println!("{} ({:.2})", block.element_type, block.score);
}
```

## Available Predictors

| Predictor | Output |
|---|---|
| `TextDetectionPredictor` | Text polygons and scores |
| `TextRecognitionPredictor` | Transcribed lines and confidence |
| `TextLineOrientationPredictor` | Line orientation |
| `LayoutDetectionPredictor` | Semantic regions such as titles, tables, and figures |
| `TableClassificationPredictor` | Wired or wireless table class |
| `TableStructureRecognitionPredictor` | HTML structure tokens and cell boxes |
| `TableCellDetectionPredictor` | Individual table cells |
| `FormulaRecognitionPredictor` | LaTeX formulas |
| `DocumentOrientationPredictor` | Page rotation |
| `DocumentRectificationPredictor` | Perspective- or curvature-corrected image |
| `SealTextDetectionPredictor` | Text regions on curved stamps |
