# oar-ocr-core

Shared pure-Rust foundation crate for [oar-ocr](https://crates.io/crates/oar-ocr) and [oar-ocr-vl](https://crates.io/crates/oar-ocr-vl). It carries zero ONNX Runtime and zero Candle dependencies, providing common error types, document structure and DocLang models, geometric primitives, image loading utilities, and optional model/snapshot downloads.

For ONNX Runtime predictors (`TextDetectionPredictor`, `TextRecognitionPredictor`, `LayoutDetectionPredictor`, `OAROCRBuilder`, `OARStructureBuilder`) depend on `oar-ocr`; for Candle vision-language parsers depend on `oar-ocr-vl`.

## Installation and Features

```bash
cargo add oar-ocr-core
```

| Feature | Effect |
|---|---|
| `auto-download` | Fetch registered model files from ModelScope and immutable repository snapshots from ModelScope or Hugging Face into `$OAR_HOME` (default `~/.oar`). |

## Modules

- `core::errors`: shared `OCRError`, `OcrResult`, `OpaqueError`, and `ProcessingStage`.
- `core::config`: shared `ConfigError`.
- `core::download` (`auto-download`): SHA-256-verified single-file registry (`resolve_path`, `fetch`, `REGISTRY`) and immutable repo snapshots (`DownloadSource`, `download_snapshot`, `download_snapshot_from`).
- `domain`: `TextRegion`, `LayoutElementType`, `TableType`, `FormulaResult`, `StructureResult`, and DocLang XML serialization (`domain::doclang`).
- `domain::ocr` provides `LineDetection`, `TextLineDetector` and `TextLineRecognizer` for composing page detectors and line readers across inference backends.
- `processors`: geometric primitives (`Point`, `BoundingBox`, `MinAreaRect`) and layout overlap helpers.
- `utils`: content-sniffing image loading (`load_image`, `load_image_from_memory`, `load_images`, `open_image_any_format`), resize-and-pad, and region masking.

## JPEG decoding

The loaders use the `image` crate's pure-Rust JPEG backend. The direct `zune-jpeg` dependency sets a minimum version of 0.5.17 for libjpeg-compatible inverse DCT and chroma upsampling. Cargo shares this decoder with `image`. No system JPEG library or OpenCV installation is required.

Run `cargo test -p oar-ocr-core --test jpeg` from the workspace to check the file and memory loaders against RGB bytes recorded with OpenCV.
