# Cargo Features

The root `oar-ocr` crate exposes optional Cargo features for ONNX Runtime execution providers, CPU SIMD kernels, model auto-downloads (forwarded to `oar-ocr-core`), and the optional Indra OCR pipeline.

The Cargo feature named `default` is not an additional capability. It is a feature set that enables `download-binaries` and `simd`.

## At a Glance

| Feature | Enabled by default | Category | Purpose |
|---|:---:|---|---|
| `simd` | Yes | CPU optimization | Accelerates CHW image normalization, CTC argmax decoding and DB thresholding |
| `cuda` | No | Execution provider | Enables the ONNX Runtime CUDA provider for NVIDIA GPUs |
| `tensorrt` | No | Execution provider | Enables the ONNX Runtime TensorRT provider |
| `directml` | No | Execution provider | Enables the DirectML provider on Windows |
| `coreml` | No | Execution provider | Enables the Core ML provider on macOS and iOS |
| `webgpu` | No | Execution provider | Enables the WebGPU provider on supported ONNX Runtime targets |
| `openvino` | No | Execution provider | Enables the Intel OpenVINO provider |
| `ort-api-22` | No | Runtime configuration | Enables ONNX Runtime API 22 and sets the default device policy to `PreferCPU` |
| `download-binaries` | Yes | Build setup | Downloads a compatible ONNX Runtime distribution during the build |
| `auto-download` | No | Model management | Downloads registered OCR model files and checkpoint snapshots when first used |
| `indra` | No | Optional pipeline | Enables `oar_ocr::indra` (Datalab Indra OCR ONNX page reader and `.npz` n-gram language models) |

## Default Configuration

The standard dependency declaration enables `download-binaries` and `simd`:

```bash
cargo add oar-ocr
```

This configuration uses the CPU execution provider unless an accelerator is enabled and selected through `OrtSessionConfig`. It also downloads the ONNX Runtime binaries required for linking and enables the optimized CPU preprocessing kernels.

Disable both defaults with:

```bash
cargo add oar-ocr --no-default-features
```

With default features disabled, CPU preprocessing uses scalar fallbacks. An ONNX Runtime installation must also be supplied before linking. See [`download-binaries`](#download-binaries) for the system-runtime setup.

## CPU Optimization

### `simd`

`simd` accelerates three CPU operations in `oar-ocr`.

- Per-pixel CHW image normalization
- Per-timestep CTC argmax decoding
- DB probability map thresholding. `threshold_row` converts each score above the threshold to 255 and all others to 0.

The implementation uses `wide` and `multiversion` to select an available instruction set at runtime. Supported targets can use AVX2, SSE4.2, or NEON without compiling with `target-cpu=native`. The SIMD and scalar paths are tested for identical output.

This feature improves CPU pre-processing and post-processing only. It does not change the ONNX Runtime execution provider.

To keep automatic ONNX Runtime setup while disabling SIMD:

```bash
cargo add oar-ocr --no-default-features --features download-binaries
```

## Execution Provider Features

The execution provider features make their corresponding ONNX Runtime providers available to the crate. Library session defaults remain CPU. Use automatic selection or configure providers explicitly, placing CPU last when a fallback is desired.

```rust
use oar_ocr::core::config::{OrtExecutionProvider, OrtSessionConfig};

let ort_config = OrtSessionConfig::new().with_execution_providers(vec![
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

Pass the configuration to `OAROCRBuilder::ort_session` or `OARStructureBuilder::ort_session`. Requesting a provider without its matching Cargo feature returns a configuration error.

Examples default to `--device auto`; library callers opt in with `OrtSessionConfig::auto()` or `oar_ocr_vl::auto_device()`. See [Automatic Device Selection](usage.md#automatic-device-selection) for provider priorities, fallback behavior, and dtype selection.

### `cuda`

Enables the NVIDIA CUDA execution provider. It is intended for supported Linux and Windows targets and requires a compatible NVIDIA driver, CUDA runtime, and cuDNN installation.

```bash
cargo add oar-ocr --features cuda
```

The CUDA provider supports device selection, a GPU memory limit, arena growth strategy, cuDNN convolution algorithm selection, and maximum-workspace control through `OrtExecutionProvider::CUDA`.

Every ONNX Runtime session keeps its own CUDA memory arena, and arenas do not return memory to the device on their own. `OrtSessionConfig::with_arena_shrinkage(true)` releases idle arena memory after each run, at a small per-run cost. `OARStructureBuilder` enables it by default on CUDA because its many resident models would otherwise reach about 19 GB on a multi-page PDF (about 9 GB with shrinkage). Pass `with_arena_shrinkage(false)` to opt out.

### `tensorrt`

Enables the NVIDIA TensorRT execution provider on supported Linux and Windows targets. The host must provide compatible TensorRT and CUDA runtimes.

TensorRT can fall back directly to CPU. For the usual TensorRT to CUDA to CPU provider chain, enable both accelerator features:

```bash
cargo add oar-ocr --features tensorrt,cuda
```

`OrtExecutionProvider::TensorRT` exposes workspace, FP16, timing-cache, engine-cache, and embedded-engine context options.

### `directml`

Enables the DirectML execution provider for Windows devices supported by DirectX 12. Select a device with the `device_id` field on `OrtExecutionProvider::DirectML`.

```bash
cargo add oar-ocr --features directml
```

### `coreml`

Enables the Core ML execution provider on macOS and iOS. Its configuration can prefer the Apple Neural Engine and can enable subgraph execution.

```bash
cargo add oar-ocr --features coreml
```

This feature controls the ONNX Runtime Core ML provider used by the classic pipeline. The `metal` feature in `oar-ocr-vl` is separate.

`OrtExecutionProvider::CoreML` retains its original `ane_only` and `subgraphs` fields. `OrtSessionConfig::with_coreml_config` adds compute-unit selection, MLProgram versus legacy NeuralNetwork format, static-input filtering, specialization strategy, low-precision GPU accumulation, profiling, and a compiled-model cache path without changing that provider variant's shape. The OCR example accepts `coreml[:gpu|ane|cpu]`, `coreml-nn[:...]`, and `coreml-static[:...]`.

`static_input_shapes` only controls which graphs Core ML will claim. It does not turn a dynamic ONNX model into a fixed-shape model: the ONNX input itself must contain concrete dimensions, and preprocessing must produce that exact shape. Static Core ML is most useful for larger models processing repeated, fixed-size pages; compilation and provider handoff can outweigh the benefit for small mobile models or one-off requests.

### `webgpu`

Enables the ONNX Runtime WebGPU execution provider. Target and binary support depends on the ONNX Runtime distribution used for the build.

```bash
cargo add oar-ocr --features webgpu
```

Select it with `OrtExecutionProvider::WebGPU`.

### `openvino`

Enables the Intel OpenVINO execution provider on supported Linux and Windows targets. `OrtExecutionProvider::OpenVINO` accepts a device type and an optional thread count.

```bash
cargo add oar-ocr --features openvino
```

## Runtime Configuration

### `ort-api-22`

Enable `ort-api-22` when another dependency enables `ort/api-22` or a newer API feature on the same version of `ort`. Cargo unifies those dependency features without enabling `oar-ocr/ort-api-22` automatically. With API 22 or later, `ort` defaults to `MaxEfficiency`, which can select Core ML on Apple Silicon even when you request CPU inference.

```bash
cargo add oar-ocr --features ort-api-22
```

This feature forwards to `ort/api-22` and sets `AutoDevicePolicy::PreferCPU` on session builders created by `oar-ocr`. Explicitly registered execution providers still take precedence. The runtime must support at least ONNX Runtime 1.22, or the highest API version enabled in your dependency graph.

## Runtime and Model Downloads

### `download-binaries`

`download-binaries` asks the pinned `ort` dependency to fetch a compatible ONNX Runtime distribution during the build. It is enabled by default and uses the platform certificate store for TLS.

This feature supplies the inference runtime. It does not download OCR model files.

For offline, enterprise, or custom ONNX Runtime builds, disable the default features and point `ORT_LIB_LOCATION` at the directory containing the ONNX Runtime libraries:

```bash
ORT_LIB_LOCATION=/opt/onnxruntime/lib \
    cargo build --no-default-features --features simd
```

If an execution provider feature is enabled, the supplied ONNX Runtime build must contain that provider and its runtime dependencies. Prebuilt availability also varies by target and provider combination.

### `auto-download`

`auto-download` fetches registered OCR model files from [`greatv/oar-ocr` on ModelScope](https://www.modelscope.cn/models/greatv/oar-ocr) when a builder receives a missing bare model name. Files are cached under `$OAR_HOME`, which defaults to `~/.oar`, and are verified against the bundled size and SHA-256 registry.

```bash
cargo add oar-ocr --features auto-download
```

Existing files and explicit paths remain under caller control. In-memory ONNX sources also bypass the download resolver. See the [model guide](models.md#auto-download) for the complete path-resolution and cache rules.

`auto-download` supplies model files at runtime. It does not install ONNX Runtime or any accelerator dependencies.

## `oar-ocr-vl` features

`oar-ocr-vl` runs all its models on Candle, including PP-DocLayoutV2/V3/V4. It has no ONNX Runtime dependency. All model implementations are available in the default CPU build. The following optional features are off by default.

| Feature | Purpose |
|---|---|
| `cuda` | Candle CUDA backend |
| `metal` | Candle Metal backend on macOS |
| `auto-download` | Download and cache checkpoint snapshots for `AnyPageParser::from_pretrained` |
| `mkl` | Use Intel MKL for Candle CPU tensor operations on x86-64 |
| `accelerate` | Use Apple Accelerate for Candle CPU tensor operations on macOS |

To source layout from somewhere else, implement `oar_ocr_vl::LayoutSource` and pass it to `DocParser::parse`.

## Recommended Combinations

| Use case | Features |
|---|---|
| Standard CPU inference | Defaults only |
| CPU inference with automatic model downloads | `auto-download` |
| NVIDIA CUDA | `cuda` |
| NVIDIA CUDA with automatic model downloads | `cuda,auto-download` |
| NVIDIA TensorRT with CUDA and CPU fallbacks | `tensorrt,cuda` |
| Windows DirectML | `directml` |
| Apple Core ML | `coreml` |
| Intel OpenVINO | `openvino` |
| WebGPU on a supported target | `webgpu` |

Features listed in this table are added to the two default features unless `--no-default-features` is supplied.

## Selection Rules and Common Pitfalls

- Cargo features are additive. Another dependency in the graph can re-enable a feature that was disabled locally.
- CPU execution is always available and does not have a dedicated feature.
- Execution provider order matters. ONNX Runtime tries providers in the order supplied to `OrtSessionConfig`.
- Feature flags compile provider support but do not install GPU drivers, TensorRT, DirectML, Core ML, OpenVINO, or other system runtimes.
- Avoid `--all-features` for normal builds. Several providers are platform-specific and some provider combinations have no matching prebuilt ONNX Runtime distribution.
- See [`oar-ocr-vl` features](#oar-ocr-vl-features) for the Candle backends and checkpoint downloads.

Inspect the resolved feature graph with:

```bash
cargo tree -e features -i oar-ocr
```
