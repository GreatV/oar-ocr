# Environment Variables

These variables configure model storage, CPU parallelism, logging and build tools.

## `OAR_HOME`

Directory where the `auto-download` feature caches model files (default `~/.oar`). Bare model file names passed to the builders are downloaded here and verified against their expected SHA-256. VL repository snapshots use the same cache root. See [models.md](models.md#auto-download) for classic model paths and the [VL README](../oar-ocr-vl/README.md) for checkpoint downloads.

```bash
OAR_HOME=/data/oar-models cargo run --release --example ocr -- doc.jpg
```

## `ORT_LIB_LOCATION`

At build time, `ort-sys` uses this directory to locate a preinstalled ONNX Runtime. For a build without automatic binary downloads, use `ORT_LIB_LOCATION=/opt/onnxruntime/lib cargo build --no-default-features --features simd`. See [ONNX Runtime setup](features.md#download-binaries) for details.

## `RAYON_NUM_THREADS`

Set a positive integer before starting the process to size the default Rayon thread pool. The `oar` CLI honors an existing value and otherwise uses up to eight available CPU threads. For example, `RAYON_NUM_THREADS=4 oar parse --device cpu page.png` limits the Rayon pool to four threads. ONNX Runtime intra-op threads have a separate setting in `OrtSessionConfig`.

## VL runtime options

Use `RuntimeConfig`, `AnyPageParserLoadOptions` or `AnyPageParserPretrainedOptions` to configure the compute dtype (`with_dtype`), decoder weight storage (`with_quantization`) and decoder KV cache storage (`with_kv_cache_quantization`). The corresponding `oar parse` flags are `--dtype`, `--quantization` and `--kv-cache-quantization`. Weight and cache quantization default to `none`. Supported decoders can use Q8 or Q4 weights. Q8 KV storage supports single-sequence CUDA or Metal decoding with F16 or BF16 activations and head dimensions of 64 or 128. On supported CUDA decoders, selecting Q8 KV disables dense decoder graphs. Padded batches use dense KV storage.

Both page parser loaders accept these model-specific options.

- `with_glm_options` accepts `GlmOcrLoadOptions::default().with_mtp(false)` to disable GLM-OCR's default CUDA MTP head.
- `with_jina_options` accepts `JinaOcrLoadOptions::default().with_mtp(true)` to enable FastMTP for jina-ocr-v1.
- `with_granite_docling_options` accepts `GraniteDoclingLoadOptions`. Its MTP heads and CUDA graphs are enabled by default where available. Use `with_mtp(false)` or `with_cuda_graphs(false)` to disable them independently.
- `with_openocrv2_options` selects the CTC or autoregressive line checkpoint through `OpenOcrV2LoadOptions::with_recognizer`. OpenOCRv2 uses unquantized F32.

See the [VL README](../oar-ocr-vl/README.md) for the supported models and backends.

## CUDA Build Overrides

With the `cuda` feature enabled, `oar-ocr-vl` compiles its custom kernels, including OvisOCR2 Gated DeltaNet, to PTX. `CUDA_COMPUTE_CAP` overrides automatic GPU detection and accepts values such as `89`, `8.9`, `sm_89`, or `compute_89`. Compute capability 8.0 or newer is required. `NVCC` overrides the CUDA compiler executable.

```bash
CUDA_COMPUTE_CAP=89 NVCC=/usr/local/cuda/bin/nvcc \
    cargo build -p oar-ocr-vl --features cuda
```

## `CUDA_LAUNCH_BLOCKING`

PP-FormulaNet can produce incorrect tokens when its CUDA inference runs interleave with other models. The classic pipeline warns when PP-FormulaNet requests CUDA or TensorRT and `CUDA_LAUNCH_BLOCKING` is unset or differs from `1`. The library leaves the process environment and your provider choices unchanged. The deprecated `ensure_cuda_launch_blocking()` now only checks the setting and logs a diagnostic.

To keep other models on the GPU, import `OrtSessionConfig` and `OrtExecutionProvider` from `oar_ocr::core::config` and configure just the formula session on `OARStructureBuilder` with `.formula_ort_session(OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU]))`.

If formula inference must use CUDA, you can try launching a separate formula process with `CUDA_LAUNCH_BLOCKING=1` set before startup. This debugging workaround makes CUDA launches synchronous throughout that process and may reduce throughput. Setting it after device probing or CUDA initialization may be too late.

## `RUST_LOG`

Standard [`tracing_subscriber::EnvFilter`](https://docs.rs/tracing-subscriber) filter used by the examples, e.g. `RUST_LOG=oar_ocr_vl=debug`.
