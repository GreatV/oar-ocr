# OAR command-line tool

Use `oar` to read text, analyze document structure, or parse images and PDFs with a vision-language model.

## Install

```bash
cargo install oar-ocr-cli
cargo install oar-ocr-cli --features cuda --force
```

For Candle CPU acceleration, install with `cargo install oar-ocr-cli --features mkl --force` on x86-64 or `cargo install oar-ocr-cli --features accelerate --force` on macOS.

The default build runs on CPU. With `--device auto`, the ONNX components of `ocr`, `structure` and `indra` try CUDA device 0 when built with `--features cuda`, then DirectML device 0 on Windows with `--features directml`, and fall back to CPU.

On Apple Silicon, `auto` uses CPU for ONNX components. To request CoreML explicitly, build with `--features coreml` or `--features metal` and pass `--device coreml` (`--device metal` is also accepted). For Candle models, including OpenOCRv2, build with `--features metal`. Then `oar parse --device auto` selects Metal when available, and `oar parse --device metal` requests it explicitly.

## Quick Start

```bash
oar ocr page.png
oar ocr --preset openthai22 thai-page.png
oar ocr --preset openocrv2 --recognizer ar --format json page.png
oar structure --preset ocria-nano scan.pdf --format json
oar structure report.pdf --pages 1-3,5 --dpi 144 -o pages
oar parse page.png
oar parse --model ibm-granite/granite-docling-v2-2b --format doclang report.pdf
oar indra report.pdf --device cpu --workers 4 --batch-size 16
```

## Commands and Presets

| Command | What it reads and returns |
|---|---|
| `ocr` | PP-OCRv6 Tiny by default. Choose `--size small` or `medium` for a larger detector and recognizer. |
| `structure` | PP-StructureV3 with PP-DocLayoutV4, PP-OCRv6 Tiny, and wired and wireless table models. |
| `parse` | PaddleOCR-VL-1.8 with PP-DocLayoutV4 by default. List the supported checkpoint IDs with `oar parse --list-models`. |
| `indra` | Multilingual OCR with reading order, tables, and optional math. Text joins lines in reading order. |
| `ocr --preset openocrv2` | Text lines with 14-point detection contours and rectified quadrilaterals. Choose `--recognizer ctc` (default) or `ar`. |
| `ocr --preset openthai` or `openthai22` | Thai and English in reading order. JSON adds confidence and original-image line and word boxes. |
| `ocr --preset ocria-nano` or `structure --preset ocria-nano` | Multiscript text lines. Structure adds LayoutNet headings, paragraphs, lists, and tables. |

For a custom OCR pair, pass `--det`, `--rec`, and `--dict` together to `ocr` or `structure`, using paths or registered names (e.g. `--det pp-ocrv5_mobile_det.onnx --rec pp-ocrv5_mobile_rec.onnx --dict ppocrv5_dict.txt`). This selects generic PaddleX v4/v5 thresholds, excludes `--size` and presets, and retains the structure command's layout and table models.

`--tile-detection` makes `ocr` (PP-OCRv6 sizes) and `structure` detect text on overlapping 960-pixel tiles of the resized page, one tile at a time, and decode the stitched probability map once. It lowers detector memory on large pages and is slower on CPU, so it is off by default. Both commands reject it with `--preset`, and `ocr` also rejects it with a custom `--det`/`--rec`/`--dict` pair, whose 960-pixel resize limit leaves nothing to tile.

## Key Flags and Output Formats

| Flag | Behavior |
|---|---|
| `--device` | Pass `auto`, `metal`, or `coreml` individually. CPU and CUDA entries can be combined in a comma-separated list such as `cuda:0,cuda:1`. Each entry runs one replica, preserving input order. Repeated entries load another copy on that device, including VL weights. |
| `--pages`, `--dpi` | Select 1-based PDF pages in document order (e.g. `1-3,5`), at 144 DPI by default. Duplicates collapse and out-of-range pages are errors. Selection applies to each PDF. |
| `--format` | OCR supports `text` (default) and `json`. Structure and parse support `markdown` (default), `json`, and `doclang`. Indra also accepts `text`. |
| `-o DIR`, `--output DIR` | Write one file per image or selected page. Existing files are protected. Without this option, results go to stdout and warn-level logs to stderr. Add `-v` for progress. |
| `--model`, `--model-dir`, `--source` | Select a VL repo ID, local checkpoint, or download source. ModelScope is the usual default. Use `--source huggingface` to select Hugging Face. |
| `parse --dtype` | Select `auto` (default), `f32`, `f16` or `bf16` for the parser and its layout detector. OpenOCRv2 requires unquantized F32. |
| `parse --quantization` | Select decoder weight storage on supported models with `none` (default), `q8` or `q4`. |
| `parse --kv-cache-quantization` | Select `none` (default) or `q8` for supported single-sequence CUDA or Metal decoders. This is independent of decoder weight storage. |
| `parse --region-batch-size` | Limit the number of regions decoded together. Omit for the model default. OpenOCRv2 batches up to eight crops per size bucket by default. |
| `--layout-dir`, `--max-tokens` | Local PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, DT-OCR-1.0, and VenusOCR also require a V2/V3/V4 layout directory. Downloads default to V4. A token limit can yield partial output with warnings. |
| `--workers`, `--batch-size` | Indra CPU workers and pages per batch, per replica. The default batch is max(8, 4 × workers). Smaller batches can leave workers idle. Accelerators require one worker. |

### Images and PDFs

Pass individual files. All commands recognize PDFs by the `%PDF-` signature and render selected pages on white as needed. The CLI uses the same image loader as the Rust library. It detects the format from the file contents and keeps the original resolution, even when a JPEG has a `.png` extension. Directory recursion and service modes are unsupported. For model-specific rendering sizes, weight terms, and multi-page context, see the [VL model reference](https://github.com/GreatV/oar-ocr/blob/main/docs/vl-models.md).

- **Files.** An image produces `<stem>.md`, `.json`, or `.doclang`. A PDF uses `<stem>_p<N>` with the original 1-based page number. Plain text also uses `.md`. Writes are incremental, so earlier output can survive a later error.
- **Stdout.** Image text has no header. PDF text and Markdown include `<!-- filename: page N -->`. DocLang is one document with `<page_break/>` between pages. Granite preserves its native single-page XML. Other parsers convert blocks or Markdown.
- **JSON.** One image produces an object. Multiple images or any PDF produce an array, even for one selected PDF page. Structure, Indra, and parse add `source` to the [page schema](https://github.com/GreatV/oar-ocr/blob/main/docs/page-format.md). Dimensions are rendered pixels and `page.index` is the original zero-based page (0 for an image). Indra uses the upright page. OCR uses pixel regions and confidence, with `page_number` and `input_path` for PDFs.
- **Batching.** PP-OCR, OpenThai, and PP-Structure process up to eight pages across inputs. Ordered dispatch bounds rendered-image memory across replicas. VL processes one page at a time except for Unlimited-OCR-2, which groups up to ten pages from one input. Each page still gets its own output.
- **Threads.** Classic PP-OCR and structure use up to eight available cores on CPU and four threads on accelerators. Versus four CPU threads, confidences can differ by about `1e-6` with the same text, boxes, and order. Parse uses up to eight available cores by default and honors `RAYON_NUM_THREADS`.

### OpenOCRv2

Use `parse` for Markdown, DocLang or the shared page JSON schema. Use `ocr` for plain text or pixel coordinates. With `ocr --format json`, each line in `text_regions` retains its original contour in `dt_poly`, crop quadrilateral in `rec_poly`, detector score in `detection_score` and recognition score in `confidence`.

```bash
oar parse --model Yesianrohn/OpenOCRv2 --recognizer ar --region-batch-size 4 report.pdf
oar ocr --preset openocrv2 --model-dir OpenOCRv2 --format json page.png
oar ocr --detector pp-ocrv6 --size small --tile-detection --recognizer ar page.png
oar ocr --detector openocrv2 --recognizer pp-ocrv6 --size tiny page.png
oar structure --recognizer ctc report.pdf
oar structure --recognizer ar --model-dir OpenOCRv2 --tile-detection page.png
```

CTC is the default for the full OpenOCRv2 pipeline. AR uses a separate checkpoint. The first download fetches the selected components from the pinned Hugging Face revision. Switching recognizers reuses the detector. For local weights, point `--model-dir` at the repository root containing the relevant `det`, `rec_ctc` or `rec_ar` directories. OpenOCRv2 uses unquantized F32 on Candle. On macOS, use `--device metal` with a Metal build for acceleration.

For mixed `ocr` pipelines, `--size` selects the PP-OCRv6 component and `--model-dir` applies to the OpenOCRv2 component. PP-OCRv6 files still use the model registry cache. With no preset or detector flag, `ocr` defaults to PP-OCRv6 detection. Only this detector supports `--tile-detection` in mixed pipelines.

With `structure`, choose `--recognizer ctc` or `--recognizer ar` to replace only the line reader. PP-StructureV3 keeps its layout, text detection and table models. Omit `--model-dir` to download the reader, or point it at the root containing `rec_ctc` or `rec_ar`. The other models still use the registry cache. `--recognizer` conflicts with `--preset`, `--det`, `--rec` and `--dict`. Without `--recognizer`, `--model-dir` requires `--preset`.

Mixed pipelines select devices independently for ONNX Runtime and Candle with `--device auto`. On macOS, `--device metal` with a Metal build requests CoreML for ONNX and Metal for OpenOCRv2. `--device coreml` is only available for ONNX-only pipelines.

### DT-OCR-1.0

`oar parse --model inclusionAI/DT-OCR-1.0 page.jpg` downloads the pinned recognizer from Hugging Face and uses PP-DocLayoutV4. For local weights, provide both directories.

```bash
oar parse --model inclusionAI/DT-OCR-1.0 --model-dir inclusionAI/DT-OCR-1.0 --layout-dir PaddlePaddle/PP-DocLayoutV4_safetensors --device cuda:0 page.jpg
```

The decoder allows 16,384 tokens per region per attempt. `--no-retry` disables the single correction attempt for malformed formulas, repetition or truncation. `--no-page-rules` disables final Markdown refinements and keeps region formatting. Use `--format json` to inspect the individual blocks. Both switches are specific to DT-OCR.

### OpenThai Text and OCRia-nano-1

`openthai` resolves the four v2.1 files through the model registry. `openthai22` downloads the pinned Hugging Face snapshot for runtime 2.2.1, adding `judge9.onnx` to distinguish ๕ and ๙. Both OpenThai Text releases use Apache-2.0. OCRia-nano-1 downloads a pinned snapshot from LlamaIndex on Hugging Face under the OCRia-nano-1 Model License, which restricts commercial use. Pass `--model-dir DIR` to read the upstream files locally. See the [pre-trained model guide](https://github.com/GreatV/oar-ocr/blob/main/docs/models.md) for files, licenses, and revisions.

### Indra OCR

The CLI downloads [Indra OCR v1.2.0](https://huggingface.co/datalab-to/indra-ocr/tree/a04fa100e778192aa54d040a983983c6d3ee4ce5) at pinned revision `a04fa100`. Check the [weight license](https://huggingface.co/datalab-to/indra-ocr/blob/v1.2.0/LICENSE) before deployment. Use `--model-dir DIR` for local checkpoints, including v1.1.0 and v3.1. This option is required without auto-download.

A local checkpoint must contain `meta.json`, `det.onnx`, `rec.onnx`, and `order.onnx`. Optional orientation, script and handwriting models, language models, and word-level table models load when present.

- `--keep-furniture` includes headers and footers in Markdown. Indra JSON identifies the pipeline as `"indra"`.
- `--rot-gate` searches for sideways labels after upright OCR, using `rotcls.onnx` when present.
- `--table-heads` enables the order model's table heads as a fallback before line geometry.
- `--math` reads formulas as inline LaTeX. Use matching `math_meta.json`, `mathcls.onnx`, `math_enc.onnx`, `math_dec_init.onnx`, and `math_dec_step_kv.onnx` (legacy checkpoints use `math_dec_step.onnx`). The v1.2.0 image span model can also read formulas embedded in non-Latin text.
- CPU workers own model sessions and share language models within each replica. Multiple workers default to one intra- and inter-op thread each. Duplicate CPU entries multiply workers and memory. CPU and CUDA text matched in testing, with occasional near-tie reading-order or table-column differences. See the [Indra usage guide](https://github.com/GreatV/oar-ocr/blob/main/docs/usage.md#indraocrbuilder---indra-ocr) for measured throughput and memory use.
