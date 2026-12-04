# OAR command-line tool

`oar` provides PP-OCR, Indra OCR, OpenThai Text, OCRia-nano-1, document structure analysis, and vision-language page parsing. Missing classic and VL models download automatically from ModelScope by default; Indra downloads directly from Hugging Face. The default device is `auto`, selecting compiled accelerators before CPU.

## Install

```bash
cargo install oar-ocr-cli
cargo install oar-ocr-cli --features cuda --force
```

On macOS, use `--features metal` for CoreML and Metal acceleration. Explicit accelerator requests need the corresponding feature; the default CPU installation works without a GPU.

## Use

```bash
oar ocr page.png
oar structure page.png -o documents
oar parse --model PaddlePaddle/PaddleOCR-VL-1.5 page.png -o parsed

# Earlier PP-OCR versions, e.g. PP-OCRv5 mobile
oar ocr --det pp-ocrv5_mobile_det.onnx --rec pp-ocrv5_mobile_rec.onnx --dict ppocrv5_dict.txt page.png
```

OCR uses the PP-OCRv6 builder preset, defaulting to Tiny for fast initial downloads, low memory use, and responsive CPU inference. Select another preset size with `--size small` or `--size medium`. Custom models require `--det`, `--rec`, and `--dict` together, accepting local files or registered names; they cannot be combined with `--size` and use generic detection defaults (the PaddleX values for PP-OCRv4/v5) rather than the PP-OCRv6 preset's tuned thresholds. Structure uses the PP-StructureV3 builder preset with PP-DocLayoutV3, PP-OCRv6 Tiny, and wired/wireless table models; the same three custom OCR options replace its OCR combination while retaining the layout and table preset.

All four commands accept a comma-separated `--device` list such as `cuda:0,cuda:1` and run one pipeline replica per entry, splitting pages across them while keeping output in input order; a repeated entry like `cuda:0,cuda:0` runs two replicas on one GPU. For Indra, CPU and CUDA recognized text matched in testing, but near-tie reading-order or table-column decisions can differ on a few pages. Each `oar parse` replica loads its own copy of the VL model, so GPU memory grows with the number of replicas.

On CPU, `oar ocr` and `oar structure` use up to eight ONNX Runtime threads, capped by the cores available to the process; accelerators keep four. Recognition confidences can differ from the previous four-thread default by about `1e-6`; text, boxes and ordering are unchanged.

`oar parse` defaults to up to eight Rayon threads, capped by the cores available to the process; `RAYON_NUM_THREADS` sets the CLI's Rayon pool size.

Use `--format doclang` with `parse`, `structure`, or `indra` to write DocLang XML. Stdout carries one document, with `<page_break/>` between pages. With `-o DIR`, images write `<stem>.doclang` and PDF pages write `<stem>_p<N>.doclang`.

```bash
oar parse --model ibm-granite/granite-docling-v2-2b --format doclang document.pdf
```

Granite Docling downloads from ModelScope by default and supports `--source huggingface`. Its native XML is preserved on single-page export. Other parsers convert their layout blocks or Markdown.

Use `--format json` for structured results. Structure, Indra, and parse emit the shared [page JSON format](https://github.com/GreatV/oar-ocr/blob/main/docs/page-format.md), with pixel dimensions from the rendered page image (Indra uses the upright page after orientation correction). `page.index` is the 0-based position within the input file: images use `0`, and PDF page N uses `N-1`, including when selecting a subset of pages. The only CLI-specific addition to that format is top-level `source`, containing the input path. OCR keeps its text-region JSON with pixel coordinates and confidence scores. Text output goes to stdout without headers. `-o/--output DIR` instead writes `<image-stem>.md` or `.json` per image, and refuses to overwrite existing files. Multiple images on JSON stdout produce an array; a single image produces an object. Logs go to stderr at warn level; `-v` enables info progress.

`oar parse --list-models` lists the supported Hugging Face IDs without downloading anything. IDs are explicit, and downloading from ModelScope does not change their spelling. Use `--source huggingface` to choose that source, or `--model-dir DIR` to load a local checkpoint; local PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, and VenusOCR checkpoints also require `--layout-dir DIR`. Remote loading automatically downloads the required layout checkpoint unless `--layout-dir` is supplied: `PaddlePaddle/PaddleOCR-VL-1.8` gets PP-DocLayoutV4 (quadrilateral regions and D²RO reading order), and the other layout-composed models get PP-DocLayoutV3. A local PaddleOCR-VL checkpoint runs with whichever PP-DocLayout version `--layout-dir` holds. `--max-tokens N` limits VL generation and can produce partial output with warnings.

`oar parse --model baidu/Unlimited-OCR-2 document.pdf` sends up to 10 pages of one input per request, the official SGLang page window. Pages in different requests share no context, and each page is still written separately, so a table the model merges across pages stays split in the output.

`llamaindex/OCRia-1` parses pages to Markdown without an external layout model. Its weights are downloaded from LlamaIndex's Hugging Face repository under the OCRia-1 Model and Code License, which restricts commercial use; see the [OCRia-1 guide](../oar-ocr-vl/README.md#ocria-1).

`lightonai/LightOnOCR-3-0.8B`, `lightonai/LightOnOCR-3-1B`, and `lightonai/LightOnOCR-3-4B` transcribe pages to Markdown without an external layout model. Larger pages are scaled down to the checkpoint's training size, a 2048-pixel longest edge (1540 for the 1B); the default 144 DPI renders a letter page below that, so `--dpi 200` matches it more closely. Grounding output with boxes is available through the library's `LightOnOcr3ParseOptions`; see the [LightOnOCR-3 guide](../oar-ocr-vl/README.md#lightonocr-3).

`infly/Infinity-Parser2-Flash` parses pages with the official doc2json prompt into blocks with categories and boxes, and Markdown without headers and footers. Pages keep about their rendered size, so the image cost grows with `--dpi`; the official package renders PDFs at 300 DPI. Direct Markdown output is available through the library's `InfinityParser2ParseOptions`; see the [Infinity-Parser2 guide](../oar-ocr-vl/README.md#infinity-parser2-flash).

`typhoon-ai/typhoon-ocr2-0.8b` and `typhoon-ai/typhoon-ocr2-2b` parse Thai and English pages into blocks with categories and boxes, and Markdown without headers and footers. Pages whose long side is under 1,600 pixels are enlarged to it first; larger pages keep about their rendered size. The official package renders PDF pages at a 2048-pixel long side, about 175 DPI for an A4 page and 186 for a letter page, so `--dpi 175` comes close. Their weights are also subject to the [OpenTyphoon Terms and Conditions](https://opentyphoon.ai/tac); see the [Typhoon OCR V2 guide](../oar-ocr-vl/README.md#typhoon-ocr-v2).

`datalab-to/chandra-ocr-2` writes pages as HTML layout blocks with labels and boxes, and Markdown without page headers and footers. Pages whose short side is under 1,536 pixels are enlarged to it first; the official package renders PDF pages at 192 DPI, so `--dpi 192` matches it. The weights are under a modified OpenRAIL-M license (research, personal use, and organizations under $2M in revenue or funding; not for competitors of Datalab) whose terms also cover the output, and the license file is downloaded with them; see the [Chandra OCR 2 guide](../oar-ocr-vl/README.md#chandra-ocr-2).

`ATH-MaaS/OvisOCR3` selects the v3 Markdown page protocol without an external layout model. Structured parsing is available through the library's `OvisOcr3ParseOptions`; see the [OvisOCR3 guide](../oar-ocr-vl/README.md#ovisocr3).

Inputs can be individual images or PDFs for all four commands. PDF detection uses the `%PDF-` content signature, regardless of the filename extension. Pages are rendered on a white background as needed: PP-OCR, OpenThai Text and structure process batches of at most eight pages across inputs, Indra defaults to max(8, 4 × workers) pages per replica, and VL parsing processes one page at a time except for Unlimited-OCR-2's joint page windows. The ordered dispatch window bounds rendered-image memory across replicas. `--pages 1-3,5` selects 1-based PDF page numbers in document order, removing duplicates; without it, every page is processed. The selection applies to each PDF, and requesting a page beyond its page count is an error. `--dpi N` controls PDF rendering resolution; the default 144 DPI matches the examples' 2× scale. Both options leave image inputs unchanged. Directory recursion and service modes are not supported.

With `-o DIR`, PDFs produce `<stem>_p<N>.md` or `.json` for each selected page, retaining the original 1-based page numbers. Text and Markdown on stdout include `<!-- filename: page N -->` markers. PDF JSON on stdout is always an array of per-page objects, even when only one page is selected. Structure, Indra, and parse use the page format's `page.index` plus `source`; OCR PDF results keep their existing `page_number` and `input_path` fields. Outputs are written incrementally; a later page error may leave earlier files or partial stdout output.

```bash
oar ocr document.pdf --pages 1-3,5 --dpi 144 -o pages
oar structure document.pdf --format json
oar parse --model PaddlePaddle/PaddleOCR-VL-1.5 document.pdf --pages 2
```

## OpenThai Text

```bash
oar ocr --preset openthai page.png --device cpu
oar ocr --preset openthai report.pdf --model-dir checkpoints/OpenThai2.0-OCR-Text --format json
oar ocr --preset openthai22 page.png --device cpu
```

The default output joins Thai and English text in page reading order. JSON contains ordinary OCR regions, recognition confidence and original-image line and word boxes. The `openthai` preset is v2.1; the default build resolves its pinned inference files through the model registry, and `--model-dir` reads the four upstream files locally. The `openthai22` preset is version 2.2.1: without `--model-dir` it downloads the pinned `iapp/OpenThai2.2-OCR-Text-20261127` snapshot from Hugging Face, which adds `judge9.onnx` to the same four files.

## OCRia-nano-1

```bash
oar ocr --preset ocria-nano page.png --device cpu
oar ocr --preset ocria-nano --model-dir checkpoints/OCRia-nano-1 scan.pdf --format json
oar structure --preset ocria-nano scan.pdf
```

`oar ocr` reads Latin, CJK, right-to-left and other scripts, one line of text per detected line. `oar structure` adds LayoutNet, which groups those lines into headings, paragraphs, lists and tables and writes Markdown or page JSON. Without `--model-dir`, the files are downloaded at a pinned revision from [llamaindex/OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1), the publisher's Hugging Face repository. They are under the OCRia-nano-1 Model License, which restricts commercial use.

## Indra OCR

```bash
oar indra page.png --device cpu
oar indra report.pdf --device cpu --workers 4 --batch-size 16 --pages 1-8 -o pages
oar indra page.png --device cuda:0 --format json
oar indra page.png --model-dir checkpoints/indra-ocr --device cpu --format text
```

Without `--model-dir`, Indra downloads `datalab-to/indra-ocr` at the pinned, parity-validated [revision `5993a956`](https://huggingface.co/datalab-to/indra-ocr/tree/5993a956d7ea1d43c0d40d409962bb0b033ac1e8) from Hugging Face into an immutable cached snapshot; it is not mirrored on ModelScope. Its weights use a modified OpenRAIL-M license. A local directory always takes precedence and is never filled in by downloading: it needs `meta.json`, `det.onnx`, `rec.onnx`, and `order.onnx`. Optional orientation, script recognizers, and language models are loaded when present. Builds without `auto-download` require `--model-dir`.

`--workers N` selects N CPU page workers per device-list entry, with separate model sessions and shared language models within each replica. ONNX thread counts use the library defaults: with multiple workers, unset intra/inter-op counts become one. CPU-only duplicate device entries multiply the worker count and memory use. Accelerator entries require `--workers 1`, including when `auto` selects an accelerator; use `--device cpu` for CPU workers. See the [Indra usage guide](../docs/usage.md#indraocrbuilder---indra-ocr) for measured throughput and memory use.

`--batch-size N` overrides the per-replica default of max(8, 4 × workers); batches smaller than the worker count can leave workers idle. Markdown is the default output, `--format text` joins lines in reading order, and `--format json` emits the shared page schema with `pipeline: "indra"`. Non-JSON files use the same `.md` extension as the other commands. Boxes and dimensions refer to the upright page.

`--keep-furniture` retains headers and footers in Markdown. `--table-heads` enables the optional reading-order table heads. `--math` reads math lines as inline LaTeX and additionally requires `math_meta.json`, `mathcls.onnx`, `math_enc.onnx`, `math_dec_init.onnx`, and `math_dec_step.onnx`. PDFs use the shared rasterizer, page selection, and DPI options.

Use `oar parse --model iapp/OpenThai2.2-OCR-Markdown-20261127 page.png` or `oar parse --model iapp/OpenThai2.0-OCR-Markdown page.png` for the Thai fine-tunes or `oar parse --model nvidia/Nemotron-3.5-Parse page.png` for the base checkpoint. They return page Markdown with HTML tables. Add `--model-dir DIR` to use local weights.
