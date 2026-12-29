# Vision-Language Model Reference

Choose a checkpoint by its Hugging Face repository ID. The [VL quick start](../oar-ocr-vl/README.md#quick-start) covers loading, devices, and page export. For shared region budgets, label handling, and Markdown assembly, see [DocParser](#docparser).


## PaddleOCR-VL

[PaddlePaddle/PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL), [PaddlePaddle/PaddleOCR-VL-1.5](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5), [PaddlePaddle/PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6), [PaddlePaddle/PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)

- Pass one `PaddleOcrVlTask` per image to `generate`. Base tasks are `Ocr`, `Table`, `Formula` and `Chart`. Versions 1.5 onward add `Spotting` and `Seal`. The 1.6 region-aware refinement and the new 1.8 recognition weights use the 1.5 loader. The official 1.8 page pipeline pairs them with PP-DocLayoutV4.
- Region crops follow PaddleX bounds of 112,896–1,003,520 pixels, or up to 1,605,632 for spotting. Standalone generation follows the checkpoint processor. `paddleocr_vl::postprocess_spotting_output(raw, width, height)` returns texts, pixel quadrilaterals and Markdown.
- Charts are skipped by default. `PaddleOcrVl::with_chart_recognition(true)` extracts their data as HTML tables. Region cleanup rewrites math delimiters and truncates repetitions above 50 characters (5000 for tables). Formulas retain line breaks. Direct formula generation trims math wrappers, while element recognition also crops margins and rewrites delimiters.
- Generation stops at either `</s>` or `<|end_of_sentence|>`. Upstream's generation config lists only the first.

## PP-DocLayout

[PaddlePaddle/PP-DocLayoutV2_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV2_safetensors), [PaddlePaddle/PP-DocLayoutV3_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors), [PaddlePaddle/PP-DocLayoutV4_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors)

- Load the `_safetensors` checkpoints. `PpDocLayout` selects V2 or V3 from `config.json`. V2 uses per-class score thresholds. V3 uses a single `with_score_threshold` and masks for rectangular, quadrilateral or polygon crops. `LayoutShapeMode::Auto` follows PaddleX geometry.
- Both apply strict score thresholds, same- and cross-class NMS, large-image filtering and class-specific containment. `with_max_elements` changes the default cap of 100 surviving regions. `with_postprocess_options` configures filtering. `LayoutSource::detect_with_options` returns rectangles, aligned crop polygons and a trace.
- `PpDocLayoutV4` shares the V3 backbone, encoder and decoder, predicts quadrilaterals, and defaults to a 0.3 threshold. Its PaddleX 3.8 D²RO reading order builds a graph of positive successor logits, breaks cycles at the weakest edge, and topologically sorts each component using relative-order Borda votes for ties. Mean votes order the components.
- V4 uses `LayoutPrediction::quad_polygons` for crops, NMS, large-image, containment and document-overlap filters. `LayoutShapeMode::Rect` uses enclosing rectangles. The deformation head reports roll, quarter-turn confidence, shear and keystone in `LayoutPrediction::page_deformation`.
- Enable PaddleOCR-VL-1.8's crop rectification with `DocParserOptions::with_layout_deform(LayoutDeformOptions::default().with_enabled(true))`. It undoes a confident quarter turn losslessly. Residual roll, shear or keystone of at least two degrees selects a page homography applied per crop with equal-area scaling. Rectification defaults to off.

## OpenOCRv2

[Yesianrohn/OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2)

The [publisher's model card at the pinned revision](https://huggingface.co/Yesianrohn/OpenOCRv2/blob/8737eab03a270d2707c0b8ae7ad62b21b55650c7/README.md) lists the weights under [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Commercial use and modification are permitted. When redistributing the weights or derivatives, include the license, mark changed files and retain applicable attribution and NOTICE information as required by section 4.

- `oar parse --model Yesianrohn/OpenOCRv2 page.png` and `AnyPageParserModel::OpenOcrV2` use CTC by default. Pass `--recognizer ar` for autoregressive line decoding. The pinned Hugging Face download includes the shared detector and only the selected reader's weights and character table. Switching between CTC and AR keeps both readers cached. No separate layout checkpoint or Python runtime is needed.
- For local loading, pass the repository root containing `det/model.safetensors` and either `rec_ctc/` or `rec_ar/`. Each selected recognizer needs `model.safetensors` and `characters.json`. Use `OpenOcrV2::from_dir` for CTC or `OpenOcrV2::from_dir_with_recognizer(dir, device, OpenOcrV2Recognizer::Ar)` for autoregressive decoding. Both use unquantized F32. Load just one component with `openocrv2::Detector::from_dir(dir, device)` or `openocrv2::LineRecognizer::from_dir(dir, device, recognizer)`.
- `detect` returns 14-point polygons and quadrilaterals in page pixels. `recognize` accepts upright RGB line crops. `read` rectifies and recognizes detected lines in top-left order and retains both confidence scores. `PageParser` emits one normalized text block per nonempty line and joins lines with newlines.
- `AnyPageParserOptions::with_region_batch_size` controls the number of crops processed together within each size bucket (default 8). `with_max_new_tokens` can lower the autoregressive limit of 200 tokens per line. CTC uses every output column.

Select the checkpoint when loading the parser. Both `AnyPageParserLoadOptions` and `AnyPageParserPretrainedOptions` accept `with_openocrv2_options`.

```rust
use oar_ocr_vl::{AnyPageParserLoadOptions, OpenOcrV2LoadOptions, OpenOcrV2Recognizer};

let options = AnyPageParserLoadOptions::default().with_openocrv2_options(
    OpenOcrV2LoadOptions::default().with_recognizer(OpenOcrV2Recognizer::Ar),
);
```

For pixel-level results, the classic builder accepts loaded components through `TextLineDetector` and `TextLineRecognizer`. This example uses a tiled PP-OCRv6 detector with the OpenOCRv2 AR reader. Only the detector comes from the PP-OCRv6 registry.

```rust
use oar_ocr::oarocr::{DetectionTiling, OAROCRBuilder, PpOcrV6Size};
use candle_core::Device;
use oar_ocr_vl::{OpenOcrV2Recognizer, openocrv2::LineRecognizer};

let reader = LineRecognizer::from_dir("OpenOCRv2", Device::Cpu, OpenOcrV2Recognizer::Ar)?;
let ocr = OAROCRBuilder::pp_ocrv6(PpOcrV6Size::Tiny)
    .detection_tiling(DetectionTiling::default())
    .with_line_recognizer(reader)
    .build()?;
```

Use `with_line_detector` for the reverse pairing, or `OAROCRBuilder::from_components(detector, reader)` for two preloaded components. The same setters work with `OAROCRBuilder::ocria_nano_from_dir`. Replacing the reader also replaces the preset's script router and disables its faint-token rereads. Check line segmentation on representative pages before changing a preset.

`predict_with_rows` returns detection scores aligned with the final regions. The original contour lives in `dt_poly`, the recognized crop in `rec_poly` and the recognition score in `confidence`. Lines introduced by splitting or fallback can have no detector score.

For structured documents, keep PP-StructureV3's layout, text detection and table models and replace its line reader. The preset's ONNX recognizer and dictionary are skipped.

```rust
use candle_core::Device;
use oar_ocr::oarocr::OARStructureBuilder;
use oar_ocr_vl::{OpenOcrV2Recognizer, openocrv2::LineRecognizer};

let reader = LineRecognizer::from_dir("OpenOCRv2", Device::Cpu, OpenOcrV2Recognizer::Ctc)?;
let structure = OARStructureBuilder::pp_structurev3()
    .with_line_recognizer(reader)
    .build()?;
```

```bash
oar parse --model Yesianrohn/OpenOCRv2 --recognizer ar page.png
oar ocr --preset openocrv2 --recognizer ar --format json page.png
oar structure --recognizer ctc --model-dir OpenOCRv2 page.png
cargo run --release -p oar-ocr-vl --example openocrv2 -- --model-dir OpenOCRv2 page.png
cargo run --release -p oar-ocr-vl --example openocrv2 -- --model-dir OpenOCRv2 --ar --lines line.png
```

## GLM-OCR

[zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)

- Use PP-DocLayout for pages, or pass a prompt such as `Text Recognition:` directly. Crops undergo the SDK's preliminary smart resize. Repetition cleanup starts at 2048 characters, preserves complete HTML tables and retains formula line breaks.
- The SDK repetition penalty of 1.1 covers prompt and generated tokens, including MTP verification. `with_repetition_penalty(1.0)` gives plain greedy decoding. CUDA loads the MTP head by default. Disable it with `GlmOcrLoadOptions::default().with_mtp(false)`.

## HunyuanOCR

[tencent/HunyuanOCR](https://huggingface.co/tencent/HunyuanOCR)

- The repository root contains 1.5. Load the archived directory for 1.0. The checkpoint selects the version. An empty `HunyuanOcrParseOptions::prompt` selects that version's official document instruction. Version 1.5 uses Chinese task prompts and the benchmark's empty system turn. Region OCR requests plain text. Direct prompts support text spotting, tables, formulas and charts.
- For spotting, an explicit instruction is `Detect and recognize text in the image, and output the text coordinates in a formatted manner.` On 1.5, `generate_joint(&images, instruction, max_new_tokens)` produces one answer across images. Batch generation answers each image separately.
- Both versions use area-based smart resizing and the training/vLLM positional interpolation offset of +0.1. Generation stops at EOS or the token budget (default 16,384). Repeated suffixes are trimmed after 2000 characters on 1.5 and 8000 on 1.0. The official streaming clients also stop repeats during decoding, and the OmniDocBench benchmark additionally runs `normalize_doc_parse_markdown`.
- For the official 15-token parallel draft on 1.5, use `HunyuanOcr::from_dir_with_dflash` with the bundled `dflash/`, or `HunyuanOcr::from_dirs(target_dir, dflash_dir, device)` with a separate draft. The example accepts `--dflash-dir`.

## Granite Docling v2

[ibm-granite/granite-docling-v2-2b](https://huggingface.co/ibm-granite/granite-docling-v2-2b)

- A tiled vision encoder and Granite decoder produce native XML. `GraniteDoclingTask::DocLang` defaults to 16,384 tokens. Choose `Detailed` for picture descriptions, `Table` or `Formula` for selected content, `OcrLayout` for located text, or `Custom` for combinations such as `<doclang> [<table>, <formula>]`.
- `parse_page` returns normalized blocks, Markdown, raw XML and diagnostics for incomplete pages. `GraniteDoclingParseOptions::with_include_headers_footers(true)` retains furniture. Greedy generation uses available MTP heads. `GraniteDoclingLoadOptions::with_mtp(false)` selects target-only decoding and `with_cuda_graphs(false)` selects eager execution.
- Use `oar parse --model ibm-granite/granite-docling-v2-2b --format doclang page.png` to preserve the native single-page XML. ModelScope is the default source. Use `--source huggingface` to switch.

## OvisOCR2

[ATH-MaaS/OvisOCR2](https://huggingface.co/ATH-MaaS/OvisOCR2)

- `parse` uses the official page prompt for reading-order Markdown with LaTeX, HTML tables and bounding-box `<img>` references. RGB inputs use antialiased bicubic resizing to 32-pixel multiples within `448²`–`2880²`. Default generation allows 16,384 tokens per page and returns one response per image.
- Page cleanup removes visual-region blocks and trims repeated tails. Use `parse_with_image_tags(..., true)` to retain image references or `generate` for model output. Callers create the crop files for those references.

## OvisOCR3

[ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3)

- Select v3 by repo ID or load `OvisOcr3` directly. It shares OvisOCR2's Qwen3.5 engine and image bounds, uses greedy decoding with thinking off, and stops on IDs 248044 and 248046. The v3 prompt is verbatim `document_markdown.txt`. V2's upstream example adds a leading newline.
- Markdown mode trims the page, strips image blocks unless `with_keep_image_tags(true)`, and cleans repeated tails. Structured mode (`OvisOcr3ParseOptions::default().with_mode(OvisOcr3ParseMode::Structured)`) strips JSON fences, recovers complete objects after truncation, and diagnoses invalid boxes or missing/unknown categories. Invalid boxes cover the whole page. Export normalized coordinates as pixels with `to_json()`.
- Structured Markdown uses the default label exclusions. `raw_output` holds the original structured response or the cleaned Markdown, depending on mode. Use raw generation or keep image tags for cross-page reconstruction.
- Region prompts are `plain_ocr`, `formula_recognition`, `chart_parsing` and, for HTML tables, `document_markdown`. All crop tasks trim repeated tails, and only charts retain image tags. The 18 upstream templates ship as `ovisocr3::prompts` constants. Replace placeholders literally, e.g. `prompts::REGION_OCR.replace("{target_region}", "[0,0,999,999]")`, to preserve JSON and LaTeX braces before `generate_with_prompt`.
- `parse_page` reads one image. `generate_joint_with_prompt(&images, prompt, max_new_tokens)` reads several in one response. `reconstruct_tables(&two_images, &two_page_markdowns, max_new_tokens)` returns spanning HTML tables with source pages, or an empty vector. For `page_N/images/` references use `reconstruct_tables_with_page_numbers` with `[first_page, second_page]`. For longer runs, work backwards pairwise and re-render between merges.

## MiniCPM-OCR 1.0

[openbmb/MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0)

- The Apache-2.0 weights and reference code pair SigLIP and a 2×2 merger MLP with a tied Qwen3.5 decoder. PP-DocLayout supplies ordered regions. `MiniCpmOcr::generate` accepts `MiniCpmOcrTask::{Text, Table, Formula, Chart, Seal}` and returns raw text. The SDK prompts are `Text Recognition:`, `Table Recognition:`, `Formula Recognition:`, `Chart to Table:` and `Seal Recognition:`. Use `generate_with_prompt` for other instructions such as key-information extraction.
- The processor builds an overview and up to nine 448-pixel slices, upscaling small crops to the slice budget, with 4× visual-token downsampling. Set `MiniCpmOcrGenerationOptions::with_max_slice_nums` to change the budget. Greedy decoding stops on `<|endoftext|>` or `<|im_end|>` and uses the Qwen3.5 decode graph on CUDA.
- Fixed-scale region crops use the checkpoint's 4× image path. Original labels select the SDK prompts and budgets, including 8192 tokens for tables and 256 for seals and formula numbers, capped by the caller. Tables and charts convert OTSL to HTML. Markdown hides margin labels but retains vision footnotes and formula numbers. Display math uses the SDK's ordered repairs. Inline math retains surrounding prose, and paragraph splitting preserves code, tables and math.

## OXR-1.0

[SoMarkAI/OXR-1.0](https://huggingface.co/SoMarkAI/OXR-1.0)

- A SigLIP2 NaViT tokenizer feeds a tied Qwen3-0.6B decoder. The page parser pairs PP-DocLayout regions with OXR's grounding-box reading-order prompt. The official pipeline uses D-FINE. Invalid permutations fall back to detector order. `Oxr::with_reading_order(false)` skips the ordering request.
- `Oxr::generate` accepts `OxrTask::{Text, Formula, Table, Code, ChemicalStructure, WholePage}`. `generate_with_options` accepts `OxrGenerationOptions`. Defaults are 32-pixel alignment, 200,704–921,600 pixels, greedy decoding, repetition penalty 1.0 and stop IDs 151643 and 151645. Pillow-exact bilinear filtering can differ from the official torchvision processor by one intensity level. Generation is sequential and eager. Non-null `fullatt_block_indexes` are unsupported.
- Any `LayoutSource` can supply regions. Set pixel bounds (`with_min_pixels`, `with_max_pixels`) and repetition penalty through `Oxr::with_generation_options`, and the region budget via `DocParserConfig::max_tokens`. Code and chemical structures keep indentation, SMILES and repeated lines. Token-limited crops retain their first response. The official pipeline retries tables at 0.75× scale and text-like crops at penalty ≥1.1. Crop bounds truncate toward zero here and round ties to even upstream.
- Accept the [OXR License](https://huggingface.co/SoMarkAI/OXR-1.0/blob/main/LICENSE) before using local or auto-downloaded Hugging Face weights. It supplements Apache 2.0 with commercial thresholds, attribution, and restrictions on competing hosted APIs.

## Xiaomi-OCR-0

[SeerRay-Lab/Xiaomi-OCR-0](https://huggingface.co/SeerRay-Lab/Xiaomi-OCR-0)

- The shared OvisOCR2 Qwen3.5 text tower reads whole pages or regions. Official prompts in `xiaomi_ocr` cover pages, text, OTSL tables, LaTeX and key-information extraction. Crop recognition converts table OTSL to HTML and leaves charts unrecognized. `parse` returns per-page Markdown, cleans repeats and normalizes LaTeX delimiters.
- `PageParser` first shrinks the long edge to 2048 pixels with Lanczos, following evaluation. Direct generation uses the processor's antialiased bicubic RGB resize on a 32-pixel grid within `256²`–`4096²`. The default budget is 4096 tokens. Evaluation uses 16,384.
- Requests follow the model card's image-before-text order. Evaluation places the instruction first and uses an unescaped table converter with two-stage region assembly. Native Markdown uses the shared HTML-escaping OTSL converter.

## OCRia-1

[llamaindex/OCRia-1](https://huggingface.co/llamaindex/OCRia-1)

- This Qwen3.5-4B fine-tune uses the Xiaomi-OCR-0 engine with the model directory's `prompt.txt` system turn, an image-only user turn, thinking off and greedy decoding up to 24,576 tokens. Pages contain HTML tables and chart data, LaTeX and Mermaid diagrams.
- `generate` returns the raw fenced answer. `parse` and `PageParser` strip its outer Markdown fence, retaining `<page_header>`, `<page_footer>`, `<page_number>`, `<watermark>` and `![label: description]`. The benchmark scorer separately removes furniture, diagrams and image markers. The publisher's `ocria_grounding` layout-box code is outside this parser.
- `PageParser` downscales above the published 4.1-megapixel budget with Lanczos (about 210 DPI on letter). `OcriaParseOptions::with_max_pixels` changes or removes the limit. Direct generation uses `256²`–`4096²` bounds, so a 300-DPI page costs about twice the image tokens.
- The weights and prompt come from a local directory or a pinned snapshot downloaded directly from LlamaIndex. Accept the [OCRia-1 Model and Code License](https://huggingface.co/llamaindex/OCRia-1/blob/main/LICENSE) before use. It permits research, personal use, and organizations under $2M in both annual revenue and total funding. Above either threshold, or for a parsing, OCR, or extraction product competing with LlamaParse or LlamaCloud, a commercial license is required.

## LightOnOCR-3

[lightonai/LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B), [lightonai/LightOnOCR-3-1B](https://huggingface.co/lightonai/LightOnOCR-3-1B), [lightonai/LightOnOCR-3-4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)

- Select the checkpoint with `LightOnOcr3Variant`, such as `LightOnOcr3Variant::V1B`. The 0.8B and 4B variants use Qwen3.5 with torchvision bicubic resizing to 32-pixel multiples within checkpoint bounds. The 1B retains LightOnOCR-2's Pixtral encoder and Qwen3 decoder, rounding up to 14-pixel patches.
- The default image-only prompt transcribes a page to Markdown. `LightOnOcr3ParseOptions::with_mode(LightOnOcr3Mode::Grounding)` selects the `grounding` prompt, emitting `![label](x1,y1,x2,y2)` on a 0–1000 grid, image descriptions and chart data as HTML. Each marker yields a labeled block. A trailing `+` joins a continuation to its previous paragraph, including across columns.
- The client scales long edges down with Lanczos to 2048 pixels (1540 for 1B). On letter pages `--dpi 200` comes closer to 2048 than the default 144. Decoding is greedy up to 4096 tokens. The model card samples at temperature 0.2.
- Page cleanup repairs escaped math dollars with `fix_escaped_dollars`. `parse_grounding` and `grounding_markdown` process raw replies, and `raw_output` retains the original. `AnyPageParser` and the CLI select transcription.

## Infinity-Parser2-Flash

[infly/Infinity-Parser2-Flash](https://huggingface.co/infly/Infinity-Parser2-Flash)

- This Qwen3.5 parser defaults to the package's doc2json prompt. It emits reading-ordered records on a 0–1000 grid using 13 categories (titles, text, figures, tables, formulas, captions, footnotes and page furniture). Content is Markdown, HTML tables or LaTeX. Figures have empty text. For direct Markdown use `InfinityParser2ParseOptions::with_task(InfinityParser2Task::Doc2Md)`.
- The Transformers path uses Pillow bicubic resizing to 32-pixel multiples within 2048–16,777,216 pixels. `with_max_pixels` can lower the cap. The upstream PDF renderer uses 300 DPI. Image cost grows with rendering resolution. Greedy decoding allows 32,768 tokens.
- doc2json strips the JSON fence, recovers complete elements after truncation, and normalizes boxes to [0, 1]. Markdown separates elements by blank lines and excludes headers, footers and page footnotes. A non-array answer becomes Markdown with a diagnostic. doc2md strips the Markdown fence. `parse_output` processes raw responses and `raw_output` retains them.

## Typhoon OCR V2

[typhoon-ai/typhoon-ocr2-0.8b](https://huggingface.co/typhoon-ai/typhoon-ocr2-0.8b), [typhoon-ai/typhoon-ocr2-2b](https://huggingface.co/typhoon-ai/typhoon-ocr2-2b)

- Both Thai/English checkpoints use the shared Qwen3.5 engine. The 0.8B derives from OvisOCR2 and the 2B from Infinity-Parser2-Flash. `TyphoonOcr2::from_dir` accepts either. `TyphoonOcr2Task::Parse` uses doc2json for ordered categories, boxes, Markdown text, HTML tables and LaTeX. The 2B also supports `ExtractAll`, named `ExtractFields` (JSON), and `Ask` (plain text).
- Pages below a 1600-pixel long edge are enlarged with Pillow Lanczos unless `with_upscale_min_long(None)` is set. Torchvision bicubic then fits a 32-pixel grid in 2048–16,777,216 pixels. Training used up to 4 MP, and the card reports better recognition at the larger cap. The upstream PDF target is 2048 pixels on the long edge (about 175 DPI on A4 or 186 on letter).
- Greedy decoding allows 16,384 tokens. As in upstream `output.py`, parsing ignores text after JSON, recovers complete elements after truncation and normalizes boxes. Markdown joins elements with blank lines and omits headers, footers and page footnotes unless `with_keep_header_footer(true)`. An unrecoverable answer yields empty Markdown and a diagnostic. Extraction and question answers are returned as Markdown text. `parse_output` processes raw responses and `raw_output` retains them.
- The Apache-2.0 weights are also subject to the [OpenTyphoon Terms and Conditions](https://opentyphoon.ai/tac), which forbid using the output to train or fine-tune models.

## Chandra OCR 2

[datalab-to/chandra-ocr-2](https://huggingface.co/datalab-to/chandra-ocr-2)

- `ChandraOcr2Task::OcrLayout` on the shared Qwen3.5 engine produces HTML `<div>` blocks with a `data-label` (19 labels) and `data-bbox` on a 0–1000 grid. Content includes tables, `<math>`, form checkboxes, image descriptions and chart data. `ChandraOcr2Task::Ocr` asks for plain HTML.
- The image path enlarges short edges below 1536 with Pillow Lanczos. Use `with_min_image_dim(None)` and `--dpi 192` to match upstream PDF rendering. A Lanczos fit to a 28-pixel grid within 1792×28 to 3072×2048 pixels precedes torchvision's bicubic resize to the 32-pixel grid. Greedy decoding allows 12,384 tokens. Upstream's vLLM backend also retries repetitive pages with sampling.
- The `chandra/output.py` and `markdownify` conversions preserve inner HTML and normalize boxes. Blank blocks drop out and unreadable boxes cover the page. Markdown keeps HTML tables and inline/display dollar math. Use `with_include_headers_footers(true)` to retain furniture or `with_include_images(false)` to drop references of the form `![description](<md5>_<n>_img.webp)`. `parse_output` processes raw HTML and `raw_output` retains it.
- Auto-download includes the modified OpenRAIL-M license. Free use covers research, personal use, and organizations under $2M in both revenue and funding. Datalab competitors are excluded. Use restrictions, attribution, and share-alike terms extend to output; see [Datalab pricing](https://www.datalab.to/pricing) for broader licenses.

## Youtu-Parsing-Omni

[tencent/Youtu-Parsing-Omni](https://huggingface.co/tencent/Youtu-Parsing-Omni)

- The shared omni encoder and MLA decoder use the official document prompt with greedy decoding. The image API returns reading-order blocks, LaTeX and HTML tables. `raw_output` retains OmniSchema JSON, including box and table tokens. `generate` returns the native answer. Audio and video are outside this API.
- Aspect-preserving preprocessing pads the right and bottom edges. Coordinates are mapped back from that canvas, a convention still unverified on padded inputs. The HF config's image-token ceiling is 32,768 (16,384 in the vLLM benchmark). For a smaller page budget, use `YoutuParsingOmniParseOptions::default().with_max_new_tokens(8192).with_max_pixels(1_048_576)`. Stop tokens are suppressed for the first 16 generated tokens, bounded by the generation budget.
- `with_prompt` selects other image instructions. Blocks retain chart notes, captions, Mermaid and geometric expressions. Natural-image tasks append a full-image `global_description` with caption, narrative and scene. ModelScope uses the verified `tencent-community/Youtu-Parsing-Omni` mirror under the public model ID.
- Parsing takes the first complete JSON value, strips trailing protocol tokens and repeated tails, repairs escapes and recovers categories and content with diagnostics. Markdown keeps visuals, wraps bare formulas in `$$` and prefers OTSL. Upstream drops visuals, keeps raw LaTeX and tries HTML and Markdown before OTSL.

## WeVisDoc

[tencent/WeVisDoc-2B](https://huggingface.co/tencent/WeVisDoc-2B), [tencent/WeVisDoc-4B](https://huggingface.co/tencent/WeVisDoc-4B)

- Both Qwen3-VL sizes inject intermediate vision features into early decoder layers (DeepStack). Generation follows upstream `wevisdoc/local.py` with greedy decoding, the WeDocKit system prompt and `Convert this document image to Markdown.`
- Qwen2-VL smart resize uses 32-pixel multiples within `256²`–`4096²`. Page and crop `generate` calls emit Markdown with LaTeX delimiters and HTML tables. `PageParser` retains token-limited answers with a diagnostic. The upstream local recipe raises an error before EOS in that case.

## MonkeyOCRv2

[zenosai/MonkeyOCRv2-B-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing), [zenosai/MonkeyOCRv2-S-Parsing](https://huggingface.co/zenosai/MonkeyOCRv2-S-Parsing)

- The S and B checkpoints pair ViT-S or ViT-B with Qwen3-0.6B. The loader reads dimensions from config. `Layout` emits boxes and labels. `EndToEnd` adds content in reading order. `Text`, `Formula` and `Table` also work as region tasks. The image cap is 1,003,520 pixels with Lanczos, with preliminary upscaling for small layout inputs.
- `PageParser` runs native layout (4096 tokens), then `DocParser` reads rounded crops with label prompts (5000 tokens), both within the caller's cap. Picture boxes remain, failed crops get diagnostics, and `raw_output` holds the layout answer. OTSL handles ragged rows, spans and embedded HTML. Formulas retain equation numbers.
- `with_two_stage_parsing(false)` selects one-pass parsing. It applies shared title, label and exclusion rules. The official END2END renderer joins nonempty content after table conversion and margin exclusions. Generation makes one greedy attempt. Upstream's optional `--retry-repeat` retries loops at temperatures up to 0.8 with `top_p=0.95`.
- Both snapshots include `preprocessor1.pth` and `preprocessor2.pth`. When present, `from_dir` enables the mask and point-grid networks once before layout or one-pass generation. `with_dewarp(false)` releases them and `with_dewarp(true)` loads them again. Standalone `monkeyocrv2::MonkeyOcrV2Dewarp` exposes `from_dir` and `preprocess`. Boxes refer to the rectified canvas at the input dimensions.

## HPD-Parsing

[PaddlePaddle/HPD-Parsing](https://huggingface.co/PaddlePaddle/HPD-Parsing)

- Dynamic 448-pixel InternVL tiles feed a parent that emits layout and `<FORK>` markers. Each marker forks a content child from that KV prefix. Continuous batching advances admitted branches together. Segmented attention reads shared, reference-counted prefixes and private writable tails without copying prefix K/V. The native stream is `<BLOCK>type [bbox]<CHILD>content`. Page output retains the raw stream.
- The model must be trained for the fork/child protocol. The shared Qwen3-family cache and batched decoder alone do not enable it. Embedded P-MTP weights draft and verify six future tokens per active branch by default. The separate duplicate `P-MTP/model.safetensors` is unnecessary. Set `HpdGenerationConfig::use_mtp` to false for ordinary greedy decoding.
- The default prompt is `document parsing with fork.` with the Transformers demo's InternVL system turn. The vLLM benchmark uses a user-only turn and additionally stops 64–128-token patterns after ten repeats. Here branches stop at protocol terminators or budget. `HpdParsing::with_reference_inline_formulas(false)` keeps the model's display delimiters in place of the converter's inline formatting.
- In the example, `--verbose` reports scheduler rounds, peak active branches, shared-prefix tokens and draft acceptance. Use `--speculative-tokens` and `--max-active-branches` to tune decoding.

## MinerU2.5

[opendatalab/MinerU2.5-2509-1.2B](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B), [opendatalab/MinerU2.5-Pro-2605-1.2B](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B)

- Both checkpoints run two-step layout and crop recognition. Post-processing removes near-duplicate regions, captions inside images and text inside tables, accepts extended layout labels, repairs equations and inline math, and merges `txt_contd_tgt` continuations. The shared OTSL dialect pads to the widest row and handles empty `fcel` cells.
- Image Analysis defaults on for eligible images and charts. Its replies can reclassify a region as a table or equation, retain chart data, caption a natural image or repair a Mermaid flowchart. `raw_output` includes layout and Image Analysis replies. A missing class tag yields an empty image caption and a diagnostic. The 2509 checkpoint often returns untagged chart tables. `MinerU::with_image_analysis(false)` skips the extra decode.
- Generation follows Transformers with greedy decoding, a 100-token no-repeat n-gram guard and a limit of 16,384 tokens. Pro table crops retain image pixels. The official Pro extractor masks embedded images and restores references. Here text, table and equation crops truncate repetitions, and Markdown applies shared headings and exclusions. Upstream keeps repeated content and `json2md` joins every nonempty block without adding headings.

## MinerU-Diffusion

[opendatalab/MinerU-Diffusion-V1-0320-2.5B](https://huggingface.co/opendatalab/MinerU-Diffusion-V1-0320-2.5B)

- Use block-diffusion decoding for layout followed by crop recognition, or `--single-pass` for full-page text. Layout and tables receive 2048 tokens, text and formulas 1024, capped by `MinerUDiffusionParseOptions::generation.gen_length` (default 2048). Standalone `DiffusionGenerationConfig` defaults to 1024.
- Crop bounds use floor/ceil, with round-to-even upscaling for small crops. Lists and unknown labels use text recognition. Equations are wrapped as generated and tables use the diffusion OTSL dialect. The seeded sampler is reproducible with its own random stream. Block content uses shared repetition truncation. Upstream's end-to-end script retains repetitions.

## TeleOCR

[XingChen-AGI/TeleOCR](https://huggingface.co/XingChen-AGI/TeleOCR)

- Formerly NaviDC-OCR, this Qwen2.5-VL model supports text, tables, formulas, code and layout. `TeleOcrTask` uses model-card prompts and a repetition penalty of 1.05. Direct layout tasks resize to 1036×1036. Use `convert_otsl_to_html` on raw table output and `TeleOcrTask::postprocess` for formulas.
- The crop adapter uses newline-prefixed pipeline prompts, including seals and scientific figures, and converts chart OTSL to HTML. `AnyPageParser` uses PP-DocLayout. Upstream runs TeleOCR's own layout pass and a seven-step LaTeX repair chain. This parser uses the model-card unwrap/rewrap helper.

## DT-OCR-1.0

[inclusionAI/DT-OCR-1.0](https://huggingface.co/inclusionAI/DT-OCR-1.0) · [DT-OCR pipeline](https://github.com/ant-research/DT-OCR) · Apache-2.0

- `DtOcr` runs a 0.8B Qwen3.5 checkpoint. Each user turn places the task instruction before the image with thinking disabled. Crops larger than 2,048 pixels on either side are scaled down with Lanczos before the fast Qwen image processor.
- `DtOcrTask` selects `Text`, `Table` or `Formula`. `generate` returns the selected raw response. `recognize_element` renders a crop as Markdown with HTML tables and LaTeX math. OTSL cell content is preserved verbatim. Sanitize model-generated HTML before showing it in a browser.
- Decoding is greedy with a 16,384-token budget per attempt. A malformed formula gets a stricter prompt. Otherwise a truncated or repetitive response gets a presence penalty of 1.5. Only one retry is allowed. An empty, truncated, repetitive or malformed retry leaves the original response in place.
- `AnyPageParserModel::DtOcr` loads the four inference files from the pinned Hugging Face release. Page parsing uses PP-DocLayoutV4 by default with a 0.25 score threshold, 0.15 for text and display formulas, and 0.45 for images. Charts and images stay in the layout without OCR. Seals, margins and equation numbers use the text prompt.
- Page correction is enabled. On unrectified pages, tables use a rectangular RGB crop with up to four additional pixels on the right and five below, capped at half the distance to neighboring recognized blocks. Formula splitting looks for separated ink rows inside the predicted quadrilateral. Curved baselines and tightly spaced rows that require suppressed detector candidates may remain grouped.
- Markdown assembly attaches adjacent equation numbers, repairs unambiguous LaTeX, joins hyphenated words using word shape, aligns bullets and unwraps single-cell text boxes. `DtOcrParseOptions::with_page_rules(false)` skips the final pass over the assembled Markdown. See [usage](usage.md#dt-ocr-10) for the crop and page APIs.

## VenusOCR 2.0

[flow3rdown/VenusOCR](https://huggingface.co/flow3rdown/VenusOCR)

- A SigLIP NaViT tower shared with PaddleOCR-VL feeds a Qwen3 decoder. Direct `Text Recognition:`, `Formula Recognition:` and `Table Recognition:` prompts each read one crop with torchvision bicubic resizing and greedy decoding. The unified loader downloads only the target.
- `VenusOcr::from_dir_with_ptp2` loads the bundled `ptp2/` draft. `from_dirs` accepts a separate directory. PTPv2 reads four target layers and proposes five tokens from the last verified token and four masks. The target keeps the longest greedy-matching prefix. Drafted images decode individually. Plain generation batches equal-length prompts.
- Pages default to PP-DocLayoutV4. Select V3 to match the SDK detector. Crops span 112,896–1,003,520 pixels. Tables convert from OTSL to plain HTML, charts and seals remain images, and Markdown retains headers, footers and page numbers.
- With matching checkpoints, PaddleX polygons can differ by one pixel from the SDK's default Transformers backend. The SDK transports JPEG crops through vLLM and writes image files and Markdown links. This pipeline passes decoded pixels and leaves asset writing to callers.

## jina-ocr-v1

[jinaai/jina-ocr-v1](https://huggingface.co/jinaai/jina-ocr-v1)

- A SAM ViT-B + CLIP-L DeepEncoder reads a padded 1024-pixel global view and up to nine 640-pixel tiles. The 12-layer DeepSeek-V2 MoE decoder has 64 routed and two shared experts (top six, about 570M active parameters). The loader rejects `crop_mode=false` single 640-pixel views.
- Generation uses the Transformers sliding-window no-repeat n-gram guard and emits Markdown with LaTeX and HTML tables. Crops use the page prompt and table crops retain the first table. Multi-image calls batch padded prefill and decode. Plain single-token decoding uses a CUDA graph.
- CUDA FastMTP is opt-in via `JinaOcrLoadOptions::default().with_mtp(true)` or `--mtp`. Greedy verification and the host n-gram guard match plain decoding in exact arithmetic. BF16 verification can flip near-ties (measured maximum absolute logit difference 0.25–0.56 with identical KV). On the OmniDocBench demo pages with an RTX 4090, adaptive MTP won on no page, was 3.7% slower at the median and added 0.7% to total time.

## Unlimited-OCR-2

[baidu/Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2)

- This MIT model shares jina's SAM ViT-B + CLIP-L DeepEncoder and 12-layer DeepSeek-V2 MoE decoder. DASH block-sparse attention uses a 128-token local window plus up to twelve routed 32-token blocks of the current page's image tokens, with learned routing and two-axis page/token RoPE. Per-step attention cost stays bounded with document length. Dynamic routing uses eager decoding.
- Direct `generate` with `UnlimitedOcrViewMode::Auto` uses a letterboxed 1024-pixel view plus up to sixteen 640-pixel tiles for one page and global views for several. Multi-page `parse_document` resolves `Auto` to `Tiled`, matching upstream `crop_mode=True` (see the [evaluation and serving recipe](https://huggingface.co/baidu/Unlimited-OCR-2/blob/c14071b549f4fcab10909f3c4acc6a2edb366947/README.md)). Choose `Global` explicitly for joint global views.
- The raw protocol uses `<PAGE>` then `<BLOCK>label<LEVELn>[x1,y1,x2,y2]<FORK>content` on a 0–1000 grid. `cross_` and `append_` continue text or tables across pages. `<MERGE>` joins columns. `to_markdown` merges continuations, removes repeated table headers and renders title levels. `keep_image_refs` emits `![](page{N}_x1_y1_x2_y2.jpg)` figure references. Otherwise only captions appear.
- Greedy decoding forces the next page or end after `max_page_tokens` (20,000) on a page and defers EOS until all pages have started. SGLang bans another page marker once the last page begins. The HF guard instead allows an extra marker then forces EOS. A second guard bans 35-token repeats within 128 generated tokens for one page or 1024 for several (`no_repeat_ngram_size`, `ngram_window`). The whole request's `max_new_tokens` defaults to the remainder of the 131,072-token context.
- `parse_document` reads ordered images jointly, retaining raw output, normalized page blocks, individual fragments and merged document Markdown. Unparsed pages receive diagnostics at the generation limit. Over-context requests fail. `pages_per_request` gives the CLI ten pages per input window, matching SGLang. Windows share no context, and per-page CLI output keeps cross-page tables split.

## Nemotron-3.5-Parse

[nvidia/Nemotron-3.5-Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse)

- A single F32 visual-prefix decoding pass produces the raw stream, ordered blocks with content-normalized boxes, Markdown, and table conversion diagnostics. HTML tables preserve row and column spans. The weights use OpenMDW-1.1 with separate MIT tokenizer attribution; see the [pinned checkpoint details](models.md#openthai-markdown-and-nemotron-35-parse).
- The 89M-parameter DFlash2 draft in `dflash2/` proposes 32 tokens from three target layers. One target pass verifies them with the same repetition penalty as ordinary decoding, keeping only greedy matches. Load it with `NemotronParse::from_dir_with_dflash(model_dir, device)`, or `from_dirs(model_dir, dflash_dir, device)` for a separate draft. The example accepts `--dflash-dir`. Derived checkpoints such as OpenThai 2.2 carry their own draft.

## OpenThai OCR Markdown

[iapp/OpenThai2.0-OCR-Markdown](https://huggingface.co/iapp/OpenThai2.0-OCR-Markdown), [iapp/OpenThai2.2-OCR-Markdown-20261127](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127)

- Both fine-tunes use the [Nemotron parser](#nemotron-35-parse) for printed Thai and English. They return ordered blocks and HTML tables. Use local weights or the pinned Hugging Face downloads (see [snapshot revisions](models.md#openthai-markdown-and-nemotron-35-parse)). Both have OpenMDW-1.1 weights and separately attributed MIT tokenizers.
- Version 2.2 changes weights and retains the 2.0 prompt, tokenizer and image processor. Its ID selects `NemotronParseOutput::OpenThai`, also available with `NemotronParse::with_output`. Blank pages return empty before inference. Headers and footers stay in blocks and are omitted from Markdown. Formulas use one `$$...$$` pair, sara am uses one character, and unit row and column spans are dropped. The upstream package additionally supports rotating and dewarping photos.

## DocParser

Pair any `LayoutSource` with a `RecognitionBackend` for ordered crop recognition (see the [composition example](../oar-ocr-vl/README.md#document-parsing-pipeline)). PaddleOCR-VL, GLM-OCR, TeleOCR, MiniCPM-OCR, OXR, DT-OCR-1.0, and VenusOCR use this path in the unified loader. jina-ocr-v1, MonkeyOCRv2, OvisOCR2/3, WeVisDoc, Xiaomi-OCR-0, HunyuanOCR, and both MinerU families also accept externally detected crops and offer native page parsers. HPD-Parsing and Youtu use their native page protocols.

Settings apply in order from the backend's `DocParserProfile` through an explicit `DocParserConfig` to `DocParserOptions`. Per-call options override parser options. Use `with_options` on either parser and `LayoutPageParserOptions::with_doc_parser_options` for individual overrides. `StructureResult::to_markdown` uses the shared renderer. `DocParser::render_markdown` and the cached page Markdown use the selected profile.

| Backend | Region budget | Assembly |
| --- | --- | --- |
| PaddleOCR-VL | 4096 | Recognize margins and hide them in Markdown, center captions and tables, optionally attach a following formula number through `FormulaNumberComposition::FollowingStarTag` |
| GLM-OCR | 8192 | Separate crops, SDK label map and thousandth-grid bounds, adjacent formula numbers with `\tag`, plain tables and fixed section headings |
| MiniCPM-OCR | SDK label budgets, up to 8192 | Text/vertical-text crop merging, repaired math, italic figure captions and separate formula-number paragraphs |
| DT-OCR-1.0 | 16384 | Separate crops, HTML tables, adjacent formula numbers with `\tag` and optional page rules |
| OXR | 8192 | Separate crops, retained body footnotes as Markdown definitions, native code and chemistry formatting |
| MonkeyOCRv2 | 5000 | Separate crops, per-line titles, retained region errors and its formula/table dialects |

Custom backends use the default profile. Empty layouts return empty pages for PaddleOCR-VL, GLM-OCR, DT-OCR-1.0, MiniCPM-OCR and MonkeyOCRv2. OXR retains full-page OCR fallback. `RenderStyle` carries title, caption, table, prose, footnote and image-template parameters. GLM hyphen joins use the SDK's dependency-free word-shape rule, and its resized crops use lossless RGB transport.

`PagePreprocessor` transforms a page once before layout. Supply it with `DocParser::with_page_preprocessor` or an owned `Arc` through `LayoutPageParser::with_page_preprocessor`. Region coordinates follow the prepared canvas. Images remain structured regions, and callers supply their Markdown asset references. PaddleOCR-VL follows the official pipeline for figures inside tables. It paints `[F#]` tokens over them in the table crop and replaces the tokens in the reply with `<img src="image_{index}.png" alt="Image" />`, where `index` is the one-based region index. The figure regions stay in the structured output, and Markdown shows them only inside the table.
