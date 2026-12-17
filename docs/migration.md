# Migrating from 0.11 to 0.12

0.12 moves the ONNX Runtime engine into `oar-ocr`, turns `oar-ocr-core` into a shared pure-Rust crate, and replaces the adapter and task layers with concrete predictors. Building an `OAROCRBuilder`, `OARStructureBuilder` or `AnyPageParser` pipeline is unchanged. Every `predict` call now [borrows its images](#predictors-and-pipelines), JSON export [uses the page dimensions stored in each result](#results-and-export), and some [defaults changed](#defaults-and-device-selection).

## Crates and features

- `oar-ocr-core` no longer depends on ONNX Runtime. It keeps the error types, `domain` (text regions, structure results, DocLang), geometry, image loading and the `auto-download` registry. `core::inference`, `OrtSessionConfig`, `models`, `predictors` and the ONNX pre/post-processors now live in `oar-ocr` under the same `oar_ocr::…` paths as before. If you depended on `oar-ocr-core` for any of them, depend on `oar-ocr`.
- The `oar-ocr-core` features `cuda`, `tensorrt`, `directml`, `coreml`, `webgpu`, `openvino`, `download-binaries` and `simd` are gone, and its default feature set is empty. Enable them on `oar-ocr`, whose feature names are unchanged. `auto-download` exists on all three library crates.
- `oar_ocr::indra` is behind the new `indra` feature: `cargo add oar-ocr --features indra`. `oar-ocr-cli` enables it.
- The `oar-ocr-derive` crate and the `oar_ocr::ConfigValidator` and `oar_ocr::TaskPredictorBuilder` derives are removed. Config structs have an inherent `validate()`.
- `OCRError::Session` and `OCRError::Tensor` now hold a boxed error, so `?` no longer converts `ort::Error` or `ndarray::ShapeError`. Use `.map_err(OCRError::session)` and `.map_err(OCRError::tensor)`. Removing variants changed some numeric discriminants in the core error enums. Update matches and avoid relying on numeric casts for persisted values.

## Imports and error handling

The following paths disappeared from `oar_ocr_core`. If you also use `oar_ocr`, some imports can move there directly.

| Former path under `oar_ocr_core` | Migration |
|---|---|
| `core::constants`, `core::validation` | Use `oar_ocr::core::constants` for the image, batch and top-k defaults and `oar_ocr::core::validation` for input validation. `DEFAULT_PARALLEL_THRESHOLD` and `MAX_TENSOR_SIZE` were removed. |
| `core::config::{builder, onnx}` | Use `oar_ocr::core::config::{ModelInferenceConfig, OrtSessionConfig}`. CoreML types are also available under `oar_ocr::core::config`. |
| `core::batch`, `core::config::parallel` | `DynamicBatchConfig` and `ParallelPolicy` were removed. Set image and region batch sizes on the pipeline builder. |
| `core::config::{transform, model_input}` | Configure preprocessing on the predictor. The `model_input::presets` constants `SLANET`, `SLANET_PLUS`, `SLANEXT_WIRED`, `SLANEXT_WIRELESS`, `PP_LCNET_DOC_ORI` and `PP_LCNET_TABLE_CLS` were removed. |
| `domain::{predictions, orientation, validation}` and the task-specific `domain` modules | Consume the corresponding result types from `oar_ocr::predictors`. |
| `utils::{bbox_crop, dict, tensor, topk, transform}` | Use the same module names under `oar_ocr::utils`. |
| `core::image_reader`, `utils::{cow, crop, validation}` | Use the shared image loaders, borrowed image slices and the crop and validation helpers in `oar_ocr`. |

The `core::macros` module and the exported `apply_ort_config!`, `common_builder_methods!`, `impl_adapter_builder!`, `impl_common_builder_methods!`, `impl_complete_builder!`, `impl_config_new_and_with_common!`, `impl_task_type_enum!`, `with_nested!` and `with_task_registry!` macros are gone. Use the concrete predictor builders directly.

`OCRError`, `ConfigError`, `ImageProcessError` and `ProcessingStage` in the core crate, plus `oar_ocr_vl::Error` and `oar_ocr_vl::ProcessingStage`, are now `#[non_exhaustive]`. Include a wildcard arm when matching them outside their defining crate. The core crate removed these variants.

- `ProcessingStage` lost `BatchProcessing`, `Normalization`, `PipelineExecution`, `PostProcessing`, `Resize` and `TensorOperation`.
- `ImageProcessError` lost `CropOutOfBounds`, `CropSizeTooLarge` and `UnsupportedMode`.
- `ConfigError` lost `InvalidFieldValue`, `MissingRequiredField`, `ResourceLimitExceeded` and `ValidationFailed`.

The following `OCRError` helpers were removed.

| Removed helpers | How to migrate |
|---|---|
| `post_processing`, `normalization`, `resize_error`, `processing_error`, `processing_error_with_details` | Use `image_processing` or `image_processing_error` for image failures and include the stage in the context. |
| `basic_inference_error`, `model_inference_error` | Use `inference_error` or `model_inference_error_builder` to retain the source error. |
| `config_error_with_context`, `config_error_with_suggestion`, `invalid_field`, `resource_limit_error` | Use `config_error_detailed` for settings or `validation_error` for limits and invalid fields. |
| `batch_processing`, `batch_processing_error`, `pipeline_stage_error`, `batch_item_error`, `format_batch_error_message` | Propagate the underlying error and attach the stage and item index where you process each result. |

## Geometry and preprocessing

- `oar-ocr-core` now requires at least version 0.5.17 of `zune-jpeg`, the JPEG decoder used by `image`. This improves agreement with OpenCV. Small pixel changes can affect detection boxes and recognized text, so check JPEG-based regression fixtures when upgrading. If you pass decoded `RgbImage` values to `predict`, your application still controls decoding.
- The shared geometry types no longer depend on `imageproc`. Replace `Point::from_imageproc_point` and `Point::to_imageproc_point` with explicit coordinate conversion using `Point::new`, `x` and `y`. Replace `BoundingBox::from_contour` with `BoundingBox::from_contour_points` for unsigned coordinate pairs or `BoundingBox::new` for a vector of points.
- To reproduce the removed `BoundingBox::overlaps_with` test, call `aabb()` on each box and compare both the intersection width and the intersection height to the threshold using strict `>`. The threshold is in pixels.
- Replace `OCRResizePadConfig::with_padding_strategy` and `with_filter_type` by assigning `padding_strategy` and `filter_type` on a mutable `OCRResizePadConfig::new(height, max_width)`.
- `OrtCoreMLConfig`, `OrtCoreMLComputeUnits`, `OrtCoreMLModelFormat` and `OrtCoreMLSpecializationStrategy` are now `#[non_exhaustive]`. Use `OrtCoreMLConfig::default().with_compute_units(OrtCoreMLComputeUnits::CPUOnly).with_static_input_shapes(true)` in place of a struct literal. Each option has a by-value setter. Include a wildcard arm when matching the enums.

## Predictors and pipelines

The `Model → Adapter → Task → Predictor` layers are collapsed: each predictor owns its model and config. `oar_ocr::core::traits` (`Task`, `ModelAdapter`, `AdapterBuilder`, `OrtConfigurable`, `ImageTaskInput`), `oar_ocr::domain::adapters`, the `*Task` and `*Output` types and `TaskPredictorCore` are removed. Builder methods such as `with_config` and `with_ort_config` are inherent, so drop the trait imports.

The task config types (`TextDetectionConfig`, `TextRecognitionConfig`, `LayoutDetectionConfig`, …) and detection types (`Detection`, `LayoutDetectionElement`, `MergeBboxMode`, …) moved to `oar_ocr::predictors`. The `oar_ocr::domain::…` and `oar_ocr::domain::tasks::…` paths no longer resolve, so update the imports. Their fields are unchanged, so struct literals keep working.

```rust
// 0.11
use oar_ocr::domain::tasks::TextDetectionConfig;
// 0.12
use oar_ocr::predictors::TextDetectionConfig;
```

Every image entry point borrows its input. Predictors and the high-level pipelines take `predict(&[RgbImage])` and return one result per image; predictors also have `predict_refs(&[&RgbImage])`. The pipelines copy each page once, because a result keeps its page image.

| 0.11 | 0.12 |
|---|---|
| `ocr.predict(vec![image])` (`OAROCR`, `IndraOcr`) | `ocr.predict(&[image])` |
| `ocr.predict_with_rows(images)` | `ocr.predict_with_rows(&images)` |
| `structure.predict("page.png")`, `predict_detailed("page.png")` | `structure.predict_path("page.png")`, `predict_path_detailed("page.png")` |
| `structure.predict_image(image)` | `structure.predict_image(&image)` |
| `structure.predict_images(images)` | `structure.predict_images(&images)` for per-page results, or `structure.predict(&images)?` to stop at the first failed page |

```rust
use oar_ocr::predictors::TextDetectionPredictor;

let predictor = TextDetectionPredictor::builder().build("pp-ocrv6_tiny_det.onnx")?;
// 0.11: predictor.predict(images.clone())?
let result = predictor.predict(&images)?;
```

Also removed from `oar_ocr::oarocr`: `EdgeProcessorConfig`, `EdgeProcessorFactory`, `ChainProcessor`, `ImageRotationProcessor` and `EdgeProcessor::name`, and the `OARStructureBuilder` setters `region_model_name` and `text_detection_model_name`, which had no effect.

## Results and export

- `oar_ocr_core::domain::structure::StructureResult` and `oar_ocr_vl::PageDocument` now store the coordinate frame's pixel `width` and `height`. Both are `#[non_exhaustive]`. Replace external struct literals with `StructureResult::new(path, index).with_size(width, height)` or `PageDocument::default().with_size(width, height)`, then set the content with `with_layout_elements`, `with_blocks` and the other setters. Public fields remain writable. `StructureResult::with_rectified_img` takes the dimensions from the supplied image.
- For both types, replace `page.to_json(image.width(), image.height())` with `page.to_json()`. Pipelines populate the dimensions automatically. For older serialized results with missing dimensions, set them with `with_size` before exporting.
- Version 0.12 adds `StructureResult::to_doclang()` and `PageDocument::to_doclang()` for DocLang XML export.
- `load_image` reports a file that cannot be opened or decoded as the new `OCRError::ImageFile { path, source }` (in `oar-ocr-vl`, `Error::ImageFile`), whose message names the path. `OCRError::ImageLoad` remains for in-memory decoding.

## Vision-language crate

- `AnyPageParser::PaddleOcrVlV4` is merged into `AnyPageParser::PaddleOcrVl`. Every layout-composed variant now holds a `LayoutPageParser<PpDocLayoutSource, _>`, where `PpDocLayoutSource` wraps a V2/V3 or V4 detector. `AnyPageParser::from(LayoutPageParser::new(layout, backend))` accepts a `PpDocLayout`, `PpDocLayoutV4` or `PpDocLayoutSource`, and `from_dir_with_options` picks the detector from the layout checkpoint's `model_type`.
- These option structs are now `#[non_exhaustive]`: `DocParserConfig`, `MinerUParseOptions`, `MinerUDiffusionParseOptions`, `DiffusionGenerationConfig`, `HpdGenerationConfig`, `HunyuanOcrParseOptions`, `JinaOcrParseOptions`, `MonkeyOcrV2ParseOptions`, `OvisOcr2ParseOptions`, `WeVisDocParseOptions` and `XiaomiOcrParseOptions`. Replace struct literals with `Default` and the `with_*` setters, for example `MinerUParseOptions::default().with_max_tokens(2048)`.
- `Point`, `BoundingBox`, `LayoutElementType`, `TableType`, `FormulaResult` and the `auto-download` feature's `DownloadSource` now come from `oar-ocr-core`. Their previous `oar_ocr_vl` paths remain available as re-exports.
- `OvisOcr2VisionConfig` and `XiaomiOcrVisionConfig` are aliases for two specializations of the shared Qwen3.5 vision configuration. Keep using their public names.
- `DTypePolicy` is now `#[non_exhaustive]`. Add a wildcard arm when matching it, as for `Quantization` and `KvCacheQuantization`.
- `AnyPageParserLoadOptions` and `AnyPageParserPretrainedOptions` forward the compute dtype (`with_dtype`), decoder weight quantization (`with_quantization`) and KV cache quantization (`with_kv_cache_quantization`) to the model. All three default to the previous behavior.

## Defaults and device selection

- `OAROCRBuilder::pp_ocrv6(size)` now uses the detection parameters of the PaddleOCR general OCR pipeline for every size: score threshold 0.3, box threshold 0.6, unclip ratio 1.5, and the page at its own resolution (short side raised to 64, long side capped at 4000). 0.11 used the model-config thresholds (0.2, 0.45 or 0.4 for Tiny, 1.4) and shrank the long side to 960. Pages wider than 960 pixels are detected at full resolution, which reads small text better and takes longer; pass `text_detection_config(TextDetectionConfig::default().with_limit_side_len(960).with_limit_type(LimitType::Max))` to keep the old size limit.
- `OARStructureBuilder::pp_structurev3()` uses the PaddleX PP-StructureV3 text detection parameters, so its box threshold is 0.6 instead of the 0.4 the builder applies to other table pipelines.
- Text detection matches PaddleX in two more places, which changes boxes near a threshold for every DB detector: a side exactly halfway between two multiples of 32 is resized to the even one (720 becomes 704, not 736), and a box is scored over the pixels `cv2.fillPoly` covers, boundary included, which lowers box scores by a few hundredths.
- `OARStructureBuilder::pp_structurev3()` uses PP-DocLayoutV4 (`pp-doclayoutv4.onnx`) instead of PP-DocLayoutV3, and no longer loads `rt-detr-l_wired_table_cell_det.onnx`. Call `.with_wired_table_cell_detection(…)` to add cell detection, or build from `OARStructureBuilder::new("pp-doclayoutv3.onnx").layout_model_name("PP-DocLayoutV3")` to keep the V3 layout.
- RT-DETR and PicoDet now use RGB and bicubic resizing to match PaddleX. PP-DocLayout-S/M now use the ImageNet normalization that PicoDet already used in 0.11. `LayoutDetectionPredictor` now honors `layout_nms = false` for both PicoDet and RT-DETR. If you filter `RT-DETR-H_layout_3cls` results by label, update class 0 from `"figure"` to `"image"`.
- `TableCellDetectionPredictor` no longer filters overlapping cells with a 0.5 NMS threshold after decoding. SLANet v1 keeps its 488×488 input and now decodes boxes against the original width and height (`ImageSize`). `FormulaPreprocessor` and `UniMERNetPreprocessor` share PaddleX's two-step resize and fall back to a single pass when an extreme aspect ratio would produce an oversized intermediate image.
- `oar_ocr_vl::DEFAULT_LAYOUT_REPO` is `PaddlePaddle/PP-DocLayoutV4_safetensors`, so `AnyPageParser::from_pretrained` downloads V4 for every layout-composed model (0.11 used V4 only for PaddleOCR-VL-1.8). `AnyPageParserPretrainedOptions::with_layout("PaddlePaddle/PP-DocLayoutV3_safetensors")` restores V3.
- `oar parse` no longer requires `--model`; it defaults to `PaddlePaddle/PaddleOCR-VL-1.8`.
- `OrtSessionConfig::auto()` tries CUDA device 0, then DirectML device 0 on Windows, then CPU. CoreML is no longer an automatic candidate; select it explicitly. Library session defaults remain CPU, and `oar_ocr_vl::auto_device()` still tries CUDA device 0, Metal device 0, then CPU.
