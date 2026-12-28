//! High-level builder API for document structure analysis.
//!
//! This module provides a fluent builder interface for constructing document structure
//! analysis pipelines that can detect layout elements, recognize tables, extract formulas,
//! and optionally integrate OCR for text extraction.

use super::TextLineRecognizer;
use super::builder_utils::{
    apply_gpu_memory_budget, default_cpu_region_batch_size, resolve_device_batch_sizes,
    resolve_model_path, resolve_model_source,
};
use crate::core::config::{OrtExecutionProvider, OrtSessionConfig};
use crate::core::{ModelSource, OCRError};
use crate::domain::structure::{StructureResult, TableResult, TableType};
pub use crate::predictors::PageDeformation;
use crate::predictors::{
    DocumentOrientationPredictor, DocumentRectificationPredictor, FormulaModelKind,
    FormulaRecognitionConfig, FormulaRecognitionPredictor, LayoutDetectionConfig,
    LayoutDetectionElement, LayoutDetectionPredictor, LayoutModelConfig, MergeBboxMode,
    SealTextDetectionPredictor, TableCellDetectionConfig, TableCellDetectionPredictor,
    TableCellModelConfig, TableClassificationConfig, TableClassificationPredictor,
    TableStructureRecognitionConfig, TableStructureRecognitionPredictorBuilder,
    TextDetectionConfig, TextDetectionPredictor, TextLineOrientationPredictor,
    TextRecognitionConfig, TextRecognitionPredictor,
};
use crate::processors::BoundingBox;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// IoU threshold for removing overlapping layout elements (0.5 = 50% overlap).
const LAYOUT_OVERLAP_IOU_THRESHOLD: f32 = 0.5;
/// Minimum overlap (in pixels, on both axes) for an OCR box to match a layout box.
const OCR_LAYOUT_MIN_OVERLAP_PIXELS: f32 = 3.0;
/// Overlap threshold for duplicate crops, duplicate readings and whole-line reuse.
const OCR_DUPLICATE_OVERLAP: f32 = 0.8;

/// IoU threshold for determining if an OCR box overlaps with table cells.
const CELL_OVERLAP_IOU_THRESHOLD: f32 = 0.5;

/// IoA threshold for assigning layout elements to region blocks during reading order.
/// A low threshold (0.1 = 10%) allows elements near region boundaries to be included.
const REGION_MEMBERSHIP_IOA_THRESHOLD: f32 = 0.1;

/// IoA threshold for splitting text boxes that intersect with container elements.
/// A moderate threshold (0.3 = 30%) balances precision with avoiding over-splitting.
const TEXT_BOX_SPLIT_IOA_THRESHOLD: f32 = 0.3;

/// Pending external line recognizer held on [`OARStructureBuilder`].
///
/// External models are opaque until `build` consumes the builder; no builder
/// method invokes them or exposes their state across an unwind. Keep this
/// assertion local to the builder slot, never the running pipeline.
#[derive(Clone)]
struct PendingLineRecognizer(Arc<dyn TextLineRecognizer>);

impl std::fmt::Debug for PendingLineRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("External")
    }
}

impl std::panic::UnwindSafe for PendingLineRecognizer {}
impl std::panic::RefUnwindSafe for PendingLineRecognizer {}

impl TextLineRecognizer for PendingLineRecognizer {
    fn recognize_lines(
        &self,
        crops: &[&image::RgbImage],
        batch_size: usize,
    ) -> Result<Vec<(String, f32)>, OCRError> {
        self.0.recognize_lines(crops, batch_size)
    }
}

enum StructureTextRecognizer {
    Onnx(Box<TextRecognitionPredictor>),
    External(Arc<dyn TextLineRecognizer>),
}

impl std::fmt::Debug for StructureTextRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Onnx(predictor) => predictor.fmt(f),
            Self::External(_) => f.write_str("External"),
        }
    }
}

impl StructureTextRecognizer {
    fn recommended_batch_size(&self) -> usize {
        match self {
            Self::Onnx(predictor) => predictor.recommended_batch_size(),
            Self::External(_) => 8,
        }
    }

    fn recognize_external(
        recognizer: &dyn TextLineRecognizer,
        crops: &[&image::RgbImage],
        batch_size: usize,
    ) -> Result<Vec<(String, f32)>, OCRError> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let readings = recognizer.recognize_lines(crops, batch_size.max(1))?;
        if readings.len() != crops.len() {
            return Err(OCRError::validation_error(
                "line recognizer",
                "result count",
                &crops.len().to_string(),
                &readings.len().to_string(),
            ));
        }
        Ok(readings)
    }

    /// The cropper emits contiguous runs in page order. External recognizers
    /// may have side effects, so isolate failures without replaying any crops.
    fn recognize_external_pages(
        recognizer: &dyn TextLineRecognizer,
        crops: &[Arc<image::RgbImage>],
        locations: &[(usize, BoundingBox)],
        batch_size: usize,
        pages: &mut [Result<PreparedPage, OCRError>],
        readings: &mut [Option<(String, f32)>],
    ) {
        let mut start = 0;
        for group in locations.chunk_by(|a, b| a.0 == b.0) {
            let page = group[0].0;
            let end = start + group.len();
            let refs: Vec<_> = crops[start..end].iter().map(AsRef::as_ref).collect();
            match Self::recognize_external(recognizer, &refs, batch_size) {
                Ok(output) => {
                    for (slot, (text, score)) in readings[start..end].iter_mut().zip(output) {
                        if !text.is_empty() {
                            *slot = Some((text, score));
                        }
                    }
                }
                Err(err) => pages[page] = Err(err),
            }
            start = end;
        }
    }

    fn recognize_independent(
        &self,
        crops: &[Arc<image::RgbImage>],
        batch_size: usize,
    ) -> Result<Vec<(String, f32)>, OCRError> {
        match self {
            Self::Onnx(predictor) => predictor.recognize_independent(crops, batch_size),
            Self::External(recognizer) => {
                let refs: Vec<_> = crops.iter().map(AsRef::as_ref).collect();
                Self::recognize_external(recognizer.as_ref(), &refs, batch_size)
            }
        }
    }

    fn recognize_slice(
        &self,
        crops: &[image::RgbImage],
        batch_size: usize,
    ) -> Result<(Vec<String>, Vec<f32>), OCRError> {
        match self {
            Self::Onnx(predictor) => {
                let mut texts = Vec::with_capacity(crops.len());
                let mut scores = Vec::with_capacity(crops.len());
                for chunk in crops.chunks(predictor.effective_batch_limit(batch_size)) {
                    let rec_result = predictor.predict(chunk)?;
                    texts.extend(rec_result.texts);
                    scores.extend(rec_result.scores);
                }
                Ok((texts, scores))
            }
            Self::External(recognizer) => {
                let refs: Vec<_> = crops.iter().collect();
                let readings = Self::recognize_external(recognizer.as_ref(), &refs, batch_size)?;
                Ok(readings.into_iter().unzip())
            }
        }
    }
}

/// Internal structure holding the structure analysis pipeline adapters.
#[derive(Debug)]
struct StructurePipeline {
    // Document preprocessing (optional)
    document_orientation_adapter: Option<DocumentOrientationPredictor>,
    rectification_adapter: Option<DocumentRectificationPredictor>,

    // Layout analysis (required)
    layout_detection_adapter: LayoutDetectionPredictor,

    // Region detection for hierarchical ordering (optional, PP-DocBlockLayout)
    region_detection_adapter: Option<LayoutDetectionPredictor>,

    tables: super::table_analyzer::TableAnalyzer,

    formula_recognition_adapter: Option<FormulaRecognitionPredictor>,

    seal_text_detection_adapter: Option<SealTextDetectionPredictor>,

    // OCR integration (optional)
    text_detection_adapter: Option<TextDetectionPredictor>,
    text_line_orientation_adapter: Option<TextLineOrientationPredictor>,
    text_recognition_adapter: Option<StructureTextRecognizer>,

    // Batch sizes for image-level and region-level processing.
    image_batch_size: Option<usize>,
    region_batch_size: Option<usize>,
}

/// High-level builder for document structure analysis pipelines.
///
/// This builder provides a fluent API for constructing document structure analysis
/// pipelines with various components:
/// - Document preprocessing (optional): orientation detection and rectification
/// - Layout detection (required)
/// - Table classification (optional)
/// - Table cell detection (optional)
/// - Table structure recognition (optional)
/// - Formula recognition (optional)
/// - Seal text detection (optional)
/// - OCR integration (optional)
///
/// # Example
///
/// ```no_run
/// use oar_ocr::oarocr::structure::OARStructureBuilder;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let structure = OARStructureBuilder::new("layout.onnx")
///     .with_table_classification("table_cls.onnx")
///     .with_table_cell_detection("table_cell.onnx", "wired")
///     .with_table_structure_recognition("table_struct.onnx", "wired")
///     .with_formula_recognition(
///         "formula.onnx",
///         "tokenizer.json",
///         "pp_formulanet"
///     )
///     .build()?;
/// # let _ = structure;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct OARStructureBuilder {
    // Required models
    layout_detection_model: ModelSource,
    layout_model_name: Option<String>,
    // Directory of an OCR preset whose lines the layout model reads (OCRia-nano-1).
    text_layout_dir: Option<PathBuf>,

    // Optional document preprocessing
    document_orientation_model: Option<ModelSource>,
    document_rectification_model: Option<ModelSource>,

    // Optional region detection for hierarchical ordering (PP-DocBlockLayout)
    region_detection_model: Option<ModelSource>,

    // Optional table analysis models
    table_classification_model: Option<ModelSource>,
    table_orientation_model: Option<ModelSource>, // Reuses doc orientation model for rotated tables
    table_cell_detection_model: Option<ModelSource>,
    table_cell_detection_type: Option<Result<TableType, String>>,
    table_structure_recognition_model: Option<ModelSource>,
    table_structure_recognition_type: Option<Result<TableType, String>>,
    table_structure_dict_path: Option<PathBuf>,

    wired_table_structure_model: Option<ModelSource>,
    wireless_table_structure_model: Option<ModelSource>,
    wired_table_cell_model: Option<ModelSource>,
    wireless_table_cell_model: Option<ModelSource>,
    // E2E mode: when true, skip cell detection and use only structure model output
    // Defaults: wired=false, wireless=true
    use_e2e_wired_table_rec: bool,
    use_e2e_wireless_table_rec: bool,
    // PaddleX compatibility: build table HTML from cell detection boxes
    // Defaults: wired=false, wireless=false
    use_wired_table_cells_trans_to_html: bool,
    use_wireless_table_cells_trans_to_html: bool,

    // Optional formula recognition
    formula_recognition_model: Option<ModelSource>,
    formula_recognition_type: Option<Result<FormulaModelKind, String>>,
    formula_tokenizer_path: Option<PathBuf>,
    formula_ort_session_config: Option<OrtSessionConfig>,

    // Optional seal text detection
    seal_text_detection_model: Option<ModelSource>,

    // Optional OCR integration
    text_detection_model: Option<ModelSource>,
    text_line_orientation_model: Option<ModelSource>,
    text_recognition_model: Option<ModelSource>,
    character_dict_path: Option<PathBuf>,
    line_recognizer: Option<PendingLineRecognizer>,

    // Model name presets for loading correct pre/post processors
    wired_table_structure_model_name: Option<String>,
    wireless_table_structure_model_name: Option<String>,
    wired_table_cell_model_name: Option<String>,
    wireless_table_cell_model_name: Option<String>,
    text_recognition_model_name: Option<String>,

    // Configuration
    ort_session_config: Option<OrtSessionConfig>,
    layout_detection_config: Option<LayoutDetectionConfig>,
    table_classification_config: Option<TableClassificationConfig>,
    table_cell_detection_config: Option<TableCellDetectionConfig>,
    table_structure_recognition_config: Option<TableStructureRecognitionConfig>,
    formula_recognition_config: Option<FormulaRecognitionConfig>,
    text_detection_config: Option<TextDetectionConfig>,
    text_detection_tiling: Option<crate::oarocr::DetectionTiling>,
    text_recognition_config: Option<TextRecognitionConfig>,
    recognition_width_bucketing: bool,

    // Batch sizes
    image_batch_size: Option<usize>,
    region_batch_size: Option<usize>,
    gpu_memory_budget: Option<usize>,
}

/// Detection thresholds and merge rules for a layout preset without an explicit
/// config; PP-StructureV3 defaults cover the earlier 20/23-class models.
fn default_layout_detection_config(model_name: &str) -> LayoutDetectionConfig {
    match model_name {
        "pp-doclayoutv2" => LayoutDetectionConfig::with_pp_doclayoutv2_defaults(),
        "pp-doclayoutv3" => LayoutDetectionConfig::with_pp_doclayoutv3_defaults(),
        "pp-doclayoutv4" => LayoutDetectionConfig::with_pp_doclayoutv4_defaults(),
        _ => LayoutDetectionConfig::with_pp_structurev3_defaults(),
    }
}

/// Resolves a `layout_model_name` preset, falling back to PP-DocLayout_plus-L.
fn layout_model_config_for(name: &str) -> LayoutModelConfig {
    LayoutModelConfig::from_name(name).unwrap_or_else(|| {
        tracing::warn!(
            requested = %name,
            "Unknown --layout-model-name preset; falling back to PP-DocLayout_plus-L. \
             This may apply the wrong class labels/preprocessing for your model."
        );
        LayoutModelConfig::pp_doclayout_plus_l()
    })
}

/// Turns CUDA arena shrinkage on for a CUDA session config unless the caller
/// already chose a value; CPU-only configs are left untouched.
fn default_arena_shrinkage(config: &mut OrtSessionConfig) {
    let uses_cuda = config
        .execution_providers
        .iter()
        .flatten()
        .any(|ep| matches!(ep, OrtExecutionProvider::CUDA { .. }));
    if uses_cuda && config.arena_shrinkage.is_none() {
        config.arena_shrinkage = Some(true);
    }
}

/// Both configs have already resolved automatic provider selection.
fn formula_session(
    kind: FormulaModelKind,
    explicit: Option<OrtSessionConfig>,
    inherited: Option<&OrtSessionConfig>,
    launch_blocking: bool,
) -> Option<OrtSessionConfig> {
    if explicit.is_some() {
        return explicit;
    }
    let mut config = inherited?.clone();
    if kind == FormulaModelKind::PPFormulaNet && !launch_blocking && config.has_cuda_or_tensorrt() {
        tracing::info!(
            "Running PP-FormulaNet on CPU to avoid CUDA Loop arena corruption when models \
             interleave (onnxruntime#4829). Override with .formula_ort_session(...) or start \
             the process with CUDA_LAUNCH_BLOCKING=1 to inherit the pipeline providers."
        );
        config.execution_providers = Some(vec![OrtExecutionProvider::CPU]);
        config.arena_shrinkage = None;
    }
    Some(config)
}

// Keep each one-field setter next to its public documentation. Setters that
// validate a kind or replace another model slot are implemented separately.
macro_rules! optional_setters {
    ($( $(#[$doc:meta])* $name:ident($value:ident: $ty:ty) => $field:ident; )*) => {
        $(
            $(#[$doc])*
            pub fn $name(mut self, $value: $ty) -> Self {
                self.$field = Some($value.into());
                self
            }
        )*
    };
}

impl OARStructureBuilder {
    const MAX_BATCH_SIZE: usize = 4096;

    /// Creates a new structure builder with the required layout detection model.
    ///
    /// # Arguments
    ///
    /// * `layout_detection_model` - Path to the layout detection model file
    pub fn new(layout_detection_model: impl Into<ModelSource>) -> Self {
        Self {
            layout_detection_model: layout_detection_model.into(),
            layout_model_name: None,
            text_layout_dir: None,
            document_orientation_model: None,
            document_rectification_model: None,
            region_detection_model: None,
            table_classification_model: None,
            table_orientation_model: None,
            table_cell_detection_model: None,
            table_cell_detection_type: None,
            table_structure_recognition_model: None,
            table_structure_recognition_type: None,
            table_structure_dict_path: None,
            wired_table_structure_model: None,
            wireless_table_structure_model: None,
            wired_table_cell_model: None,
            wireless_table_cell_model: None,
            // Defaults: wired=false (use cell detection), wireless=true (E2E mode)
            use_e2e_wired_table_rec: false,
            use_e2e_wireless_table_rec: true,
            use_wired_table_cells_trans_to_html: false,
            use_wireless_table_cells_trans_to_html: false,
            formula_recognition_model: None,
            formula_recognition_type: None,
            formula_tokenizer_path: None,
            formula_ort_session_config: None,
            seal_text_detection_model: None,
            text_detection_model: None,
            text_line_orientation_model: None,
            text_recognition_model: None,
            character_dict_path: None,
            line_recognizer: None,
            wired_table_structure_model_name: None,
            wireless_table_structure_model_name: None,
            wired_table_cell_model_name: None,
            wireless_table_cell_model_name: None,
            text_recognition_model_name: None,
            ort_session_config: None,
            layout_detection_config: None,
            table_classification_config: None,
            table_cell_detection_config: None,
            table_structure_recognition_config: None,
            formula_recognition_config: None,
            text_detection_config: None,
            text_detection_tiling: None,
            text_recognition_config: None,
            recognition_width_bucketing: false,
            image_batch_size: None,
            region_batch_size: None,
            gpu_memory_budget: None,
        }
    }

    /// Creates a PP-StructureV3-style document analysis pipeline.
    ///
    /// The preset combines the following models:
    /// PP-DocLayoutV4 layout detection, PP-OCRv6 Tiny text detection and
    /// recognition (the structure pipeline OCRs many small region crops, where
    /// the tiny recognizer's throughput wins and the larger layout and table
    /// models already dominate memory), PP-LCNet table classification,
    /// SLANeXt wired and SLANet+ wireless table structure recognition, and
    /// the Chinese table structure dictionary. Text detection uses the
    /// parameters of the PaddleX PP-StructureV3 pipeline (score 0.3, box 0.6,
    /// unclip 1.5, short side raised to 736, long side capped at 4000) with
    /// the 3000 candidates of the PP-OCRv6 model config; an explicit
    /// [`text_detection_config`](Self::text_detection_config) replaces them.
    /// With the `auto-download` feature
    /// the names resolve through
    /// the model registry; without it they resolve as local paths like any
    /// other model source. The returned builder is ordinary, so every setter
    /// can still override anything.
    ///
    /// ```no_run
    /// use oar_ocr::oarocr::OARStructureBuilder;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let structure = OARStructureBuilder::pp_structurev3().build()?;
    /// # let _ = structure;
    /// # Ok(())
    /// # }
    /// ```
    pub fn pp_structurev3() -> Self {
        use super::ocr::PpOcrV6Size;
        let size = PpOcrV6Size::Tiny;
        Self::new("pp-doclayoutv4.onnx")
            .layout_model_name("PP-DocLayoutV4")
            .with_ocr(
                size.detection_model(),
                size.recognition_model(),
                size.character_dict(),
            )
            .with_table_classification("pp-lcnet_x1_0_table_cls.onnx")
            .with_wired_table_structure("slanext_wired.onnx")
            .with_wireless_table_structure("slanet_plus.onnx")
            .table_structure_dict_path("table_structure_dict_ch.txt")
            .text_detection_config(TextDetectionConfig {
                score_threshold: 0.3,
                box_threshold: 0.6,
                unclip_ratio: 1.5,
                max_candidates: 3000,
                limit_side_len: Some(736),
                limit_type: Some(crate::processors::LimitType::Min),
                max_side_len: Some(4000),
            })
    }

    /// Load the OCRia-nano-1 preset from the upstream file names in a local directory.
    ///
    /// OCR runs first, as [`OAROCRBuilder::ocria_nano_from_dir`](super::OAROCRBuilder::ocria_nano_from_dir) sets it up. LayoutNet (`tablenet.onnx`) then groups the recognized lines into layout blocks and tables, treating the page as a 150 dpi scan. Of the builder's options only [`ort_session`](Self::ort_session) applies.
    ///
    /// ```no_run
    /// use oar_ocr::oarocr::OARStructureBuilder;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let structure = OARStructureBuilder::ocria_nano_from_dir("models/OCRia-nano-1").build()?;
    /// # let _ = structure;
    /// # Ok(())
    /// # }
    /// ```
    pub fn ocria_nano_from_dir(dir: impl AsRef<std::path::Path>) -> Self {
        let dir = dir.as_ref();
        let mut builder = Self::new(dir.join("tablenet.onnx"));
        builder.text_layout_dir = Some(dir.to_path_buf());
        builder
    }

    /// Run text detection on overlapping tiles of the resized detector input when its longer side exceeds the tile window.
    ///
    /// Off by default; see [`OAROCRBuilder::detection_tiling`](super::OAROCRBuilder::detection_tiling).
    pub fn text_detection_tiling(mut self, tiling: crate::oarocr::DetectionTiling) -> Self {
        self.text_detection_tiling = Some(tiling);
        self
    }

    /// Group dynamic-width CRNN inputs into 64-pixel widths to reuse convolution shapes.
    /// This is opt-in because additional right padding can change CTC scores and text.
    pub fn with_recognition_width_bucketing(mut self, enable: bool) -> Self {
        self.recognition_width_bucketing = enable;
        self
    }

    /// Sets whether to use end-to-end mode for wired table recognition.
    ///
    /// When enabled, cell detection model is skipped and only the table structure
    /// recognition model's cell output is used. When disabled, RT-DETR cell detection
    /// provides more precise cell bounding boxes.
    ///
    /// Default: `false` (use cell detection for wired tables)
    pub fn use_e2e_wired_table_rec(mut self, enabled: bool) -> Self {
        self.use_e2e_wired_table_rec = enabled;
        self
    }

    /// Sets whether to use end-to-end mode for wireless table recognition.
    ///
    /// When enabled, cell detection model is skipped and only the table structure
    /// recognition model's cell output is used. When disabled, RT-DETR cell detection
    /// provides more precise cell bounding boxes.
    ///
    /// Default: `true` (E2E mode for wireless tables)
    pub fn use_e2e_wireless_table_rec(mut self, enabled: bool) -> Self {
        self.use_e2e_wireless_table_rec = enabled;
        self
    }

    /// Enables PaddleX-compatible conversion of wired cell detections to HTML structure tokens.
    ///
    /// When enabled, wired tables can derive structure tokens directly from detected cell boxes,
    /// which is useful for parity testing with PaddleX `use_wired_table_cells_trans_to_html`.
    pub fn use_wired_table_cells_trans_to_html(mut self, enabled: bool) -> Self {
        self.use_wired_table_cells_trans_to_html = enabled;
        self
    }

    /// Enables PaddleX-compatible conversion of wireless cell detections to HTML structure tokens.
    ///
    /// When enabled, wireless tables can derive structure tokens directly from detected cell boxes,
    /// which is useful for parity testing with PaddleX `use_wireless_table_cells_trans_to_html`.
    pub fn use_wireless_table_cells_trans_to_html(mut self, enabled: bool) -> Self {
        self.use_wireless_table_cells_trans_to_html = enabled;
        self
    }

    /// Adds table cell detection to the pipeline.
    ///
    /// # Arguments
    ///
    /// * `model_path` - Path to the table cell detection model
    /// * `cell_type` - `"wired"`, `"wireless"`, or the corresponding [`TableType`]
    ///
    /// This replaces any model previously set for the same type with
    /// [`with_wired_table_cell_detection`](Self::with_wired_table_cell_detection)
    /// or [`with_wireless_table_cell_detection`](Self::with_wireless_table_cell_detection),
    /// for example one chosen by [`pp_structurev3`](Self::pp_structurev3).
    pub fn with_table_cell_detection(
        mut self,
        model_source: impl Into<ModelSource>,
        cell_type: impl AsRef<str>,
    ) -> Self {
        let cell_type = cell_type.as_ref().parse();
        match cell_type {
            Ok(TableType::Wired) => self.wired_table_cell_model = None,
            Ok(TableType::Wireless) => self.wireless_table_cell_model = None,
            _ => {}
        }
        self.table_cell_detection_model = Some(model_source.into());
        self.table_cell_detection_type = Some(cell_type);
        self
    }

    /// Adds table structure recognition to the pipeline.
    ///
    /// # Arguments
    ///
    /// * `model_path` - Path to the table structure recognition model
    /// * `table_type` - `"wired"`, `"wireless"`, or the corresponding [`TableType`]
    ///
    /// This component recognizes the structure of tables and outputs HTML. It
    /// replaces any model previously set for the same type with
    /// [`with_wired_table_structure`](Self::with_wired_table_structure) or
    /// [`with_wireless_table_structure`](Self::with_wireless_table_structure),
    /// for example one chosen by [`pp_structurev3`](Self::pp_structurev3).
    pub fn with_table_structure_recognition(
        mut self,
        model_source: impl Into<ModelSource>,
        table_type: impl AsRef<str>,
    ) -> Self {
        let table_type = table_type.as_ref().parse();
        match table_type {
            Ok(TableType::Wired) => self.wired_table_structure_model = None,
            Ok(TableType::Wireless) => self.wireless_table_structure_model = None,
            _ => {}
        }
        self.table_structure_recognition_model = Some(model_source.into());
        self.table_structure_recognition_type = Some(table_type);
        self
    }

    /// Adds formula recognition to the pipeline.
    ///
    /// # Arguments
    ///
    /// * `model_path` - Path to the formula recognition model
    /// * `tokenizer_path` - Path to the tokenizer JSON file
    /// * `model_type` - `"pp_formulanet"`, `"unimernet"`, or the corresponding
    ///   [`FormulaModelKind`]
    ///
    /// This component recognizes mathematical formulas and outputs LaTeX.
    pub fn with_formula_recognition(
        mut self,
        model_source: impl Into<ModelSource>,
        tokenizer_path: impl Into<PathBuf>,
        model_type: impl AsRef<str>,
    ) -> Self {
        self.formula_recognition_model = Some(model_source.into());
        self.formula_tokenizer_path = Some(tokenizer_path.into());
        self.formula_recognition_type = Some(model_type.as_ref().parse());
        self
    }

    /// Integrates OCR into the pipeline for text extraction.
    ///
    /// # Arguments
    ///
    /// * `text_detection_model` - Text detection model: a path or raw model bytes
    /// * `text_recognition_model` - Text recognition model: a path or raw model bytes
    /// * `character_dict_path` - Path to the character dictionary file
    pub fn with_ocr(
        mut self,
        text_detection_model: impl Into<ModelSource>,
        text_recognition_model: impl Into<ModelSource>,
        character_dict_path: impl Into<PathBuf>,
    ) -> Self {
        self.text_detection_model = Some(text_detection_model.into());
        self.text_recognition_model = Some(text_recognition_model.into());
        self.character_dict_path = Some(character_dict_path.into());
        self.line_recognizer = None;
        self
    }

    /// Replaces the text recognition stage with an external [`TextLineRecognizer`].
    ///
    /// The external recognizer supplies its own preprocessing, inference, and
    /// decoding. Any previously configured ONNX recognition model and character
    /// dictionary are cleared and will not be loaded. Pair with a preset such as
    /// [`Self::pp_structurev3`] or configure a detector via
    /// [`Self::with_text_detection`].
    pub fn with_line_recognizer(mut self, recognizer: impl TextLineRecognizer + 'static) -> Self {
        self.line_recognizer = Some(PendingLineRecognizer(Arc::new(recognizer)));
        self.text_recognition_model = None;
        self.character_dict_path = None;
        self
    }

    optional_setters! {
        /// Sets the ONNX Runtime session configuration.
        ///
        /// This configuration will be applied to all models in the pipeline.
        ort_session(config: OrtSessionConfig) => ort_session_config;

        /// Sets a GPU memory budget in bytes without selecting a device.
        ///
        /// With `g = floor(bytes / GiB)`, image batches use `clamp(2*g - 6, 1, 8)`
        /// and text-region batches use `clamp(12*g - 28, 4, 64)`, saturating negative
        /// values at zero. Thus 4 GiB gives 2/20, and 8 GiB or more gives 8/64.
        /// Explicit batch sizes take precedence. CUDA sessions cap each arena at half
        /// the budget and default to idle memory recovery and SameAsRequested growth.
        /// Existing smaller limits and explicit arena settings are retained. This is a tuning hint, not a device-wide cap:
        /// other sessions, weights, and driver allocations also consume memory.
        gpu_memory_budget(bytes: usize) => gpu_memory_budget;

        /// Sets the layout detection model configuration.
        layout_detection_config(config: LayoutDetectionConfig) => layout_detection_config;

        /// Overrides the built-in layout model preset used to configure preprocessing/postprocessing.
        ///
        /// This is useful when the ONNX file name alone is not enough to infer the correct
        /// model family. Preset names are matched case- and separator-insensitively
        /// (`-` and `_` are interchangeable), so `PP-DocLayout_plus-L` and
        /// `pp_doclayout_plus_l` are equivalent. Supported presets:
        /// - `PP-DocLayout_plus-L` (default)
        /// - `PP-DocLayout-S`, `PP-DocLayout-M`, `PP-DocLayout-L`
        /// - `PP-DocLayoutV2`, `PP-DocLayoutV3`, `PP-DocLayoutV4`
        /// - `PP-DocBlockLayout`
        /// - `PicoDet_layout_1x`, `PicoDet_layout_1x_table`
        /// - `PicoDet-S_layout_3cls`, `PicoDet-L_layout_3cls`
        /// - `PicoDet-S_layout_17cls`, `PicoDet-L_layout_17cls`
        /// - `RT-DETR-H_layout_3cls`, `RT-DETR-H_layout_17cls`
        ///
        /// An unrecognized name logs a warning and falls back to the default preset.
        layout_model_name(name: impl Into<String>) => layout_model_name;

        /// Selects the wired table structure model's input size and box normalization.
        /// An explicit name takes precedence over the filename and the table type.
        /// Use `SLANeXt_wired`, `SLANeXt_wireless`, `SLANet` or `SLANet_plus`.
        wired_table_structure_model_name(name: impl Into<String>) => wired_table_structure_model_name;

        /// Selects the wireless table structure model's input size and box normalization.
        /// See [`Self::wired_table_structure_model_name`] for supported names.
        wireless_table_structure_model_name(name: impl Into<String>) => wireless_table_structure_model_name;

        /// Sets the reported model name for the wired table cell detector
        /// (e.g. `RT-DETR-L_wired_table_cell_det`). Identification metadata only.
        wired_table_cell_model_name(name: impl Into<String>) => wired_table_cell_model_name;

        /// Sets the reported model name for the wireless table cell detector
        /// (e.g. `RT-DETR-L_wireless_table_cell_det`). Identification metadata only.
        wireless_table_cell_model_name(name: impl Into<String>) => wireless_table_cell_model_name;

        /// Sets the reported model name for the text recognizer
        /// (e.g. `PP-OCRv5_server_rec`). Identification metadata only: recognition
        /// behavior is driven by the config, dictionary, and the ONNX model.
        text_recognition_model_name(name: impl Into<String>) => text_recognition_model_name;

        /// Sets the batch size for image-level processing.
        ///
        /// Controls how many pages are processed together by image-level stages such as
        /// layout detection, region detection, and OCR text detection. When unset, CPU
        /// execution uses `1`; explicitly configured accelerators retain adapter defaults.
        image_batch_size(size: usize) => image_batch_size;

        /// Sets the batch size for region-level processing (text recognition).
        ///
        /// Controls how many text regions are processed together during OCR recognition.
        /// When unset, CPU execution uses `16` for PP-OCRv6 Tiny and `4` for other
        /// recognizers; explicitly configured accelerators retain their larger
        /// throughput-oriented default.
        region_batch_size(size: usize) => region_batch_size;

        /// Adds document orientation detection to the pipeline.
        ///
        /// This component detects and corrects document rotation (0°, 90°, 180°, 270°).
        /// Should be run before other processing for best results.
        with_document_orientation(model_source: impl Into<ModelSource>) => document_orientation_model;

        /// Adds document rectification to the pipeline.
        ///
        /// This component corrects document distortion and perspective issues.
        /// Should be run after orientation detection if both are enabled.
        with_document_rectification(model_source: impl Into<ModelSource>) => document_rectification_model;

        /// Adds region detection to the pipeline (PP-DocBlockLayout).
        ///
        /// This component detects document regions (columns, blocks) for hierarchical
        /// layout ordering. Region blocks provide grouping information for improved
        /// reading order within multi-column or complex layouts.
        ///
        /// # PP-StructureV3 Integration
        ///
        /// When enabled, the pipeline uses region detection results to:
        /// 1. Group layout elements by their parent regions
        /// 2. Apply XY-cut ordering within each region
        /// 3. Order regions based on their relative positions
        with_region_detection(model_source: impl Into<ModelSource>) => region_detection_model;

        /// Adds seal text detection to the pipeline.
        ///
        /// This component detects circular/curved seal and stamp text regions.
        /// Seal regions will be included in the layout elements.
        with_seal_text_detection(model_source: impl Into<ModelSource>) => seal_text_detection_model;

        /// Adds table classification to the pipeline.
        ///
        /// This component classifies tables as wired or wireless.
        with_table_classification(model_source: impl Into<ModelSource>) => table_classification_model;

        /// Sets the table classification configuration.
        table_classification_config(config: TableClassificationConfig) => table_classification_config;

        /// Adds table orientation detection to the pipeline.
        ///
        /// This component detects if tables are rotated (0°, 90°, 180°, 270°) and corrects them
        /// before structure recognition. Uses the same model as document orientation detection
        /// (PP-LCNet_x1_0_doc_ori).
        ///
        /// # Arguments
        ///
        /// * `model_path` - Path to the orientation classification model (same as document orientation)
        with_table_orientation(model_source: impl Into<ModelSource>) => table_orientation_model;

        /// Sets the table cell detection configuration.
        table_cell_detection_config(config: TableCellDetectionConfig) => table_cell_detection_config;

        /// Sets the dictionary path for table structure recognition.
        ///
        /// The dictionary file should match the model type:
        /// - `table_structure_dict_ch.txt` for Chinese
        /// - `table_structure_dict.txt` for English
        /// - `table_master_structure_dict.txt` for extended tags
        table_structure_dict_path(path: impl Into<PathBuf>) => table_structure_dict_path;

        /// Sets the table structure recognition configuration.
        table_structure_recognition_config(config: TableStructureRecognitionConfig) => table_structure_recognition_config;

        /// Adds wired table structure recognition model.
        ///
        /// When both wired and wireless models are configured along with table classification,
        /// the system automatically selects the appropriate model based on classification results.
        with_wired_table_structure(model_source: impl Into<ModelSource>) => wired_table_structure_model;

        /// Adds wireless table structure recognition model.
        ///
        /// When both wired and wireless models are configured along with table classification,
        /// the system automatically selects the appropriate model based on classification results.
        with_wireless_table_structure(model_source: impl Into<ModelSource>) => wireless_table_structure_model;

        /// Adds wired table cell detection model.
        ///
        /// When both wired and wireless models are configured along with table classification,
        /// the system automatically selects the appropriate model based on classification results.
        with_wired_table_cell_detection(model_source: impl Into<ModelSource>) => wired_table_cell_model;

        /// Adds wireless table cell detection model.
        ///
        /// When both wired and wireless models are configured along with table classification,
        /// the system automatically selects the appropriate model based on classification results.
        with_wireless_table_cell_detection(model_source: impl Into<ModelSource>) => wireless_table_cell_model;

        /// Sets the formula recognition configuration.
        formula_recognition_config(config: FormulaRecognitionConfig) => formula_recognition_config;

        /// Sets an ONNX Runtime session configuration only for formula recognition.
        /// Overrides the default CPU isolation of PP-FormulaNet when the pipeline
        /// uses CUDA or TensorRT without CUDA_LAUNCH_BLOCKING=1.
        formula_ort_session(config: OrtSessionConfig) => formula_ort_session_config;

        /// Adds text detection to the OCR pipeline without selecting an ONNX
        /// recognizer. Combine with [`Self::with_line_recognizer`] to pair a
        /// classic detector with an external line recognizer.
        with_text_detection(model_source: impl Into<ModelSource>) => text_detection_model;

        /// Adds text line orientation detection to the OCR pipeline.
        ///
        /// This component detects whether text lines are upright (0°) or inverted (180°),
        /// which helps improve OCR accuracy for documents with mixed text orientations.
        ///
        /// # PP-StructureV3 Integration
        ///
        /// When enabled, detected text lines are classified before recognition:
        /// - Lines classified as 180° rotated are flipped before OCR
        /// - This improves accuracy for documents scanned upside-down or with mixed orientations
        with_text_line_orientation(model_source: impl Into<ModelSource>) => text_line_orientation_model;

        /// Sets the text detection configuration.
        text_detection_config(config: TextDetectionConfig) => text_detection_config;

        /// Sets the text recognition configuration.
        text_recognition_config(config: TextRecognitionConfig) => text_recognition_config;
    }

    /// Builds the structure analyzer runtime.
    ///
    /// This method instantiates all adapters and returns a ready-to-use structure analyzer.
    pub fn build(mut self) -> Result<OARStructure, OCRError> {
        if let Some(dir) = &self.text_layout_dir {
            let mut ocr = super::ocr::OAROCRBuilder::ocria_nano_from_dir(dir);
            if let Some(recognizer) = self.line_recognizer.take() {
                ocr = ocr.with_line_recognizer(recognizer);
            }
            if let Some(config) = &self.ort_session_config {
                ocr = ocr.ort_session(config.clone());
            }
            let layout_net = crate::models::layout_net::LayoutNetModel::new(
                resolve_model_source(&self.layout_detection_model)?,
                self.ort_session_config
                    .clone()
                    .map(OrtSessionConfig::resolve_auto),
            )?;
            let structure = super::text_layout::TextLayoutStructure {
                ocr: ocr.build()?,
                layout_net,
            };
            return Ok(OARStructure {
                inner: StructureKind::TextLayout(Box::new(structure)),
            });
        }
        for (component, selection) in [
            ("table_cell_detection", &self.table_cell_detection_type),
            (
                "table_structure_recognition",
                &self.table_structure_recognition_type,
            ),
        ] {
            match selection {
                Some(Err(message)) => {
                    return Err(OCRError::config_error_detailed(component, message.clone()));
                }
                Some(Ok(TableType::Unknown)) => {
                    return Err(OCRError::config_error_detailed(
                        component,
                        "'unknown' is not valid when selecting a table model".to_string(),
                    ));
                }
                _ => {}
            }
        }
        if let Some(Err(message)) = self.formula_recognition_type.as_ref() {
            return Err(OCRError::config_error_detailed(
                "formula_recognition",
                message.clone(),
            ));
        }

        if let Some(size) = self.image_batch_size {
            Self::validate_batch_size("image_batch_size", size)?;
        }
        if let Some(size) = self.region_batch_size {
            Self::validate_batch_size("region_batch_size", size)?;
        }

        self.ort_session_config = self.ort_session_config.map(OrtSessionConfig::resolve_auto);
        self.formula_ort_session_config = self
            .formula_ort_session_config
            .map(OrtSessionConfig::resolve_auto);

        // The structure pipeline keeps a dozen CUDA sessions resident, each with
        // its own memory arena sized to the largest crop it has seen; together
        // they reach ~19 GB on a multi-page PDF and OOM 16 GB cards. Returning
        // idle arena memory after each run keeps the peak near 9 GB with
        // byte-identical output, so it is the default here unless the caller
        // chose explicitly.
        for mut config in [
            self.ort_session_config.as_mut(),
            self.formula_ort_session_config.as_mut(),
        ] {
            if let Some(cfg) = config.as_deref_mut() {
                default_arena_shrinkage(cfg);
            }
            apply_gpu_memory_budget(config, self.gpu_memory_budget)?;
        }

        // Resolve every model/dict/tokenizer path through the auto-download
        // cache when the `auto-download` feature is enabled. With the feature
        // off these calls are infallible no-ops.
        self.layout_detection_model = resolve_model_source(&self.layout_detection_model)?;
        fn resolve_opt_path(p: &mut Option<PathBuf>) -> Result<(), OCRError> {
            if let Some(path) = p {
                *path = resolve_model_path(path)?;
            }
            Ok(())
        }
        fn resolve_opt_source(s: &mut Option<ModelSource>) -> Result<(), OCRError> {
            if let Some(source) = s {
                *source = resolve_model_source(source)?;
            }
            Ok(())
        }
        resolve_opt_source(&mut self.document_orientation_model)?;
        resolve_opt_source(&mut self.document_rectification_model)?;
        resolve_opt_source(&mut self.region_detection_model)?;
        resolve_opt_source(&mut self.table_classification_model)?;
        resolve_opt_source(&mut self.table_orientation_model)?;
        resolve_opt_source(&mut self.table_cell_detection_model)?;
        resolve_opt_source(&mut self.table_structure_recognition_model)?;
        resolve_opt_path(&mut self.table_structure_dict_path)?;
        resolve_opt_source(&mut self.wired_table_structure_model)?;
        resolve_opt_source(&mut self.wireless_table_structure_model)?;
        resolve_opt_source(&mut self.wired_table_cell_model)?;
        resolve_opt_source(&mut self.wireless_table_cell_model)?;
        resolve_opt_source(&mut self.formula_recognition_model)?;
        resolve_opt_path(&mut self.formula_tokenizer_path)?;
        resolve_opt_source(&mut self.seal_text_detection_model)?;
        resolve_opt_source(&mut self.text_detection_model)?;
        resolve_opt_source(&mut self.text_line_orientation_model)?;
        resolve_opt_source(&mut self.text_recognition_model)?;
        resolve_opt_path(&mut self.character_dict_path)?;

        let cpu_region_batch_size = if self.line_recognizer.is_some() {
            8
        } else {
            default_cpu_region_batch_size(
                self.text_recognition_model.as_ref(),
                self.text_recognition_model_name.as_deref(),
            )
        };
        (self.image_batch_size, self.region_batch_size) = resolve_device_batch_sizes(
            self.ort_session_config.as_ref(),
            self.image_batch_size,
            self.region_batch_size,
            1,
            cpu_region_batch_size,
            self.gpu_memory_budget,
        );

        let char_dict = self
            .character_dict_path
            .as_ref()
            .map(|path| {
                std::fs::read_to_string(path).map_err(|e| OCRError::InvalidInput {
                    message: format!(
                        "Failed to read character dictionary from '{}': {e}",
                        path.display()
                    ),
                })
            })
            .transpose()?;

        let ort = self.ort_session_config.as_ref();
        let document_orientation_adapter = self
            .document_orientation_model
            .as_ref()
            .map(|src| {
                let mut b = DocumentOrientationPredictor::builder();
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(src)
            })
            .transpose()?;
        let rectification_adapter = self
            .document_rectification_model
            .as_ref()
            .map(|src| {
                let mut b = DocumentRectificationPredictor::builder();
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(src)
            })
            .transpose()?;

        let model = self
            .layout_model_name
            .as_deref()
            .map(layout_model_config_for)
            .unwrap_or_else(LayoutModelConfig::pp_doclayout_plus_l);
        let config = self
            .layout_detection_config
            .unwrap_or_else(|| default_layout_detection_config(&model.model_name));
        let mut layout_builder = LayoutDetectionPredictor::builder()
            .model_config(model)
            .with_config(config);
        if let Some(ort) = ort {
            layout_builder = layout_builder.with_ort_config(ort.clone());
        }
        let layout_detection_adapter = layout_builder.build(&self.layout_detection_model)?;

        let region_detection_adapter = self
            .region_detection_model
            .as_ref()
            .map(|src| {
                // PP-DocBlockLayout is the region detector for every preset.
                let cfg = LayoutDetectionConfig {
                    class_merge_modes: Some([("region".to_string(), MergeBboxMode::Small)].into()),
                    ..Default::default()
                };
                let mut b = LayoutDetectionPredictor::builder()
                    .model_config(LayoutModelConfig::pp_docblocklayout())
                    .with_config(cfg);
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(src)
            })
            .transpose()?;

        let table_classification_adapter = self
            .table_classification_model
            .as_ref()
            .map(|source| {
                let mut b = TableClassificationPredictor::builder();
                if let Some(cfg) = &self.table_classification_config {
                    b = b.with_config(cfg.clone());
                }
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(source)
            })
            .transpose()?;

        let table_orientation_adapter = self
            .table_orientation_model
            .as_ref()
            .map(|src| {
                let mut b = DocumentOrientationPredictor::builder();
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(src)
            })
            .transpose()?;

        let build_cells = |source: Option<&ModelSource>, kind, name: Option<&String>| {
            source
                .map(|source| {
                    let mut model = if kind == TableType::Wireless {
                        TableCellModelConfig::rtdetr_l_wireless_table_cell_det()
                    } else {
                        TableCellModelConfig::rtdetr_l_wired_table_cell_det()
                    };
                    if let Some(name) = name {
                        model.model_name.clone_from(name);
                    }
                    let mut b = TableCellDetectionPredictor::builder().model_config(model);
                    if let Some(cfg) = &self.table_cell_detection_config {
                        b = b.with_config(cfg.clone());
                    }
                    if let Some(ort) = ort {
                        b = b.with_ort_config(ort.clone());
                    }
                    b.build(source)
                })
                .transpose()
        };
        // Invalid kinds were rejected before model resolution.
        let table_kind = |selection: Option<&Result<TableType, String>>| {
            selection
                .and_then(|kind| kind.as_ref().ok())
                .copied()
                .unwrap_or(TableType::Wired)
        };
        let table_cell_detection_adapter = build_cells(
            self.table_cell_detection_model.as_ref(),
            table_kind(self.table_cell_detection_type.as_ref()),
            None,
        )?;

        let build_structure = |source: Option<&ModelSource>,
                               kind,
                               name: Option<&String>,
                               component| {
            const MISSING_DICT: &str = "Dictionary path is required. Call table_structure_dict_path() when enabling table structure recognition.";
            source
                .map(|source| {
                    let dict = self.table_structure_dict_path.as_ref().ok_or_else(|| {
                        OCRError::config_error_detailed(component, MISSING_DICT.to_string())
                    })?;
                    let mut builder = if kind == TableType::Wireless {
                        TableStructureRecognitionPredictorBuilder::wireless()
                    } else {
                        TableStructureRecognitionPredictorBuilder::wired()
                    }
                    .dict_path(dict);
                    if let Some(name) = name {
                        builder = builder.model_name(name);
                    }
                    if let Some(cfg) = &self.table_structure_recognition_config {
                        builder = builder.with_config(cfg.clone());
                    }
                    if let Some(ort) = ort {
                        builder = builder.with_ort_config(ort.clone());
                    }
                    builder.build(source)
                })
                .transpose()
        };
        let table_structure_recognition_adapter = build_structure(
            self.table_structure_recognition_model.as_ref(),
            table_kind(self.table_structure_recognition_type.as_ref()),
            None,
            "table_structure_recognition",
        )?;
        let wired_table_structure_adapter = build_structure(
            self.wired_table_structure_model.as_ref(),
            TableType::Wired,
            self.wired_table_structure_model_name.as_ref(),
            "wired_table_structure",
        )?;
        let wireless_table_structure_adapter = build_structure(
            self.wireless_table_structure_model.as_ref(),
            TableType::Wireless,
            self.wireless_table_structure_model_name.as_ref(),
            "wireless_table_structure",
        )?;
        let wired_table_cell_adapter = build_cells(
            self.wired_table_cell_model.as_ref(),
            TableType::Wired,
            self.wired_table_cell_model_name.as_ref(),
        )?;
        let wireless_table_cell_adapter = build_cells(
            self.wireless_table_cell_model.as_ref(),
            TableType::Wireless,
            self.wireless_table_cell_model_name.as_ref(),
        )?;
        let formula_recognition_adapter = self
            .formula_recognition_model
            .as_ref()
            .map(|source| {
                let tokenizer = self.formula_tokenizer_path.as_ref().ok_or_else(|| {
                    OCRError::config_error_detailed(
                        "formula_recognition",
                        "Tokenizer path is required for formula recognition".to_string(),
                    )
                })?;
                let kind = self
                    .formula_recognition_type
                    .as_ref()
                    .and_then(|kind| kind.as_ref().ok())
                    .copied()
                    .ok_or_else(|| {
                        OCRError::config_error_detailed(
                            "formula_recognition",
                            "Formula model kind is required".to_string(),
                        )
                    })?;
                let mut builder = FormulaRecognitionPredictor::builder()
                    .model_kind(kind)
                    .tokenizer_path(tokenizer);
                if let Some(config) = &self.formula_recognition_config {
                    builder = builder.with_config(config.clone());
                }
                if let Some(session) = formula_session(
                    kind,
                    self.formula_ort_session_config.take(),
                    ort,
                    std::env::var("CUDA_LAUNCH_BLOCKING").as_deref() == Ok("1"),
                ) {
                    builder = builder.with_ort_config(session);
                }
                builder.build(source)
            })
            .transpose()?;
        let seal_text_detection_adapter = self
            .seal_text_detection_model
            .as_ref()
            .map(|src| {
                let mut b = SealTextDetectionPredictor::builder();
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(src)
            })
            .transpose()?;

        // Build text detection predictor if enabled.
        //
        // PP-StructureV3 overall OCR uses DB preprocess with:
        // - limit_side_len=736
        // - limit_type="min"
        // - max_side_limit=4000
        // We fill these defaults here (only for the structure pipeline) unless the caller
        // explicitly overrides them via `text_detection_config`.
        let text_detection_adapter = if let Some(ref model_path) = self.text_detection_model {
            let mut builder = TextDetectionPredictor::builder();

            // Table-heavy documents are sensitive to detection fragmentation.
            // Match PaddleX's lower table-scene threshold when users don't override config.
            let has_table_pipeline = self.table_classification_model.is_some()
                || self.table_structure_recognition_model.is_some()
                || self.wired_table_structure_model.is_some()
                || self.wireless_table_structure_model.is_some()
                || self.table_cell_detection_model.is_some()
                || self.wired_table_cell_model.is_some()
                || self.wireless_table_cell_model.is_some();
            let mut effective_cfg = self.text_detection_config.unwrap_or_else(|| {
                let mut config = TextDetectionConfig::default();
                if has_table_pipeline {
                    config.box_threshold = 0.4;
                }
                config
            });

            effective_cfg.limit_side_len.get_or_insert(736);
            effective_cfg
                .limit_type
                .get_or_insert(crate::processors::LimitType::Min);
            effective_cfg.max_side_len.get_or_insert(4000);
            builder = builder.with_config(effective_cfg);
            if let Some(tiling) = self.text_detection_tiling {
                builder = builder.tiling(tiling);
            }
            if let Some(ort) = ort {
                builder = builder.with_ort_config(ort.clone());
            }

            Some(builder.build(model_path)?)
        } else {
            None
        };

        let text_line_orientation_adapter = self
            .text_line_orientation_model
            .as_ref()
            .map(|src| {
                let mut b = TextLineOrientationPredictor::builder();
                if let Some(ort) = ort {
                    b = b.with_ort_config(ort.clone());
                }
                b.build(src)
            })
            .transpose()?;

        // Build text recognition predictor if enabled
        let text_recognition_adapter = if let Some(recognizer) = self.line_recognizer.take() {
            Some(StructureTextRecognizer::External(recognizer.0))
        } else if let Some(ref model_path) = self.text_recognition_model {
            let dict = char_dict.ok_or_else(|| OCRError::InvalidInput {
                message: "Character dictionary is required for text recognition".to_string(),
            })?;

            let char_vec: Vec<String> = dict.lines().map(|s| s.to_string()).collect();

            let mut builder = TextRecognitionPredictor::builder()
                .with_width_bucketing(self.recognition_width_bucketing)
                .character_dict(char_vec);
            if let Some(cfg) = &self.text_recognition_config {
                builder = builder.with_config(cfg.clone());
            }
            if let Some(ort) = ort {
                builder = builder.with_ort_config(ort.clone());
            }

            Some(StructureTextRecognizer::Onnx(Box::new(
                builder.build(model_path)?,
            )))
        } else {
            None
        };

        let pipeline = StructurePipeline {
            document_orientation_adapter,
            rectification_adapter,
            layout_detection_adapter,
            region_detection_adapter,
            tables: super::table_analyzer::TableAnalyzer {
                table_classification_adapter,
                table_orientation_adapter,
                table_cell_detection_adapter,
                table_structure_recognition_adapter,
                wired_table_structure_adapter,
                wireless_table_structure_adapter,
                wired_table_cell_adapter,
                wireless_table_cell_adapter,
                use_e2e_wired_table_rec: self.use_e2e_wired_table_rec,
                use_e2e_wireless_table_rec: self.use_e2e_wireless_table_rec,
                use_wired_table_cells_trans_to_html: self.use_wired_table_cells_trans_to_html,
                use_wireless_table_cells_trans_to_html: self.use_wireless_table_cells_trans_to_html,
            },
            formula_recognition_adapter,
            seal_text_detection_adapter,
            text_detection_adapter,
            text_line_orientation_adapter,
            text_recognition_adapter,
            image_batch_size: self.image_batch_size,
            region_batch_size: self.region_batch_size,
        };

        Ok(OARStructure {
            inner: StructureKind::Detection(Box::new(DetectionStructure { pipeline })),
        })
    }

    fn validate_batch_size(field: &str, size: usize) -> Result<(), OCRError> {
        if size == 0 || size > Self::MAX_BATCH_SIZE {
            return Err(OCRError::validation_error(
                "OARStructureBuilder",
                field,
                &format!("1..={}", Self::MAX_BATCH_SIZE),
                &size.to_string(),
            ));
        }

        Ok(())
    }
}

/// Runtime for document structure analysis.
///
/// This struct represents a configured and ready-to-use document structure analyzer.
#[derive(Debug)]
pub struct OARStructure {
    inner: StructureKind,
}

#[derive(Debug)]
enum StructureKind {
    /// Layout detection on the page image, then OCR and table models per region.
    Detection(Box<DetectionStructure>),
    /// OCR first, then a layout model over the recognized lines.
    TextLayout(Box<super::text_layout::TextLayoutStructure>),
}

/// A [`StructureResult`] with the page geometry of layout models that
/// predict it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StructureDetailedResult {
    /// The analyzed page.
    pub structure: StructureResult,
    /// The page deformation predicted by the layout model (PP-DocLayoutV4's
    /// `warp_params`); `None` for layout models without a deformation head and
    /// for text-first layout.
    pub page_deformation: Option<PageDeformation>,
}

impl OARStructure {
    /// Analyzes document page images, returning one result per image in input order.
    ///
    /// This is [`predict_images`](Self::predict_images) stopping at the first page that fails.
    pub fn predict(&self, images: &[image::RgbImage]) -> Result<Vec<StructureResult>, OCRError> {
        self.predict_images(images).into_iter().collect()
    }

    /// Analyzes owned document page images without copying page pixel buffers.
    ///
    /// This is [`predict_images_owned`](Self::predict_images_owned) returning the first error in
    /// input order.
    pub fn predict_owned(
        &self,
        images: Vec<image::RgbImage>,
    ) -> Result<Vec<StructureResult>, OCRError> {
        self.predict_images_owned(images).into_iter().collect()
    }

    /// Loads an image file and analyzes it, recording the path in the result's `input_path`.
    pub fn predict_path(
        &self,
        image_path: impl Into<PathBuf>,
    ) -> Result<StructureResult, OCRError> {
        self.predict_path_detailed(image_path)
            .map(|result| result.structure)
    }

    /// [`predict_path`](Self::predict_path), also returning the predicted page deformation.
    pub fn predict_path_detailed(
        &self,
        image_path: impl Into<PathBuf>,
    ) -> Result<StructureDetailedResult, OCRError> {
        let image_path = image_path.into();
        let image = crate::utils::load_image(&image_path)?;
        let mut result = self.predict_image_owned_detailed(image)?;
        result.structure.input_path = std::sync::Arc::from(image_path.to_string_lossy().as_ref());
        Ok(result)
    }

    /// Analyzes the structure of a single document image.
    pub fn predict_image(&self, image: &image::RgbImage) -> Result<StructureResult, OCRError> {
        self.predict_image_detailed(image)
            .map(|result| result.structure)
    }

    /// Analyzes the structure of a single owned document image without copying its pixel buffer.
    pub fn predict_image_owned(&self, image: image::RgbImage) -> Result<StructureResult, OCRError> {
        self.predict_image_owned_detailed(image)
            .map(|result| result.structure)
    }

    /// [`predict_image`](Self::predict_image), also returning the predicted
    /// page deformation.
    pub fn predict_image_detailed(
        &self,
        image: &image::RgbImage,
    ) -> Result<StructureDetailedResult, OCRError> {
        match &self.inner {
            StructureKind::Detection(structure) => structure
                .predict_images_from_iter(std::iter::once(image.clone()), false)
                .pop()
                .expect("one result per input page"),
            StructureKind::TextLayout(structure) => {
                structure
                    .predict_image(image)
                    .map(|structure| StructureDetailedResult {
                        structure,
                        page_deformation: None,
                    })
            }
        }
    }

    /// [`predict_image_owned`](Self::predict_image_owned), also returning the predicted
    /// page deformation.
    pub fn predict_image_owned_detailed(
        &self,
        image: image::RgbImage,
    ) -> Result<StructureDetailedResult, OCRError> {
        match &self.inner {
            StructureKind::Detection(structure) => structure
                .predict_images_from_iter(std::iter::once(image), false)
                .pop()
                .expect("one result per input page"),
            StructureKind::TextLayout(structure) => {
                structure
                    .predict_image_owned(image)
                    .map(|structure| StructureDetailedResult {
                        structure,
                        page_deformation: None,
                    })
            }
        }
    }

    /// Analyzes multiple document page images with configured batching.
    ///
    /// Image-level stages are chunked according to `image_batch_size` when
    /// configured, otherwise the layout adapter's recommended batch size is used.
    /// ONNX recognition batches can span pages. External line recognizers
    /// receive crops from one page per call so failures stay local to that page.
    /// Both use `region_batch_size` when configured. The OCRia-nano-1 preset
    /// reads pages one at a time.
    ///
    /// Per-page errors are returned individually so that a failure on one page does
    /// not abort the remaining pages.
    pub fn predict_images(
        &self,
        images: &[image::RgbImage],
    ) -> Vec<Result<StructureResult, OCRError>> {
        self.predict_images_detailed(images)
            .into_iter()
            .map(|result| result.map(|result| result.structure))
            .collect()
    }

    /// [`predict_images`](Self::predict_images) taking owned page images without copying pixel
    /// buffers.
    pub fn predict_images_owned(
        &self,
        images: Vec<image::RgbImage>,
    ) -> Vec<Result<StructureResult, OCRError>> {
        self.predict_images_owned_detailed(images)
            .into_iter()
            .map(|result| result.map(|result| result.structure))
            .collect()
    }

    /// [`predict_images`](Self::predict_images), also returning each page's
    /// predicted deformation.
    pub fn predict_images_detailed(
        &self,
        images: &[image::RgbImage],
    ) -> Vec<Result<StructureDetailedResult, OCRError>> {
        match &self.inner {
            StructureKind::Detection(structure) => {
                structure.predict_images_from_iter(images.iter().cloned(), true)
            }
            StructureKind::TextLayout(structure) => images
                .iter()
                .enumerate()
                .map(|(index, image)| {
                    let mut structure = structure.predict_image(image)?;
                    structure.index = index;
                    Ok(StructureDetailedResult {
                        structure,
                        page_deformation: None,
                    })
                })
                .collect(),
        }
    }

    /// [`predict_images_owned`](Self::predict_images_owned), also returning each page's
    /// predicted deformation.
    pub fn predict_images_owned_detailed(
        &self,
        images: Vec<image::RgbImage>,
    ) -> Vec<Result<StructureDetailedResult, OCRError>> {
        match &self.inner {
            StructureKind::Detection(structure) => structure.predict_images_from_iter(images, true),
            StructureKind::TextLayout(structure) => images
                .into_iter()
                .enumerate()
                .map(|(index, image)| {
                    let mut structure = structure.predict_image_owned(image)?;
                    structure.index = index;
                    Ok(StructureDetailedResult {
                        structure,
                        page_deformation: None,
                    })
                })
                .collect(),
        }
    }
}

/// The detection-first structure pipeline.
#[derive(Debug)]
struct DetectionStructure {
    pipeline: StructurePipeline,
}

/// Intermediate result from preprocessing and layout detection for a single page.
/// Produced by `DetectionStructure::preprocess_page` and consumed by `complete_page`.
struct PreparedPage {
    original_image: std::sync::Arc<image::RgbImage>,
    current_image: std::sync::Arc<image::RgbImage>,
    orientation_angle: Option<f32>,
    rectified_img: Option<std::sync::Arc<image::RgbImage>>,
    rotation: Option<crate::oarocr::preprocess::OrientationCorrection>,
    layout_elements: Vec<crate::domain::structure::LayoutElement>,
    detected_region_blocks: Option<Vec<crate::domain::structure::RegionBlock>>,
    text_regions: Vec<crate::oarocr::TextRegion>,
    page_deformation: Option<PageDeformation>,
}

impl DetectionStructure {
    fn intersection_box(b1: &BoundingBox, b2: &BoundingBox, min_size: f32) -> Option<BoundingBox> {
        let (x, y, right, bottom) = super::stitching::overlap_bounds(b1, b2, min_size)?;
        Some(BoundingBox::from_coords(x, y, right, bottom))
    }

    fn finish_layout_elements(layout_elements: &mut Vec<crate::domain::structure::LayoutElement>) {
        if layout_elements.len() > 1 {
            let removed = crate::domain::structure::remove_overlapping_layout_elements(
                layout_elements,
                LAYOUT_OVERLAP_IOU_THRESHOLD,
            );
            if removed > 0 {
                tracing::info!(
                    "Removing {} overlapping layout elements (threshold={})",
                    removed,
                    LAYOUT_OVERLAP_IOU_THRESHOLD
                );
            }
        }

        crate::domain::structure::apply_standardized_layout_label_fixes(layout_elements);
    }

    fn layout_elements_from_detection(
        elements: &[LayoutDetectionElement],
    ) -> Vec<crate::domain::structure::LayoutElement> {
        use crate::domain::structure::LayoutElementType;

        elements
            .iter()
            .map(|element| {
                let element_type_enum = LayoutElementType::from_label(&element.element_type);
                crate::domain::structure::LayoutElement::new(
                    element.bbox.clone(),
                    element_type_enum,
                    element.score,
                )
                .with_label(element.element_type.clone())
            })
            .collect()
    }

    /// Refinement of overall OCR results using layout boxes.
    ///
    /// This mirrors two behaviors in `layout_parsing/pipeline_v2.py`:
    /// 1) For lines overlapping multiple layout blocks, keep the original reading
    ///    when one crop covers the line, or recognize the distinct parts in layout order.
    /// 2) If a non-vision layout block has no matched OCR text, run recognition
    ///    on the layout bbox crop as a fallback.
    ///
    /// We approximate poly handling with AABB intersections. The resulting
    /// crops are stored into `TextRegion` with `dt_poly/rec_poly` set to the crop box.
    fn refine_overall_ocr_with_layout(
        text_regions: &mut Vec<crate::oarocr::TextRegion>,
        layout_elements: &[crate::domain::structure::LayoutElement],
        page_image: &image::RgbImage,
        text_recognition_adapter: &StructureTextRecognizer,
        region_batch_size: usize,
    ) -> Result<(), OCRError> {
        use crate::domain::structure::LayoutElementType;
        use crate::processors::BoundingBox;
        use crate::utils::BBoxCrop;

        if text_regions.is_empty() || layout_elements.is_empty() {
            return Ok(());
        }

        let is_excluded_layout = Self::is_excluded_from_ocr_matching;
        let min_pixels = OCR_LAYOUT_MIN_OVERLAP_PIXELS;
        let (multi_layout_ocr_count, multi_layout_crop_count) =
            Self::rerecognize_multi_layout_lines(
                text_regions,
                layout_elements,
                page_image,
                |crops| text_recognition_adapter.recognize_slice(crops, region_batch_size),
            )?;

        // Recognize a layout box only if it still lacks overlapping text.
        let overlaps = |a: &BoundingBox, b: &BoundingBox| {
            super::stitching::overlap_bounds(a, b, min_pixels).is_some()
        };
        let mut crops = Vec::new();
        let mut boxes = Vec::new();
        for elem in layout_elements {
            if is_excluded_layout(elem.element_type)
                || matches!(
                    elem.element_type,
                    LayoutElementType::Image | LayoutElementType::Chart
                )
                || text_regions.iter().any(|r| {
                    r.text.as_ref().is_some_and(|s| !s.is_empty())
                        && overlaps(&r.bounding_box, &elem.bbox)
                })
            {
                continue;
            }
            if let Ok(crop) = BBoxCrop::crop_bounding_box(page_image, &elem.bbox) {
                crops.push(Arc::new(crop));
                boxes.push(&elem.bbox);
            }
        }
        let fallback_blocks = crops.len();
        let original_len = text_regions.len();
        let readings = text_recognition_adapter.recognize_independent(&crops, region_batch_size)?;
        for (bbox, (text, score)) in boxes.into_iter().zip(readings) {
            // Earlier successful fallbacks suppress overlapping blocks in layout order.
            if !text.is_empty()
                && !text_regions[original_len..]
                    .iter()
                    .any(|r| overlaps(&r.bounding_box, bbox))
            {
                text_regions.push(Self::recognized_region(bbox.clone(), text, score));
            }
        }

        tracing::info!(
            "overall OCR refine: multi-layout OCR boxes={}, crops={}, fallback layout blocks={}",
            multi_layout_ocr_count,
            multi_layout_crop_count,
            fallback_blocks
        );

        Ok(())
    }

    /// Whether a layout box is left out of OCR matching (formulas, tables, seals).
    fn is_excluded_from_ocr_matching(t: crate::domain::structure::LayoutElementType) -> bool {
        use crate::domain::structure::LayoutElementType;
        matches!(
            t,
            LayoutElementType::Formula
                | LayoutElementType::FormulaNumber
                | LayoutElementType::Table
                | LayoutElementType::Seal
        )
    }

    fn aabb_area(bbox: &BoundingBox) -> f32 {
        let (x1, y1, x2, y2) = bbox.aabb();
        (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
    }

    // PaddleX calculate_overlap_ratio(..., "small") uses the smaller box as the denominator.
    fn overlap_of_smaller(a: &BoundingBox, b: &BoundingBox) -> f32 {
        let smaller = Self::aabb_area(a).min(Self::aabb_area(b));
        if smaller > 0.0 {
            a.intersection_area(b) / smaller
        } else {
            0.0
        }
    }

    /// Merge near-duplicate intersections of the same line, preserving their outer edges.
    /// Process larger crops first and restore the earliest contributing block's order.
    fn distinct_layout_crops(
        line_box: &BoundingBox,
        layout_boxes: &[&BoundingBox],
        blocks: &[usize],
    ) -> Vec<(usize, BoundingBox)> {
        let mut candidates: Vec<_> = blocks
            .iter()
            .filter_map(|&block| {
                Self::intersection_box(line_box, layout_boxes[block], 0.0).map(|bbox| (block, bbox))
            })
            .collect();
        candidates.sort_by(|(_, a), (_, b)| Self::aabb_area(b).total_cmp(&Self::aabb_area(a)));
        let mut kept: Vec<(usize, BoundingBox)> = Vec::new();
        for (mut block, mut crop_box) in candidates {
            // A union can now cover another retained crop. Each merge removes one entry.
            while let Some((idx, _)) = kept
                .iter()
                .enumerate()
                .map(|(idx, (_, other))| (idx, Self::overlap_of_smaller(other, &crop_box)))
                .filter(|&(_, overlap)| overlap > OCR_DUPLICATE_OVERLAP)
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
            {
                let (other_block, other) = kept.remove(idx);
                block = block.min(other_block);
                crop_box = crop_box.union(&other);
            }
            kept.push((block, crop_box));
        }
        kept.sort_unstable_by_key(|&(block, _)| block);
        kept
    }

    /// Refines OCR lines that overlap multiple layout boxes using their distinct intersections.
    ///
    /// A single crop with IoU above 0.8 keeps the original reading and its geometry.
    /// Otherwise the first nonempty reading replaces the line and later ones are
    /// appended. A crop suppresses another line only if it covers more than 80% of
    /// that line's area. Rejected crops never clear text, and suppressed lines stay suppressed.
    ///
    /// `recognize` returns parallel vectors of texts and scores in crop order.
    /// Returns the number of multi-block lines considered and crops sent to recognition.
    fn rerecognize_multi_layout_lines<F>(
        text_regions: &mut Vec<crate::oarocr::TextRegion>,
        layout_elements: &[crate::domain::structure::LayoutElement],
        page_image: &image::RgbImage,
        mut recognize: F,
    ) -> Result<(usize, usize), OCRError>
    where
        F: FnMut(&[image::RgbImage]) -> Result<(Vec<String>, Vec<f32>), OCRError>,
    {
        use crate::processors::BoundingBox;
        use crate::utils::BBoxCrop;

        let original_len = text_regions.len();
        let layout_boxes: Vec<&BoundingBox> = layout_elements
            .iter()
            .filter(|e| !Self::is_excluded_from_ocr_matching(e.element_type))
            .map(|e| &e.bbox)
            .collect();
        let overlaps = |a: &BoundingBox, b: &BoundingBox| {
            super::stitching::overlap_bounds(a, b, OCR_LAYOUT_MIN_OVERLAP_PIXELS).is_some()
        };
        // OCR lines matched to each layout box (PaddleX `block_to_ocr_map`) and the
        // reverse map for initial lines. Loop mutations to `block_to_ocr` only touch the
        // current `ocr_idx` or newly pushed indices (`>= original_len`), so
        // `ocr_to_blocks[ocr_idx]` remains exact for every not-yet-processed original line
        // (`ocr_idx < original_len`), and processed lines are never queried here again.
        let mut block_to_ocr: Vec<Vec<usize>> = vec![Vec::new(); layout_boxes.len()];
        let mut ocr_to_blocks: Vec<Vec<usize>> = vec![Vec::new(); original_len];
        for (block_idx, layout_box) in layout_boxes.iter().enumerate() {
            for (ocr_idx, region) in text_regions.iter().enumerate() {
                if overlaps(&region.bounding_box, layout_box) {
                    block_to_ocr[block_idx].push(ocr_idx);
                    ocr_to_blocks[ocr_idx].push(block_idx);
                }
            }
        }

        let suppress_duplicates = |regions: &mut [crate::oarocr::TextRegion],
                                   matches: &[Vec<usize>],
                                   crop_box: &BoundingBox,
                                   keep_idx: Option<usize>| {
            for (layout_box, indices) in layout_boxes.iter().zip(matches) {
                if !overlaps(crop_box, layout_box) {
                    continue;
                }
                for &other_idx in indices {
                    let other = &mut regions[other_idx];
                    // Measure coverage of the target so a short crop cannot erase a wider line.
                    if Some(other_idx) != keep_idx
                        && other.text.is_some()
                        && other.bounding_box.ioa(crop_box) > OCR_DUPLICATE_OVERLAP
                    {
                        other.text = None;
                    }
                }
            }
        };

        let mut multi_layout_ocr_count = 0;
        let mut multi_layout_crop_count = 0;
        for ocr_idx in 0..original_len {
            if text_regions[ocr_idx]
                .text
                .as_deref()
                .is_none_or(str::is_empty)
            {
                continue;
            }
            let blocks = &ocr_to_blocks[ocr_idx];
            if blocks.len() < 2 {
                continue;
            }
            multi_layout_ocr_count += 1;

            let line_box = &text_regions[ocr_idx].bounding_box;
            let candidates = Self::distinct_layout_crops(line_box, &layout_boxes, blocks);
            if let [(_, crop_box)] = candidates.as_slice()
                && crop_box.iou(line_box) > OCR_DUPLICATE_OVERLAP
            {
                suppress_duplicates(text_regions, &block_to_ocr, crop_box, Some(ocr_idx));
                continue;
            }

            let mut crops = Vec::new();
            let mut crop_boxes = Vec::new();
            for (block, crop_box) in candidates {
                if let Ok(crop_img) = BBoxCrop::crop_bounding_box(page_image, &crop_box) {
                    crops.push(crop_img);
                    crop_boxes.push((block, crop_box));
                }
            }
            multi_layout_crop_count += crop_boxes.len();
            if crops.is_empty() {
                continue;
            }

            // Crops come from the original line box, so they can be read in one batch
            // before the suppression below is applied crop by crop.
            let (rec_texts, rec_scores) = recognize(&crops)?;

            let mut accepted = 0;
            for ((block, crop_box), (text, score)) in crop_boxes
                .into_iter()
                .zip(rec_texts.into_iter().zip(rec_scores))
            {
                if text.is_empty() {
                    continue;
                }
                suppress_duplicates(text_regions, &block_to_ocr, &crop_box, None);
                accepted += 1;
                let idx = if accepted == 1 {
                    let region = &mut text_regions[ocr_idx];
                    region.bounding_box = crop_box.clone();
                    region.dt_poly = Some(crop_box.clone());
                    region.rec_poly = Some(crop_box);
                    region.text = Some(Arc::from(text));
                    region.confidence = Some(score);
                    ocr_idx
                } else {
                    text_regions.push(Self::recognized_region(crop_box, text, score));
                    block_to_ocr[block].retain(|&i| i != ocr_idx);
                    text_regions.len() - 1
                };
                let crop_box = &text_regions[idx].bounding_box;
                for (layout_box, indices) in layout_boxes.iter().zip(&mut block_to_ocr) {
                    if overlaps(crop_box, layout_box) {
                        if !indices.contains(&idx) {
                            indices.push(idx);
                        }
                    } else if idx == ocr_idx {
                        indices.retain(|&i| i != idx);
                    }
                }
            }
        }

        Ok((multi_layout_ocr_count, multi_layout_crop_count))
    }

    fn recognized_region(
        bbox: crate::processors::BoundingBox,
        text: String,
        score: f32,
    ) -> crate::oarocr::TextRegion {
        let mut region =
            crate::oarocr::TextRegion::with_recognition(bbox, Some(text.into()), Some(score));
        region.dt_poly = Some(region.bounding_box.clone());
        region.rec_poly = Some(region.bounding_box.clone());
        region
    }

    /// Split OCR bounding boxes based on table cell boundaries when they span multiple cells.
    ///
    /// This mirrors `split_ocr_bboxes_by_table_cells`:
    /// - For each OCR box that overlaps >= k cells (by intersection / cell_area > 0.5),
    ///   split the box vertically at cell boundaries
    /// - Re-run text recognition on each split crop
    /// - Replace the original only if a split crop produced text
    fn split_ocr_bboxes_by_table_cells(
        tables: &[TableResult],
        text_regions: &mut Vec<crate::oarocr::TextRegion>,
        page_image: &image::RgbImage,
        text_recognition_adapter: &StructureTextRecognizer,
        batch_size: usize,
    ) -> Result<(), OCRError> {
        use crate::processors::BoundingBox;

        let cells: Vec<_> = tables
            .iter()
            .filter(|table| !table.is_e2e)
            .flat_map(|table| &table.cells)
            .map(|c| &c.bbox)
            .collect();
        if cells.is_empty() || text_regions.is_empty() {
            return Ok(());
        }

        let mut crops = Vec::new();
        let mut destinations = Vec::new();

        for (index, region) in text_regions.iter().enumerate() {
            let (left, top, right, bottom) = region.bounding_box.aabb();
            // Re-recognition uses coverage of each cell. The stitcher's text-only split uses coverage of the OCR region.
            let mut spans: Vec<_> = cells
                .iter()
                .filter(|cell| cell.ioa(&region.bounding_box) > CELL_OVERLAP_IOU_THRESHOLD)
                .map(|cell| (cell.x_min(), cell.x_max()))
                .collect();
            if spans.len() < 2 {
                continue;
            }
            spans.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut segments = Vec::new();
            let mut previous = left;
            for (start, end) in spans {
                if previous < start {
                    segments.push((previous, start));
                }
                segments.push((left.max(start), right.min(end)));
                previous = end;
            }
            if previous < right {
                segments.push((previous, right));
            }
            let mut seen = std::collections::HashSet::new();
            for (start, end) in segments {
                if !seen.insert((start.to_bits(), end.to_bits())) {
                    continue;
                }
                let (width, height) = page_image.dimensions();
                let x1 = (start.floor() as u32).min(width.saturating_sub(1));
                let y1 = (top.floor() as u32).min(height.saturating_sub(1));
                let x2 = (end.ceil() as u32).min(width);
                let y2 = (bottom.ceil() as u32).min(height);
                if x2.saturating_sub(x1) <= 1 || y2.saturating_sub(y1) <= 1 {
                    continue;
                }
                let crop =
                    image::imageops::crop_imm(page_image, x1, y1, x2 - x1, y2 - y1).to_image();
                let bbox = BoundingBox::from_coords(start, top, end, bottom);
                destinations.push((index, bbox));
                crops.push(Arc::new(crop));
            }
        }
        if crops.is_empty() {
            return Ok(());
        }
        let readings = text_recognition_adapter.recognize_independent(&crops, batch_size)?;
        // Crops are in source order. Commit replacements per line only after
        // inference succeeds, keeping all metadata when no strip was readable.
        let mut splits = destinations.into_iter().zip(readings).peekable();
        let mut new_regions = Vec::with_capacity(text_regions.len());
        for (index, region) in text_regions.drain(..).enumerate() {
            let start = new_regions.len();
            while let Some(((_, bbox), (text, score))) =
                splits.next_if(|((source, _), _)| *source == index)
            {
                if !text.is_empty() {
                    new_regions.push(Self::recognized_region(bbox, text, score));
                }
            }
            if new_regions.len() == start {
                new_regions.push(region);
            }
        }
        *text_regions = new_regions;
        Ok(())
    }

    fn detect_layout_batch(
        &self,
        chunk: &[(usize, Arc<image::RgbImage>)],
        pages: &mut [Result<PreparedPage, OCRError>],
    ) -> Result<(), OCRError> {
        use crate::domain::structure::RegionBlock;
        let refs: Vec<&image::RgbImage> = chunk.iter().map(|(_, img)| img.as_ref()).collect();
        let layout = self
            .pipeline
            .layout_detection_adapter
            .predict_detailed_refs(&refs)?;
        let regions = self
            .pipeline
            .region_detection_adapter
            .as_ref()
            .and_then(|adapter| {
                adapter
                    .predict_refs(&refs)
                    .inspect_err(|err| tracing::warn!("Region detection failed: {err}"))
                    .ok()
            });
        for (i, (idx, _)) in chunk.iter().enumerate() {
            let Ok(page) = &mut pages[*idx] else { continue };
            page.layout_elements = layout
                .elements
                .get(i)
                .map(|elems| Self::layout_elements_from_detection(elems))
                .unwrap_or_default();
            Self::finish_layout_elements(&mut page.layout_elements);
            page.page_deformation = layout.page_deformations.get(i).copied().flatten();
            page.detected_region_blocks = regions
                .as_ref()
                .and_then(|r| r.elements.get(i))
                .filter(|elems| !elems.is_empty())
                .map(|elems| {
                    elems
                        .iter()
                        .map(|e| RegionBlock {
                            bbox: e.bbox.clone(),
                            confidence: e.score,
                            order_index: None,
                            element_indices: Vec::new(),
                        })
                        .collect()
                });
        }
        Ok(())
    }

    fn detect_seal_text(
        &self,
        page_image: &image::RgbImage,
        layout_elements: &mut Vec<crate::domain::structure::LayoutElement>,
    ) -> Result<(), OCRError> {
        use crate::domain::structure::{LayoutElement, LayoutElementType};
        use crate::utils::BBoxCrop;

        let Some(ref seal_adapter) = self.pipeline.seal_text_detection_adapter else {
            return Ok(());
        };

        let mut seal_crops = Vec::new();
        let mut crop_offsets = Vec::new();
        for region in layout_elements
            .iter()
            .filter(|e| e.element_type == LayoutElementType::Seal)
        {
            let region_bbox = &region.bbox;
            match BBoxCrop::crop_bounding_box(page_image, region_bbox) {
                Ok(crop) => {
                    seal_crops.push(crop);
                    crop_offsets.push((region_bbox.x_min(), region_bbox.y_min()));
                }
                Err(err) => {
                    tracing::warn!("Seal region crop failed: {}", err);
                }
            }
        }

        if seal_crops.is_empty() {
            return Ok(());
        }

        let seal_result = seal_adapter.predict(&seal_crops)?;

        for ((dx, dy), detections) in crop_offsets.iter().zip(seal_result.detections) {
            for detection in detections {
                let translated_bbox = detection.bbox.translate(*dx, *dy);
                layout_elements.push(
                    LayoutElement::new(translated_bbox, LayoutElementType::Seal, detection.score)
                        .with_label("seal".to_string()),
                );
            }
        }

        Ok(())
    }

    fn assign_region_block_membership(
        region_blocks: &mut [crate::domain::structure::RegionBlock],
        layout_elements: &[crate::domain::structure::LayoutElement],
    ) {
        use std::cmp::Ordering;

        if region_blocks.is_empty() {
            return;
        }

        region_blocks.sort_by(|a, b| {
            a.bbox
                .y_min()
                .partial_cmp(&b.bbox.y_min())
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    a.bbox
                        .x_min()
                        .partial_cmp(&b.bbox.x_min())
                        .unwrap_or(Ordering::Equal)
                })
        });

        for (i, region) in region_blocks.iter_mut().enumerate() {
            region.order_index = Some((i + 1) as u32);
            region.element_indices.clear();
        }

        for (idx, elem) in layout_elements.iter().enumerate() {
            let area = elem.bbox.area();
            if area > 0.0 {
                super::stitching::assign_to_region(
                    region_blocks,
                    idx,
                    &elem.bbox,
                    area,
                    REGION_MEMBERSHIP_IOA_THRESHOLD,
                );
            }
        }
    }

    fn detection_image(
        &self,
        image: &Arc<image::RgbImage>,
        layout: &[crate::domain::structure::LayoutElement],
    ) -> Arc<image::RgbImage> {
        let mut image = Arc::clone(image);
        if self.pipeline.formula_recognition_adapter.is_some() {
            let boxes: Vec<_> = layout
                .iter()
                .filter(|e| e.element_type.is_formula())
                .map(|e| e.bbox.clone())
                .collect();
            if !boxes.is_empty() {
                crate::utils::mask_regions(Arc::make_mut(&mut image), &boxes, [255, 255, 255]);
            }
        }
        image
    }

    /// Preprocesses a page image before layout detection. Batch callers fill the
    /// layout fields later so model inference can run across pages.
    fn preprocess_page(&self, image: image::RgbImage) -> Result<PreparedPage, OCRError> {
        use crate::oarocr::preprocess::DocumentPreprocessor;
        use std::sync::Arc;

        let preprocessor = DocumentPreprocessor::new(
            self.pipeline.document_orientation_adapter.as_ref(),
            self.pipeline.rectification_adapter.as_ref(),
        );
        let original_image = Arc::new(image);
        let preprocess = preprocessor.preprocess(Arc::clone(&original_image))?;
        let current_image = preprocess.image;
        let orientation_angle = preprocess.orientation_angle;
        let rectified_img = preprocess.rectified_img;
        let rotation = preprocess.rotation;

        Ok(PreparedPage {
            original_image,
            current_image,
            orientation_angle,
            rectified_img,
            rotation,
            layout_elements: Vec::new(),
            detected_region_blocks: None,
            text_regions: Vec::new(),
            page_deformation: None,
        })
    }

    fn finalize_layout(&self, page: &mut PreparedPage) -> Result<(), OCRError> {
        self.detect_seal_text(&page.current_image, &mut page.layout_elements)?;

        // Sort layout elements after all detection/augmentation steps (formulas/seals)
        // so reading order includes any injected blocks.
        if !page.layout_elements.is_empty() {
            let (width, height) = if let Some(img) = &page.rectified_img {
                (img.width() as f32, img.height() as f32)
            } else {
                (
                    page.current_image.width() as f32,
                    page.current_image.height() as f32,
                )
            };
            super::stitching::ResultStitcher::sort_layout_elements_enhanced(
                &mut page.layout_elements,
                width,
                height,
            );
        }

        if let Some(ref mut regions) = page.detected_region_blocks {
            Self::assign_region_block_membership(regions, &page.layout_elements);
        }

        Ok(())
    }

    /// Completes page analysis given a `PreparedPage` and pre-computed formula results.
    /// Runs seal detection, OCR, table analysis, stitching, and coordinate transforms.
    fn complete_page(
        &self,
        prepared: PreparedPage,
        mut formulas: Vec<crate::domain::structure::FormulaResult>,
    ) -> Result<StructureResult, OCRError> {
        let PreparedPage {
            original_image,
            current_image,
            orientation_angle,
            rectified_img,
            rotation,
            mut layout_elements,
            mut detected_region_blocks,
            mut text_regions,
            page_deformation: _,
        } = prepared;

        let t_tables = Instant::now();
        let mut tables = if self.pipeline.tables.is_configured() {
            self.pipeline
                .tables
                .analyze_tables(&current_image, &layout_elements)?
        } else {
            Vec::new()
        };
        tracing::debug!(
            "structure stage: table analysis {:.1} ms, tables={}",
            t_tables.elapsed().as_secs_f64() * 1000.0,
            tables.len()
        );
        // Re-recognize strips from OCR boxes spanning multiple detected cells.
        if !tables.is_empty()
            && !text_regions.is_empty()
            && let Some(ref text_rec_adapter) = self.pipeline.text_recognition_adapter
        {
            Self::split_ocr_bboxes_by_table_cells(
                &tables,
                &mut text_regions,
                &current_image,
                text_rec_adapter,
                self.pipeline
                    .region_batch_size
                    .unwrap_or_else(|| text_rec_adapter.recommended_batch_size()),
            )?;
        }

        // Transform bounding boxes back to original coordinate system if rotation was applied.
        // If rectification was applied, keep coordinates in rectified space (UVDoc can't be inverted).
        if let Some(rot) = rotation {
            let rotate = |b: &mut BoundingBox| {
                *b = b.rotate_back_to_original(rot.angle, rot.rotated_width, rot.rotated_height);
            };
            for element in &mut layout_elements {
                rotate(&mut element.bbox);
            }
            for table in &mut tables {
                rotate(&mut table.bbox);
                for cell in &mut table.cells {
                    rotate(&mut cell.bbox);
                }
                for bbox in table.detected_cell_bboxes.iter_mut().flatten() {
                    rotate(bbox);
                }
            }
            for formula in &mut formulas {
                rotate(&mut formula.bbox);
            }
            for region in &mut text_regions {
                rotate(&mut region.bounding_box);
                for poly in region
                    .dt_poly
                    .iter_mut()
                    .chain(&mut region.rec_poly)
                    .chain(region.word_boxes.iter_mut().flatten())
                {
                    rotate(poly);
                }
            }
            for region in detected_region_blocks.iter_mut().flatten() {
                rotate(&mut region.bbox);
            }
        }

        // PaddleX: convert_formula_res_to_ocr_format — inject formula results into
        // the overall OCR pool so they participate in normal block matching and table
        // cell matching. The raw LaTeX text is used here (no $...$ wrapping);
        // wrapping is handled by to_markdown() for formula elements, by
        // stitch_tables() for table cells, and by sort_and_join_texts for inline formulas.
        for formula in &formulas {
            let w = formula.bbox.x_max() - formula.bbox.x_min();
            let h = formula.bbox.y_max() - formula.bbox.y_min();
            if w > 1.0 && h > 1.0 {
                let mut region = crate::oarocr::TextRegion::new(formula.bbox.clone());
                region.text = Some(formula.latex.clone().into());
                region.confidence = Some(1.0);
                region.label = Some("formula".into()); // Mark as formula for inline wrapping
                text_regions.push(region);
            }
        }

        // Construct and return result.
        // Keep `rectified_img` in the exact same coordinate frame as the result
        // boxes: when UVDoc ran, boxes stay in rectified coordinates; otherwise
        // any orientation rotation has already been inverted back onto
        // `original_image`, so store `original_image` rather than the rotated
        // `current_image`.
        let final_image = rectified_img.unwrap_or(original_image);
        let mut result = StructureResult::new("memory", 0)
            .with_rectified_img(final_image)
            .with_layout_elements(layout_elements)
            .with_tables(tables)
            .with_formulas(formulas)
            .with_orientation_angle(orientation_angle);
        result.text_regions = (!text_regions.is_empty()).then_some(text_regions);
        result.region_blocks = detected_region_blocks;

        // Stitch text results into layout elements and tables
        // Note: When region_blocks is present, stitching preserves the hierarchical order
        use crate::oarocr::stitching::{ResultStitcher, StitchConfig};
        let stitch_cfg = StitchConfig::default();
        ResultStitcher::stitch_with_config(&mut result, &stitch_cfg);

        Ok(result)
    }

    fn recognize_page_text(
        &self,
        prepared_pages: &mut [Result<PreparedPage, OCRError>],
        batch_detection: bool,
    ) {
        use crate::oarocr::processors::{EdgeProcessor, TextCroppingProcessor};
        use std::sync::Arc;

        let Some(ref text_detection_adapter) = self.pipeline.text_detection_adapter else {
            return;
        };
        let Some(ref text_recognition_adapter) = self.pipeline.text_recognition_adapter else {
            return;
        };

        let image_batch_size = self
            .pipeline
            .image_batch_size
            .unwrap_or_else(|| text_detection_adapter.recommended_batch_size())
            .max(1);

        let t_total = Instant::now();

        let mut crops = Vec::new();
        let mut crop_locations = Vec::new();
        let cropper = TextCroppingProcessor::new(true);
        let mut batched_detection_boxes: Vec<Option<Vec<crate::processors::BoundingBox>>> =
            (0..prepared_pages.len()).map(|_| None).collect();

        let t_detection = Instant::now();
        if batch_detection {
            let valid_pages: Vec<_> = prepared_pages
                .iter()
                .enumerate()
                .filter_map(|(idx, page)| Some((idx, page.as_ref().ok()?)))
                .collect();
            for chunk in valid_pages.chunks(image_batch_size) {
                let images: Vec<_> = chunk
                    .iter()
                    .map(|(_, page)| {
                        self.detection_image(&page.current_image, &page.layout_elements)
                    })
                    .collect();
                let image_refs: Vec<_> = images.iter().map(AsRef::as_ref).collect();
                match text_detection_adapter.predict_refs(&image_refs) {
                    Ok(output) => {
                        for ((idx, _), detections) in chunk.iter().zip(output.detections) {
                            batched_detection_boxes[*idx] =
                                Some(detections.into_iter().map(|d| d.bbox).collect());
                        }
                    }
                    Err(err) => tracing::warn!(
                        "Batch text detection failed; retrying individual pages: {err}"
                    ),
                }
            }
        }
        let detection_ms = t_detection.elapsed().as_secs_f64() * 1000.0;

        let t_crop = Instant::now();
        for page_idx in 0..prepared_pages.len() {
            let prepared = match &prepared_pages[page_idx] {
                Ok(prepared) => prepared,
                Err(_) => continue,
            };

            let mut detection_boxes = if let Some(boxes) = batched_detection_boxes[page_idx].take()
            {
                boxes
            } else {
                let ocr_image =
                    self.detection_image(&prepared.current_image, &prepared.layout_elements);

                let det_result = match text_detection_adapter.predict_refs(&[ocr_image.as_ref()]) {
                    Ok(result) => result,
                    Err(err) => {
                        prepared_pages[page_idx] = Err(err);
                        continue;
                    }
                };

                det_result
                    .detections
                    .into_iter()
                    .next()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|d| d.bbox)
                    .collect()
            };

            if !detection_boxes.is_empty() {
                use crate::domain::structure::LayoutElementType::{FooterImage, HeaderImage};
                let containers: Vec<_> = match &prepared.detected_region_blocks {
                    Some(regions) => regions.iter().map(|r| &r.bbox).collect(),
                    None => prepared
                        .layout_elements
                        .iter()
                        .filter(|e| {
                            e.element_type.should_ocr()
                                && !matches!(e.element_type, HeaderImage | FooterImage)
                        })
                        .map(|e| &e.bbox)
                        .collect(),
                };
                if !containers.is_empty() {
                    let mut split = Vec::new();
                    for bbox in detection_boxes {
                        let area = bbox.area();
                        let start = split.len();
                        if area > 0.0 {
                            for container in &containers {
                                if let Some(overlap) = Self::intersection_box(&bbox, container, 2.0)
                                    && overlap.area() / area >= TEXT_BOX_SPLIT_IOA_THRESHOLD
                                {
                                    split.push(overlap);
                                }
                            }
                        }
                        if split.len() - start < 2 {
                            split.truncate(start);
                            split.push(bbox);
                        }
                    }
                    detection_boxes = split;
                }
                detection_boxes = crate::processors::sort_quad_boxes(&detection_boxes);
            }

            if !detection_boxes.is_empty() {
                match cropper.process((prepared.current_image.clone(), detection_boxes.clone())) {
                    Ok(cropped) => {
                        for (bbox, crop) in detection_boxes.into_iter().zip(cropped) {
                            if let Some(img) = crop {
                                crops.push(img);
                                crop_locations.push((page_idx, bbox));
                            }
                        }
                    }
                    Err(err) => prepared_pages[page_idx] = Err(err),
                }
            }
        }
        let mut readings = vec![None; crops.len()];
        let batch_size = self
            .pipeline
            .region_batch_size
            .unwrap_or_else(|| text_recognition_adapter.recommended_batch_size())
            .max(1);
        let crop_ms = t_crop.elapsed().as_secs_f64() * 1000.0;

        let mut tlo_ms = 0.0;
        let mut recognition_ms = 0.0;
        if !crops.is_empty() {
            if let Some(ref tlo_adapter) = self.pipeline.text_line_orientation_adapter {
                let t_tlo = Instant::now();
                let tlo_batch_size = self
                    .pipeline
                    .region_batch_size
                    .unwrap_or_else(|| tlo_adapter.recommended_batch_size())
                    .max(1);
                for crop_chunk in crops.chunks_mut(tlo_batch_size) {
                    let crop_refs: Vec<_> = crop_chunk.iter().map(AsRef::as_ref).collect();
                    match tlo_adapter.predict_refs(&crop_refs) {
                        Ok(tlo_result) => {
                            for (crop, classifications) in
                                crop_chunk.iter_mut().zip(tlo_result.orientations)
                            {
                                if let Some(top_cls) = classifications.first()
                                    && top_cls.class_id == 1
                                {
                                    *crop = Arc::new(image::imageops::rotate180(crop.as_ref()));
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                "Text-line orientation batch failed; proceeding without rotation: {}",
                                err
                            );
                        }
                    }
                }
                tlo_ms = t_tlo.elapsed().as_secs_f64() * 1000.0;
            }

            let t_recognition = Instant::now();
            match text_recognition_adapter {
                StructureTextRecognizer::Onnx(predictor) => {
                    for (indices, _) in predictor.recognition_batches(&crops, batch_size) {
                        let refs: Vec<_> = indices.iter().map(|&i| crops[i].as_ref()).collect();
                        match predictor.predict_refs(&refs) {
                            Ok(output) => {
                                for (i, (text, score)) in indices
                                    .into_iter()
                                    .zip(output.texts.into_iter().zip(output.scores))
                                {
                                    if !text.is_empty() {
                                        readings[i] = Some((text, score));
                                    }
                                }
                            }
                            Err(err) => tracing::warn!(
                                "Text recognition batch failed for {} crops and will be skipped: {}",
                                indices.len(),
                                err
                            ),
                        }
                    }
                }
                StructureTextRecognizer::External(recognizer) => {
                    StructureTextRecognizer::recognize_external_pages(
                        recognizer.as_ref(),
                        &crops,
                        &crop_locations,
                        batch_size,
                        prepared_pages,
                        &mut readings,
                    );
                }
            }
            recognition_ms = t_recognition.elapsed().as_secs_f64() * 1000.0;
        }

        let t_refine = Instant::now();
        for ((page, bbox), reading) in crop_locations.into_iter().zip(readings) {
            if let Some((text, score)) = reading
                && let Ok(prepared) = &mut prepared_pages[page]
            {
                prepared
                    .text_regions
                    .push(Self::recognized_region(bbox, text, score));
            }
        }
        let mut precomputed_pages = 0;
        let mut text_region_count = 0;
        for page in prepared_pages {
            let Ok(prepared) = page else {
                continue;
            };
            if let Err(err) = Self::refine_overall_ocr_with_layout(
                &mut prepared.text_regions,
                &prepared.layout_elements,
                &prepared.current_image,
                text_recognition_adapter,
                batch_size,
            ) {
                *page = Err(err);
                continue;
            }

            text_region_count += prepared.text_regions.len();
            precomputed_pages += 1;
        }
        let refine_ms = t_refine.elapsed().as_secs_f64() * 1000.0;

        tracing::debug!(
            "structure batch OCR: pages={}, regions={}, detection={:.1} ms, crop/split={:.1} ms, tlo={:.1} ms, recognition={:.1} ms, refine={:.1} ms, total={:.1} ms",
            precomputed_pages,
            text_region_count,
            detection_ms,
            crop_ms,
            tlo_ms,
            recognition_ms,
            refine_ms,
            t_total.elapsed().as_secs_f64() * 1000.0
        );
    }

    fn predict_images_from_iter<I>(
        &self,
        images: I,
        batched: bool,
    ) -> Vec<Result<StructureDetailedResult, OCRError>>
    where
        I: IntoIterator<Item = image::RgbImage>,
        I::IntoIter: ExactSizeIterator,
    {
        use crate::domain::structure::FormulaResult;
        use crate::utils::BBoxCrop;

        let images = images.into_iter();
        if images.len() == 0 {
            return Vec::new();
        }

        let image_batch_size = self
            .pipeline
            .image_batch_size
            .unwrap_or_else(|| {
                self.pipeline
                    .layout_detection_adapter
                    .recommended_batch_size()
            })
            .max(1);

        let t_total = Instant::now();

        // Phase 1: Preprocess every page, then run layout/region detection in
        // batches. The original single-page path is still used as a fallback if
        // a batched layout call fails.
        // Pages that fail preparation are recorded as Err and skipped in later phases.
        let t_preprocess = Instant::now();
        let mut prepared_pages: Vec<Result<PreparedPage, OCRError>> =
            images.map(|image| self.preprocess_page(image)).collect();
        let preprocess_ms = t_preprocess.elapsed().as_secs_f64() * 1000.0;

        let batch_pages: Vec<(usize, std::sync::Arc<image::RgbImage>)> = prepared_pages
            .iter()
            .enumerate()
            .filter_map(|(page_idx, prepared)| {
                prepared
                    .as_ref()
                    .ok()
                    .map(|page| (page_idx, std::sync::Arc::clone(&page.current_image)))
            })
            .collect();

        let t_layout = Instant::now();
        for chunk in batch_pages.chunks(image_batch_size) {
            if let Err(err) = self.detect_layout_batch(chunk, &mut prepared_pages) {
                if batched {
                    tracing::warn!(
                        "Batch layout detection failed; retrying individual pages: {err}"
                    );
                    for entry in chunk {
                        if let Err(err) = self
                            .detect_layout_batch(std::slice::from_ref(entry), &mut prepared_pages)
                        {
                            prepared_pages[entry.0] = Err(err);
                        }
                    }
                } else {
                    prepared_pages[chunk[0].0] = Err(err);
                }
            }
        }
        let layout_ms = t_layout.elapsed().as_secs_f64() * 1000.0;

        // Phase 2: Batch formula recognition across all successfully prepared pages.
        let t_formula = Instant::now();
        let num_pages = prepared_pages.len();
        let mut per_page_formulas: Vec<Vec<FormulaResult>> =
            (0..num_pages).map(|_| Vec::new()).collect();

        if let Some(ref formula_adapter) = self.pipeline.formula_recognition_adapter {
            let mut crops = Vec::new();
            let mut results = Vec::new();

            for (page_idx, prepared) in prepared_pages.iter().enumerate() {
                let prepared = match prepared {
                    Ok(p) => p,
                    Err(_) => continue,
                };
                for elem in prepared
                    .layout_elements
                    .iter()
                    .filter(|e| e.element_type.is_formula())
                {
                    match BBoxCrop::crop_bounding_box(&prepared.current_image, &elem.bbox) {
                        Ok(crop) => {
                            crops.push((results.len(), crop));
                            results.push((page_idx, elem.bbox.clone(), None));
                        }
                        Err(err) => {
                            tracing::warn!("Formula region crop failed (batch): {}", err);
                        }
                    }
                }
            }

            // Group similarly sized formulas so short lines need fewer padded Loop steps.
            crops.sort_unstable_by_key(|(index, crop)| {
                let (w, h) = crop.dimensions();
                (u64::from(w) * u64::from(h), w, *index)
            });
            let batch_size = formula_adapter.recommended_batch_size().max(1);
            for chunk in crops.chunks(batch_size) {
                let images: Vec<_> = chunk.iter().map(|(_, crop)| crop).collect();
                match formula_adapter.predict_refs(&images) {
                    Ok(output) => {
                        for ((index, _), prediction) in chunk
                            .iter()
                            .zip(output.formulas.into_iter().zip(output.scores))
                        {
                            results[*index].2 = Some(prediction);
                        }
                    }
                    Err(err) if !batched => {
                        prepared_pages[0] = Err(err);
                        break;
                    }
                    Err(err) => tracing::warn!("Batch formula recognition failed: {}", err),
                }
            }
            // Restore layout order, skipping any failed batch without shifting later results.
            for (page_idx, bbox, prediction) in results {
                if let Some((latex, score)) = prediction
                    && bbox.x_max() > bbox.x_min()
                    && bbox.y_max() > bbox.y_min()
                {
                    per_page_formulas[page_idx].push(FormulaResult {
                        bbox,
                        latex,
                        confidence: score.unwrap_or(0.0),
                    });
                }
            }
        }
        let formula_ms = t_formula.elapsed().as_secs_f64() * 1000.0;

        let t_ocr = Instant::now();
        // Seals and single-page prediction use reading-order layout for OCR refinement.
        let ocr_after_sort = !batched || self.pipeline.seal_text_detection_adapter.is_some();
        if !ocr_after_sort {
            self.recognize_page_text(&mut prepared_pages, true);
        }
        let ocr_ms = t_ocr.elapsed().as_secs_f64() * 1000.0;

        // Phase 3: Complete each page with its pre-computed formula results.
        let t_complete = Instant::now();
        let results: Vec<_> = prepared_pages
            .into_iter()
            .zip(per_page_formulas)
            .enumerate()
            .map(|(index, (prepared, formulas))| {
                let mut page = prepared?;
                self.finalize_layout(&mut page)?;
                let prepared = if ocr_after_sort {
                    let mut page = Ok(page);
                    self.recognize_page_text(std::slice::from_mut(&mut page), false);
                    page?
                } else {
                    page
                };
                let page_deformation = prepared.page_deformation;
                let mut structure = self.complete_page(prepared, formulas)?;
                structure.index = index;
                Ok(StructureDetailedResult {
                    structure,
                    page_deformation,
                })
            })
            .collect();
        tracing::debug!(
            "structure batch: pages={}, preprocess={:.1} ms, layout/region={:.1} ms, formula={:.1} ms, ocr={:.1} ms, complete={:.1} ms, total={:.1} ms",
            num_pages,
            preprocess_ms,
            layout_ms,
            formula_ms,
            ocr_ms,
            t_complete.elapsed().as_secs_f64() * 1000.0,
            t_total.elapsed().as_secs_f64() * 1000.0
        );
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod refine_multi_layout {
        use super::*;
        use crate::domain::structure::{LayoutElement, LayoutElementType};
        use crate::oarocr::TextRegion;
        use crate::processors::BoundingBox;

        fn text_box(x1: f32, y1: f32, x2: f32, y2: f32) -> LayoutElement {
            LayoutElement::new(
                BoundingBox::from_coords(x1, y1, x2, y2),
                LayoutElementType::Text,
                0.9,
            )
        }

        fn line(x1: f32, y1: f32, x2: f32, y2: f32, text: &str) -> TextRegion {
            TextRegion::with_recognition(
                BoundingBox::from_coords(x1, y1, x2, y2),
                Some(Arc::from(text)),
                Some(0.9),
            )
        }

        /// Runs the refinement with a recognizer that answers `readings` in crop order.
        fn refine(
            regions: &mut Vec<TextRegion>,
            layout: &[LayoutElement],
            readings: &[&str],
        ) -> Vec<String> {
            let image = image::RgbImage::new(1000, 100);
            let mut next = readings.iter();
            let (_, crop_count) = DetectionStructure::rerecognize_multi_layout_lines(
                regions,
                layout,
                &image,
                |crops| {
                    assert!(!readings.is_empty(), "unexpected recognition call");
                    let texts: Vec<String> = crops
                        .iter()
                        .map(|_| next.next().expect("unexpected crop").to_string())
                        .collect();
                    let scores = texts
                        .iter()
                        .map(|t| if t.is_empty() { 0.0 } else { 0.9 })
                        .collect();
                    Ok((texts, scores))
                },
            )
            .unwrap();
            assert_eq!(crop_count, readings.len());
            assert!(next.next().is_none(), "unused mock reading");
            regions
                .iter()
                .filter_map(|r| r.text.as_deref())
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect()
        }

        #[test]
        fn fixed_batch_one_rereads_both_columns_in_order() -> Result<(), OCRError> {
            // Minimal ONNX opset 11 graph: Squeeze(x, axes=[2]) maps
            // [1, 3, 1, 4] to [1, 3, 4]. Each channel is one CTC step,
            // with the brightest column selecting the class. ORT rejects B > 1.
            let graph = b"\x08\x07\x3a\x5b\x0a\x1c\x0a\x01x\x12\x01y\x22\x07Squeeze\
                \x2a\x0b\x0a\x04axes\x40\x02\xa0\x01\x07\x12\x05fixed\
                \x5a\x1b\x0a\x01x\x12\x16\x0a\x14\x08\x01\x12\x10\
                \x0a\x02\x08\x01\x0a\x02\x08\x03\x0a\x02\x08\x01\x0a\x02\x08\x04\
                \x62\x17\x0a\x01y\x12\x12\x0a\x10\x08\x01\x12\x0c\
                \x0a\x02\x08\x01\x0a\x02\x08\x03\x0a\x02\x08\x04\x42\x02\x10\x0b";
            let predictor = TextRecognitionPredictor::builder()
                .model_input_shape([3, 1, 4])
                .character_dict(vec!["a".into(), "b".into()])
                .with_ort_config(OrtSessionConfig::new().with_intra_threads(1))
                .build(graph.as_slice())?;
            assert_eq!(predictor.effective_batch_limit(4), 1);
            let reader = StructureTextRecognizer::Onnx(Box::new(predictor));
            let page = image::RgbImage::from_fn(160, 20, |x, _| {
                let white = (20..40).contains(&x) || (120..140).contains(&x);
                image::Rgb([if white { 255 } else { 0 }; 3])
            });
            let mut regions = vec![line(0., 0., 160., 20., "merged")];
            let layout = [text_box(0., 0., 80., 20.), text_box(80., 0., 160., 20.)];
            DetectionStructure::refine_overall_ocr_with_layout(
                &mut regions,
                &layout,
                &page,
                &reader,
                4,
            )?;
            let texts: Vec<_> = regions.iter().map(|r| r.text.as_deref()).collect();
            assert_eq!(texts, [Some("a"), Some("b")]);
            Ok(())
        }

        #[test]
        fn line_spanning_two_columns_is_split_per_column() {
            let mut regions = vec![line(10.0, 20.0, 190.0, 40.0, "left right")];
            let layout = [
                text_box(0.0, 0.0, 100.0, 60.0),
                text_box(100.0, 0.0, 200.0, 60.0),
            ];
            let texts = refine(&mut regions, &layout, &["left", "right"]);
            assert_eq!(texts, ["left", "right"]);
        }

        #[test]
        fn line_inside_two_overlapping_boxes_is_returned_once() {
            let mut regions = vec![line(10.0, 20.0, 190.0, 40.0, "line")];
            let layout = [
                text_box(0.0, 0.0, 200.0, 60.0),
                text_box(0.0, 10.0, 200.0, 90.0),
            ];
            let texts = refine(&mut regions, &layout, &[]);
            assert_eq!(texts, ["line"]);
        }

        #[test]
        fn line_inside_three_overlapping_boxes_is_returned_once() {
            let mut regions = vec![line(10.0, 20.0, 190.0, 40.0, "line")];
            let layout = vec![text_box(0.0, 0.0, 200.0, 60.0); 3];
            assert_eq!(refine(&mut regions, &layout, &[]), ["line"]);
            assert_eq!(regions.len(), 1);
        }

        #[test]
        fn vertical_overlap_strip_does_not_overwrite_full_line() {
            let mut regions = vec![line(10.0, 20.0, 190.0, 40.0, "original")];
            // Merging the five-pixel strip into the full line must preserve its geometry.
            let layout = [
                text_box(0.0, 35.0, 200.0, 80.0),
                text_box(0.0, 0.0, 200.0, 50.0),
            ];
            assert_eq!(refine(&mut regions, &layout, &[]), ["original"]);
            assert_eq!(regions[0].bounding_box.aabb(), (10.0, 20.0, 190.0, 40.0));
        }

        #[test]
        fn small_line_inside_a_crop_is_suppressed() {
            // The second box's crop covers all of the small line, but their IoU is low.
            let mut regions = vec![
                line(10.0, 20.0, 190.0, 40.0, "left right"),
                line(120.0, 22.0, 150.0, 38.0, "right"),
            ];
            let layout = [
                text_box(0.0, 0.0, 100.0, 60.0),
                text_box(100.0, 0.0, 200.0, 60.0),
            ];
            let texts = refine(&mut regions, &layout, &["left", "right"]);
            assert_eq!(texts, ["left", "right"]);
        }

        #[test]
        fn rejected_first_crop_does_not_keep_the_whole_line() {
            let mut regions = vec![line(10.0, 20.0, 190.0, 40.0, "left right")];
            let layout = [
                text_box(0.0, 0.0, 100.0, 60.0),
                text_box(100.0, 0.0, 200.0, 60.0),
            ];
            let texts = refine(&mut regions, &layout, &["", "right"]);
            assert_eq!(texts, ["right"]);
            assert_eq!(regions[0].bounding_box.aabb(), (100.0, 20.0, 190.0, 40.0));
        }

        #[test]
        fn rejected_second_crop_does_not_erase_accepted_first_crop() {
            let mut regions = vec![
                line(10.0, 20.0, 190.0, 40.0, "left right"),
                line(130.0, 22.0, 170.0, 38.0, "existing right"),
            ];
            let layout = [
                text_box(0.0, 0.0, 120.0, 60.0),
                text_box(80.0, 0.0, 200.0, 60.0),
            ];
            let texts = refine(&mut regions, &layout, &["left", ""]);
            assert_eq!(texts, ["left", "existing right"]);
            assert_eq!(regions[0].bounding_box.aabb(), (10.0, 20.0, 120.0, 40.0));
        }

        #[test]
        fn retained_line_suppresses_a_later_duplicate_without_recognition() {
            // Two detections of the same line, both inside two overlapping boxes.
            let mut regions = vec![
                line(10.0, 20.0, 190.0, 40.0, "line"),
                line(11.0, 21.0, 189.0, 39.0, "duplicate"),
            ];
            let layout = [
                text_box(0.0, 0.0, 200.0, 60.0),
                text_box(0.0, 10.0, 200.0, 90.0),
            ];
            let texts = refine(&mut regions, &layout, &[]);
            assert_eq!(texts, ["line"]);
            assert!(regions[1].text.is_none());
        }

        #[test]
        fn reverse_index_preserves_multi_line_splitting_and_suppression() {
            // Line 0 splits across 3 columns (mutating `block_to_ocr` and appending regions),
            // line 1 is covered and suppressed by line 0's middle crop, line 2 spans 2 columns
            // after those mutations, and line 3 lies in a single column and stays untouched.
            let mut regions = vec![
                line(10.0, 10.0, 290.0, 30.0, "a b c"),
                line(120.0, 12.0, 180.0, 28.0, "stale b"),
                line(110.0, 40.0, 290.0, 60.0, "d e"),
                line(10.0, 70.0, 80.0, 90.0, "solo"),
            ];
            let layout = [
                text_box(0.0, 0.0, 100.0, 95.0),
                text_box(100.0, 0.0, 200.0, 95.0),
                text_box(200.0, 0.0, 300.0, 95.0),
            ];
            let texts = refine(&mut regions, &layout, &["a", "b", "c", "d", "e"]);
            assert_eq!(texts, ["a", "d", "solo", "b", "c", "e"]);
            assert!(regions[1].text.is_none());
        }

        #[test]
        fn split_line_suppresses_duplicates_across_overlapping_right_blocks() {
            let mut regions = vec![
                line(10.0, 20.0, 190.0, 40.0, "left right"),
                // Only the last block matches this detection. The middle block
                // overlaps by exactly three pixels, below the required strict cutoff.
                line(177.0, 22.0, 180.5, 38.0, "duplicate"),
            ];
            let layout = [
                text_box(0.0, 0.0, 80.0, 60.0),
                text_box(80.0, 0.0, 180.0, 60.0),
                text_box(100.0, 0.0, 200.0, 60.0),
            ];
            let texts = refine(&mut regions, &layout, &["left", "right"]);
            assert_eq!(texts, ["left", "right"]);
            assert!(regions[1].text.is_none());
            assert_eq!(regions[0].bounding_box.aabb(), (10.0, 20.0, 80.0, 40.0));
            assert_eq!(regions[2].bounding_box.aabb(), (80.0, 20.0, 190.0, 40.0));
        }

        #[test]
        fn narrow_overlapping_line_does_not_suppress_wider_multiline_region() {
            let mut regions = vec![
                line(9.0, 20.0, 90.0, 40.0, "duplicate left"),
                line(10.0, 20.0, 490.0, 40.0, "left right"),
                // The right block already has text, so fallback would not recover a lost line.
                line(120.0, 60.0, 400.0, 80.0, "existing right"),
            ];
            let layout = [
                text_box(0.0, 0.0, 90.0, 60.0),
                text_box(5.0, 10.0, 90.0, 50.0),
                text_box(90.0, 0.0, 500.0, 90.0),
            ];
            let texts = refine(&mut regions, &layout, &["left", "right"]);
            assert_eq!(texts, ["left", "existing right", "right"]);
            assert!(regions[0].text.is_none());
            assert_eq!(regions[1].bounding_box.aabb(), (10.0, 20.0, 90.0, 40.0));
            assert_eq!(regions[3].bounding_box.aabb(), (90.0, 20.0, 490.0, 40.0));
        }

        #[test]
        fn pruning_overlapping_crops_preserves_unique_prefix_edge() {
            let mut regions = vec![line(10.0, 20.0, 990.0, 40.0, "prefix left right")];
            let layout = [
                text_box(10.0, 0.0, 250.0, 60.0),
                text_box(30.0, 0.0, 300.0, 60.0),
                text_box(300.0, 0.0, 990.0, 60.0),
            ];
            let texts = refine(&mut regions, &layout, &["prefix left", "right"]);
            assert_eq!(texts, ["prefix left", "right"]);
            assert_eq!(regions[0].bounding_box.aabb(), (10.0, 20.0, 300.0, 40.0));
            assert_eq!(regions[1].bounding_box.aabb(), (300.0, 20.0, 990.0, 40.0));
        }
    }

    #[test]
    fn pp_structurev3_preset_selects_layout_ocr_and_tables() {
        let builder = OARStructureBuilder::pp_structurev3();
        assert_eq!(
            builder.layout_detection_model.as_path(),
            Some(std::path::Path::new("pp-doclayoutv4.onnx"))
        );
        assert_eq!(builder.layout_model_name.as_deref(), Some("PP-DocLayoutV4"));
        assert_eq!(
            builder
                .text_detection_model
                .as_ref()
                .and_then(|m| m.as_path()),
            Some(std::path::Path::new("pp-ocrv6_tiny_det.onnx"))
        );
        assert_eq!(
            builder
                .text_recognition_model
                .as_ref()
                .and_then(|m| m.as_path()),
            Some(std::path::Path::new("pp-ocrv6_tiny_rec.onnx"))
        );
        assert_eq!(
            builder.character_dict_path.as_deref(),
            Some(std::path::Path::new("ppocrv6_tiny_dict.txt"))
        );
        assert_eq!(
            builder
                .table_classification_model
                .as_ref()
                .and_then(|m| m.as_path()),
            Some(std::path::Path::new("pp-lcnet_x1_0_table_cls.onnx"))
        );
        assert_eq!(
            builder
                .wired_table_structure_model
                .as_ref()
                .and_then(|m| m.as_path()),
            Some(std::path::Path::new("slanext_wired.onnx"))
        );
        assert_eq!(
            builder
                .wireless_table_structure_model
                .as_ref()
                .and_then(|m| m.as_path()),
            Some(std::path::Path::new("slanet_plus.onnx"))
        );
        assert!(builder.wired_table_cell_model.is_none());
        assert_eq!(
            builder.table_structure_dict_path.as_deref(),
            Some(std::path::Path::new("table_structure_dict_ch.txt"))
        );
    }

    #[test]
    fn layout_presets_include_doclayout_v2_to_v4() {
        for (name, expected) in [
            ("PP-DocLayoutV2", "pp-doclayoutv2"),
            ("pp_doclayout_v2", "pp-doclayoutv2"),
            ("PP-DocLayoutV3", "pp-doclayoutv3"),
            ("PP-DocLayout-V3", "pp-doclayoutv3"),
            ("PP-DocLayoutV4", "pp-doclayoutv4"),
            ("PP-DocLayout-V4", "pp-doclayoutv4"),
        ] {
            let config = layout_model_config_for(name);
            assert_eq!(config.model_name, expected, "{name}");
            assert_eq!(config.num_classes, 25, "{name}");
        }
        assert_eq!(
            layout_model_config_for("unknown").model_name,
            layout_model_config_for("PP-DocLayout_plus-L").model_name
        );
    }

    #[test]
    fn layout_presets_select_their_detection_defaults() {
        let json = |config: LayoutDetectionConfig| serde_json::to_value(config).unwrap();
        for (preset, expected) in [
            (
                "PP-DocLayoutV2",
                LayoutDetectionConfig::with_pp_doclayoutv2_defaults(),
            ),
            (
                "PP-DocLayoutV3",
                LayoutDetectionConfig::with_pp_doclayoutv3_defaults(),
            ),
            (
                "PP-DocLayoutV4",
                LayoutDetectionConfig::with_pp_doclayoutv4_defaults(),
            ),
            (
                "PP-DocLayout_plus-L",
                LayoutDetectionConfig::with_pp_structurev3_defaults(),
            ),
        ] {
            let name = layout_model_config_for(preset).model_name;
            assert_eq!(
                json(default_layout_detection_config(&name)),
                json(expected),
                "{preset}"
            );
        }
    }

    fn cuda() -> OrtExecutionProvider {
        OrtExecutionProvider::CUDA {
            device_id: None,
            gpu_mem_limit: None,
            arena_extend_strategy: None,
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
        }
    }

    #[test]
    fn only_inherited_nonblocking_formulanet_uses_cpu() {
        use FormulaModelKind::{PPFormulaNet, UniMERNet};
        let inherited = OrtSessionConfig::new()
            .with_execution_providers(vec![cuda(), OrtExecutionProvider::CPU])
            .with_arena_shrinkage(true)
            .with_intra_threads(3);
        let session = |kind, explicit, blocking| {
            formula_session(kind, explicit, Some(&inherited), blocking).unwrap()
        };
        let isolated = session(PPFormulaNet, None, false);
        assert_eq!(
            isolated.execution_providers,
            Some(vec![OrtExecutionProvider::CPU])
        );
        assert_eq!(isolated.arena_shrinkage, None);
        assert_eq!(isolated.intra_threads, Some(3));

        let explicit = inherited.clone().with_arena_shrinkage(false);
        let selected = session(PPFormulaNet, Some(explicit), false);
        assert_eq!(selected.execution_providers, inherited.execution_providers);
        assert_eq!(selected.arena_shrinkage, Some(false));
        for config in [
            session(UniMERNet, None, false),
            session(PPFormulaNet, None, true),
        ] {
            assert_eq!(config.execution_providers, inherited.execution_providers);
            assert_eq!(config.arena_shrinkage, Some(true));
        }
    }

    #[test]
    fn arena_shrinkage_defaults_on_for_cuda_only() {
        let mut config = OrtSessionConfig::new().with_execution_providers(vec![cuda()]);
        default_arena_shrinkage(&mut config);
        assert_eq!(config.arena_shrinkage, Some(true));

        let mut explicit = OrtSessionConfig::new()
            .with_execution_providers(vec![cuda()])
            .with_arena_shrinkage(false);
        default_arena_shrinkage(&mut explicit);
        assert_eq!(explicit.arena_shrinkage, Some(false));

        let mut cpu =
            OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU]);
        default_arena_shrinkage(&mut cpu);
        assert_eq!(cpu.arena_shrinkage, None);
    }

    #[test]
    fn generic_table_setters_replace_same_type_preset_models() {
        let builder = OARStructureBuilder::pp_structurev3()
            .with_table_structure_recognition("custom_structure.onnx", "wired")
            .with_table_cell_detection("custom_cells.onnx", "wired");
        assert!(builder.wired_table_structure_model.is_none());
        assert!(builder.wired_table_cell_model.is_none());
        assert!(builder.wireless_table_structure_model.is_some());
    }

    #[test]
    fn test_structure_builder_with_table_components() {
        let builder = OARStructureBuilder::new("layout.onnx")
            .with_table_classification("table_cls.onnx")
            .with_table_cell_detection("table_cell.onnx", TableType::Wired)
            .with_table_structure_recognition("table_struct.onnx", TableType::Wired)
            .table_structure_dict_path("table_structure_dict.txt");

        assert!(builder.table_classification_model.is_some());
        assert!(builder.table_cell_detection_model.is_some());
        assert!(builder.table_structure_recognition_model.is_some());
        assert_eq!(
            builder.table_cell_detection_type,
            Some(Ok(TableType::Wired))
        );
        assert_eq!(
            builder.table_structure_recognition_type,
            Some(Ok(TableType::Wired))
        );
        assert_eq!(
            builder.table_structure_dict_path,
            Some(PathBuf::from("table_structure_dict.txt"))
        );
    }

    #[test]
    fn test_structure_builder_accepts_strict_string_kinds() {
        let builder = OARStructureBuilder::new("layout.onnx")
            .with_table_cell_detection("table_cell.onnx", "wireless")
            .with_table_structure_recognition("table_struct.onnx", "wired")
            .with_formula_recognition("formula.onnx", "tokenizer.json", "pp_formulanet");

        assert_eq!(
            builder.table_cell_detection_type,
            Some(Ok(TableType::Wireless))
        );
        assert_eq!(
            builder.table_structure_recognition_type,
            Some(Ok(TableType::Wired))
        );
        assert_eq!(
            builder.formula_recognition_type,
            Some(Ok(FormulaModelKind::PPFormulaNet))
        );
    }

    #[test]
    fn test_structure_builder_preserves_invalid_string_kinds() {
        let builder = OARStructureBuilder::new("layout.onnx")
            .with_table_cell_detection("table_cell.onnx", "border-ish")
            .with_formula_recognition("formula.onnx", "tokenizer.json", "mystery");

        assert!(matches!(
            builder.table_cell_detection_type,
            Some(Err(ref message)) if message.contains("border-ish")
        ));
        assert!(matches!(
            builder.formula_recognition_type,
            Some(Err(ref message)) if message.contains("mystery")
        ));
    }

    #[test]
    fn test_structure_builder_reports_invalid_string_before_loading_models() {
        let result = OARStructureBuilder::new("missing-layout.onnx")
            .with_table_cell_detection("missing-table.onnx", "border-ish")
            .build();
        let error = match result {
            Ok(_) => panic!("invalid selector must fail"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(message.contains("table_cell_detection"));
        assert!(message.contains("border-ish"));
    }

    #[test]
    fn with_line_recognizer_replaces_onnx_rec_and_preserves_builder_traits() {
        struct DummyReader;
        impl TextLineRecognizer for DummyReader {
            fn recognize_lines(
                &self,
                crops: &[&image::RgbImage],
                _: usize,
            ) -> Result<Vec<(String, f32)>, OCRError> {
                Ok(vec![("ok".to_string(), 0.9); crops.len()])
            }
        }
        fn assert_builder_traits<
            T: Clone + std::fmt::Debug + Send + Sync + std::panic::UnwindSafe,
        >() {
        }
        assert_builder_traits::<OARStructureBuilder>();

        let builder = OARStructureBuilder::pp_structurev3().with_line_recognizer(DummyReader);
        assert!(builder.text_detection_model.is_some());
        assert!(builder.text_recognition_model.is_none());
        assert!(builder.character_dict_path.is_none());
        assert!(builder.line_recognizer.is_some());

        let cloned = builder.clone();
        assert!(cloned.line_recognizer.is_some());

        let overridden = builder.with_ocr("det.onnx", "rec.onnx", "dict.txt");
        assert!(overridden.line_recognizer.is_none());
        assert!(overridden.text_recognition_model.is_some());
        assert!(overridden.character_dict_path.is_some());

        let custom = OARStructureBuilder::new("layout.onnx")
            .with_text_detection("det.onnx")
            .with_line_recognizer(DummyReader);
        assert_eq!(
            custom
                .text_detection_model
                .as_ref()
                .and_then(|m| m.as_path()),
            Some(std::path::Path::new("det.onnx"))
        );
        assert!(custom.line_recognizer.is_some());
    }

    #[test]
    fn external_recognition_isolates_errors_without_replaying_pages() {
        #[derive(Default)]
        struct Reader(std::sync::Mutex<Vec<Vec<u32>>>);
        impl TextLineRecognizer for Reader {
            fn recognize_lines(
                &self,
                crops: &[&image::RgbImage],
                batch_size: usize,
            ) -> Result<Vec<(String, f32)>, OCRError> {
                assert_eq!(batch_size, 4);
                self.0
                    .lock()
                    .unwrap()
                    .push(crops.iter().map(|c| c.width()).collect());
                if crops.iter().any(|c| c.width() == 20) {
                    return Err(OCRError::invalid_input("page B"));
                }
                Ok(crops.iter().map(|c| (c.width().to_string(), 0.9)).collect())
            }
        }

        let reader = Reader::default();
        let image = Arc::new(image::RgbImage::new(40, 10));
        let mut pages = std::array::from_fn::<_, 3, _>(|_| {
            Ok(PreparedPage {
                original_image: image.clone(),
                current_image: image.clone(),
                orientation_angle: None,
                rectified_img: None,
                rotation: None,
                layout_elements: Vec::new(),
                detected_region_blocks: None,
                text_regions: Vec::new(),
                page_deformation: None,
            })
        });
        let crops = [10, 11, 20, 30].map(|w| Arc::new(image::RgbImage::new(w, 10)));
        let locations = [0, 0, 1, 2].map(|i| (i, BoundingBox::from_coords(0., 0., 10., 10.)));
        let mut readings = vec![None; crops.len()];
        StructureTextRecognizer::recognize_external_pages(
            &reader,
            &crops,
            &locations,
            4,
            &mut pages,
            &mut readings,
        );
        assert_eq!(
            reader.0.into_inner().unwrap(),
            [vec![10, 11], vec![20], vec![30]]
        );
        assert!(pages[0].is_ok() && pages[2].is_ok());
        assert!(
            matches!(&pages[1], Err(OCRError::InvalidInput { message }) if message == "page B")
        );
        assert_eq!(
            readings,
            [
                Some(("10".into(), 0.9)),
                Some(("11".into(), 0.9)),
                None,
                Some(("30".into(), 0.9))
            ]
        );
    }

    mod table_split {
        use super::*;
        use crate::domain::structure::TableCell;
        use crate::oarocr::TextRegion;

        struct Reader(&'static [&'static str]);
        impl TextLineRecognizer for Reader {
            fn recognize_lines(
                &self,
                crops: &[&image::RgbImage],
                _: usize,
            ) -> Result<Vec<(String, f32)>, OCRError> {
                assert_eq!(crops.len(), self.0.len());
                Ok(self.0.iter().map(|s| (s.to_string(), 0.8)).collect())
            }
        }

        fn row(y: f32, height: f32, text: &str) -> (TableResult, TextRegion) {
            let bbox = BoundingBox::from_coords(0., y, 40., y + height);
            let mut table = TableResult::new(bbox.clone(), TableType::Wired);
            for x in [0., 20.] {
                table.cells.push(TableCell::new(
                    BoundingBox::from_coords(x, y, x + 20., y + height),
                    0.9,
                ));
            }
            (
                table,
                DetectionStructure::recognized_region(bbox, text.into(), 0.9),
            )
        }

        #[test]
        fn unrelated_non_e2e_table_does_not_split_e2e_text() {
            let (e2e, first) = row(0., 20., "original");
            let (other, second) = row(80., 20., "merged");
            let mut regions = vec![first, second];
            DetectionStructure::split_ocr_bboxes_by_table_cells(
                &[e2e.with_e2e(true), other],
                &mut regions,
                &image::RgbImage::new(40, 100),
                &StructureTextRecognizer::External(Arc::new(Reader(&["left", "right"]))),
                4,
            )
            .unwrap();
            let texts: Vec<_> = regions.iter().map(|r| r.text.as_deref()).collect();
            assert_eq!(texts, [Some("original"), Some("left"), Some("right")]);
            assert_eq!(regions[0].bounding_box.aabb(), (0., 0., 40., 20.));
        }

        #[test]
        fn keeps_unreadable_and_tiny_rows_but_replaces_a_partial_success() {
            let (empty, first) = row(0., 20., "unreadable");
            let (tiny, second) = row(30., 1., "tiny");
            let (partial, third) = row(40., 20., "merged");
            let mut regions = vec![first, second, third];
            DetectionStructure::split_ocr_bboxes_by_table_cells(
                &[empty, tiny, partial],
                &mut regions,
                &image::RgbImage::new(40, 60),
                &StructureTextRecognizer::External(Arc::new(Reader(&["", "", "", "right"]))),
                4,
            )
            .unwrap();
            let texts: Vec<_> = regions.iter().map(|r| r.text.as_deref()).collect();
            assert_eq!(texts, [Some("unreadable"), Some("tiny"), Some("right")]);
            assert_eq!(regions[0].confidence, Some(0.9));
            assert_eq!(regions[2].bounding_box.aabb(), (20., 40., 40., 60.));
        }
    }

    #[test]
    fn external_line_recognizer_runs_refinement_table_split_and_validates_count() {
        use crate::domain::structure::{LayoutElement, LayoutElementType, TableCell};

        struct WidthReader;
        impl TextLineRecognizer for WidthReader {
            fn recognize_lines(
                &self,
                crops: &[&image::RgbImage],
                batch_size: usize,
            ) -> Result<Vec<(String, f32)>, OCRError> {
                assert_eq!(batch_size, 4);
                Ok(crops
                    .iter()
                    .map(|c| (format!("w={}", c.width()), 0.95))
                    .collect())
            }
        }

        struct ShortReader;
        impl TextLineRecognizer for ShortReader {
            fn recognize_lines(
                &self,
                _: &[&image::RgbImage],
                _: usize,
            ) -> Result<Vec<(String, f32)>, OCRError> {
                Ok(Vec::new())
            }
        }

        let page = image::RgbImage::new(200, 120);
        let recognizer = StructureTextRecognizer::External(Arc::new(WidthReader));

        // 1. Multi-layout split + unmatched fallback block.
        let mut regions = vec![DetectionStructure::recognized_region(
            BoundingBox::from_coords(10.0, 10.0, 190.0, 30.0),
            "spanning".to_string(),
            0.9,
        )];
        let layout = vec![
            LayoutElement::new(
                BoundingBox::from_coords(10.0, 5.0, 90.0, 40.0),
                LayoutElementType::Text,
                0.9,
            ),
            LayoutElement::new(
                BoundingBox::from_coords(100.0, 5.0, 190.0, 40.0),
                LayoutElementType::Text,
                0.9,
            ),
            LayoutElement::new(
                BoundingBox::from_coords(10.0, 60.0, 70.0, 90.0),
                LayoutElementType::Text,
                0.9,
            ),
        ];
        DetectionStructure::refine_overall_ocr_with_layout(
            &mut regions,
            &layout,
            &page,
            &recognizer,
            4,
        )
        .unwrap();
        let texts: Vec<&str> = regions.iter().filter_map(|r| r.text.as_deref()).collect();
        assert_eq!(texts, ["w=80", "w=90", "w=60"]);

        // 2. Table-cell horizontal split re-recognition.
        let mut table_regions = vec![DetectionStructure::recognized_region(
            BoundingBox::from_coords(10.0, 10.0, 170.0, 30.0),
            "merged cells".to_string(),
            0.9,
        )];
        let mut table = TableResult::new(
            BoundingBox::from_coords(0.0, 0.0, 180.0, 40.0),
            TableType::Wired,
        );
        table.cells = vec![
            TableCell::new(BoundingBox::from_coords(10.0, 10.0, 80.0, 30.0), 0.9),
            TableCell::new(BoundingBox::from_coords(90.0, 10.0, 170.0, 30.0), 0.9),
        ];
        DetectionStructure::split_ocr_bboxes_by_table_cells(
            &[table],
            &mut table_regions,
            &page,
            &recognizer,
            4,
        )
        .unwrap();
        let split_texts: Vec<&str> = table_regions
            .iter()
            .filter_map(|r| r.text.as_deref())
            .collect();
        assert_eq!(split_texts, ["w=70", "w=10", "w=80"]);

        // 3. Result count mismatch must return a validation error.
        let bad = StructureTextRecognizer::External(Arc::new(ShortReader));
        let err = bad
            .recognize_independent(&[Arc::new(image::RgbImage::new(20, 10))], 4)
            .unwrap_err();
        assert!(err.to_string().contains("result count"), "{err}");
    }

    #[test]
    fn test_structure_batch_size_validation() {
        assert!(OARStructureBuilder::validate_batch_size("image_batch_size", 1).is_ok());
        assert!(
            OARStructureBuilder::validate_batch_size(
                "region_batch_size",
                OARStructureBuilder::MAX_BATCH_SIZE,
            )
            .is_ok()
        );

        let err = OARStructureBuilder::validate_batch_size("image_batch_size", 0).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("image_batch_size"));
        assert!(msg.contains(&format!("1..={}", OARStructureBuilder::MAX_BATCH_SIZE)));
    }
}
