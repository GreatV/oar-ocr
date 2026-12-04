//! Concrete task-specific predictors.
//!
//! Each predictor directly owns its underlying ONNX model and configuration,
//! accepting borrowed image slices (`&[RgbImage]` / `&[&RgbImage]`) without
//! intermediate adapter or task wrapper layers.

use std::path::{Path, PathBuf};

use image::RgbImage;

use crate::core::config::{OrtExecutionProvider, OrtSessionConfig};
use crate::core::{ModelSource, OCRError, OcrResult};

mod classifier;
pub mod document_orientation;
pub mod document_rectification;
pub mod formula_recognition;
pub mod layout_detection;
mod pp_doclayout_v4;
pub mod seal_text_detection;
pub mod table_cell_detection;
pub mod table_classification;
pub mod table_structure_recognition;
pub mod text_detection;
pub mod text_line_orientation;
pub mod text_recognition;

pub use classifier::Classification;
pub use document_orientation::{
    DocumentOrientationConfig, DocumentOrientationPredictor, DocumentOrientationPredictorBuilder,
    DocumentOrientationResult,
};
pub use document_rectification::{
    DocumentRectificationConfig, DocumentRectificationPredictor,
    DocumentRectificationPredictorBuilder, DocumentRectificationResult,
};
pub use formula_recognition::{
    FormulaModelKind, FormulaRecognitionConfig, FormulaRecognitionPredictor,
    FormulaRecognitionPredictorBuilder, FormulaRecognitionResult,
};
pub use layout_detection::{
    LayoutDetectionConfig, LayoutDetectionDetailedResult, LayoutDetectionElement,
    LayoutDetectionPredictor, LayoutDetectionPredictorBuilder, LayoutDetectionResult,
    LayoutModelConfig, MergeBboxMode, PageDeformation, UnclipRatio,
};
pub use seal_text_detection::{
    SealTextDetectionConfig, SealTextDetectionPredictor, SealTextDetectionPredictorBuilder,
    SealTextDetectionResult,
};
pub use table_cell_detection::{
    TableCellDetection, TableCellDetectionConfig, TableCellDetectionPredictor,
    TableCellDetectionPredictorBuilder, TableCellDetectionResult, TableCellModelConfig,
    TableCellModelVariant,
};
pub use table_classification::{
    TableClassificationConfig, TableClassificationPredictor, TableClassificationPredictorBuilder,
    TableClassificationResult,
};
pub use table_structure_recognition::{
    TableStructureRecognitionConfig, TableStructureRecognitionPredictor,
    TableStructureRecognitionPredictorBuilder, TableStructureRecognitionResult,
};
pub use text_detection::{
    Detection, LineDetections, TextDetectionConfig, TextDetectionPredictor,
    TextDetectionPredictorBuilder, TextDetectionResult,
};
pub use text_line_orientation::{
    TextLineOrientationConfig, TextLineOrientationPredictor, TextLineOrientationPredictorBuilder,
    TextLineOrientationResult,
};
pub use text_recognition::{
    TextRecognitionConfig, TextRecognitionPredictor, TextRecognitionPredictorBuilder,
    TextRecognitionResult,
};

pub(crate) fn resolve_asset_path(path: &Path) -> OcrResult<PathBuf> {
    #[cfg(feature = "auto-download")]
    {
        crate::core::download::resolve_path(path)
    }
    #[cfg(not(feature = "auto-download"))]
    {
        Ok(path.to_path_buf())
    }
}

/// Resolves `Path` sources through the auto-download cache; in-memory
/// sources pass through untouched.
pub(crate) fn resolve_model_source(source: ModelSource) -> OcrResult<ModelSource> {
    match source {
        ModelSource::Path(path) => Ok(ModelSource::Path(resolve_asset_path(&path)?)),
        memory @ ModelSource::Memory(_) => Ok(memory),
    }
}

/// Ensures at least one image was provided.
pub(crate) fn ensure_non_empty(images: &[&RgbImage], task: &str) -> OcrResult<()> {
    if images.is_empty() {
        return Err(OCRError::InvalidInput {
            message: format!("No images provided for {task}"),
        });
    }
    Ok(())
}

/// Validates a unit-interval threshold in `[0.0, 1.0]`.
pub(crate) fn validate_unit_range(name: &str, value: f32) -> OcrResult<()> {
    if !(0.0..=1.0).contains(&value) {
        return Err(OCRError::ConfigError {
            message: format!("{name} must be between 0.0 and 1.0"),
        });
    }
    Ok(())
}

/// Validates a minimum `usize` bound.
pub(crate) fn validate_min_usize(name: &str, value: usize, min: usize) -> OcrResult<()> {
    if value < min {
        return Err(OCRError::ConfigError {
            message: format!("{name} must be at least {min}"),
        });
    }
    Ok(())
}

/// Defaults an unset CUDA `cudnn_conv_algo_search` to `Heuristic` for fixed-shape
/// models (layout detection, table cells, table structure, table classification).
///
/// The crate's global `Default` choice exists for variable-size OCR inputs, where
/// every new width re-runs cuDNN 9 plan selection. Fixed-shape models always resize
/// to one constant spatial shape, so heuristic selection runs once. Explicit
/// provider settings take precedence.
pub(crate) fn prefer_heuristic_cudnn_search(mut config: OrtSessionConfig) -> OrtSessionConfig {
    for provider in config.execution_providers.iter_mut().flatten() {
        if let OrtExecutionProvider::CUDA {
            cudnn_conv_algo_search: search @ None,
            ..
        } = provider
        {
            *search = Some("Heuristic".to_string());
        }
    }
    config
}

pub(crate) fn slice_refs(images: &[RgbImage]) -> Vec<&RgbImage> {
    images.iter().collect()
}
