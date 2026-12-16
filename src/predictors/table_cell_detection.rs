//! Table Cell Detection Predictor
//!
//! Detects table cell boundaries in wired and wireless tables using RT-DETR.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::{ModelInferenceConfig, OrtSessionConfig};
use crate::core::inference::OrtInfer;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::detection::{RTDetrModel, RTDetrModelBuilder, RTDetrPostprocessConfig};
use crate::processors::{BoundingBox, LayoutPostProcess};

/// Configuration for table cell detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableCellDetectionConfig {
    /// Minimum confidence score threshold (default: 0.3)
    pub score_threshold: f32,
    /// Maximum number of cells per image (default: 300)
    pub max_cells: usize,
}

impl Default for TableCellDetectionConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.3,
            max_cells: 300,
        }
    }
}

impl TableCellDetectionConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("max_cells", self.max_cells, 1)
    }
}

/// A detected table cell bounding box and score.
#[derive(Debug, Clone)]
pub struct TableCellDetection {
    /// Bounding box of the cell
    pub bbox: BoundingBox,
    /// Confidence score (0.0 to 1.0)
    pub score: f32,
    /// Class label (typically `"cell"`)
    pub label: String,
}

/// Table cell detection prediction result.
#[derive(Debug, Clone)]
pub struct TableCellDetectionResult {
    /// Detected table cells for each input image
    pub cells: Vec<Vec<TableCellDetection>>,
}

/// Configuration describing a table cell detection model.
#[derive(Debug, Clone)]
pub struct TableCellModelConfig {
    pub model_name: String,
    pub num_classes: usize,
    pub class_labels: HashMap<usize, String>,
    pub input_size: Option<(u32, u32)>,
}

impl TableCellModelConfig {
    pub fn rtdetr_l_wired_table_cell_det() -> Self {
        Self::single_cell("rt-detr-l_wired_table_cell_det")
    }

    pub fn rtdetr_l_wireless_table_cell_det() -> Self {
        Self::single_cell("rt-detr-l_wireless_table_cell_det")
    }

    fn single_cell(model_name: &str) -> Self {
        let mut class_labels = HashMap::new();
        class_labels.insert(0, "cell".to_string());
        Self {
            model_name: model_name.to_string(),
            num_classes: 1,
            class_labels,
            input_size: Some((640, 640)),
        }
    }
}

/// Supported table cell model variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableCellModelVariant {
    /// RT-DETR-L wired table cell detector.
    RTDetrLWired,
    /// RT-DETR-L wireless table cell detector.
    RTDetrLWireless,
}

impl TableCellModelVariant {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RTDetrLWired => "rt-detr-l_wired_table_cell_det",
            Self::RTDetrLWireless => "rt-detr-l_wireless_table_cell_det",
        }
    }

    pub fn to_model_config(&self) -> TableCellModelConfig {
        match self {
            Self::RTDetrLWired => TableCellModelConfig::rtdetr_l_wired_table_cell_det(),
            Self::RTDetrLWireless => TableCellModelConfig::rtdetr_l_wireless_table_cell_det(),
        }
    }

    pub fn detect_from_path(path: &Path) -> Option<Self> {
        let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
        if stem.contains("wired_table_cell") {
            Some(Self::RTDetrLWired)
        } else if stem.contains("wireless_table_cell") {
            Some(Self::RTDetrLWireless)
        } else {
            None
        }
    }

    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            "rt-detr-l_wired_table_cell_det" => Some(Self::RTDetrLWired),
            "rt-detr-l_wireless_table_cell_det" => Some(Self::RTDetrLWireless),
            _ => None,
        }
    }
}

/// Table cell detection predictor backed by RT-DETR.
#[derive(Debug)]
pub struct TableCellDetectionPredictor {
    model: RTDetrModel,
    postprocessor: LayoutPostProcess,
    model_config: TableCellModelConfig,
    config: TableCellDetectionConfig,
}

impl TableCellDetectionPredictor {
    pub fn builder() -> TableCellDetectionPredictorBuilder {
        TableCellDetectionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        4
    }

    /// Predict table cells in the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<TableCellDetectionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict table cells for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<TableCellDetectionResult> {
        super::ensure_non_empty(images, "table cell detection")?;
        let postprocess_config = RTDetrPostprocessConfig {
            num_classes: self.model_config.num_classes,
        };
        let (output, img_shapes) = self
            .model
            .forward_rgb(
                images.iter().map(|&img| Cow::Borrowed(img)).collect(),
                &postprocess_config,
            )
            .map_err(|e| {
                OCRError::adapter_execution_error(
                    "TableCellDetectionPredictor",
                    format!("RTDetr forward (batch_size={})", images.len()),
                    e,
                )
            })?;

        let (boxes, class_ids, scores) = self.postprocessor.apply(&output.predictions, img_shapes);
        let mut all_cells = Vec::with_capacity(boxes.len());
        for (img_boxes, (img_classes, img_scores)) in
            boxes.into_iter().zip(class_ids.into_iter().zip(scores))
        {
            let mut cells = Vec::new();
            for (bbox, (class_id, score)) in img_boxes
                .into_iter()
                .zip(img_classes.into_iter().zip(img_scores))
            {
                if score.is_nan() || score < self.config.score_threshold {
                    continue;
                }
                let label = self
                    .model_config
                    .class_labels
                    .get(&class_id)
                    .cloned()
                    .unwrap_or_else(|| "cell".to_string());
                cells.push(TableCellDetection { bbox, score, label });
                if cells.len() >= self.config.max_cells {
                    break;
                }
            }
            all_cells.push(cells);
        }

        Ok(TableCellDetectionResult { cells: all_cells })
    }
}

/// Builder for [`TableCellDetectionPredictor`].
#[derive(Debug, Clone)]
pub struct TableCellDetectionPredictorBuilder {
    config: TableCellDetectionConfig,
    ort_config: Option<OrtSessionConfig>,
    model_variant: Option<TableCellModelVariant>,
    model_config: Option<TableCellModelConfig>,
}

impl TableCellDetectionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: TableCellDetectionConfig::default(),
            ort_config: None,
            model_variant: None,
            model_config: None,
        }
    }

    pub fn wired() -> Self {
        Self::new().model_variant(TableCellModelVariant::RTDetrLWired)
    }

    pub fn wireless() -> Self {
        Self::new().model_variant(TableCellModelVariant::RTDetrLWireless)
    }

    pub fn with_config(mut self, config: TableCellDetectionConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_ort_config(mut self, config: OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.config.score_threshold = threshold;
        self
    }

    pub fn max_cells(mut self, max: usize) -> Self {
        self.config.max_cells = max;
        self
    }

    pub fn model_variant(mut self, variant: TableCellModelVariant) -> Self {
        self.model_variant = Some(variant);
        self
    }

    pub fn model_config(mut self, config: TableCellModelConfig) -> Self {
        self.model_config = Some(config);
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<TableCellDetectionPredictor> {
        self.config.validate()?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let model_config = match self.model_config {
            Some(cfg) => cfg,
            None => {
                let variant = self
                    .model_variant
                    .or_else(|| {
                        model_source
                            .as_path()
                            .and_then(TableCellModelVariant::detect_from_path)
                    })
                    .ok_or_else(|| OCRError::ConfigError {
                        message: format!(
                            "Unable to determine table cell model variant from '{}'. \
                             Provide `model_variant(...)` on the builder or use a filename \
                             containing 'wired_table_cell' or 'wireless_table_cell'.",
                            model_source.display_path().display()
                        ),
                    })?;
                variant.to_model_config()
            }
        };

        let inference = if let Some(ort_cfg) = self.ort_config {
            let common = ModelInferenceConfig {
                ort_session: Some(super::prefer_heuristic_cudnn_search(ort_cfg)),
                ..Default::default()
            };
            OrtInfer::from_config(&common, model_source, None)?
        } else {
            OrtInfer::new(model_source, None)?
        };

        let mut model_builder = RTDetrModelBuilder::new();
        if let Some((h, w)) = model_config.input_size {
            model_builder = model_builder.image_shape(h, w);
        }
        let model = model_builder.build(inference)?;

        let postprocessor = LayoutPostProcess::new(
            model_config.num_classes,
            self.config.score_threshold,
            0.5,
            self.config.max_cells,
            "rtdetr".to_string(),
        )
        .with_apply_nms(false);

        Ok(TableCellDetectionPredictor {
            model,
            postprocessor,
            model_config,
            config: self.config,
        })
    }
}

impl Default for TableCellDetectionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::TableCellModelVariant;

    #[test]
    fn test_from_model_type_accepts_dash_form() {
        assert_eq!(
            TableCellModelVariant::from_model_type("rt-detr-l_wired_table_cell_det"),
            Some(TableCellModelVariant::RTDetrLWired)
        );
        assert_eq!(
            TableCellModelVariant::from_model_type("rt_detr_l_wireless_table_cell_det"),
            None
        );
        assert_eq!(
            TableCellModelVariant::from_model_type("rt-detr-l_wired_table_cell_det "),
            None
        );
    }
}
