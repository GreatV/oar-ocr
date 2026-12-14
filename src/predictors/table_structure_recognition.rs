//! Table Structure Recognition Predictor
//!
//! Recognizes table structure as HTML tokens and cell bounding boxes using SLANet / SLANeXt.

use std::path::{Path, PathBuf};

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::recognition::{SLANetModel, SLANetModelBuilder};
use crate::processors::{TableBoxNormalization, TableStructureDecode};

/// Configuration for table structure recognition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableStructureRecognitionConfig {
    /// Minimum structure confidence score threshold (default: 0.5)
    pub score_threshold: f32,
    /// Maximum number of structure tokens per table (default: 500)
    pub max_structure_length: usize,
}

impl Default for TableStructureRecognitionConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.5,
            max_structure_length: 500,
        }
    }
}

impl TableStructureRecognitionConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_min_usize("max_structure_length", self.max_structure_length, 1)
    }
}

/// Table structure recognition prediction result.
#[derive(Debug, Clone)]
pub struct TableStructureRecognitionResult {
    /// Recognized table structures as HTML token sequences (one per image)
    pub structures: Vec<Vec<String>>,
    /// Bounding boxes for table cells as 8-point coordinates (one per image)
    pub bboxes: Vec<Vec<Vec<f32>>>,
    /// Mean structure confidence score per image
    pub structure_scores: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableStructureModelFamily {
    Wired,
    Wireless,
}

impl TableStructureModelFamily {
    /// `Wired` carries the 512x512 default (SLANeXt); `Wireless` carries 488x488 (SLANet/SLANet_plus).
    fn from_model_name(model_name: &str) -> Option<Self> {
        match model_name {
            "SLANeXt_wired" | "SLANeXt_wireless" => Some(Self::Wired),
            "SLANet" | "SLANet_plus" => Some(Self::Wireless),
            _ => None,
        }
    }

    fn detect_from_path(path: &Path) -> Option<Self> {
        let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
        if stem.contains("slanext") {
            Some(Self::Wired)
        } else if stem.contains("slanet_plus") || stem.contains("slanet") {
            Some(Self::Wireless)
        } else if stem.contains("wired") {
            Some(Self::Wired)
        } else {
            None
        }
    }

    /// How the family's models normalise their cell boxes: SLANeXt by the image's width and height,
    /// SLANet_plus by the padded square (PaddleX's `TableLabelDecode` scales every model but SLANet by the
    /// longest side, which puts SLANeXt's boxes of a wide table below the image).
    fn box_normalization(self) -> TableBoxNormalization {
        match self {
            Self::Wired => TableBoxNormalization::ImageSize,
            Self::Wireless => TableBoxNormalization::PaddedSquare,
        }
    }

    fn default_input_shape(self) -> (u32, u32) {
        match self {
            Self::Wired => TableStructureRecognitionPredictor::DEFAULT_INPUT_SHAPE,
            Self::Wireless => TableStructureRecognitionPredictor::DEFAULT_WIRELESS_INPUT_SHAPE,
        }
    }
}

/// Table structure recognition predictor backed by SLANet / SLANeXt.
#[derive(Debug)]
pub struct TableStructureRecognitionPredictor {
    model: SLANetModel,
    decoder: TableStructureDecode,
    config: TableStructureRecognitionConfig,
}

impl TableStructureRecognitionPredictor {
    /// Default input shape for wired table structure recognition (SLANeXt).
    pub const DEFAULT_INPUT_SHAPE: (u32, u32) = (512, 512);
    /// Default input shape for wireless table structure recognition (SLANet / SLANet_plus).
    pub const DEFAULT_WIRELESS_INPUT_SHAPE: (u32, u32) = (488, 488);

    pub fn builder() -> TableStructureRecognitionPredictorBuilder {
        TableStructureRecognitionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        8
    }

    /// Predict table structures for the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<TableStructureRecognitionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict table structures for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<TableStructureRecognitionResult> {
        super::ensure_non_empty(images, "table structure recognition")?;
        let num_images = images.len();

        let model_output = self.model.forward_refs(images).map_err(|e| {
            OCRError::adapter_execution_error(
                "TableStructureRecognitionPredictor",
                format!("model forward (batch_size={num_images})"),
                e,
            )
        })?;

        let decode_output = self
            .decoder
            .decode(
                &model_output.structure_logits,
                &model_output.bbox_preds,
                &model_output.shape_info,
            )
            .map_err(|e| {
                OCRError::adapter_execution_error("TableStructureRecognitionPredictor", "decode", e)
            })?;

        let mut structures = Vec::with_capacity(num_images);
        let mut bboxes = Vec::with_capacity(num_images);
        let mut structure_scores = Vec::with_capacity(num_images);

        for img_idx in 0..num_images {
            let structure_tokens =
                decode_output.structure_tokens.get(img_idx).ok_or_else(|| {
                    OCRError::InvalidInput {
                        message: format!("No structure tokens decoded for image {img_idx}"),
                    }
                })?;
            let image_bboxes =
                decode_output
                    .bboxes
                    .get(img_idx)
                    .ok_or_else(|| OCRError::InvalidInput {
                        message: format!("No bboxes decoded for image {img_idx}"),
                    })?;
            let structure_score = decode_output
                .structure_scores
                .get(img_idx)
                .copied()
                .unwrap_or(0.0);

            if structure_score < self.config.score_threshold {
                tracing::warn!(
                    "Image {}: Structure score {:.3} below threshold {:.3}, keeping result",
                    img_idx,
                    structure_score,
                    self.config.score_threshold
                );
            }

            let trimmed_tokens: Vec<String> = structure_tokens
                .iter()
                .take(self.config.max_structure_length)
                .cloned()
                .collect();
            let trimmed_len = trimmed_tokens.len();
            if trimmed_len < structure_tokens.len() {
                tracing::warn!(
                    "Image {}: Structure tokens {} exceed max {}, truncating output",
                    img_idx,
                    structure_tokens.len(),
                    self.config.max_structure_length
                );
            }

            let bbox: Vec<Vec<f32>> = if trimmed_len < structure_tokens.len() {
                let cell_count = crate::processors::parse_cell_grid_info(&trimmed_tokens).len();
                image_bboxes
                    .iter()
                    .take(cell_count)
                    .map(|coords| coords.to_vec())
                    .collect()
            } else {
                image_bboxes.iter().map(|coords| coords.to_vec()).collect()
            };

            structures.push(trimmed_tokens);
            bboxes.push(bbox);
            structure_scores.push(structure_score);
        }

        Ok(TableStructureRecognitionResult {
            structures,
            bboxes,
            structure_scores,
        })
    }
}

/// Builder for [`TableStructureRecognitionPredictor`].
#[derive(Debug, Clone)]
pub struct TableStructureRecognitionPredictorBuilder {
    config: TableStructureRecognitionConfig,
    ort_config: Option<OrtSessionConfig>,
    dict_path: Option<PathBuf>,
    model_name: Option<String>,
    input_shape: Option<(u32, u32)>,
    family_override: Option<TableStructureModelFamily>,
}

impl TableStructureRecognitionPredictorBuilder {
    const SUPPORTED_MODEL_NAMES: &'static [&'static str] =
        &["SLANeXt_wired", "SLANeXt_wireless", "SLANet", "SLANet_plus"];

    pub fn new() -> Self {
        Self {
            config: TableStructureRecognitionConfig::default(),
            ort_config: None,
            dict_path: None,
            model_name: None,
            input_shape: None,
            family_override: None,
        }
    }

    pub fn wired() -> Self {
        let mut b = Self::new();
        b.family_override = Some(TableStructureModelFamily::Wired);
        b
    }

    pub fn wireless() -> Self {
        let mut b = Self::new();
        b.family_override = Some(TableStructureModelFamily::Wireless);
        b
    }

    pub fn with_config(mut self, config: TableStructureRecognitionConfig) -> Self {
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

    pub fn dict_path<P: AsRef<Path>>(mut self, path: P) -> Self {
        self.dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    pub fn model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = Some(name.into());
        self
    }

    pub fn input_shape(mut self, height: u32, width: u32) -> Self {
        self.input_shape = Some((height, width));
        self
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<TableStructureRecognitionPredictor> {
        self.config.validate()?;
        let dict_path = self.dict_path.ok_or_else(|| {
            OCRError::missing_field("dict_path", "TableStructureRecognitionPredictor")
        })?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let family = if let Some(name) = self.model_name.as_deref() {
            TableStructureModelFamily::from_model_name(name).ok_or_else(|| {
                OCRError::ConfigError {
                    message: format!(
                        "Unknown model name '{}'. Supported names: {}",
                        name,
                        Self::SUPPORTED_MODEL_NAMES.join(", ")
                    ),
                }
            })?
        } else if let Some(family) = self.family_override {
            family
        } else {
            model_source
                .as_path()
                .and_then(TableStructureModelFamily::detect_from_path)
                .unwrap_or(TableStructureModelFamily::Wired)
        };

        let dict_path = super::resolve_asset_path(&dict_path)?;
        let input_size = self
            .input_shape
            .unwrap_or_else(|| family.default_input_shape());

        let mut model_builder = SLANetModelBuilder::new().input_size(input_size);
        if let Some(ort_cfg) = self.ort_config {
            model_builder =
                model_builder.with_ort_config(super::prefer_heuristic_cudnn_search(ort_cfg));
        }
        let model = model_builder.build(model_source)?;
        let decoder = TableStructureDecode::from_dict_path(&dict_path)?
            .with_box_normalization(family.box_normalization());

        Ok(TableStructureRecognitionPredictor {
            model,
            decoder,
            config: self.config,
        })
    }
}

impl Default for TableStructureRecognitionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{TableBoxNormalization, TableStructureModelFamily};
    use std::path::Path;

    #[test]
    fn test_model_family_resolution() {
        assert_eq!(
            TableStructureModelFamily::from_model_name("SLANeXt_wired"),
            Some(TableStructureModelFamily::Wired)
        );
        assert_eq!(
            TableStructureModelFamily::from_model_name("SLANeXt_wireless"),
            Some(TableStructureModelFamily::Wired)
        );
        assert_eq!(
            TableStructureModelFamily::from_model_name("SLANet_plus"),
            Some(TableStructureModelFamily::Wireless)
        );
        assert_eq!(TableStructureModelFamily::from_model_name("unknown"), None);
        assert_eq!(
            TableStructureModelFamily::Wired.box_normalization(),
            TableBoxNormalization::ImageSize
        );
        assert_eq!(
            TableStructureModelFamily::Wireless.box_normalization(),
            TableBoxNormalization::PaddedSquare
        );
        assert_eq!(
            TableStructureModelFamily::detect_from_path(Path::new("slanet_plus.onnx")),
            Some(TableStructureModelFamily::Wireless)
        );
        assert_eq!(
            TableStructureModelFamily::detect_from_path(Path::new("slanext_wired.onnx")),
            Some(TableStructureModelFamily::Wired)
        );
        assert_eq!(
            TableStructureModelFamily::detect_from_path(Path::new("custom.onnx")),
            None
        );
    }
}
