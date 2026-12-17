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
#[expect(clippy::enum_variant_names, reason = "Sla is part of each model name")]
enum TableStructureModelFamily {
    SlaNext,
    SlaNetPlus,
    SlaNet,
}

impl TableStructureModelFamily {
    fn from_model_name(model_name: &str) -> Option<Self> {
        match model_name {
            "SLANeXt_wired" | "SLANeXt_wireless" => Some(Self::SlaNext),
            "SLANet_plus" => Some(Self::SlaNetPlus),
            "SLANet" => Some(Self::SlaNet),
            _ => None,
        }
    }

    fn architecture_from_path(path: &Path) -> Option<Self> {
        let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
        if stem.contains("slanext") {
            Some(Self::SlaNext)
        } else if stem.contains("slanet_plus")
            || stem.contains("slanet-plus")
            || stem.contains("slanetplus")
        {
            Some(Self::SlaNetPlus)
        } else if stem.contains("slanet") {
            Some(Self::SlaNet)
        } else {
            None
        }
    }

    /// Only SLANet_plus predicts coordinates relative to the padded square.
    fn box_normalization(self) -> TableBoxNormalization {
        match self {
            Self::SlaNext | Self::SlaNet => TableBoxNormalization::ImageSize,
            Self::SlaNetPlus => TableBoxNormalization::PaddedSquare,
        }
    }

    fn default_input_shape(self) -> (u32, u32) {
        match self {
            Self::SlaNext => TableStructureRecognitionPredictor::DEFAULT_INPUT_SHAPE,
            Self::SlaNet | Self::SlaNetPlus => {
                TableStructureRecognitionPredictor::DEFAULT_WIRELESS_INPUT_SHAPE
            }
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
    box_normalization: Option<TableBoxNormalization>,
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
            box_normalization: None,
        }
    }

    /// Use SLANeXt defaults when neither the model name nor the filename identifies the architecture.
    pub fn wired() -> Self {
        let mut b = Self::new();
        b.family_override = Some(TableStructureModelFamily::SlaNext);
        b
    }

    /// Use SLANet_plus defaults when neither the model name nor the filename identifies the architecture.
    pub fn wireless() -> Self {
        let mut b = Self::new();
        b.family_override = Some(TableStructureModelFamily::SlaNetPlus);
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

    /// Select the architecture explicitly, overriding the filename and table type.
    pub fn model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = Some(name.into());
        self
    }

    pub fn input_shape(mut self, height: u32, width: u32) -> Self {
        self.input_shape = Some((height, width));
        self
    }

    /// Override the model's cell box normalization without changing its input shape.
    /// Useful for renamed or in-memory weights with a custom coordinate convention.
    pub fn box_normalization(mut self, box_normalization: TableBoxNormalization) -> Self {
        self.box_normalization = Some(box_normalization);
        self
    }

    fn resolve_model_settings(
        &self,
        model_source: &ModelSource,
    ) -> OcrResult<(TableStructureModelFamily, TableBoxNormalization)> {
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
        } else {
            // A table type describes the ruling lines. SLANeXt_wireless still uses SLANeXt.
            // A bare "wired" hint has the same fallback as an unrecognized filename.
            model_source
                .as_path()
                .and_then(TableStructureModelFamily::architecture_from_path)
                .or(self.family_override)
                .unwrap_or(TableStructureModelFamily::SlaNext)
        };
        let normalization = self
            .box_normalization
            .unwrap_or_else(|| family.box_normalization());
        Ok((family, normalization))
    }

    pub fn build(
        self,
        model_source: impl Into<ModelSource>,
    ) -> OcrResult<TableStructureRecognitionPredictor> {
        self.config.validate()?;
        let model_source = model_source.into();
        let (family, normalization) = self.resolve_model_settings(&model_source)?;
        let dict_path = self.dict_path.ok_or_else(|| {
            OCRError::missing_field("dict_path", "TableStructureRecognitionPredictor")
        })?;
        let model_source = super::resolve_model_source(model_source)?;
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
        let decoder =
            TableStructureDecode::from_dict_path(&dict_path)?.with_box_normalization(normalization);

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
    use super::{
        ModelSource, OCRError,
        TableBoxNormalization::{ImageSize, PaddedSquare},
        TableStructureModelFamily::{SlaNet, SlaNetPlus, SlaNext},
        TableStructureRecognitionPredictorBuilder as Builder,
    };

    #[test]
    fn explicit_model_name_takes_precedence_and_must_be_known() {
        for name in ["SLANeXt_wired", "SLANeXt_wireless"] {
            let builder = Builder::wireless().model_name(name);
            assert_eq!(
                builder
                    .resolve_model_settings(&"slanet_plus.onnx".into())
                    .unwrap(),
                (SlaNext, ImageSize)
            );
        }
        for (name, expected) in [
            ("SLANet", (SlaNet, ImageSize)),
            ("SLANet_plus", (SlaNetPlus, PaddedSquare)),
        ] {
            let builder = Builder::wired().model_name(name);
            assert_eq!(
                builder
                    .resolve_model_settings(&"slanext_wired.onnx".into())
                    .unwrap(),
                expected
            );
        }
        assert!(matches!(
            Builder::wireless()
                .model_name("unknown")
                .resolve_model_settings(&"slanext_wireless.onnx".into()),
            Err(OCRError::ConfigError { .. })
        ));
    }

    #[test]
    fn architecture_in_filename_beats_table_type() {
        for (path, expected) in [
            ("slanext_wireless.onnx", (SlaNext, ImageSize)),
            ("slanet_plus.onnx", (SlaNetPlus, PaddedSquare)),
            ("slanet-plus.onnx", (SlaNetPlus, PaddedSquare)),
            ("SLANetPlus.onnx", (SlaNetPlus, PaddedSquare)),
            ("slanext/export_SLANet.onnx", (SlaNet, ImageSize)),
        ] {
            let builder = if expected.0 == SlaNext {
                Builder::wireless()
            } else {
                Builder::wired()
            };
            let settings = builder.resolve_model_settings(&path.into()).unwrap();
            assert_eq!(settings, expected, "{path}");
        }
        assert_eq!(SlaNext.default_input_shape(), (512, 512));
        assert_eq!(SlaNet.default_input_shape(), (488, 488));
        assert_eq!(SlaNetPlus.default_input_shape(), (488, 488));
    }

    #[test]
    fn table_type_is_a_fallback_and_box_normalization_is_independent() {
        let memory = ModelSource::from(vec![0u8]);
        for source in [
            ModelSource::from("custom.onnx"),
            "custom_wired.onnx".into(),
            memory,
        ] {
            assert_eq!(
                Builder::new().resolve_model_settings(&source).unwrap(),
                (SlaNext, ImageSize)
            );
            assert_eq!(
                Builder::wireless().resolve_model_settings(&source).unwrap(),
                (SlaNetPlus, PaddedSquare)
            );
            assert_eq!(
                Builder::wireless()
                    .box_normalization(ImageSize)
                    .resolve_model_settings(&source)
                    .unwrap(),
                (SlaNetPlus, ImageSize)
            );
        }
    }
}
