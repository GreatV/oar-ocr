//! Text Detection Predictor
//!
//! Detects text regions in images using the DB (Differentiable Binarization) model.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::detection::db::{
    DBModel, DBModelBuilder, DBPostprocessConfig, DBPreprocessConfig, DbGeometry,
    DetectionPreprocessing,
};
use crate::processors::{BoundingBox, BoxType, LimitType, ScoreMode};

/// A single detected text region with its bounding polygon and confidence score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    /// Bounding box or polygon of the detected region
    pub bbox: BoundingBox,
    /// Confidence score (0.0 to 1.0)
    pub score: f32,
}

impl Detection {
    pub fn new(bbox: BoundingBox, score: f32) -> Self {
        Self { bbox, score }
    }
}

/// Text lines of one image with the faint short-token candidates beside them.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LineDetections {
    /// Detected line boxes.
    pub lines: Vec<BoundingBox>,
    /// Regions the detector scored under its threshold beside a detected line.
    pub faint: Vec<BoundingBox>,
}

/// Configuration for text detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextDetectionConfig {
    /// Pixel probability threshold (default: 0.3)
    pub score_threshold: f32,
    /// Box confidence threshold (default: 0.6)
    pub box_threshold: f32,
    /// Polygon unclip expansion ratio (default: 1.5)
    pub unclip_ratio: f32,
    /// Maximum number of candidate regions per image (default: 1000)
    pub max_candidates: usize,
    /// Optional resize limit side length
    pub limit_side_len: Option<u32>,
    /// Optional resize limit type (Min or Max)
    pub limit_type: Option<LimitType>,
    /// Optional maximum allowed side length
    pub max_side_len: Option<u32>,
}

impl Default for TextDetectionConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.3,
            box_threshold: 0.6,
            unclip_ratio: 1.5,
            max_candidates: 1000,
            limit_side_len: None,
            limit_type: None,
            max_side_len: None,
        }
    }
}

impl TextDetectionConfig {
    pub fn validate(&self) -> OcrResult<()> {
        super::validate_unit_range("score_threshold", self.score_threshold)?;
        super::validate_unit_range("box_threshold", self.box_threshold)?;
        if self.unclip_ratio < 0.0 {
            return Err(OCRError::ConfigError {
                message: "unclip_ratio must be at least 0.0".to_string(),
            });
        }
        super::validate_min_usize("max_candidates", self.max_candidates, 1)
    }
}

/// Text detection prediction result.
#[derive(Debug, Clone)]
pub struct TextDetectionResult {
    /// Detected text regions for each input image
    pub detections: Vec<Vec<Detection>>,
}

type PerImage<T> = Vec<Vec<T>>;

/// Text detection predictor backed by a DB model.
#[derive(Debug)]
pub struct TextDetectionPredictor {
    model: DBModel,
    preprocessing: DetectionPreprocessing,
    geometry: DbGeometry,
    config: TextDetectionConfig,
}

impl TextDetectionPredictor {
    pub fn builder() -> TextDetectionPredictorBuilder {
        TextDetectionPredictorBuilder::new()
    }

    pub fn recommended_batch_size(&self) -> usize {
        8
    }

    fn detect(
        &self,
        images: &[&RgbImage],
        config: &TextDetectionConfig,
        with_faint: bool,
    ) -> OcrResult<(PerImage<Detection>, PerImage<BoundingBox>)> {
        super::ensure_non_empty(images, "text detection")?;
        let geometry_config = crate::processors::DBPostProcessConfig::new(
            config.score_threshold,
            config.box_threshold,
            config.unclip_ratio,
        );
        let (model_output, faint) = self
            .model
            .detect_with_geometry(
                images,
                self.preprocessing,
                self.geometry,
                config.limit_side_len.unwrap_or(1280),
                &geometry_config,
                with_faint,
            )
            .map_err(|e| {
                OCRError::adapter_execution_error(
                    "TextDetectionPredictor",
                    format!(
                        "failed to detect text (score_threshold={}, box_threshold={}, unclip_ratio={})",
                        config.score_threshold, config.box_threshold, config.unclip_ratio
                    ),
                    e,
                )
            })?;
        let detections = model_output
            .boxes
            .into_iter()
            .zip(model_output.scores)
            .map(|(boxes, scores)| {
                boxes
                    .into_iter()
                    .zip(scores)
                    .map(|(bbox, score)| Detection::new(bbox, score))
                    .collect()
            })
            .collect();
        Ok((detections, faint))
    }

    /// Predict text regions in the given images.
    pub fn predict(&self, images: &[RgbImage]) -> OcrResult<TextDetectionResult> {
        self.predict_refs(&super::slice_refs(images))
    }

    /// Predict text regions for borrowed image references.
    pub fn predict_refs(&self, images: &[&RgbImage]) -> OcrResult<TextDetectionResult> {
        let (detections, _) = self.detect(images, &self.config, false)?;
        Ok(TextDetectionResult { detections })
    }

    /// Detect text lines and, per image, the faint short-token candidates of the same pass.
    ///
    /// Only [`DbGeometry::LineKernels`] finds candidates. They are worth keeping only when a
    /// recognizer reads them confidently.
    pub fn detect_with_faint(&self, images: &[&RgbImage]) -> OcrResult<Vec<LineDetections>> {
        let (detections, faint) = self.detect(images, &self.config, true)?;
        Ok(detections
            .into_iter()
            .zip(faint)
            .map(|(lines, faint)| LineDetections {
                lines: lines.into_iter().map(|d| d.bbox).collect(),
                faint,
            })
            .collect())
    }
}

/// Builder for [`TextDetectionPredictor`].
#[derive(Debug, Clone)]
pub struct TextDetectionPredictorBuilder {
    config: TextDetectionConfig,
    ort_config: Option<OrtSessionConfig>,
    preprocessing: DetectionPreprocessing,
    geometry: DbGeometry,
    text_type: Option<String>,
}

impl TextDetectionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: TextDetectionConfig::default(),
            ort_config: None,
            preprocessing: DetectionPreprocessing::Standard,
            geometry: DbGeometry::Standard,
            text_type: None,
        }
    }

    pub fn with_config(mut self, config: TextDetectionConfig) -> Self {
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

    pub fn box_threshold(mut self, threshold: f32) -> Self {
        self.config.box_threshold = threshold;
        self
    }

    pub fn unclip_ratio(mut self, ratio: f32) -> Self {
        self.config.unclip_ratio = ratio;
        self
    }

    pub fn max_candidates(mut self, max: usize) -> Self {
        self.config.max_candidates = max;
        self
    }

    pub fn preprocessing(mut self, policy: DetectionPreprocessing) -> Self {
        self.preprocessing = policy;
        self
    }

    pub fn geometry(mut self, policy: DbGeometry) -> Self {
        self.geometry = policy;
        self
    }

    /// Sets the text type (`"seal"` uses `736/Min` + polygon boxes; general uses `960/Max` + quads).
    pub fn text_type(mut self, text_type: impl Into<String>) -> Self {
        self.text_type = Some(text_type.into());
        self
    }

    pub fn build(self, model_source: impl Into<ModelSource>) -> OcrResult<TextDetectionPredictor> {
        self.config.validate()?;
        let model_source = super::resolve_model_source(model_source.into())?;

        let is_seal = self
            .text_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("seal"));

        let mut preprocess_config = if is_seal {
            DBPreprocessConfig {
                limit_side_len: Some(736),
                limit_type: Some(LimitType::Min),
                max_side_limit: Some(4000),
                ..Default::default()
            }
        } else {
            DBPreprocessConfig {
                limit_side_len: Some(960),
                limit_type: Some(LimitType::Max),
                max_side_limit: Some(4000),
                ..Default::default()
            }
        };

        if let Some(limit) = self.config.limit_side_len {
            preprocess_config.limit_side_len = Some(limit);
        }
        if let Some(limit_type) = self.config.limit_type.clone() {
            preprocess_config.limit_type = Some(limit_type);
        }
        if let Some(max_limit) = self.config.max_side_len {
            preprocess_config.max_side_limit = Some(max_limit);
        }

        let postprocess_config = DBPostprocessConfig {
            score_threshold: self.config.score_threshold,
            box_threshold: self.config.box_threshold,
            unclip_ratio: self.config.unclip_ratio,
            max_candidates: self.config.max_candidates,
            use_dilation: false,
            score_mode: ScoreMode::Fast,
            box_type: if is_seal {
                BoxType::Poly
            } else {
                BoxType::Quad
            },
        };

        let mut model_builder = DBModelBuilder::new()
            .preprocess_config(preprocess_config)
            .postprocess_config(postprocess_config);
        if let Some(ort_cfg) = self.ort_config {
            model_builder = model_builder.with_ort_config(ort_cfg);
        }
        let model = model_builder.build(model_source)?;

        Ok(TextDetectionPredictor {
            model,
            preprocessing: self.preprocessing,
            geometry: self.geometry,
            config: self.config,
        })
    }
}

impl Default for TextDetectionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
