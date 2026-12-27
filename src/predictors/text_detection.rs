//! Text Detection Predictor
//!
//! Detects text regions in images using the DB (Differentiable Binarization) model.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::detection::db::{
    DBModel, DBModelBuilder, DBPostprocessConfig, DBPreprocessConfig, DbGeometry,
    DetectionPreprocessing, DetectionTiling,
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
    /// The detection parameters of the PaddleOCR general OCR pipeline, as [`OAROCRBuilder::pp_ocrv6`](crate::oarocr::OAROCRBuilder::pp_ocrv6) sets them (PaddleX `OCR.yaml`: `thresh` 0.3, `box_thresh` 0.6, `unclip_ratio` 1.5, `limit_side_len` 64 with `limit_type` min, `max_side_limit` 4000), with the 3000 `max_candidates` the pipeline reads from the PP-OCRv6 model configs.
    ///
    /// For detection on its own with [`TextDetectionPredictor`], without building the pipeline.
    pub fn pp_ocrv6() -> Self {
        Self {
            score_threshold: 0.3,
            box_threshold: 0.6,
            unclip_ratio: 1.5,
            max_candidates: 3000,
            limit_side_len: Some(64),
            limit_type: Some(LimitType::Min),
            max_side_len: Some(4000),
        }
    }

    /// Sets the pixel probability threshold.
    pub fn with_score_threshold(mut self, score_threshold: f32) -> Self {
        self.score_threshold = score_threshold;
        self
    }

    /// Sets the box confidence threshold.
    pub fn with_box_threshold(mut self, box_threshold: f32) -> Self {
        self.box_threshold = box_threshold;
        self
    }

    /// Sets the polygon unclip expansion ratio.
    pub fn with_unclip_ratio(mut self, unclip_ratio: f32) -> Self {
        self.unclip_ratio = unclip_ratio;
        self
    }

    /// Sets the maximum number of candidate regions per image.
    pub fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }

    /// Sets the resize limit side length.
    pub fn with_limit_side_len(mut self, limit_side_len: u32) -> Self {
        self.limit_side_len = Some(limit_side_len);
        self
    }

    /// Sets the resize limit type.
    pub fn with_limit_type(mut self, limit_type: LimitType) -> Self {
        self.limit_type = Some(limit_type);
        self
    }

    /// Sets the maximum allowed side length.
    pub fn with_max_side_len(mut self, max_side_len: u32) -> Self {
        self.max_side_len = Some(max_side_len);
        self
    }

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
    tiling: Option<DetectionTiling>,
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
                self.tiling,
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
    tiling: Option<DetectionTiling>,
    text_type: Option<String>,
}

impl TextDetectionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            config: TextDetectionConfig::default(),
            ort_config: None,
            preprocessing: DetectionPreprocessing::Standard,
            geometry: DbGeometry::Standard,
            tiling: None,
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

    /// Runs the detector on overlapping tiles of the resized input when its longer side exceeds the tile window.
    ///
    /// Off by default. [`build`](Self::build) fails when tiling cannot apply: with non-standard preprocessing, OpenCv or LineKernels geometry, or with a `Max` resize limit no larger than the window. See [`DetectionTiling`].
    pub fn tiling(mut self, tiling: DetectionTiling) -> Self {
        self.tiling = Some(tiling);
        self
    }

    /// Sets the text type (`"seal"` uses `736/Min` + polygon boxes; general uses `960/Max` + quads).
    pub fn text_type(mut self, text_type: impl Into<String>) -> Self {
        self.text_type = Some(text_type.into());
        self
    }

    pub fn build(self, model_source: impl Into<ModelSource>) -> OcrResult<TextDetectionPredictor> {
        self.config.validate()?;
        if let Some(tiling) = &self.tiling {
            tiling.validate()?;
            if self.preprocessing != DetectionPreprocessing::Standard
                || !matches!(self.geometry, DbGeometry::Standard | DbGeometry::DenseLines)
            {
                return Err(OCRError::ConfigError {
                    message:
                        "detection tiling needs standard preprocessing with standard or dense-line geometry"
                            .to_string(),
                });
            }
        }
        let is_seal = self
            .text_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("seal"));

        if self.geometry == DbGeometry::DenseLines
            && (is_seal || self.preprocessing != DetectionPreprocessing::Standard)
        {
            return Err(OCRError::ConfigError {
                message: "dense-line recovery requires standard preprocessing and quadrilateral text boxes".to_string(),
            });
        }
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
        if let Some(tiling) = &self.tiling
            && preprocess_config.limit_type == Some(LimitType::Max)
            && preprocess_config
                .limit_side_len
                .is_some_and(|limit| limit <= tiling.window)
        {
            return Err(OCRError::ConfigError {
                message: format!(
                    "detection tiling has no effect: the Max limit of {} keeps the detector input within the {}-pixel window; use LimitType::Min as the PP-OCRv6 presets do",
                    preprocess_config.limit_side_len.unwrap_or_default(),
                    tiling.window
                ),
            });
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

        let model_source = super::resolve_model_source(model_source.into())?;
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
            tiling: self.tiling,
            config: self.config,
        })
    }
}

impl Default for TextDetectionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiling_is_rejected_where_it_cannot_apply() {
        let tiled = || TextDetectionPredictor::builder().tiling(DetectionTiling::default());
        // The general default (960, Max) never lets the input exceed the window.
        let no_effect = tiled().build("missing.onnx").unwrap_err();
        assert!(no_effect.to_string().contains("no effect"), "{no_effect}");
        let other_path = tiled()
            .with_config(TextDetectionConfig::default().with_limit_type(LimitType::Min))
            .preprocessing(DetectionPreprocessing::AreaLongSide)
            .build("missing.onnx")
            .unwrap_err();
        assert!(other_path.to_string().contains("standard"), "{other_path}");
    }
}
