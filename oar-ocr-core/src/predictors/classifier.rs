//! Shared PP-LCNet image classification core for orientation and table classifiers.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::core::config::OrtSessionConfig;
use crate::core::{ModelSource, OCRError, OcrResult};
use crate::models::classification::{
    PPLCNetModel, PPLCNetModelBuilder, PPLCNetPostprocessConfig, PPLCNetPreprocessConfig,
};

/// A single classification result with class ID, label, and confidence score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Classification {
    /// Class index (0-based)
    pub class_id: usize,
    /// Human-readable class label
    pub label: String,
    /// Confidence score (0.0 to 1.0)
    pub score: f32,
}

impl Classification {
    /// Creates a new classification result.
    pub fn new(class_id: usize, label: String, score: f32) -> Self {
        Self {
            class_id,
            label,
            score,
        }
    }
}

#[derive(Debug)]
pub(super) struct PplcnetClassifier {
    model: PPLCNetModel,
    labels: Vec<String>,
    topk: usize,
    score_threshold: f32,
    task_name: &'static str,
}

impl PplcnetClassifier {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        model_source: ModelSource,
        ort_config: Option<OrtSessionConfig>,
        input_shape: (u32, u32),
        direct_resize: bool,
        labels: Vec<String>,
        topk: usize,
        score_threshold: f32,
        task_name: &'static str,
    ) -> OcrResult<Self> {
        let model_source = super::resolve_model_source(model_source)?;
        let mut preprocess = PPLCNetPreprocessConfig {
            input_shape,
            ..Default::default()
        };
        if direct_resize {
            preprocess.resize_short = None;
        }
        let mut builder = PPLCNetModelBuilder::new().preprocess_config(preprocess);
        if let Some(ort_cfg) = ort_config {
            builder = builder.with_ort_config(ort_cfg);
        }
        let model = builder.build(model_source)?;
        Ok(Self {
            model,
            labels,
            topk,
            score_threshold,
            task_name,
        })
    }

    pub(super) fn classify(&self, images: &[&RgbImage]) -> OcrResult<Vec<Vec<Classification>>> {
        super::ensure_non_empty(images, self.task_name)?;
        let postprocess = PPLCNetPostprocessConfig {
            labels: self.labels.clone(),
            topk: self.topk,
        };
        let output = self.model.forward_refs(images, &postprocess).map_err(|e| {
            OCRError::adapter_execution_error(
                self.task_name,
                format!("classification failed (topk={})", self.topk),
                e,
            )
        })?;

        let label_names = output.label_names.unwrap_or_else(|| {
            output
                .class_ids
                .iter()
                .map(|ids| {
                    ids.iter()
                        .map(|&id| {
                            self.labels
                                .get(id)
                                .cloned()
                                .unwrap_or_else(|| id.to_string())
                        })
                        .collect()
                })
                .collect()
        });

        Ok(output
            .class_ids
            .into_iter()
            .zip(output.scores)
            .zip(label_names)
            .map(|((class_ids, scores), labels)| {
                class_ids
                    .into_iter()
                    .zip(scores)
                    .zip(labels)
                    .filter(|((_, score), _)| *score >= self.score_threshold)
                    .map(|((class_id, score), label)| Classification::new(class_id, label, score))
                    .collect()
            })
            .collect())
    }
}
