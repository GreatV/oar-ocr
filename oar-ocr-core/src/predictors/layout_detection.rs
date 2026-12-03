//! Layout Detection Predictor
//!
//! This module provides a high-level API for document layout detection.

use super::builder::PredictorBuilderState;
use crate::TaskPredictorBuilder;
use crate::core::OcrResult;
use crate::core::errors::OCRError;
use crate::core::traits::OrtConfigurable;
use crate::core::traits::task::ImageTaskInput;
use crate::core::traits::task::Task;
use crate::domain::adapters::{LayoutDetectionAdapter, LayoutDetectionAdapterBuilder};
pub use crate::domain::tasks::layout_detection::PageDeformation;
use crate::domain::tasks::layout_detection::{
    LayoutDetectionConfig, LayoutDetectionDetailedOutput, LayoutDetectionOutput,
    LayoutDetectionTask,
};
use image::RgbImage;

/// Layout detection prediction result
#[derive(Debug, Clone)]
pub struct LayoutDetectionResult {
    /// Detected layout elements for each input image
    pub elements: Vec<Vec<crate::domain::tasks::layout_detection::LayoutDetectionElement>>,
    /// Whether elements are already sorted by reading order (e.g., from PP-DocLayoutV2)
    ///
    /// When `true`, downstream consumers can skip reading order sorting algorithms
    /// as the elements are already in the correct reading order based on model output.
    pub is_reading_order_sorted: bool,
}

/// Layout detection result with the page geometry of models that predict it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LayoutDetectionDetailedResult {
    /// Detected layout elements for each input image.
    pub elements: Vec<Vec<crate::domain::tasks::layout_detection::LayoutDetectionElement>>,
    /// Whether elements are already sorted by reading order.
    pub is_reading_order_sorted: bool,
    /// Page geometry for each input image (PP-DocLayoutV4's `warp_params`);
    /// `None` for models without a deformation head.
    pub page_deformations: Vec<Option<PageDeformation>>,
}

/// Layout detection predictor
pub struct LayoutDetectionPredictor {
    adapter: Box<LayoutDetectionAdapter>,
    task: LayoutDetectionTask,
    config: LayoutDetectionConfig,
}

impl LayoutDetectionPredictor {
    pub fn builder() -> LayoutDetectionPredictorBuilder {
        LayoutDetectionPredictorBuilder::new()
    }

    /// Predict layout elements in the given images.
    pub fn predict(&self, images: Vec<RgbImage>) -> OcrResult<LayoutDetectionResult> {
        let result = self.predict_detailed(images)?;
        Ok(LayoutDetectionResult {
            elements: result.elements,
            is_reading_order_sorted: result.is_reading_order_sorted,
        })
    }

    /// Predict layout elements and, for models that estimate it, each page's
    /// deformation.
    pub fn predict_detailed(
        &self,
        images: Vec<RgbImage>,
    ) -> OcrResult<LayoutDetectionDetailedResult> {
        let input = ImageTaskInput::new(images);
        self.task.validate_input(&input)?;
        let output = self.adapter.execute_detailed(input, Some(&self.config))?;
        let LayoutDetectionDetailedOutput {
            elements,
            is_reading_order_sorted,
            page_deformations,
        } = output;
        let output = LayoutDetectionOutput {
            elements,
            is_reading_order_sorted,
        };
        self.task.validate_output(&output)?;
        Ok(LayoutDetectionDetailedResult {
            elements: output.elements,
            is_reading_order_sorted: output.is_reading_order_sorted,
            page_deformations,
        })
    }
}

#[derive(TaskPredictorBuilder)]
#[builder(config = LayoutDetectionConfig)]
pub struct LayoutDetectionPredictorBuilder {
    state: PredictorBuilderState<LayoutDetectionConfig>,
    model_name: Option<String>,
}

impl LayoutDetectionPredictorBuilder {
    pub fn new() -> Self {
        Self {
            state: PredictorBuilderState::new(LayoutDetectionConfig::default()),
            model_name: None,
        }
    }

    /// Creates a builder with PP-StructureV3 default class thresholds.
    pub fn with_pp_structurev3_thresholds() -> Self {
        Self {
            state: PredictorBuilderState::new(
                LayoutDetectionConfig::with_pp_structurev3_thresholds(),
            ),
            model_name: None,
        }
    }

    pub fn model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = Some(name.into());
        self
    }

    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.state.config_mut().score_threshold = threshold;
        self
    }

    pub fn build(
        self,
        model_source: impl Into<crate::core::ModelSource>,
    ) -> OcrResult<LayoutDetectionPredictor> {
        let (config, ort_config) = self.state.into_parts();
        let mut adapter_builder = LayoutDetectionAdapterBuilder::new().task_config(config.clone());

        // Set model configuration if model_name was provided
        if let Some(model_name) = self.model_name {
            let model_config = Self::get_model_config(&model_name)?;
            adapter_builder = adapter_builder.model_config(model_config);
        }

        if let Some(ort_cfg) = ort_config {
            adapter_builder = adapter_builder.with_ort_config(ort_cfg);
        }

        let adapter = super::build_adapter(adapter_builder, model_source)?;
        let task = LayoutDetectionTask::new(config.clone());
        Ok(LayoutDetectionPredictor {
            adapter,
            task,
            config,
        })
    }

    /// Supported layout model names
    const SUPPORTED_MODELS: &'static [&'static str] = &[
        "picodet_layout_1x",
        "picodet_layout_1x_table",
        "picodet_s_layout_3cls",
        "picodet_l_layout_3cls",
        "picodet_s_layout_17cls",
        "picodet_l_layout_17cls",
        "rtdetr_h_layout_3cls",
        "rt_detr_h_layout_3cls",
        "rtdetr_h_layout_17cls",
        "rt_detr_h_layout_17cls",
        "pp_docblocklayout",
        "pp_doclayout_s",
        "pp_doclayout_m",
        "pp_doclayout_l",
        "pp_doclayout_plus_l",
        "pp_doclayoutv2",
        "pp_doclayout_v2",
        "pp_doclayoutv3",
        "pp_doclayout_v3",
        "pp_doclayoutv4",
        "pp_doclayout_v4",
    ];

    fn get_model_config(model_name: &str) -> OcrResult<crate::domain::adapters::LayoutModelConfig> {
        use crate::domain::adapters::LayoutModelConfig;

        let normalized = model_name.to_lowercase().replace('-', "_");
        let config = match normalized.as_str() {
            "picodet_layout_1x" => LayoutModelConfig::picodet_layout_1x(),
            "picodet_layout_1x_table" => LayoutModelConfig::picodet_layout_1x_table(),
            "picodet_s_layout_3cls" => LayoutModelConfig::picodet_s_layout_3cls(),
            "picodet_l_layout_3cls" => LayoutModelConfig::picodet_l_layout_3cls(),
            "picodet_s_layout_17cls" => LayoutModelConfig::picodet_s_layout_17cls(),
            "picodet_l_layout_17cls" => LayoutModelConfig::picodet_l_layout_17cls(),
            "rtdetr_h_layout_3cls" | "rt_detr_h_layout_3cls" => {
                LayoutModelConfig::rtdetr_h_layout_3cls()
            }
            "rtdetr_h_layout_17cls" | "rt_detr_h_layout_17cls" => {
                LayoutModelConfig::rtdetr_h_layout_17cls()
            }
            "pp_docblocklayout" => LayoutModelConfig::pp_docblocklayout(),
            "pp_doclayout_s" => LayoutModelConfig::pp_doclayout_s(),
            "pp_doclayout_m" => LayoutModelConfig::pp_doclayout_m(),
            "pp_doclayout_l" => LayoutModelConfig::pp_doclayout_l(),
            "pp_doclayout_plus_l" => LayoutModelConfig::pp_doclayout_plus_l(),
            "pp_doclayoutv2" | "pp_doclayout_v2" => LayoutModelConfig::pp_doclayoutv2(),
            "pp_doclayoutv3" | "pp_doclayout_v3" => LayoutModelConfig::pp_doclayoutv3(),
            "pp_doclayoutv4" | "pp_doclayout_v4" => LayoutModelConfig::pp_doclayoutv4(),
            _ => {
                return Err(OCRError::ConfigError {
                    message: format!(
                        "Unknown model name: '{}'. Supported models: {}",
                        model_name,
                        Self::SUPPORTED_MODELS.join(", ")
                    ),
                });
            }
        };

        Ok(config)
    }
}

impl Default for LayoutDetectionPredictorBuilder {
    fn default() -> Self {
        Self::new()
    }
}
