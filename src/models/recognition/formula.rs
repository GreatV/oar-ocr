//! Shared ONNX formula-recognition model engine backing PP-FormulaNet and UniMERNet.

use crate::core::OCRError;
use crate::core::config::{
    ModelInferenceConfig, OrtExecutionProvider, OrtGraphOptimizationLevel, OrtSessionConfig,
};
use crate::core::inference::{OrtInfer, TensorInput, TensorOutput};
use crate::processors::{
    FormulaPreprocessParams, FormulaPreprocessor, UniMERNetPreprocessParams, UniMERNetPreprocessor,
};
use image::RgbImage;
use ndarray::{ArrayBase, Axis, Data, Ix2};

/// Shared postprocessing configuration for formula token filtering.
#[derive(Debug, Clone)]
pub struct FormulaPostprocessConfig {
    /// Start-of-sequence token id.
    pub sos_token_id: i64,
    /// End-of-sequence token id.
    pub eos_token_id: i64,
    /// Tokenizer vocabulary size. Non-negative IDs at or above this value are
    /// treated as padding/sentinel values emitted by exported ONNX models.
    pub vocab_size: i64,
}

impl Default for FormulaPostprocessConfig {
    fn default() -> Self {
        Self {
            sos_token_id: 0,
            eos_token_id: 2,
            vocab_size: i64::MAX,
        }
    }
}

/// Shared output from ONNX formula recognition models.
#[derive(Debug, Clone)]
pub struct FormulaModelOutput {
    /// Token IDs for each image in the batch `[batch_size, max_length]`.
    pub token_ids: ndarray::Array2<i64>,
}

/// Shared preprocessing parameters used by both formula model variants.
#[derive(Debug, Clone)]
pub(crate) struct FormulaPreprocessSpec {
    pub(crate) target_size: (u32, u32),
    pub(crate) crop_threshold: u8,
    pub(crate) padding_multiple: usize,
    pub(crate) normalize_mean: [f32; 3],
    pub(crate) normalize_std: [f32; 3],
}

#[derive(Debug)]
enum PreprocessorKind {
    PPFormulaNet(FormulaPreprocessor),
    UniMERNet(UniMERNetPreprocessor),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FormulaVariant {
    PPFormulaNet,
    UniMERNet,
}

impl FormulaVariant {
    const fn model_name(self) -> &'static str {
        match self {
            Self::PPFormulaNet => "PP-FormulaNet",
            Self::UniMERNet => "UniMERNet",
        }
    }

    const fn default_target_size(self) -> (u32, u32) {
        match self {
            Self::PPFormulaNet => (384, 384),
            Self::UniMERNet => (672, 192),
        }
    }

    /// On CUDA, make PP-FormulaNet's BFC arena grow tightly (`SameAsRequested`)
    /// and disable memory patterns so variable-shape Loop self-attention caches
    /// do not fragment the arena. For UniMERNet, cap graph optimization at
    /// Level 1 without ConstantFolding to avoid ORT CUDA constant-folding bugs.
    pub(crate) fn configure_ort_for_cuda(self, mut config: OrtSessionConfig) -> OrtSessionConfig {
        match self {
            Self::PPFormulaNet => {
                if let Some(eps) = config.execution_providers.as_mut() {
                    for ep in eps.iter_mut() {
                        if let OrtExecutionProvider::CUDA {
                            arena_extend_strategy,
                            ..
                        } = ep
                            && arena_extend_strategy.is_none()
                        {
                            *arena_extend_strategy = Some("SameAsRequested".to_string());
                        }
                        if matches!(ep, OrtExecutionProvider::CUDA { .. }) {
                            config.enable_mem_pattern.get_or_insert(false);
                        }
                    }
                }
                config
            }
            Self::UniMERNet => {
                let uses_cuda = config
                    .execution_providers
                    .as_ref()
                    .is_some_and(|providers| {
                        providers
                            .iter()
                            .any(|provider| matches!(provider, OrtExecutionProvider::CUDA { .. }))
                    });
                if !uses_cuda {
                    return config;
                }
                config.optimization_level = Some(OrtGraphOptimizationLevel::Level1);
                if config.enable_mem_pattern.is_none() {
                    config.enable_mem_pattern = Some(false);
                }
                let entries = config
                    .session_config_entries
                    .get_or_insert_with(Default::default);
                let disabled_optimizers = entries
                    .entry("optimization.disable_specified_optimizers".to_string())
                    .or_default();
                if !disabled_optimizers
                    .split(',')
                    .any(|name| name.trim() == "ConstantFolding")
                {
                    if !disabled_optimizers.trim().is_empty() {
                        disabled_optimizers.push(',');
                    }
                    disabled_optimizers.push_str("ConstantFolding");
                }
                config
            }
        }
    }

    /// Resolves automatic provider selection before applying CUDA-only
    /// settings, so a CPU fallback keeps the caller's optimization settings.
    pub(crate) fn prepare_ort_config(
        self,
        config: OrtSessionConfig,
        resolve: impl FnOnce(OrtSessionConfig) -> OrtSessionConfig,
    ) -> OrtSessionConfig {
        self.configure_ort_for_cuda(resolve(config))
    }
}

/// Shared ONNX formula recognition model core.
#[derive(Debug)]
pub(crate) struct FormulaModelCore {
    variant: FormulaVariant,
    inference: OrtInfer,
    preprocessor: PreprocessorKind,
}

impl FormulaModelCore {
    pub(crate) fn new(
        variant: FormulaVariant,
        inference: OrtInfer,
        spec: FormulaPreprocessSpec,
    ) -> Self {
        let preprocessor = match variant {
            FormulaVariant::PPFormulaNet => {
                PreprocessorKind::PPFormulaNet(FormulaPreprocessor::new(FormulaPreprocessParams {
                    target_size: spec.target_size,
                    crop_threshold: spec.crop_threshold,
                    padding_multiple: spec.padding_multiple,
                    normalize_mean: spec.normalize_mean,
                    normalize_std: spec.normalize_std,
                }))
            }
            FormulaVariant::UniMERNet => {
                PreprocessorKind::UniMERNet(UniMERNetPreprocessor::new(UniMERNetPreprocessParams {
                    target_size: spec.target_size,
                    crop_threshold: spec.crop_threshold,
                    padding_multiple: spec.padding_multiple,
                    normalize_mean: spec.normalize_mean,
                    normalize_std: spec.normalize_std,
                }))
            }
        };
        Self {
            variant,
            inference,
            preprocessor,
        }
    }

    pub(crate) fn build(
        variant: FormulaVariant,
        model_source: impl Into<crate::core::ModelSource>,
        ort_config: Option<OrtSessionConfig>,
        mut spec: FormulaPreprocessSpec,
    ) -> Result<Self, OCRError> {
        let ort_config =
            ort_config.map(|cfg| variant.prepare_ort_config(cfg, OrtSessionConfig::resolve_auto));
        let inference = if ort_config.is_some() {
            let common_config = ModelInferenceConfig {
                ort_session: ort_config,
                // Preserves name-based runtime hooks (e.g. PP-FormulaNet's
                // CUDA launch-blocking workaround).
                model_name: Some(variant.model_name().to_string()),
            };
            OrtInfer::from_config(&common_config, model_source, None)?
        } else {
            OrtInfer::new(model_source, None)?
        };

        if spec.target_size == variant.default_target_size()
            && let Some(shape) = inference.primary_input_shape()
            && shape.len() >= 4
        {
            let height = shape[shape.len() - 2];
            let width = shape[shape.len() - 1];
            if height > 0 && width > 0 {
                spec.target_size = (width as u32, height as u32);
            }
        }

        Ok(Self::new(variant, inference, spec))
    }

    pub(crate) fn preprocess(
        &self,
        images: &[impl std::borrow::Borrow<RgbImage> + Sync],
    ) -> Result<ndarray::Array4<f32>, OCRError> {
        match &self.preprocessor {
            PreprocessorKind::PPFormulaNet(p) => p.preprocess_images(images),
            PreprocessorKind::UniMERNet(p) => p.preprocess_images(images),
        }
    }

    pub(crate) fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
    ) -> Result<ndarray::Array2<i64>, OCRError> {
        let model_name = self.variant.model_name();
        let input_name = self.inference.input_name();
        let inputs = vec![(input_name, TensorInput::Array4(batch_tensor))];

        let outputs = self
            .inference
            .infer(&inputs)
            .map_err(|e| OCRError::Inference {
                model_name: model_name.to_string(),
                context: format!(
                    "failed to run inference on batch with shape {:?}",
                    batch_tensor.shape()
                ),
                source: Box::new(e),
            })?;

        match self.variant {
            FormulaVariant::PPFormulaNet => {
                tracing::debug!(
                    "PP-FormulaNet declared output shapes: {:?}",
                    self.inference.output_shapes()
                );
                // Some exported PP-FormulaNet ONNX models emit extra score/metadata
                // tensors; pick the unique 2-D i64 token-ID output explicitly.
                let i64_2d_count = outputs
                    .iter()
                    .filter(
                        |(_, t)| matches!(t, TensorOutput::I64 { shape, .. } if shape.len() == 2),
                    )
                    .count();
                if i64_2d_count != 1 {
                    let candidates: Vec<(String, &'static str, Vec<i64>)> = outputs
                        .iter()
                        .map(|(name, t)| (name.clone(), t.dtype_name(), t.shape().to_vec()))
                        .collect();
                    return Err(OCRError::Inference {
                        model_name: model_name.to_string(),
                        context: format!(
                            "expected exactly one 2-D i64 output (token ids); found {} candidate(s) among outputs {:?}",
                            i64_2d_count, candidates
                        ),
                        source: Box::new(OCRError::InvalidInput {
                            message: "PP-FormulaNet: ambiguous or missing token-id output"
                                .to_string(),
                        }),
                    });
                }
                let (name, tensor) = outputs
                    .into_iter()
                    .find(|(_, t)| matches!(t, TensorOutput::I64 { shape, .. } if shape.len() == 2))
                    .expect("i64_2d_count == 1 checked above");
                tracing::debug!(
                    "PP-FormulaNet selected output '{}' dtype={} runtime_shape={:?}",
                    name,
                    tensor.dtype_name(),
                    tensor.shape()
                );
                tensor
                    .try_into_array2_i64()
                    .map_err(|e| OCRError::Inference {
                        model_name: model_name.to_string(),
                        context: format!("failed to convert output '{name}' to 2-D i64 array"),
                        source: Box::new(e),
                    })
            }
            FormulaVariant::UniMERNet => {
                let output = outputs
                    .into_iter()
                    .next()
                    .ok_or_else(|| OCRError::InvalidInput {
                        message: "UniMERNet: no output returned from inference".to_string(),
                    })?;
                output
                    .1
                    .try_into_array2_i64()
                    .map_err(|e| OCRError::Inference {
                        model_name: model_name.to_string(),
                        context: "failed to convert output to 2D i64 array".to_string(),
                        source: Box::new(e),
                    })
            }
        }
    }

    pub(crate) fn filter_tokens<D>(
        token_ids: &ArrayBase<D, Ix2>,
        config: &FormulaPostprocessConfig,
    ) -> Vec<Vec<u32>>
    where
        D: Data<Elem = i64>,
    {
        let batch_size = token_ids.shape()[0];
        let mut filtered_tokens = Vec::with_capacity(batch_size);

        for batch_idx in 0..batch_size {
            let row = token_ids.index_axis(Axis(0), batch_idx);
            let tokens: Vec<u32> = row
                .iter()
                .copied()
                .take_while(|&id| id != config.eos_token_id)
                .take_while(|&id| id < 0 || id < config.vocab_size)
                .filter(|&id| id >= 0 && id != config.sos_token_id)
                .map(|id| id as u32)
                .collect();
            filtered_tokens.push(tokens);
        }

        filtered_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn filter_tokens_stops_at_vocab_sentinel_and_eos() {
        let config = FormulaPostprocessConfig {
            sos_token_id: 0,
            eos_token_id: 2,
            vocab_size: 50_000,
        };
        let sentinel = arr2(&[[0, 42, 49_999, 4_096_990_134i64, 77, 2]]);
        assert_eq!(
            FormulaModelCore::filter_tokens(&sentinel, &config),
            vec![vec![42, 49_999]]
        );
        let eos = arr2(&[[0, 42, 2, 43]]);
        assert_eq!(
            FormulaModelCore::filter_tokens(&eos, &config),
            vec![vec![42]]
        );
    }

    #[test]
    fn cuda_config_disables_constant_folding_for_unimernet() {
        let config = OrtSessionConfig::new().with_execution_providers(vec![
            OrtExecutionProvider::CUDA {
                device_id: Some(0),
                gpu_mem_limit: None,
                arena_extend_strategy: None,
                cudnn_conv_algo_search: None,
                cudnn_conv_use_max_workspace: None,
            },
            OrtExecutionProvider::CPU,
        ]);

        let configured = FormulaVariant::UniMERNet.configure_ort_for_cuda(config);

        assert!(matches!(
            configured.optimization_level,
            Some(OrtGraphOptimizationLevel::Level1)
        ));
        assert_eq!(configured.enable_mem_pattern, Some(false));
        assert_eq!(
            configured
                .session_config_entries
                .as_ref()
                .and_then(|entries| entries.get("optimization.disable_specified_optimizers"))
                .map(String::as_str),
            Some("ConstantFolding")
        );
    }

    #[test]
    fn auto_cpu_fallback_keeps_unimernet_ort_config_unchanged() {
        let config = OrtSessionConfig::new()
            .with_execution_providers(vec![
                OrtExecutionProvider::CUDA {
                    device_id: Some(0),
                    gpu_mem_limit: None,
                    arena_extend_strategy: None,
                    cudnn_conv_algo_search: None,
                    cudnn_conv_use_max_workspace: None,
                },
                OrtExecutionProvider::CPU,
            ])
            .with_pending_auto_selection()
            .with_optimization_level(OrtGraphOptimizationLevel::All);

        let configured = FormulaVariant::UniMERNet.prepare_ort_config(config, |config| {
            config.resolve_auto_with_probe(|_| Err(ort::Error::new("CUDA unavailable")))
        });

        assert_eq!(
            configured.get_execution_providers(),
            [OrtExecutionProvider::CPU]
        );
        assert!(matches!(
            configured.optimization_level,
            Some(OrtGraphOptimizationLevel::All)
        ));
        assert_eq!(configured.enable_mem_pattern, None);
        assert!(configured.session_config_entries.is_none());
    }

    #[test]
    fn cpu_config_keeps_unimernet_ort_config_unchanged() {
        let config =
            OrtSessionConfig::new().with_optimization_level(OrtGraphOptimizationLevel::All);

        let configured = FormulaVariant::UniMERNet.configure_ort_for_cuda(config);

        assert!(matches!(
            configured.optimization_level,
            Some(OrtGraphOptimizationLevel::All)
        ));
        assert!(configured.session_config_entries.is_none());
    }
}
