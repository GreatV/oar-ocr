use super::{session, *};
use crate::core::config::ModelInferenceConfig;
use crate::core::inference::ModelSource;
use ort::logging::LogLevel;
use std::sync::Mutex;

impl OrtInfer {
    /// Creates a new OrtInfer instance with default ONNX Runtime settings and a single session.
    pub fn new(
        model_source: impl Into<ModelSource>,
        input_name: Option<&str>,
    ) -> Result<Self, OCRError> {
        let source = model_source.into();
        let session = session::load_session_with(
            source.clone(),
            |builder| Ok(builder.with_log_level(LogLevel::Error)?),
            Some("verify model path and compatibility with selected execution providers"),
        )?;
        let model_name = "unknown_model".to_string();

        Ok(OrtInfer {
            session: Mutex::new(session),
            input_name: input_name.unwrap_or("x").to_string(),
            model_path: source.display_path(),
            model_name,
            shrink_device: None,
            run_options: None,
            #[cfg(feature = "cuda")]
            cuda_device: None,
            #[cfg(feature = "cuda")]
            gpu_mem_limit: None,
            #[cfg(feature = "cuda")]
            arena_extend_strategy: None,
        })
    }

    /// Creates a new OrtInfer instance from ModelInferenceConfig, applying ORT session
    /// configuration.
    pub fn from_config(
        common: &ModelInferenceConfig,
        model_source: impl Into<ModelSource>,
        input_name: Option<&str>,
    ) -> Result<Self, OCRError> {
        let source = model_source.into();

        if Self::formulanet_requests_cuda(common) {
            check_cuda_launch_blocking();
        }

        let session = session::load_session_with(
            source.clone(),
            |builder| {
                if let Some(cfg) = &common.ort_session {
                    Self::apply_ort_config(builder, cfg)
                } else {
                    Ok(builder.with_log_level(LogLevel::Error)?)
                }
            },
            Some("check device/EP configuration and model file"),
        )?;

        let model_name = common
            .model_name
            .clone()
            .unwrap_or_else(|| "unknown_model".to_string());
        let run_options = Self::arena_shrinkage_run_options(common, &session)?;
        #[cfg(feature = "cuda")]
        let (cuda_device, gpu_mem_limit, arena_extend_strategy) =
            Self::cuda_settings(common, |id| Self::session_has_cuda_allocator(&session, id));

        Ok(OrtInfer {
            session: Mutex::new(session),
            input_name: input_name.unwrap_or("x").to_string(),
            model_path: source.display_path(),
            model_name,
            shrink_device: run_options
                .as_ref()
                .and_then(|_| Self::arena_shrinkage_device(common)),
            run_options,
            #[cfg(feature = "cuda")]
            cuda_device,
            #[cfg(feature = "cuda")]
            gpu_mem_limit,
            #[cfg(feature = "cuda")]
            arena_extend_strategy,
        })
    }

    #[cfg(feature = "cuda")]
    fn cuda_settings(
        common: &ModelInferenceConfig,
        registered: impl Fn(i32) -> bool,
    ) -> (
        Option<i32>,
        Option<usize>,
        Option<ort::ep::ArenaExtendStrategy>,
    ) {
        use crate::core::config::OrtExecutionProvider;
        let providers = common
            .ort_session
            .as_ref()
            .and_then(|cfg| cfg.execution_providers.as_deref())
            .unwrap_or_default();
        for provider in providers {
            if let OrtExecutionProvider::CUDA {
                device_id,
                gpu_mem_limit,
                arena_extend_strategy,
                ..
            } = provider
            {
                let id = device_id.unwrap_or(0);
                if registered(id) {
                    return (
                        Some(id),
                        *gpu_mem_limit,
                        arena_extend_strategy
                            .as_deref()
                            .map(Self::cuda_arena_strategy),
                    );
                }
            }
        }
        (None, None, None)
    }

    /// Builds the run options that return idle CUDA arena memory after each
    /// run, when [`OrtSessionConfig::arena_shrinkage`] is enabled and the
    /// session actually runs on a CUDA device.
    ///
    /// A failed CUDA provider registration falls back to CPU without an error,
    /// and ONNX Runtime rejects every run whose shrink list names a device the
    /// session has no arena for. So the device comes from the session's
    /// registered allocators, not just the requested configuration.
    ///
    /// [`OrtSessionConfig::arena_shrinkage`]: crate::core::config::OrtSessionConfig::arena_shrinkage
    fn arena_shrinkage_run_options(
        common: &ModelInferenceConfig,
        session: &ort::session::Session,
    ) -> Result<Option<ort::session::RunOptions>, OCRError> {
        let Some(device_id) = Self::arena_shrinkage_device(common) else {
            return Ok(None);
        };
        if !Self::session_has_cuda_allocator(session, device_id) {
            tracing::warn!(
                "CUDA arena shrinkage requested for gpu:{device_id}, but the session has no \
                 CUDA allocator there (CUDA provider not registered); continuing without it"
            );
            return Ok(None);
        }
        let device = format!("gpu:{device_id}");
        let build = || -> ort::Result<ort::session::RunOptions> {
            let mut options = ort::session::RunOptions::new()?;
            options.set("memory.enable_memory_arena_shrinkage", &device)?;
            Ok(options)
        };
        build().map(Some).map_err(|e| OCRError::ConfigError {
            message: format!("failed to enable CUDA arena shrinkage on {device}: {e}"),
        })
    }

    /// The CUDA device whose arena to shrink (the first CUDA execution
    /// provider's), or `None` when shrinkage is off or no CUDA provider is
    /// configured.
    pub(super) fn arena_shrinkage_device(common: &ModelInferenceConfig) -> Option<i32> {
        let cfg = common.ort_session.as_ref()?;
        if cfg.arena_shrinkage != Some(true) {
            return None;
        }
        cfg.execution_providers
            .as_ref()?
            .iter()
            .find_map(|ep| match ep {
                // Without the `cuda` feature no CUDA provider is registered, so
                // there is no CUDA arena to shrink.
                #[cfg(feature = "cuda")]
                crate::core::config::OrtExecutionProvider::CUDA { device_id, .. } => {
                    Some(device_id.unwrap_or(0))
                }
                _ => None,
            })
    }

    /// Whether the session holds an allocator for CUDA device `device_id`,
    /// i.e. the CUDA execution provider registered for that device.
    fn session_has_cuda_allocator(session: &ort::session::Session, device_id: i32) -> bool {
        use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
        MemoryInfo::new(
            AllocationDevice::CUDA,
            device_id,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .and_then(|info| Allocator::new(session, info))
        .is_ok()
    }

    fn formulanet_requests_cuda(common: &ModelInferenceConfig) -> bool {
        use crate::core::config::OrtExecutionProvider;
        let (Some(name), Some(config)) = (&common.model_name, &common.ort_session) else {
            return false;
        };
        if !name.to_ascii_lowercase().contains("formulanet") {
            return false;
        }

        let resolved;
        let config = if config.has_pending_auto_selection() {
            resolved = config.clone().resolve_auto();
            &resolved
        } else {
            config
        };
        config.execution_providers.iter().flatten().any(|ep| {
            matches!(
                ep,
                OrtExecutionProvider::CUDA { .. } | OrtExecutionProvider::TensorRT { .. }
            )
        })
    }
}

fn check_cuda_launch_blocking() {
    if std::env::var("CUDA_LAUNCH_BLOCKING").as_deref() == Ok("1") {
        tracing::debug!("CUDA_LAUNCH_BLOCKING=1 is set in the process environment");
    } else {
        tracing::warn!(
            "PP-FormulaNet can produce incorrect tokens when its CUDA runs interleave with other models. \
             Use a CPU formula session via .formula_ort_session(OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU])) \
             or start a separate formula process with CUDA_LAUNCH_BLOCKING=1. \
             The requested providers and process environment are unchanged."
        );
    }
}

/// Checks the current `CUDA_LAUNCH_BLOCKING` setting and logs a diagnostic.
///
/// This function no longer modifies the process environment. To isolate
/// PP-FormulaNet from other CUDA models, use a CPU formula session or set
/// `CUDA_LAUNCH_BLOCKING=1` before starting a separate formula process.
#[deprecated(
    note = "This function only checks the environment. Configure a CPU formula session or set CUDA_LAUNCH_BLOCKING=1 before launching a separate formula process."
)]
pub fn ensure_cuda_launch_blocking() {
    check_cuda_launch_blocking();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::config::{OrtExecutionProvider, OrtSessionConfig};

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_settings_follow_the_registered_allocator() {
        use ort::ep::ArenaExtendStrategy::{NextPowerOfTwo, SameAsRequested};
        let cuda = |device_id, gpu_mem_limit, strategy: &str| OrtExecutionProvider::CUDA {
            device_id,
            gpu_mem_limit: Some(gpu_mem_limit),
            arena_extend_strategy: Some(strategy.into()),
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
        };
        let config = ModelInferenceConfig::new().ort_session(
            OrtSessionConfig::new().with_execution_providers(vec![
                cuda(None, 100, "NextPowerOfTwo"),
                cuda(Some(2), 500, "same_as_requested"),
                OrtExecutionProvider::CPU,
            ]),
        );
        assert!(matches!(
            OrtInfer::cuda_settings(&config, |_| true),
            (Some(0), Some(100), Some(NextPowerOfTwo))
        ));
        assert!(matches!(
            OrtInfer::cuda_settings(&config, |id| id == 2),
            (Some(2), Some(500), Some(SameAsRequested))
        ));
        assert!(matches!(
            OrtInfer::cuda_settings(&config, |_| false),
            (None, None, None)
        ));
    }

    #[test]
    fn formula_diagnostic_respects_the_model_and_its_session() {
        let cuda = OrtExecutionProvider::CUDA {
            device_id: None,
            gpu_mem_limit: None,
            arena_extend_strategy: None,
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
        };
        let config = ModelInferenceConfig::new()
            .model_name("PP-FormulaNet")
            .ort_session(OrtSessionConfig::new().with_execution_providers(vec![cuda]));
        assert!(OrtInfer::formulanet_requests_cuda(&config));
        assert!(!OrtInfer::formulanet_requests_cuda(
            &config.clone().model_name("UniMERNet")
        ));
        let cpu = OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU]);
        assert!(!OrtInfer::formulanet_requests_cuda(
            &config.ort_session(cpu)
        ));
    }
}
