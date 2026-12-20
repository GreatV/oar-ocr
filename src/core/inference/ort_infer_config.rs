use super::*;
use crate::core::config::{
    OrtCoreMLConfig, OrtExecutionProvider, OrtGraphOptimizationLevel as OG, OrtSessionConfig,
};
use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::logging::LogLevel;
use ort::memory::DeviceType;
use ort::session::builder::{GraphOptimizationLevel as GOL, SessionBuilder};

fn parse_plugin_device_type(value: &str) -> Result<DeviceType, String> {
    match value.to_ascii_lowercase().as_str() {
        "gpu" => Ok(DeviceType::GPU),
        "cpu" => Ok(DeviceType::CPU),
        "npu" => Ok(DeviceType::NPU),
        _ => Err(format!(
            "invalid plugin device type '{value}', expected gpu, cpu, or npu"
        )),
    }
}

fn prefixed_plugin_options(ep_name: &str, options: &[(String, String)]) -> Vec<(String, String)> {
    let prefix = format!("{ep_name}.");
    let mut prefixed = options.to_vec();
    for (key, _) in &mut prefixed {
        if !key.starts_with(&prefix) {
            key.insert_str(0, &prefix);
        }
    }
    prefixed
}

fn attach_plugin(
    builder: SessionBuilder,
    env: &Environment,
    ep_name: &str,
    device_type: Option<&str>,
    device_index: Option<usize>,
    options: &[(String, String)],
) -> ort::Result<SessionBuilder> {
    let device_type = device_type
        .map(parse_plugin_device_type)
        .transpose()
        .map_err(ort::Error::new)?;
    let target_index = device_index.unwrap_or(0);
    let device = env
        .devices()
        .filter(|dev| {
            dev.ep().ok() == Some(ep_name)
                && device_type.is_none_or(|ty| dev.hardware_device().ty() == ty)
        })
        .nth(target_index)
        .ok_or_else(|| {
            ort::Error::new(format!(
                "plugin execution provider '{ep_name}' has no matching registered device"
            ))
        })?;
    let prefixed = prefixed_plugin_options(ep_name, options);
    Ok(builder.with_devices(
        [device],
        (!prefixed.is_empty()).then_some(prefixed.as_slice()),
    )?)
}

/// Verifies that `provider` can register with ONNX Runtime instead of silently
/// falling back to CPU.
pub fn verify_execution_provider(provider: &OrtExecutionProvider) -> Result<(), OCRError> {
    OrtInfer::probe_execution_provider(provider).map_err(OCRError::session)
}

impl OrtInfer {
    pub(crate) fn probe_execution_provider_with_coreml(
        provider: &OrtExecutionProvider,
        coreml_config: Option<&OrtCoreMLConfig>,
    ) -> ort::Result<()> {
        let environment = initialize_ort_environment()?;
        // DirectML requires sequential execution and disabled memory patterns.
        let builder = SessionBuilder::new(&environment)?
            .with_intra_threads(1)?
            .with_parallel_execution(false)?
            .with_memory_pattern(false)?;
        if let OrtExecutionProvider::Plugin {
            ep_name,
            device_type,
            device_index,
            options,
        } = provider
        {
            let builder = builder
                .with_no_environment_execution_providers()?
                .with_disable_cpu_fallback()?;
            attach_plugin(
                builder,
                &environment,
                ep_name,
                device_type.as_deref(),
                *device_index,
                options,
            )?;
            return Ok(());
        }
        let providers =
            Self::build_execution_providers(std::slice::from_ref(provider), coreml_config, true)?;
        let providers: Vec<_> = providers
            .into_iter()
            .map(ExecutionProviderDispatch::error_on_failure)
            .collect();
        builder.with_execution_providers(providers)?;
        Ok(())
    }

    pub(crate) fn probe_execution_provider(provider: &OrtExecutionProvider) -> ort::Result<()> {
        Self::probe_execution_provider_with_coreml(provider, None)
    }

    pub(super) fn apply_ort_config(
        mut builder: SessionBuilder,
        cfg: &OrtSessionConfig,
    ) -> Result<SessionBuilder, ort::Error> {
        let resolved;
        let cfg = if cfg.has_pending_auto_selection() {
            resolved = cfg.clone().resolve_auto();
            &resolved
        } else {
            cfg
        };
        if let Some(intra) = cfg.intra_threads {
            builder = builder.with_intra_threads(intra)?;
        }
        if let Some(inter) = cfg.inter_threads {
            builder = builder.with_inter_threads(inter)?;
        }
        if let Some(par) = cfg.parallel_execution {
            builder = builder.with_parallel_execution(par)?;
        }
        if let Some(level) = cfg.optimization_level {
            let mapped = match level {
                OG::DisableAll => GOL::Disable,
                OG::Level1 => GOL::Level1,
                OG::Level2 => GOL::Level2,
                OG::Level3 => GOL::Level3,
                // ONNX Runtime treats "All" optimizations as an alias for the
                // highest available level (Level3) in its public API, so we mirror
                // that behavior to stay aligned with upstream semantics.
                OG::All => GOL::Level3,
            };
            builder = builder.with_optimization_level(mapped)?;
        }
        if let Some(log_level) = cfg.log_severity_level {
            // Map log severity level to LogLevel
            // 0=Verbose, 1=Info, 2=Warning, 3=Error, 4=Fatal
            let logging_level = match log_level {
                0 => LogLevel::Verbose,
                1 => LogLevel::Info,
                2 => LogLevel::Warning,
                3 => LogLevel::Error,
                _ => LogLevel::Fatal,
            };
            environment::lower_owned_environment_log_level(logging_level)?;
            builder = builder.with_log_level(logging_level)?;
        }
        if let Some(log_verbosity) = cfg.log_verbosity_level {
            builder = builder.with_log_verbosity(log_verbosity)?;
        }
        if let Some(enable) = cfg.enable_mem_pattern {
            builder = builder.with_memory_pattern(enable)?;
        }
        if let Some(entries) = &cfg.session_config_entries {
            for (key, value) in entries {
                builder = builder.with_config_entry(key, value)?;
            }
        }
        if cfg.disable_cpu_fallback == Some(true) {
            builder = builder.with_disable_cpu_fallback()?;
        }
        if let Some(eps) = &cfg.execution_providers {
            let cpu_only =
                !eps.is_empty() && eps.iter().all(|ep| matches!(ep, OrtExecutionProvider::CPU));
            if cpu_only {
                builder = builder
                    .with_no_environment_execution_providers()?
                    .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)?;
            }
            let cpu_arena = cfg
                .session_config_entries
                .as_ref()
                .and_then(|entries| entries.get("session.enable_cpu_mem_arena"))
                .map(|value| value != "0")
                .unwrap_or(true);
            let coreml_config = cfg.coreml_config();
            if eps
                .iter()
                .any(|ep| matches!(ep, OrtExecutionProvider::Plugin { .. }))
            {
                builder = builder
                    .with_no_environment_execution_providers()?
                    .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)?;
                let env = initialize_ort_environment()?;
                // Interleave V2 devices and legacy providers in the caller's priority order.
                for ep in eps {
                    builder = match ep {
                        OrtExecutionProvider::Plugin {
                            ep_name,
                            device_type,
                            device_index,
                            options,
                        } => attach_plugin(
                            builder,
                            &env,
                            ep_name,
                            device_type.as_deref(),
                            *device_index,
                            options,
                        )?,
                        _ => {
                            let providers = Self::build_execution_providers(
                                std::slice::from_ref(ep),
                                coreml_config,
                                cpu_arena,
                            )?;
                            builder.with_execution_providers(providers)?
                        }
                    };
                }
                return Ok(builder);
            }
            let providers = Self::build_execution_providers(eps, coreml_config, cpu_arena)?;
            if !providers.is_empty() {
                builder = builder.with_execution_providers(providers)?;
            }
        }
        Ok(builder)
    }

    fn build_execution_providers(
        eps: &[OrtExecutionProvider],
        _coreml_config: Option<&OrtCoreMLConfig>,
        cpu_arena: bool,
    ) -> Result<Vec<ExecutionProviderDispatch>, ort::Error> {
        use crate::core::config::OrtExecutionProvider as EP;
        let mut providers = Vec::new();

        for ep in eps {
            match ep {
                EP::Plugin { ep_name, .. } => {
                    return Err(ort::Error::new(format!(
                        "plugin execution provider '{ep_name}' requires SessionBuilder::with_devices"
                    )));
                }
                EP::CPU => {
                    providers.push(
                        ort::ep::CPU::default()
                            .with_arena_allocator(cpu_arena)
                            .build()
                            .error_on_failure(),
                    );
                }
                #[cfg(feature = "cuda")]
                EP::CUDA {
                    device_id,
                    gpu_mem_limit,
                    arena_extend_strategy,
                    cudnn_conv_algo_search,
                    cudnn_conv_use_max_workspace,
                } => {
                    use ort::ep::{ArenaExtendStrategy, cuda::ConvAlgorithmSearch};
                    let mut cuda_provider = ort::ep::CUDA::default();
                    if let Some(id) = device_id {
                        cuda_provider = cuda_provider.with_device_id(*id);
                    }
                    if let Some(limit) = gpu_mem_limit {
                        cuda_provider = cuda_provider.with_memory_limit(*limit);
                    }
                    if let Some(strategy) = arena_extend_strategy {
                        let strategy = match strategy.to_lowercase().as_str() {
                            "sameasrequested" | "same_as_requested" => {
                                ArenaExtendStrategy::SameAsRequested
                            }
                            _ => ArenaExtendStrategy::NextPowerOfTwo,
                        };
                        cuda_provider = cuda_provider.with_arena_extend_strategy(strategy);
                    }
                    // Keep Default for variable-shape OCR sessions: cuDNN 9 Heuristic
                    // re-runs plan selection on every distinct dynamic width. Fixed-shape
                    // models (layout, table structure/cells/classification) opt into
                    // Heuristic explicitly.
                    let search = match cudnn_conv_algo_search.as_deref() {
                        Some(s) if s.eq_ignore_ascii_case("heuristic") => {
                            ConvAlgorithmSearch::Heuristic
                        }
                        Some(s) if s.eq_ignore_ascii_case("exhaustive") => {
                            ConvAlgorithmSearch::Exhaustive
                        }
                        _ => ConvAlgorithmSearch::Default,
                    };
                    cuda_provider = cuda_provider.with_conv_algorithm_search(search);
                    if let Some(enable) = cudnn_conv_use_max_workspace {
                        cuda_provider = cuda_provider.with_conv_max_workspace(*enable);
                    }
                    providers.push(cuda_provider.build());
                }
                #[cfg(feature = "tensorrt")]
                EP::TensorRT {
                    device_id,
                    max_workspace_size,
                    min_subgraph_size,
                    fp16_enable,
                    timing_cache,
                    timing_cache_path,
                    force_timing_cache,
                    engine_cache,
                    engine_cache_path,
                    dump_ep_context_model,
                    ep_context_file_path,
                } => {
                    let mut trt_provider = ort::ep::TensorRT::default();
                    if let Some(id) = device_id {
                        trt_provider = trt_provider.with_device_id(*id);
                    }
                    if let Some(workspace) = max_workspace_size {
                        trt_provider = trt_provider.with_max_workspace_size(*workspace);
                    }
                    if let Some(size) = min_subgraph_size {
                        trt_provider = trt_provider.with_min_subgraph_size(*size);
                    }
                    if let Some(fp16) = fp16_enable {
                        trt_provider = trt_provider.with_fp16(*fp16);
                    }
                    if let Some(timing_cache) = timing_cache {
                        trt_provider = trt_provider.with_timing_cache(*timing_cache);
                    }
                    if let Some(path) = timing_cache_path {
                        trt_provider = trt_provider.with_timing_cache_path(path);
                    }
                    if let Some(force_timing_cache) = force_timing_cache {
                        trt_provider = trt_provider.with_force_timing_cache(*force_timing_cache);
                    }
                    if let Some(engine_cache) = engine_cache {
                        trt_provider = trt_provider.with_engine_cache(*engine_cache);
                    }
                    if let Some(path) = engine_cache_path {
                        trt_provider = trt_provider.with_engine_cache_path(path);
                    }
                    if let Some(dump_ep_context_model) = dump_ep_context_model {
                        trt_provider =
                            trt_provider.with_dump_ep_context_model(*dump_ep_context_model);
                    }
                    if let Some(path) = ep_context_file_path {
                        trt_provider = trt_provider.with_ep_context_file_path(path);
                    }
                    providers.push(trt_provider.build());
                }
                #[cfg(feature = "directml")]
                EP::DirectML { device_id } => {
                    let mut dml_provider = ort::ep::DirectML::default();
                    if let Some(id) = device_id {
                        dml_provider = dml_provider.with_device_id(*id);
                    }
                    providers.push(dml_provider.build());
                }
                #[cfg(feature = "coreml")]
                EP::CoreML {
                    ane_only,
                    subgraphs,
                } => {
                    use crate::core::config::{
                        OrtCoreMLComputeUnits, OrtCoreMLModelFormat,
                        OrtCoreMLSpecializationStrategy,
                    };
                    use ort::ep::coreml::{ComputeUnits, ModelFormat, SpecializationStrategy};
                    let mut coreml_provider = ort::ep::CoreML::default();
                    if let Some(units) = _coreml_config.and_then(|config| config.compute_units) {
                        let units = match units {
                            OrtCoreMLComputeUnits::All => ComputeUnits::All,
                            OrtCoreMLComputeUnits::CPUAndGPU => ComputeUnits::CPUAndGPU,
                            OrtCoreMLComputeUnits::CPUAndNeuralEngine => {
                                ComputeUnits::CPUAndNeuralEngine
                            }
                            OrtCoreMLComputeUnits::CPUOnly => ComputeUnits::CPUOnly,
                        };
                        coreml_provider = coreml_provider.with_compute_units(units);
                    } else if let Some(true) = ane_only {
                        coreml_provider =
                            coreml_provider.with_compute_units(ComputeUnits::CPUAndNeuralEngine);
                    }
                    if let Some(sub) = subgraphs {
                        coreml_provider = coreml_provider.with_subgraphs(*sub);
                    }
                    if let Some(format) = _coreml_config.and_then(|config| config.model_format) {
                        let format = match format {
                            OrtCoreMLModelFormat::MLProgram => ModelFormat::MLProgram,
                            OrtCoreMLModelFormat::NeuralNetwork => ModelFormat::NeuralNetwork,
                        };
                        coreml_provider = coreml_provider.with_model_format(format);
                    }
                    if let Some(enable) =
                        _coreml_config.and_then(|config| config.static_input_shapes)
                    {
                        coreml_provider = coreml_provider.with_static_input_shapes(enable);
                    }
                    if let Some(strategy) =
                        _coreml_config.and_then(|config| config.specialization_strategy)
                    {
                        let strategy = match strategy {
                            OrtCoreMLSpecializationStrategy::Default => {
                                SpecializationStrategy::Default
                            }
                            OrtCoreMLSpecializationStrategy::FastPrediction => {
                                SpecializationStrategy::FastPrediction
                            }
                        };
                        coreml_provider = coreml_provider.with_specialization_strategy(strategy);
                    }
                    if let Some(enable) = _coreml_config
                        .and_then(|config| config.allow_low_precision_accumulation_on_gpu)
                    {
                        coreml_provider =
                            coreml_provider.with_low_precision_accumulation_on_gpu(enable);
                    }
                    if let Some(enable) =
                        _coreml_config.and_then(|config| config.profile_compute_plan)
                    {
                        coreml_provider = coreml_provider.with_profile_compute_plan(enable);
                    }
                    if let Some(path) =
                        _coreml_config.and_then(|config| config.model_cache_dir.as_ref())
                    {
                        coreml_provider = coreml_provider.with_model_cache_dir(path);
                    }
                    providers.push(coreml_provider.build());
                }
                #[cfg(feature = "webgpu")]
                EP::WebGPU => {
                    providers.push(ort::ep::WebGPU::default().build());
                }
                #[cfg(feature = "openvino")]
                EP::OpenVINO {
                    device_type,
                    num_threads,
                } => {
                    let mut openvino_provider = ort::ep::OpenVINO::default();
                    if let Some(device) = device_type {
                        openvino_provider = openvino_provider.with_device_type(device.clone());
                    }
                    if let Some(threads) = num_threads {
                        openvino_provider = openvino_provider.with_num_threads(*threads);
                    }
                    providers.push(openvino_provider.build());
                }
                #[cfg(not(feature = "cuda"))]
                EP::CUDA { .. } => {
                    return Err(ort::Error::new(
                        "CUDA execution provider requested but cuda feature is not enabled",
                    ));
                }
                #[cfg(not(feature = "tensorrt"))]
                EP::TensorRT { .. } => {
                    return Err(ort::Error::new(
                        "TensorRT execution provider requested but tensorrt feature is not enabled",
                    ));
                }
                #[cfg(not(feature = "directml"))]
                EP::DirectML { .. } => {
                    return Err(ort::Error::new(
                        "DirectML execution provider requested but directml feature is not enabled",
                    ));
                }
                #[cfg(not(feature = "openvino"))]
                EP::OpenVINO { .. } => {
                    return Err(ort::Error::new(
                        "OpenVINO execution provider requested but openvino feature is not enabled",
                    ));
                }
                #[cfg(not(feature = "coreml"))]
                EP::CoreML { .. } => {
                    return Err(ort::Error::new(
                        "CoreML execution provider requested but coreml feature is not enabled",
                    ));
                }
                #[cfg(not(feature = "webgpu"))]
                EP::WebGPU => {
                    return Err(ort::Error::new(
                        "WebGPU execution provider requested but webgpu feature is not enabled",
                    ));
                }
            }
        }

        Ok(providers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_device_type_is_case_insensitive_and_rejects_unknown_types() {
        for (name, ty) in [
            ("gpu", DeviceType::GPU),
            ("CPU", DeviceType::CPU),
            ("NpU", DeviceType::NPU),
        ] {
            assert_eq!(parse_plugin_device_type(name), Ok(ty));
        }
        assert!(parse_plugin_device_type("fpga").is_err());
        assert!(parse_plugin_device_type("").is_err());
    }

    #[test]
    fn plugin_option_keys_are_prefixed_once() {
        let options = [
            ("storageBufferCacheMode".into(), "bucket".into()),
            (
                "WebGpuExecutionProvider.validationMode".into(),
                "basic".into(),
            ),
        ];
        let prefixed = prefixed_plugin_options("WebGpuExecutionProvider", &options);
        assert_eq!(
            prefixed[0],
            (
                "WebGpuExecutionProvider.storageBufferCacheMode".into(),
                "bucket".into()
            )
        );
        assert_eq!(prefixed[1], options[1]);
    }

    #[test]
    fn missing_plugin_fails_even_with_a_trailing_cpu_provider() -> ort::Result<()> {
        let plugin = OrtExecutionProvider::plugin("MissingTestExecutionProvider");
        let expected = "plugin execution provider 'MissingTestExecutionProvider' has no matching registered device";
        assert_eq!(
            OrtInfer::probe_execution_provider(&plugin)
                .unwrap_err()
                .message(),
            expected
        );

        let config = OrtSessionConfig::new()
            .with_execution_providers(vec![plugin, OrtExecutionProvider::CPU]);
        let builder = SessionBuilder::new(&initialize_ort_environment()?)?;
        let Err(err) = OrtInfer::apply_ort_config(builder, &config) else {
            panic!("a missing plugin must prevent session creation");
        };
        assert_eq!(err.message(), expected);
        Ok(())
    }
}
