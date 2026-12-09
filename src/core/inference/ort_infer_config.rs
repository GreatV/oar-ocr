use super::*;
use crate::core::config::{
    OrtCoreMLConfig, OrtCudaConfig, OrtExecutionProvider, OrtGraphOptimizationLevel as OG,
    OrtSessionConfig, OrtTensorRTConfig,
};
use ort::ep::ExecutionProviderDispatch;
use ort::logging::LogLevel;
use ort::session::builder::{GraphOptimizationLevel as GOL, SessionBuilder};

#[derive(Default, Clone, Copy)]
#[allow(dead_code)] // Fields are read only when the matching EP feature is enabled.
struct ProviderConfigs<'a> {
    cuda: Option<&'a OrtCudaConfig>,
    tensorrt: Option<&'a OrtTensorRTConfig>,
    coreml: Option<&'a OrtCoreMLConfig>,
}

/// Verifies that `provider` can register with ONNX Runtime instead of silently
/// falling back to CPU.
pub fn verify_execution_provider(provider: &OrtExecutionProvider) -> Result<(), OCRError> {
    OrtInfer::probe_execution_provider(provider).map_err(OCRError::session)
}

impl OrtInfer {
    pub(crate) fn probe_execution_provider_with_configs(
        provider: &OrtExecutionProvider,
        cuda_config: Option<&OrtCudaConfig>,
        tensorrt_config: Option<&OrtTensorRTConfig>,
        coreml_config: Option<&OrtCoreMLConfig>,
    ) -> ort::Result<()> {
        let environment = initialize_ort_environment()?;
        let providers = Self::build_execution_providers(
            std::slice::from_ref(provider),
            ProviderConfigs {
                cuda: cuda_config,
                tensorrt: tensorrt_config,
                coreml: coreml_config,
            },
        )?;
        let providers: Vec<_> = providers
            .into_iter()
            .map(ExecutionProviderDispatch::error_on_failure)
            .collect();
        // DirectML requires sequential execution and disabled memory patterns.
        let builder = SessionBuilder::new(&environment)?
            .with_intra_threads(1)?
            .with_parallel_execution(false)?
            .with_memory_pattern(false)?;
        builder.with_execution_providers(providers)?;
        Ok(())
    }

    pub(crate) fn probe_execution_provider(provider: &OrtExecutionProvider) -> ort::Result<()> {
        Self::probe_execution_provider_with_configs(provider, None, None, None)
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
        if let Some(eps) = &cfg.execution_providers {
            let providers = Self::build_execution_providers(
                eps,
                ProviderConfigs {
                    cuda: cfg.cuda_config(),
                    tensorrt: cfg.tensorrt_config(),
                    coreml: cfg.coreml_config(),
                },
            )?;
            if !providers.is_empty() {
                builder = builder.with_execution_providers(providers)?;
            }
        }
        Ok(builder)
    }

    fn build_execution_providers(
        eps: &[OrtExecutionProvider],
        configs: ProviderConfigs<'_>,
    ) -> Result<Vec<ExecutionProviderDispatch>, ort::Error> {
        use crate::core::config::OrtExecutionProvider as EP;
        let _ = configs;
        let mut providers = Vec::new();

        for ep in eps {
            match ep {
                EP::CPU => {
                    providers.push(ort::ep::CPU::default().build());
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
                    if let Some(cuda_cfg) = configs.cuda {
                        if let Some(enable) = cuda_cfg.use_tf32 {
                            cuda_provider = cuda_provider.with_tf32(enable);
                        }
                        if let Some(enable) = cuda_cfg.prefer_nhwc {
                            cuda_provider = cuda_provider.with_prefer_nhwc(enable);
                        }
                        if let Some(enable) = cuda_cfg.fuse_conv_bias {
                            cuda_provider = cuda_provider.with_fuse_conv_bias(enable);
                        }
                        if let Some(enable) = cuda_cfg.cuda_graph {
                            cuda_provider = cuda_provider.with_cuda_graph(enable);
                        }
                        if let Some(enable) = cuda_cfg.conv1d_pad_to_nc1d {
                            cuda_provider = cuda_provider.with_conv1d_pad_to_nc1d(enable);
                        }
                        if let Some(enable) = cuda_cfg.skip_layer_norm_strict_mode {
                            cuda_provider = cuda_provider.with_skip_layer_norm_strict_mode(enable);
                        }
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
                    if let Some(trt_cfg) = configs.tensorrt {
                        if let Some(enable) = trt_cfg.bf16_enable {
                            trt_provider = trt_provider.with_bf16(enable);
                        }
                        if let Some(enable) = trt_cfg.int8_enable {
                            trt_provider = trt_provider.with_int8(enable);
                        }
                        if let Some(enable) = trt_cfg.cuda_graph {
                            trt_provider = trt_provider.with_cuda_graph(enable);
                        }
                        if let Some(enable) = trt_cfg.context_memory_sharing {
                            trt_provider = trt_provider.with_context_memory_sharing(enable);
                        }
                        if let Some(enable) = trt_cfg.layer_norm_fp32_fallback {
                            trt_provider = trt_provider.with_layer_norm_fp32_fallback(enable);
                        }
                        if let Some(enable) = trt_cfg.build_heuristics {
                            trt_provider = trt_provider.with_build_heuristics(enable);
                        }
                        if let Some(enable) = trt_cfg.sparsity {
                            trt_provider = trt_provider.with_sparsity(enable);
                        }
                        if let Some(level) = trt_cfg.builder_optimization_level {
                            trt_provider = trt_provider.with_builder_optimization_level(level);
                        }
                        if let Some(streams) = trt_cfg.auxiliary_streams {
                            trt_provider = trt_provider.with_auxiliary_streams(streams);
                        }
                        if let Some(shapes) = &trt_cfg.profile_min_shapes {
                            trt_provider = trt_provider.with_profile_min_shapes(shapes);
                        }
                        if let Some(shapes) = &trt_cfg.profile_max_shapes {
                            trt_provider = trt_provider.with_profile_max_shapes(shapes);
                        }
                        if let Some(shapes) = &trt_cfg.profile_opt_shapes {
                            trt_provider = trt_provider.with_profile_opt_shapes(shapes);
                        }
                        if let Some(enable) = trt_cfg.engine_hw_compatible {
                            trt_provider = trt_provider.with_engine_hw_compatible(enable);
                        }
                        if let Some(mode) = trt_cfg.ep_context_embed_mode {
                            trt_provider = trt_provider.with_ep_context_embed_mode(mode);
                        }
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
                    let coreml_config = configs.coreml;
                    if let Some(units) = coreml_config.and_then(|config| config.compute_units) {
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
                    if let Some(format) = coreml_config.and_then(|config| config.model_format) {
                        let format = match format {
                            OrtCoreMLModelFormat::MLProgram => ModelFormat::MLProgram,
                            OrtCoreMLModelFormat::NeuralNetwork => ModelFormat::NeuralNetwork,
                        };
                        coreml_provider = coreml_provider.with_model_format(format);
                    }
                    if let Some(enable) =
                        coreml_config.and_then(|config| config.static_input_shapes)
                    {
                        coreml_provider = coreml_provider.with_static_input_shapes(enable);
                    }
                    if let Some(strategy) =
                        coreml_config.and_then(|config| config.specialization_strategy)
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
                    if let Some(enable) = coreml_config
                        .and_then(|config| config.allow_low_precision_accumulation_on_gpu)
                    {
                        coreml_provider =
                            coreml_provider.with_low_precision_accumulation_on_gpu(enable);
                    }
                    if let Some(enable) =
                        coreml_config.and_then(|config| config.profile_compute_plan)
                    {
                        coreml_provider = coreml_provider.with_profile_compute_plan(enable);
                    }
                    if let Some(path) =
                        coreml_config.and_then(|config| config.model_cache_dir.as_ref())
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

#[cfg(all(test, any(feature = "cuda", feature = "tensorrt")))]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    fn builds_cuda_provider_with_advanced_config() {
        let cuda_cfg = OrtCudaConfig::default()
            .with_tf32(true)
            .with_prefer_nhwc(true)
            .with_fuse_conv_bias(true)
            .with_cuda_graph(false)
            .with_conv1d_pad_to_nc1d(true)
            .with_skip_layer_norm_strict_mode(false);
        let ep = OrtExecutionProvider::CUDA {
            device_id: Some(0),
            gpu_mem_limit: None,
            arena_extend_strategy: None,
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
        };
        let providers = OrtInfer::build_execution_providers(
            std::slice::from_ref(&ep),
            ProviderConfigs {
                cuda: Some(&cuda_cfg),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(providers.len(), 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn registers_cuda_provider_with_advanced_config_when_available() {
        let ep = OrtExecutionProvider::CUDA {
            device_id: Some(0),
            gpu_mem_limit: None,
            arena_extend_strategy: None,
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
        };
        if OrtInfer::probe_execution_provider(&ep).is_err() {
            return;
        }
        let cuda_cfg = OrtCudaConfig::default()
            .with_tf32(true)
            .with_prefer_nhwc(true)
            .with_fuse_conv_bias(true)
            .with_cuda_graph(false)
            .with_conv1d_pad_to_nc1d(true)
            .with_skip_layer_norm_strict_mode(false);
        OrtInfer::probe_execution_provider_with_configs(&ep, Some(&cuda_cfg), None, None)
            .expect("CUDA EP should accept all OrtCudaConfig options");
    }

    #[cfg(feature = "tensorrt")]
    #[test]
    fn builds_tensorrt_provider_with_advanced_config() {
        let trt_cfg = OrtTensorRTConfig::default()
            .with_bf16(true)
            .with_int8(false)
            .with_cuda_graph(true)
            .with_context_memory_sharing(true)
            .with_layer_norm_fp32_fallback(true)
            .with_build_heuristics(true)
            .with_sparsity(false)
            .with_builder_optimization_level(3)
            .with_auxiliary_streams(1)
            .with_profile_min_shapes("x:1x3x48x16")
            .with_profile_opt_shapes("x:4x3x48x320")
            .with_profile_max_shapes("x:16x3x48x1024")
            .with_engine_hw_compatible(true)
            .with_ep_context_embed_mode(1);
        let ep = OrtExecutionProvider::TensorRT {
            device_id: Some(0),
            max_workspace_size: None,
            min_subgraph_size: None,
            fp16_enable: Some(true),
            timing_cache: None,
            timing_cache_path: None,
            force_timing_cache: None,
            engine_cache: None,
            engine_cache_path: None,
            dump_ep_context_model: None,
            ep_context_file_path: None,
        };
        let providers = OrtInfer::build_execution_providers(
            &[ep],
            ProviderConfigs {
                tensorrt: Some(&trt_cfg),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(providers.len(), 1);
    }
}
