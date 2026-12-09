use crate::runtime::cuda::CUDA_KERNEL_MODULE;
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp2, CustomOp3, InplaceOp2, InplaceOp3, Layout, Result, Shape,
};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/oar_vl_kernels.ptx"));
const PARTITIONS_PER_ROW: usize = 8;

/// Device lengths are an additional, read-only graph input. Keeping the view
/// also preserves the offset of a single-row cumulative-end tensor.
pub(crate) struct FlashDecodeGqa<'a> {
    pub lengths: &'a candle_core::Tensor,
    pub scale: f32,
}

impl CustomOp3 for FlashDecodeGqa<'_> {
    fn name(&self) -> &'static str {
        "flash-decode-gqa"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("split-KV decode requires CUDA")
    }

    fn cuda_fwd(
        &self,
        q: &candle_core::CudaStorage,
        ql: &Layout,
        k: &candle_core::CudaStorage,
        kl: &Layout,
        v: &candle_core::CudaStorage,
        vl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::{
            WrapErr,
            cudarc::driver::{LaunchConfig, PushKernelArg},
        };
        let (batch, heads, seq, d) = ql.shape().dims4()?;
        let (kb, kv_heads, capacity, kd) = kl.shape().dims4()?;
        if batch == 0
            || heads == 0
            || kb != batch
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || seq != 1
            || !matches!(d, 64 | 128 | 256)
            || kd != d
            || capacity == 0
            || kl.shape() != vl.shape()
            || self.lengths.dims() != [batch]
            || ![ql, kl, vl, self.lengths.layout()]
                .iter()
                .all(|l| l.is_contiguous())
            || !self
                .lengths
                .device()
                .same_device(&candle_core::Device::Cuda(q.device().clone()))
        {
            candle_core::bail!(
                "invalid split-KV inputs: {:?} {:?} {:?} {:?}",
                ql.shape(),
                kl.shape(),
                vl.shape(),
                self.lengths.shape()
            )
        }
        let device = q.device().clone();
        let (storage, layout) = self.lengths.storage_and_layout();
        let candle_core::Storage::Cuda(storage) = &*storage else {
            candle_core::bail!("expected CUDA lengths")
        };
        let lengths = storage
            .as_cuda_slice::<u32>()?
            .slice(layout.start_offset()..);
        let rows = batch * heads;
        let splits = 128usize.div_ceil(rows).min(32).min(capacity.div_ceil(64));
        let mut parts = unsafe { device.alloc::<f32>(rows * splits * (d + 2)) }?;
        let config = |blocks, y, threads| LaunchConfig {
            grid_dim: (blocks, y, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $suffix:literal) => {{
                let q = q.as_cuda_slice::<$ty>()?.slice(ql.start_offset()..);
                let k = k.as_cuda_slice::<$ty>()?.slice(kl.start_offset()..);
                let v = v.as_cuda_slice::<$ty>()?.slice(vl.start_offset()..);
                let split = device.get_or_load_custom_func(
                    concat!("flash_decode_gqa_split_", $suffix),
                    CUDA_KERNEL_MODULE,
                    PTX,
                )?;
                let mut args = split.builder();
                args.arg(&q).arg(&k).arg(&v).arg(&lengths).arg(&mut parts);
                candle_core::builder_arg!(
                    args,
                    heads as u32,
                    kv_heads as u32,
                    capacity as u32,
                    d as u32,
                    self.scale
                );
                unsafe { args.launch(config(rows as u32, splits as u32, 128)) }.w()?;
                let mut output = unsafe { device.alloc::<$ty>(rows * d) }?;
                let combine = device.get_or_load_custom_func(
                    concat!("flash_decode_gqa_combine_", $suffix),
                    CUDA_KERNEL_MODULE,
                    PTX,
                )?;
                let mut args = combine.builder();
                args.arg(&parts).arg(&mut output);
                candle_core::builder_arg!(args, splits as u32);
                unsafe { args.launch(config(rows as u32, 1, d as u32)) }.w()?;
                candle_core::CudaStorage::wrap_cuda_slice(output, device)
            }};
        }
        let storage = match q.dtype() {
            candle_core::DType::BF16 => launch!(half::bf16, "bf16"),
            candle_core::DType::F16 => launch!(half::f16, "f16"),
            _ => candle_core::bail!("split-KV decode requires BF16 or F16"),
        };
        Ok((storage, ql.shape().clone()))
    }
}

pub(crate) struct DynamicKvAppend {
    pub query_len: usize,
    pub cache_len: usize,
}

pub(crate) struct DynamicBatchKvAppend {
    pub query_len: usize,
    pub batch: usize,
    pub cache_len: usize,
}

impl InplaceOp3 for DynamicBatchKvAppend {
    fn name(&self) -> &'static str {
        "oar-dynamic-batch-kv-append"
    }

    fn cpu_fwd(
        &self,
        _cache: &mut CpuStorage,
        _cache_layout: &Layout,
        _source: &CpuStorage,
        _source_layout: &Layout,
        _starts: &CpuStorage,
        _starts_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("batched dynamic KV append is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        cache: &mut candle_core::CudaStorage,
        cache_layout: &Layout,
        source: &candle_core::CudaStorage,
        source_layout: &Layout,
        starts: &candle_core::CudaStorage,
        starts_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !cache_layout.is_contiguous()
            || !source_layout.is_contiguous()
            || !starts_layout.is_contiguous()
        {
            candle_core::bail!("batched dynamic KV append requires contiguous tensors")
        }
        let (cache_batch, num_heads, cache_len, head_dim) = cache_layout.shape().dims4()?;
        let (src_batch, source_heads, query_len, source_head_dim) =
            source_layout.shape().dims4()?;
        if cache_batch != self.batch
            || src_batch != self.batch
            || source_heads != num_heads
            || source_head_dim != head_dim
            || query_len != self.query_len
            || cache_len != self.cache_len
        {
            candle_core::bail!(
                "batched dynamic KV shape mismatch cache={:?} source={:?}",
                cache_layout.shape(),
                source_layout.shape()
            )
        }
        if starts_layout.shape().dims1()? != self.batch {
            candle_core::bail!(
                "batched dynamic KV append needs {} row starts, got {:?}",
                self.batch,
                starts_layout.shape()
            )
        }
        let device = cache.device().clone();
        let starts = starts.as_cuda_slice::<u32>()?;
        let starts = starts.slice(starts_layout.start_offset()..);
        let count = self.batch * num_heads * query_len * head_dim;
        if count == 0 {
            return Ok(());
        }
        macro_rules! launch {
            ($ty:ty, $function:literal) => {{
                let cache = cache.as_cuda_slice_mut::<$ty>()?;
                let source = source.as_cuda_slice::<$ty>()?;
                let mut cache = cache.slice_mut(cache_layout.start_offset()..);
                let source = source.slice(source_layout.start_offset()..);
                let function =
                    device.get_or_load_custom_func($function, CUDA_KERNEL_MODULE, PTX)?;
                let mut builder = function.builder();
                builder.arg(&mut cache);
                builder.arg(&source);
                builder.arg(&starts);
                candle_core::builder_arg!(
                    builder,
                    query_len as u32,
                    self.batch as u32,
                    num_heads as u32,
                    head_dim as u32,
                    cache_len as u32
                );
                unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
            }};
        }
        match cache.dtype() {
            candle_core::DType::F16 => launch!(half::f16, "append_kv_batch_f16"),
            candle_core::DType::BF16 => launch!(half::bf16, "append_kv_batch_bf16"),
            dtype => candle_core::bail!("batched dynamic KV append does not support {dtype:?}"),
        }
        Ok(())
    }
}

pub(crate) struct DynamicPagedKvAppend {
    pub query_len: usize,
    pub cache_len: usize,
}

pub(crate) struct FusedXdRope {
    pub projection_width: usize,
    pub projection_offset: usize,
    pub num_heads: usize,
    pub query_len: usize,
    pub head_dim: usize,
}

pub(crate) struct FusedXdRopeRmsNormF16 {
    pub projection_width: usize,
    pub projection_offset: usize,
    pub num_heads: usize,
    pub query_len: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub include_v: bool,
}

pub(crate) struct FusedRmsNormRopeBf16 {
    pub projection_width: usize,
    pub projection_offset: usize,
    pub num_heads: usize,
    pub query_len: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub include_v: bool,
}

pub(crate) struct FusedRopeBf16;

pub(crate) struct FusedAddRmsNormBf16 {
    pub eps: f32,
}

pub(crate) struct FusedSiluMulBf16;

pub(crate) struct RepetitionPenaltyF32 {
    pub penalty: f32,
}

pub(crate) struct MarkRepetitionHistoryU8;

pub(crate) struct DFlashRepetitionArgmaxBf16 {
    pub penalty: f32,
    pub candle_ties: bool,
}

pub(crate) struct RepetitionArgmaxBf16 {
    pub penalty: f32,
    pub candle_ties: bool,
}

impl InplaceOp2 for MarkRepetitionHistoryU8 {
    fn name(&self) -> &'static str {
        "hunyuan-mark-repetition-history-u8"
    }

    fn cpu_fwd(
        &self,
        _history: &mut CpuStorage,
        _history_layout: &Layout,
        _token_ids: &CpuStorage,
        _token_ids_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("repetition-history marking is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        history: &mut candle_core::CudaStorage,
        history_layout: &Layout,
        token_ids: &candle_core::CudaStorage,
        token_ids_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !history_layout.is_contiguous()
            || !token_ids_layout.is_contiguous()
            || history.dtype() != candle_core::DType::U8
            || token_ids.dtype() != candle_core::DType::U32
        {
            candle_core::bail!(
                "repetition-history marking requires contiguous U8 history and U32 ids"
            )
        }
        let vocab_size = history_layout.shape().elem_count();
        let token_count = token_ids_layout.shape().dims1()?;
        if token_count == 0 {
            return Ok(());
        }
        let device = history.device().clone();
        let history = history.as_cuda_slice_mut::<u8>()?;
        let token_ids = token_ids.as_cuda_slice::<u32>()?;
        let mut history = history.slice_mut(history_layout.start_offset()..);
        let token_ids = token_ids.slice(token_ids_layout.start_offset()..);
        let function = device.get_or_load_custom_func(
            "mark_repetition_history_u8",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = function.builder();
        builder.arg(&mut history);
        builder.arg(&token_ids);
        candle_core::builder_arg!(builder, token_count as u32, vocab_size as u32);
        unsafe { builder.launch(LaunchConfig::for_num_elems(token_count as u32)) }.w()?;
        Ok(())
    }
}

impl CustomOp2 for RepetitionArgmaxBf16 {
    fn name(&self) -> &'static str {
        "hunyuan-repetition-argmax-bf16"
    }

    fn cpu_fwd(
        &self,
        _logits: &CpuStorage,
        _logits_layout: &Layout,
        _history: &CpuStorage,
        _history_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused repetition argmax is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        logits: &candle_core::CudaStorage,
        logits_layout: &Layout,
        history: &candle_core::CudaStorage,
        history_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !logits_layout.is_contiguous() || !history_layout.is_contiguous() {
            candle_core::bail!("fused repetition argmax requires contiguous tensors")
        }
        let (rows, vocab_size) = logits_layout.shape().dims2()?;
        if rows == 0 || vocab_size == 0 {
            candle_core::bail!(
                "fused repetition argmax requires non-empty logits, got {:?}",
                logits_layout.shape()
            )
        }
        if history_layout.shape().dims() != [rows, vocab_size]
            || logits.dtype() != candle_core::DType::BF16
            || history.dtype() != candle_core::DType::U8
            || !self.penalty.is_finite()
            || self.penalty <= 0.0
        {
            candle_core::bail!(
                "fused repetition argmax mismatch logits={:?}/{:?} history={:?}/{:?} penalty={}",
                logits_layout.shape(),
                logits.dtype(),
                history_layout.shape(),
                history.dtype(),
                self.penalty
            )
        }

        let device = logits.device().clone();
        let logits = logits.as_cuda_slice::<half::bf16>()?;
        let history = history.as_cuda_slice::<u8>()?;
        let logits = logits.slice(logits_layout.start_offset()..);
        let history = history.slice(history_layout.start_offset()..);
        let partial_count = rows * PARTITIONS_PER_ROW;
        let partial_values = unsafe { device.alloc::<f32>(partial_count) }?;
        let partial_indices = unsafe { device.alloc::<u32>(partial_count) }?;
        let output = unsafe { device.alloc::<u32>(rows) }?;
        let stage1 = device.get_or_load_custom_func(
            "repetition_argmax_bf16_stage1",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = stage1.builder();
        builder.arg(&logits);
        builder.arg(&history);
        builder.arg(&partial_values);
        builder.arg(&partial_indices);
        candle_core::builder_arg!(
            builder,
            rows as u32,
            vocab_size as u32,
            PARTITIONS_PER_ROW as u32,
            self.penalty,
            self.candle_ties as u32
        );
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (partial_count as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        let stage2 = device.get_or_load_custom_func(
            "dflash_repetition_argmax_stage2",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = stage2.builder();
        builder.arg(&partial_values);
        builder.arg(&partial_indices);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            PARTITIONS_PER_ROW as u32,
            rows as u32,
            self.candle_ties as u32
        );
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            Shape::from_dims(&[rows]),
        ))
    }
}

impl CustomOp3 for DFlashRepetitionArgmaxBf16 {
    fn name(&self) -> &'static str {
        "hunyuan-dflash-repetition-argmax-bf16"
    }

    fn cpu_fwd(
        &self,
        _logits: &CpuStorage,
        _logits_layout: &Layout,
        _history: &CpuStorage,
        _history_layout: &Layout,
        _proposals: &CpuStorage,
        _proposals_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused DFlash repetition argmax is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        logits: &candle_core::CudaStorage,
        logits_layout: &Layout,
        history: &candle_core::CudaStorage,
        history_layout: &Layout,
        proposals: &candle_core::CudaStorage,
        proposals_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !logits_layout.is_contiguous()
            || !history_layout.is_contiguous()
            || !proposals_layout.is_contiguous()
        {
            candle_core::bail!("fused DFlash repetition argmax requires contiguous tensors")
        }
        let (rows, vocab_size) = logits_layout.shape().dims2()?;
        let history_size = history_layout.shape().dims1()?;
        let proposal_count = proposals_layout.shape().dims1()?;
        if rows != proposal_count + 1
            || history_size != vocab_size
            || logits.dtype() != candle_core::DType::BF16
            || history.dtype() != candle_core::DType::U8
            || proposals.dtype() != candle_core::DType::U32
            || !self.penalty.is_finite()
            || self.penalty <= 0.0
        {
            candle_core::bail!(
                "fused DFlash repetition argmax mismatch logits={:?}/{:?} history={:?}/{:?} proposals={:?}/{:?} penalty={}",
                logits_layout.shape(),
                logits.dtype(),
                history_layout.shape(),
                history.dtype(),
                proposals_layout.shape(),
                proposals.dtype(),
                self.penalty
            )
        }

        let device = logits.device().clone();
        let logits = logits.as_cuda_slice::<half::bf16>()?;
        let history = history.as_cuda_slice::<u8>()?;
        let proposals = proposals.as_cuda_slice::<u32>()?;
        let logits = logits.slice(logits_layout.start_offset()..);
        let history = history.slice(history_layout.start_offset()..);
        let proposals = proposals.slice(proposals_layout.start_offset()..);
        let partial_count = rows * PARTITIONS_PER_ROW;
        let partial_values = unsafe { device.alloc::<f32>(partial_count) }?;
        let partial_indices = unsafe { device.alloc::<u32>(partial_count) }?;
        let output = unsafe { device.alloc::<u32>(rows) }?;
        let stage1 = device.get_or_load_custom_func(
            "dflash_repetition_argmax_bf16_stage1",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = stage1.builder();
        builder.arg(&logits);
        builder.arg(&history);
        builder.arg(&proposals);
        builder.arg(&partial_values);
        builder.arg(&partial_indices);
        candle_core::builder_arg!(
            builder,
            proposal_count as u32,
            rows as u32,
            vocab_size as u32,
            PARTITIONS_PER_ROW as u32,
            self.penalty,
            self.candle_ties as u32
        );
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (partial_count as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (proposal_count * std::mem::size_of::<u32>()) as u32,
            })
        }
        .w()?;
        let stage2 = device.get_or_load_custom_func(
            "dflash_repetition_argmax_stage2",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = stage2.builder();
        builder.arg(&partial_values);
        builder.arg(&partial_indices);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            PARTITIONS_PER_ROW as u32,
            rows as u32,
            self.candle_ties as u32
        );
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            Shape::from_dims(&[rows]),
        ))
    }
}

impl InplaceOp2 for RepetitionPenaltyF32 {
    fn name(&self) -> &'static str {
        "hunyuan-repetition-penalty-f32"
    }

    fn cpu_fwd(
        &self,
        _logits: &mut CpuStorage,
        _logits_layout: &Layout,
        _token_ids: &CpuStorage,
        _token_ids_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("fused repetition penalty is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        logits: &mut candle_core::CudaStorage,
        logits_layout: &Layout,
        token_ids: &candle_core::CudaStorage,
        token_ids_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !logits_layout.is_contiguous() || !token_ids_layout.is_contiguous() {
            candle_core::bail!("repetition penalty requires contiguous tensors")
        }
        let (rows, vocab_size) = logits_layout.shape().dims2()?;
        let (token_rows, token_stride) = token_ids_layout.shape().dims2()?;
        if !matches!(token_rows, 1) && rows != token_rows
            || logits.dtype() != candle_core::DType::F32
            || token_ids.dtype() != candle_core::DType::U32
            || !self.penalty.is_finite()
            || self.penalty <= 0.0
        {
            candle_core::bail!(
                "repetition penalty shape/dtype mismatch logits={:?}/{:?} ids={:?}/{:?} penalty={}",
                logits_layout.shape(),
                logits.dtype(),
                token_ids_layout.shape(),
                token_ids.dtype(),
                self.penalty
            )
        }
        if rows == 0 || token_stride == 0 {
            return Ok(());
        }

        let device = logits.device().clone();
        let logits = logits.as_cuda_slice_mut::<f32>()?;
        let token_ids = token_ids.as_cuda_slice::<u32>()?;
        let mut logits = logits.slice_mut(logits_layout.start_offset()..);
        let token_ids = token_ids.slice(token_ids_layout.start_offset()..);
        let count = rows * token_stride;
        let function =
            device.get_or_load_custom_func("repetition_penalty_f32", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&mut logits);
        builder.arg(&token_ids);
        candle_core::builder_arg!(
            builder,
            token_stride as u32,
            token_rows as u32,
            rows as u32,
            vocab_size as u32,
            self.penalty
        );
        unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
        Ok(())
    }
}

impl CustomOp2 for FusedSiluMulBf16 {
    fn name(&self) -> &'static str {
        "hunyuan-fused-silu-mul-bf16"
    }

    fn cpu_fwd(
        &self,
        _gate: &CpuStorage,
        _gate_layout: &Layout,
        _up: &CpuStorage,
        _up_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused SiLU*up is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        gate: &candle_core::CudaStorage,
        gate_layout: &Layout,
        up: &candle_core::CudaStorage,
        up_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if gate_layout.shape() != up_layout.shape()
            || gate.dtype() != candle_core::DType::BF16
            || up.dtype() != candle_core::DType::BF16
        {
            candle_core::bail!("fused SiLU*up requires matching BF16 tensors")
        }
        let dims = gate_layout.shape().dims();
        let Some(&ncols) = dims.last() else {
            candle_core::bail!("fused SiLU*up does not support scalar tensors")
        };
        if ncols == 0 {
            candle_core::bail!("fused SiLU*up does not support empty rows")
        }
        // A last-dimension narrow of fused [gate, up] projections has unit
        // column stride but a row stride of 2*ncols. Accept that layout
        // directly so the fusion does not need two materializing copies.
        let flat_row_stride = |layout: &Layout| -> Option<usize> {
            let dims = layout.shape().dims();
            let strides = layout.stride();
            if strides.last().copied()? != 1 {
                return None;
            }
            if dims.len() == 1 {
                return Some(dims[0]);
            }
            let row_dim = dims.len() - 2;
            let row_stride = strides[row_dim];
            let mut expected = row_stride.checked_mul(dims[row_dim])?;
            for dim in (0..row_dim).rev() {
                if dims[dim] > 1 && strides[dim] != expected {
                    return None;
                }
                expected = expected.checked_mul(dims[dim])?;
            }
            Some(row_stride)
        };
        let gate_row_stride = flat_row_stride(gate_layout).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "unsupported fused SiLU gate layout {gate_layout:?}"
            ))
        })?;
        let up_row_stride = flat_row_stride(up_layout).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported fused SiLU up layout {up_layout:?}"))
        })?;
        let device = gate.device().clone();
        let gate = gate.as_cuda_slice::<half::bf16>()?;
        let up = up.as_cuda_slice::<half::bf16>()?;
        let gate = gate.slice(gate_layout.start_offset()..);
        let up = up.slice(up_layout.start_offset()..);
        let count = gate_layout.shape().elem_count();
        if count == 0 {
            let output = unsafe { device.alloc::<half::bf16>(0) }?;
            return Ok((
                candle_core::CudaStorage::wrap_cuda_slice(output, device),
                gate_layout.shape().clone(),
            ));
        }
        let output = unsafe { device.alloc::<half::bf16>(count) }?;
        let function = device.get_or_load_custom_func("silu_mul_bf16", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&gate);
        builder.arg(&up);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            count as u32,
            ncols as u32,
            gate_row_stride as u32,
            up_row_stride as u32
        );
        unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            gate_layout.shape().clone(),
        ))
    }
}

impl CustomOp3 for FusedXdRopeRmsNormF16 {
    fn name(&self) -> &'static str {
        "hunyuan-fused-xdrope-rmsnorm-f16"
    }

    fn cpu_fwd(
        &self,
        _qkv: &CpuStorage,
        _qkv_layout: &Layout,
        _cos_sin: &CpuStorage,
        _cos_sin_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused XDRoPE+RMSNorm is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        qkv: &candle_core::CudaStorage,
        qkv_layout: &Layout,
        cos_sin: &candle_core::CudaStorage,
        cos_sin_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !qkv_layout.is_contiguous()
            || !cos_sin_layout.is_contiguous()
            || !weight_layout.is_contiguous()
        {
            candle_core::bail!("fused XDRoPE+RMSNorm requires contiguous tensors")
        }
        let (batch, qkv_len, projection_width) = qkv_layout.shape().dims3()?;
        if batch != 1
            || qkv_len != self.query_len
            || projection_width != self.projection_width
            || self.head_dim != 128
            || self.projection_offset + self.num_heads * self.head_dim > projection_width
            || cos_sin_layout.shape().elem_count() != 2 * self.query_len * self.head_dim
            || weight_layout.shape().dims1()? != self.head_dim
            || (self.include_v
                && self.projection_offset + 2 * self.num_heads * self.head_dim > projection_width)
        {
            candle_core::bail!(
                "fused XDRoPE+RMSNorm shape mismatch qkv={:?} cos_sin={:?} weight={:?}",
                qkv_layout.shape(),
                cos_sin_layout.shape(),
                weight_layout.shape()
            )
        }
        let device = qkv.device().clone();
        let qkv = qkv.as_cuda_slice::<half::bf16>()?;
        let cos_sin = cos_sin.as_cuda_slice::<f32>()?;
        let weight = weight.as_cuda_slice::<half::bf16>()?;
        let qkv = qkv.slice(qkv_layout.start_offset()..);
        let cos_sin = cos_sin.slice(cos_sin_layout.start_offset()..);
        let weight = weight.slice(weight_layout.start_offset()..);
        let count = self.num_heads * self.query_len * self.head_dim;
        let output_count = if self.include_v { 2 * count } else { count };
        let output = unsafe { device.alloc::<half::f16>(output_count) }?;
        let function =
            device.get_or_load_custom_func("xdrope_rmsnorm_f16", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&qkv);
        builder.arg(&cos_sin);
        builder.arg(&weight);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.projection_width as u32,
            self.projection_offset as u32,
            self.num_heads as u32,
            self.query_len as u32,
            self.head_dim as u32,
            self.eps,
            u32::from(self.include_v)
        );
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: ((self.num_heads * self.query_len) as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        let shape = if self.include_v {
            Shape::from_dims(&[2, 1, self.num_heads, self.query_len, self.head_dim])
        } else {
            Shape::from_dims(&[1, self.num_heads, self.query_len, self.head_dim])
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            shape,
        ))
    }
}

impl CustomOp3 for FusedRmsNormRopeBf16 {
    fn name(&self) -> &'static str {
        "hunyuan-fused-rmsnorm-rope-bf16"
    }

    fn cpu_fwd(
        &self,
        _qkv: &CpuStorage,
        _qkv_layout: &Layout,
        _cos_sin: &CpuStorage,
        _cos_sin_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused RMSNorm+RoPE is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        qkv: &candle_core::CudaStorage,
        qkv_layout: &Layout,
        cos_sin: &candle_core::CudaStorage,
        cos_sin_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !qkv_layout.is_contiguous()
            || !cos_sin_layout.is_contiguous()
            || !weight_layout.is_contiguous()
        {
            candle_core::bail!("fused RMSNorm+RoPE requires contiguous tensors")
        }
        let (batch, qkv_len, projection_width) = qkv_layout.shape().dims3()?;
        if batch != 1
            || qkv_len != self.query_len
            || projection_width != self.projection_width
            || self.head_dim != 128
            || self.projection_offset + self.num_heads * self.head_dim > projection_width
            || cos_sin_layout.shape().elem_count() != 2 * self.query_len * self.head_dim
            || weight_layout.shape().dims1()? != self.head_dim
            || (self.include_v
                && self.projection_offset + 2 * self.num_heads * self.head_dim > projection_width)
        {
            candle_core::bail!(
                "fused RMSNorm+RoPE shape mismatch qkv={:?} cos_sin={:?} weight={:?}",
                qkv_layout.shape(),
                cos_sin_layout.shape(),
                weight_layout.shape()
            )
        }
        let device = qkv.device().clone();
        let qkv = qkv.as_cuda_slice::<half::bf16>()?;
        let cos_sin = cos_sin.as_cuda_slice::<half::bf16>()?;
        let weight = weight.as_cuda_slice::<half::bf16>()?;
        let qkv = qkv.slice(qkv_layout.start_offset()..);
        let cos_sin = cos_sin.slice(cos_sin_layout.start_offset()..);
        let weight = weight.slice(weight_layout.start_offset()..);
        let count = self.num_heads * self.query_len * self.head_dim;
        let output_count = if self.include_v { 2 * count } else { count };
        let output = unsafe { device.alloc::<half::bf16>(output_count) }?;
        let function =
            device.get_or_load_custom_func("rmsnorm_rope_bf16", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&qkv);
        builder.arg(&cos_sin);
        builder.arg(&weight);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.projection_width as u32,
            self.projection_offset as u32,
            self.num_heads as u32,
            self.query_len as u32,
            self.head_dim as u32,
            self.eps,
            u32::from(self.include_v)
        );
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: ((self.num_heads * self.query_len) as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        let shape = if self.include_v {
            Shape::from_dims(&[2, 1, self.num_heads, self.query_len, self.head_dim])
        } else {
            Shape::from_dims(&[1, self.num_heads, self.query_len, self.head_dim])
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            shape,
        ))
    }
}

pub(crate) struct AdditiveRms {
    pub eps: f32,
}

impl CustomOp2 for AdditiveRms {
    fn name(&self) -> &'static str {
        "qwen35-additive-rms"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused additive RMSNorm requires CUDA")
    }
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &Layout,
        w: &candle_core::CudaStorage,
        wl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let cols = wl.shape().dims1()?;
        if cols == 0
            || xl.dims().last() != Some(&cols)
            || !xl.is_contiguous()
            || !wl.is_contiguous()
        {
            candle_core::bail!("invalid additive RMSNorm layout")
        }
        let count = xl.shape().elem_count();
        let dev = x.device().clone();
        if count == 0 {
            let out = match x.dtype() {
                candle_core::DType::BF16 => candle_core::CudaStorage::wrap_cuda_slice(
                    unsafe { dev.alloc::<half::bf16>(0) }?,
                    dev,
                ),
                candle_core::DType::F16 => candle_core::CudaStorage::wrap_cuda_slice(
                    unsafe { dev.alloc::<half::f16>(0) }?,
                    dev,
                ),
                candle_core::DType::F32 => {
                    candle_core::CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f32>(0) }?, dev)
                }
                dtype => candle_core::bail!("unsupported additive RMSNorm dtype {dtype:?}"),
            };
            return Ok((out, xl.shape().clone()));
        }
        let func = dev.get_or_load_custom_func(
            &format!("additive_rms_{}", x.dtype().as_str()),
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let w = w.as_cuda_slice::<f32>()?.slice(wl.start_offset()..);
        macro_rules! launch {
            ($ty:ty) => {{
                let input = x.as_cuda_slice::<$ty>()?.slice(xl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$ty>(count) }?;
                let mut args = func.builder();
                args.arg(&input).arg(&w).arg(&mut out);
                candle_core::builder_arg!(args, cols as u32, self.eps);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: ((count / cols).try_into()?, 1, 1),
                        block_dim: (cols.min(1024).next_power_of_two() as u32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .w()?;
                candle_core::CudaStorage::wrap_cuda_slice(out, dev)
            }};
        }
        let out = match x.dtype() {
            candle_core::DType::BF16 => launch!(half::bf16),
            candle_core::DType::F16 => launch!(half::f16),
            candle_core::DType::F32 => launch!(f32),
            dtype => candle_core::bail!("unsupported additive RMSNorm dtype {dtype:?}"),
        };
        Ok((out, xl.shape().clone()))
    }
}

impl CustomOp3 for FusedAddRmsNormBf16 {
    fn name(&self) -> &'static str {
        "hunyuan-fused-add-rmsnorm-bf16"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _delta: &CpuStorage,
        _delta_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused add+RMSNorm is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        input: &candle_core::CudaStorage,
        input_layout: &Layout,
        delta: &candle_core::CudaStorage,
        delta_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !input_layout.is_contiguous()
            || !delta_layout.is_contiguous()
            || !weight_layout.is_contiguous()
            || input_layout.shape() != delta_layout.shape()
        {
            candle_core::bail!("fused add+RMSNorm requires matching contiguous tensors")
        }
        let dims = input_layout.shape().dims();
        let ncols = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("RMSNorm input is scalar".into()))?;
        if ncols == 0 || weight_layout.shape().dims1()? != ncols {
            candle_core::bail!(
                "fused add+RMSNorm requires matching row and weight widths, got input={:?} weight={:?}",
                input_layout.shape(),
                weight_layout.shape()
            )
        }
        let element_count = input_layout.shape().elem_count();
        let rows = element_count / ncols;
        let device = input.device().clone();
        if rows == 0 {
            let output = unsafe { device.alloc::<half::bf16>(0) }?;
            let mut output_shape = Vec::with_capacity(dims.len() + 1);
            output_shape.push(2);
            output_shape.extend_from_slice(dims);
            return Ok((
                candle_core::CudaStorage::wrap_cuda_slice(output, device),
                Shape::from_dims(&output_shape),
            ));
        }
        let input = input.as_cuda_slice::<half::bf16>()?;
        let delta = delta.as_cuda_slice::<half::bf16>()?;
        let additive = weight.dtype() == candle_core::DType::F32;
        let input = input.slice(input_layout.start_offset()..);
        let delta = delta.slice(delta_layout.start_offset()..);
        let output = unsafe { device.alloc::<half::bf16>(2 * element_count) }?;
        let function = device.get_or_load_custom_func(
            if additive {
                "add_additive_rms_bf16"
            } else {
                "add_rmsnorm_bf16"
            },
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = function.builder();
        builder.arg(&input);
        builder.arg(&delta);
        let start = weight_layout.start_offset();
        let (scale_f32, scale_bf16);
        if additive {
            scale_f32 = weight.as_cuda_slice::<f32>()?.slice(start..);
            builder.arg(&scale_f32);
        } else {
            scale_bf16 = weight.as_cuda_slice::<half::bf16>()?.slice(start..);
            builder.arg(&scale_bf16);
        }
        builder.arg(&output);
        candle_core::builder_arg!(builder, ncols as u32, self.eps);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (
                    if additive {
                        ncols.min(1024).next_power_of_two() as u32
                    } else if ncols < 1024 {
                        32
                    } else {
                        1024
                    },
                    1,
                    1,
                ),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        let mut output_shape = Vec::with_capacity(dims.len() + 1);
        output_shape.push(2);
        output_shape.extend_from_slice(dims);
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            Shape::from_dims(&output_shape),
        ))
    }
}

impl InplaceOp3 for FusedRopeBf16 {
    fn name(&self) -> &'static str {
        "hunyuan-fused-rope-bf16"
    }

    fn cpu_fwd(
        &self,
        _output: &mut CpuStorage,
        _output_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _cos_sin: &CpuStorage,
        _cos_sin_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("fused BF16 RoPE is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        output: &mut candle_core::CudaStorage,
        output_layout: &Layout,
        input: &candle_core::CudaStorage,
        input_layout: &Layout,
        cos_sin: &candle_core::CudaStorage,
        cos_sin_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !output_layout.is_contiguous()
            || !input_layout.is_contiguous()
            || !cos_sin_layout.is_contiguous()
            || output_layout.shape() != input_layout.shape()
        {
            candle_core::bail!("fused BF16 RoPE requires matching contiguous tensors")
        }
        let (batch, heads, query_len, head_dim) = output_layout.shape().dims4()?;
        if batch != 1
            || !head_dim.is_multiple_of(2)
            || cos_sin_layout.shape().elem_count() != 2 * query_len * head_dim
        {
            candle_core::bail!(
                "fused BF16 RoPE shape mismatch input={:?} cos_sin={:?}",
                input_layout.shape(),
                cos_sin_layout.shape()
            )
        }
        let device = output.device().clone();
        let output = output.as_cuda_slice_mut::<half::bf16>()?;
        let input = input.as_cuda_slice::<half::bf16>()?;
        let cos_sin = cos_sin.as_cuda_slice::<half::bf16>()?;
        let mut output = output.slice_mut(output_layout.start_offset()..);
        let input = input.slice(input_layout.start_offset()..);
        let cos_sin = cos_sin.slice(cos_sin_layout.start_offset()..);
        let count = heads * query_len * head_dim;
        if count == 0 {
            return Ok(());
        }
        let function = device.get_or_load_custom_func("rope_bf16", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&mut output);
        builder.arg(&input);
        builder.arg(&cos_sin);
        candle_core::builder_arg!(builder, heads as u32, query_len as u32, head_dim as u32);
        unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
        Ok(())
    }
}

impl InplaceOp3 for FusedXdRope {
    fn name(&self) -> &'static str {
        "hunyuan-fused-xdrope"
    }

    fn cpu_fwd(
        &self,
        _output: &mut CpuStorage,
        _output_layout: &Layout,
        _qkv: &CpuStorage,
        _qkv_layout: &Layout,
        _cos_sin: &CpuStorage,
        _cos_sin_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("fused XDRoPE is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        output: &mut candle_core::CudaStorage,
        output_layout: &Layout,
        qkv: &candle_core::CudaStorage,
        qkv_layout: &Layout,
        cos_sin: &candle_core::CudaStorage,
        cos_sin_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !output_layout.is_contiguous()
            || !qkv_layout.is_contiguous()
            || !cos_sin_layout.is_contiguous()
        {
            candle_core::bail!("fused XDRoPE requires contiguous tensors")
        }
        let (out_batch, heads, query_len, head_dim) = output_layout.shape().dims4()?;
        let (qkv_batch, qkv_len, projection_width) = qkv_layout.shape().dims3()?;
        if out_batch != 1
            || qkv_batch != 1
            || heads != self.num_heads
            || query_len != self.query_len
            || qkv_len != query_len
            || head_dim != self.head_dim
            || projection_width != self.projection_width
            || self.projection_offset + heads * head_dim > projection_width
            || cos_sin_layout.shape().elem_count() != 2 * query_len * head_dim
        {
            candle_core::bail!(
                "fused XDRoPE shape mismatch output={:?} qkv={:?} cos_sin={:?}",
                output_layout.shape(),
                qkv_layout.shape(),
                cos_sin_layout.shape()
            )
        }
        let device = output.device().clone();
        let output = output.as_cuda_slice_mut::<half::bf16>()?;
        let qkv = qkv.as_cuda_slice::<half::bf16>()?;
        let cos_sin = cos_sin.as_cuda_slice::<f32>()?;
        let mut output = output.slice_mut(output_layout.start_offset()..);
        let qkv = qkv.slice(qkv_layout.start_offset()..);
        let cos_sin = cos_sin.slice(cos_sin_layout.start_offset()..);
        let count = heads * query_len * head_dim;
        if count == 0 {
            return Ok(());
        }
        let function = device.get_or_load_custom_func("xdrope_bf16", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&mut output);
        builder.arg(&qkv);
        builder.arg(&cos_sin);
        candle_core::builder_arg!(
            builder,
            projection_width as u32,
            self.projection_offset as u32,
            heads as u32,
            query_len as u32,
            head_dim as u32
        );
        unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
        Ok(())
    }
}

impl InplaceOp3 for DynamicKvAppend {
    fn name(&self) -> &'static str {
        "hunyuan-dynamic-kv-append"
    }

    fn cpu_fwd(
        &self,
        _cache: &mut CpuStorage,
        _cache_layout: &Layout,
        _source: &CpuStorage,
        _source_layout: &Layout,
        _lengths: &CpuStorage,
        _lengths_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("dynamic KV append is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        cache: &mut candle_core::CudaStorage,
        cache_layout: &Layout,
        source: &candle_core::CudaStorage,
        source_layout: &Layout,
        lengths: &candle_core::CudaStorage,
        lengths_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !cache_layout.is_contiguous()
            || !source_layout.is_contiguous()
            || !lengths_layout.is_contiguous()
        {
            candle_core::bail!("dynamic KV append requires contiguous tensors")
        }
        let (cache_batch, num_heads, cache_len, head_dim) = cache_layout.shape().dims4()?;
        let (source_batch, source_heads, query_len, source_head_dim) =
            source_layout.shape().dims4()?;
        if cache_batch != 1
            || source_batch != 1
            || num_heads != source_heads
            || head_dim != source_head_dim
            || query_len != self.query_len
            || cache_len != self.cache_len
        {
            candle_core::bail!(
                "dynamic KV shape mismatch cache={:?} source={:?}",
                cache_layout.shape(),
                source_layout.shape()
            )
        }
        if lengths_layout.shape().dims1()? != 2 {
            candle_core::bail!("dynamic KV cumulative lengths must have shape [2]")
        }
        let device = cache.device().clone();
        let lengths = lengths.as_cuda_slice::<u32>()?;
        let lengths = lengths.slice(lengths_layout.start_offset()..);
        let count = num_heads * query_len * head_dim;
        if count == 0 {
            return Ok(());
        }
        macro_rules! launch {
            ($ty:ty, $function:literal) => {{
                let cache = cache.as_cuda_slice_mut::<$ty>()?;
                let source = source.as_cuda_slice::<$ty>()?;
                let mut cache = cache.slice_mut(cache_layout.start_offset()..);
                let source = source.slice(source_layout.start_offset()..);
                let function =
                    device.get_or_load_custom_func($function, CUDA_KERNEL_MODULE, PTX)?;
                let mut builder = function.builder();
                builder.arg(&mut cache);
                builder.arg(&source);
                builder.arg(&lengths);
                candle_core::builder_arg!(
                    builder,
                    query_len as u32,
                    num_heads as u32,
                    head_dim as u32,
                    cache_len as u32
                );
                unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
            }};
        }
        match cache.dtype() {
            candle_core::DType::F16 => launch!(half::f16, "append_kv_f16"),
            candle_core::DType::BF16 => launch!(half::bf16, "append_kv_bf16"),
            candle_core::DType::F32 => launch!(f32, "append_kv_f32"),
            dtype => candle_core::bail!("dynamic KV append does not support {dtype:?}"),
        }
        Ok(())
    }
}

impl InplaceOp3 for DynamicPagedKvAppend {
    fn name(&self) -> &'static str {
        "hunyuan-dynamic-paged-kv-append"
    }

    fn cpu_fwd(
        &self,
        _cache: &mut CpuStorage,
        _cache_layout: &Layout,
        _source: &CpuStorage,
        _source_layout: &Layout,
        _lengths: &CpuStorage,
        _lengths_layout: &Layout,
    ) -> Result<()> {
        candle_core::bail!("dynamic paged KV append is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        cache: &mut candle_core::CudaStorage,
        cache_layout: &Layout,
        source: &candle_core::CudaStorage,
        source_layout: &Layout,
        lengths: &candle_core::CudaStorage,
        lengths_layout: &Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !cache_layout.is_contiguous()
            || !source_layout.is_contiguous()
            || !lengths_layout.is_contiguous()
        {
            candle_core::bail!("dynamic paged KV append requires contiguous tensors")
        }
        let (blocks, page_size, num_heads, head_dim) = cache_layout.shape().dims4()?;
        let (source_batch, source_heads, query_len, source_head_dim) =
            source_layout.shape().dims4()?;
        if source_batch != 1
            || num_heads != source_heads
            || head_dim != source_head_dim
            || query_len != self.query_len
            || blocks * page_size != self.cache_len
        {
            candle_core::bail!(
                "dynamic paged KV shape mismatch cache={:?} source={:?}",
                cache_layout.shape(),
                source_layout.shape()
            )
        }
        if lengths_layout.shape().dims1()? != 2 {
            candle_core::bail!("dynamic paged KV cumulative lengths must have shape [2]")
        }
        if cache.dtype() != candle_core::DType::BF16 || source.dtype() != candle_core::DType::BF16 {
            candle_core::bail!("dynamic paged KV append requires BF16")
        }
        let device = cache.device().clone();
        let cache = cache.as_cuda_slice_mut::<half::bf16>()?;
        let source = source.as_cuda_slice::<half::bf16>()?;
        let lengths = lengths.as_cuda_slice::<u32>()?;
        let mut cache = cache.slice_mut(cache_layout.start_offset()..);
        let source = source.slice(source_layout.start_offset()..);
        let lengths = lengths.slice(lengths_layout.start_offset()..);
        let count = num_heads * query_len * head_dim;
        if count == 0 {
            return Ok(());
        }
        let function =
            device.get_or_load_custom_func("append_paged_kv_bf16", CUDA_KERNEL_MODULE, PTX)?;
        let mut builder = function.builder();
        builder.arg(&mut cache);
        builder.arg(&source);
        builder.arg(&lengths);
        candle_core::builder_arg!(
            builder,
            query_len as u32,
            num_heads as u32,
            head_dim as u32,
            self.cache_len as u32
        );
        unsafe { builder.launch(LaunchConfig::for_num_elems(count as u32)) }.w()?;
        Ok(())
    }
}

/// Fused score addition, scaling, dynamic KV length masking, and row-wise F32
/// softmax for single-sequence MLA CUDA-graph decode.
pub(crate) struct MlaMaskedSoftmaxF32 {
    pub scale: f32,
}

impl CustomOp3 for MlaMaskedSoftmaxF32 {
    fn name(&self) -> &'static str {
        "oar-mla-masked-softmax-f32"
    }

    fn cpu_fwd(
        &self,
        _scores_latent: &CpuStorage,
        _latent_layout: &Layout,
        _scores_rot: &CpuStorage,
        _rot_layout: &Layout,
        _lengths: &CpuStorage,
        _lengths_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MLA masked softmax is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        scores_latent: &candle_core::CudaStorage,
        latent_layout: &Layout,
        scores_rot: &candle_core::CudaStorage,
        rot_layout: &Layout,
        lengths: &candle_core::CudaStorage,
        lengths_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        if !latent_layout.is_contiguous()
            || !rot_layout.is_contiguous()
            || !lengths_layout.is_contiguous()
            || scores_latent.dtype() != candle_core::DType::F32
            || scores_rot.dtype() != candle_core::DType::F32
            || lengths.dtype() != candle_core::DType::U32
            || latent_layout.shape() != rot_layout.shape()
            || !self.scale.is_finite()
        {
            candle_core::bail!(
                "invalid MLA masked softmax inputs: latent={:?}/{:?} rot={:?}/{:?} lengths={:?}/{:?}",
                latent_layout.shape(),
                scores_latent.dtype(),
                rot_layout.shape(),
                scores_rot.dtype(),
                lengths_layout.shape(),
                lengths.dtype(),
            )
        }
        let (batch, heads, cache_len) = latent_layout.shape().dims3()?;
        if batch != 1 || lengths_layout.shape().dims1()? != 2 {
            candle_core::bail!(
                "MLA masked softmax expects batch=1 and cumulative lengths [2], got batch={batch}, lengths={:?}",
                lengths_layout.shape()
            )
        }
        let device = scores_latent.device().clone();
        let total = heads * cache_len;
        let output = unsafe { device.alloc::<f32>(total) }?;
        if total == 0 {
            return Ok((
                candle_core::CudaStorage::wrap_cuda_slice(output, device),
                latent_layout.shape().clone(),
            ));
        }
        let latent_slice = scores_latent
            .as_cuda_slice::<f32>()?
            .slice(latent_layout.start_offset()..);
        let rot_slice = scores_rot
            .as_cuda_slice::<f32>()?
            .slice(rot_layout.start_offset()..);
        let lengths_slice = lengths
            .as_cuda_slice::<u32>()?
            .slice(lengths_layout.start_offset()..);
        let function =
            device.get_or_load_custom_func("mla_masked_softmax_f32", CUDA_KERNEL_MODULE, PTX)?;
        let rows = u32::try_from(heads)?;
        let cache_len_u32 = u32::try_from(cache_len)?;
        let mut builder = function.builder();
        builder
            .arg(&latent_slice)
            .arg(&rot_slice)
            .arg(&lengths_slice)
            .arg(&output);
        candle_core::builder_arg!(builder, rows, cache_len_u32, self.scale);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            latent_layout.shape().clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::cuda::ArgmaxFirstBf16;
    use candle_core::{DType, Tensor};

    #[test]
    fn split_decode_matches_f32_gqa_for_ragged_prefixes() -> Result<()> {
        use crate::runtime::attention::{
            dynamic_batch_decode_attention, scaled_dot_product_attention_gqa,
        };
        let device = crate::runtime::cuda::CudaTestDevice::new()?;
        let capacity = 2048;
        let lengths = [0u32, 1, 7, 65, 513, 2048];
        for dtype in [DType::BF16, DType::F16] {
            for batch in [1, 2, 4, 8] {
                for dim in [64, 128, 256] {
                    let shape = (batch, 2, capacity, dim);
                    let k = Tensor::randn(0f32, 1., shape, &device)?.to_dtype(dtype)?;
                    let v = Tensor::randn(0f32, 1., shape, &device)?.to_dtype(dtype)?;
                    for groups in [1, 2, 4, 8] {
                        let q = Tensor::randn(0f32, 2., (batch, 2 * groups, 1, dim), &device)?
                            .to_dtype(dtype)?;
                        let scale = (dim as f64).sqrt().recip();
                        for base in (0..lengths.len()).step_by(batch) {
                            let lens: Vec<_> = (0..batch)
                                .map(|row| lengths[(base + row) % lengths.len()])
                                .collect();
                            // Include a nonzero storage offset, as for [0, end] graph inputs.
                            let ends =
                                Tensor::new([&[0u32][..], lens.as_slice()].concat(), &device)?
                                    .narrow(0, 1, batch)?;
                            let out = dynamic_batch_decode_attention(&q, &k, &v, &ends, scale)?
                                .to_dtype(DType::F32)?;
                            for (row, &end) in lens.iter().enumerate() {
                                let actual = out.get(row)?.flatten_all()?.to_vec1::<f32>()?;
                                if end == 0 {
                                    assert!(actual.iter().all(|&x| x == 0.));
                                    continue;
                                }
                                let prefix = |x: &Tensor| {
                                    x.narrow(0, row, 1)?
                                        .narrow(2, 0, end as usize)?
                                        .to_dtype(DType::F32)
                                };
                                let expected = scaled_dot_product_attention_gqa(
                                    &q.narrow(0, row, 1)?.to_dtype(DType::F32)?,
                                    &prefix(&k)?,
                                    &prefix(&v)?,
                                    None,
                                    scale,
                                    false,
                                    groups,
                                )?
                                .flatten_all()?
                                .to_vec1::<f32>()?;
                                let epsilon = if dtype == DType::BF16 {
                                    1. / 128.
                                } else {
                                    1. / 1024.
                                };
                                for (x, y) in actual.into_iter().zip(expected) {
                                    assert!(
                                        (x - y).abs() <= epsilon * y.abs() + 0.00005,
                                        "{dtype:?} B={batch} D={dim} groups={groups} length={end}: {x} vs {y}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn residual_norm_matches_separate_ops_for_qwen_widths() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        for width in [128usize, 1024, 1536, 2560] {
            let x = Tensor::arange(0u32, (2 * width) as u32, &device)?
                .to_dtype(DType::F32)?
                .affine(0.001, -0.75)?
                .to_dtype(DType::BF16)?
                .reshape((2, width))?;
            let delta = x.affine(-0.3, 0.12)?;
            let w = Tensor::arange(0u32, width as u32, &device)?
                .to_dtype(DType::F32)?
                .affine(0.00001, -0.003)?
                .to_dtype(DType::BF16)?;
            let sum = (&x + &delta)?;
            for additive in [false, true] {
                let (scale, reference) = if additive {
                    let scale = (w.to_dtype(DType::F32)? + 1.)?;
                    let f = sum.to_dtype(DType::F32)?;
                    let rms = (f.sqr()?.mean_keepdim(1)? + 1.0e-6)?.sqrt()?;
                    let norm = f
                        .broadcast_div(&rms)?
                        .broadcast_mul(&scale)?
                        .to_dtype(DType::BF16)?;
                    (scale, norm)
                } else {
                    (w.clone(), candle_nn::ops::rms_norm(&sum, &w, 1.0e-6)?)
                };
                let pair =
                    x.apply_op3_no_bwd(&delta, &scale, &FusedAddRmsNormBf16 { eps: 1.0e-6 })?;
                for (out, expected) in [(pair.get(0)?, &sum), (pair.get(1)?, &reference)] {
                    assert_eq!(
                        out.ne(expected)?
                            .to_dtype(DType::U32)?
                            .sum_all()?
                            .to_scalar::<u32>()?,
                        0
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn deterministic_bf16_argmax_keeps_first_index() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let mut values = vec![0.0f32; 2 * 1030];
        values[1] = 10.0;
        values[1024] = 10.0;
        values[1030 + 2] = 7.0;
        values[1030 + 1025] = 7.0;
        let logits = Tensor::from_vec(values, (2, 1030), &device)?.to_dtype(DType::BF16)?;
        let tokens = logits
            .apply_op1_no_bwd(&ArgmaxFirstBf16)?
            .to_vec1::<u32>()?;
        assert_eq!(tokens, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn fused_silu_mul_supports_strided_projection_halves() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let gate_up = Tensor::from_vec(
            vec![
                -2.0f32, -1.0, 0.5, 2.0, 3.0, -4.0, // row 0: gate, up
                1.5, -0.5, 4.0, -3.0, 2.0, 0.25, // row 1: gate, up
            ],
            (1, 2, 6),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let gate = gate_up.narrow(2, 0, 3)?;
        let up = gate_up.narrow(2, 3, 3)?;
        assert!(!gate.is_contiguous());
        assert!(!up.is_contiguous());

        let actual = gate.apply_op2_no_bwd(&up, &FusedSiluMulBf16)?;
        let expected = (candle_nn::ops::silu(&gate)? * up)?;
        assert_eq!(
            actual.to_vec3::<half::bf16>()?,
            expected.to_vec3::<half::bf16>()?
        );
        Ok(())
    }

    #[test]
    fn mla_masked_softmax_matches_prefix_and_zeros_tail() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let heads = 4usize;
        let cache_len = 520usize;
        let scale = 192.0f32.powf(-0.5);
        let mut s1 = vec![0.0f32; heads * cache_len];
        let mut s2 = vec![0.0f32; heads * cache_len];
        for h in 0..heads {
            for c in 0..cache_len {
                let idx = h * cache_len + c;
                s1[idx] = (((idx * 31 + 7) % 199) as f32 - 99.0) * 0.1;
                s2[idx] = (((idx * 17 + 3) % 193) as f32 - 96.0) * 0.08;
            }
        }
        // Poison tail columns to confirm dynamic masking ignores them completely.
        for live in [1usize, 7, 257, 520] {
            let mut p1 = s1.clone();
            let mut p2 = s2.clone();
            for h in 0..heads {
                for c in live..cache_len {
                    p1[h * cache_len + c] = 1e30;
                    p2[h * cache_len + c] = 1e30;
                }
            }
            let t1 = Tensor::from_vec(p1, (1, heads, cache_len), &device)?;
            let t2 = Tensor::from_vec(p2, (1, heads, cache_len), &device)?;
            let lengths = Tensor::new(&[0u32, live as u32], &device)?;
            let probs = t1.apply_op3_no_bwd(&t2, &lengths, &MlaMaskedSoftmaxF32 { scale })?;

            let exp_prefix = candle_nn::ops::softmax_last_dim(
                &((t1.narrow(2, 0, live)? + t2.narrow(2, 0, live)?)? * f64::from(scale))?,
            )?;
            let err = (probs.narrow(2, 0, live)? - exp_prefix)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < 1e-6, "live={live} softmax prefix error {err}");
            if live < cache_len {
                let tail_max = probs
                    .narrow(2, live, cache_len - live)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert_eq!(tail_max, 0.0, "live={live} tail must be exact zero");
            }
        }
        Ok(())
    }
}
