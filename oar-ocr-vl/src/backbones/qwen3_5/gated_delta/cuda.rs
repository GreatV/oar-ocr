//! CUDA bindings for the 128-wide GDN path. State mutations go through
//! Candle's in-place operations so capture, replay and eager execution all
//! refer to the same storage. Only multi-token prefill needs an output array.

use super::{CUDA_KERNEL_MODULE, PTX};
use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::WrapErr;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::{
    CpuStorage, CudaStorage, CustomOp3, DType, InplaceOp3, Layout, Result, Shape, Storage, Tensor,
};
use std::cell::RefCell;

macro_rules! dispatch {
    ($dtype:expr, $launch:ident) => {
        match $dtype {
            DType::BF16 => $launch!(half::bf16),
            DType::F16 => $launch!(half::f16),
            DType::F32 => $launch!(f32),
            dtype => candle_core::bail!("unsupported GDN CUDA dtype {dtype:?}"),
        }
    };
}

struct ConvStep;
impl InplaceOp3 for ConvStep {
    fn name(&self) -> &'static str {
        "qwen35-conv-step"
    }
    fn cpu_fwd(
        &self,
        _: &mut CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<()> {
        candle_core::bail!("GDN conv step requires CUDA")
    }

    fn cuda_fwd(
        &self,
        state: &mut CudaStorage,
        sl: &Layout,
        proj: &CudaStorage,
        pl: &Layout,
        w: &CudaStorage,
        wl: &Layout,
    ) -> Result<()> {
        let (batch, channels, slots) = sl.shape().dims3()?;
        let (pb, sequence, width) = pl.shape().dims3()?;
        let (_, wc, taps) = wl.shape().dims3()?;
        if batch != pb
            || sequence != 1
            || channels != wc
            || taps + 1 != slots
            || !(1..=8).contains(&taps)
            || width < channels
            || !sl.is_contiguous()
            || !pl.is_contiguous()
            || !wl.is_contiguous()
        {
            candle_core::bail!("invalid GDN decode convolution layouts")
        }
        let dev = state.device().clone();
        let f = dev.get_or_load_custom_func(
            &format!("gd_conv_{}", proj.dtype().as_str()),
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let w = w.as_cuda_slice::<f32>()?.slice(wl.start_offset()..);
        let count = batch * channels;
        macro_rules! launch {
            ($ty:ty) => {{
                let mut state = state
                    .as_cuda_slice_mut::<$ty>()?
                    .slice_mut(sl.start_offset()..);
                let proj = proj.as_cuda_slice::<$ty>()?.slice(pl.start_offset()..);
                let mut args = f.builder();
                args.arg(&mut state).arg(&proj).arg(&w);
                candle_core::builder_arg!(args, channels as u32, taps as u32, width, count);
                unsafe { args.launch(LaunchConfig::for_num_elems(count.try_into()?)) }.w()?;
            }};
        }
        dispatch!(proj.dtype(), launch);
        Ok(())
    }
}

pub(in crate::backbones::qwen3_5) fn conv_step(
    state: &Tensor,
    proj: &Tensor,
    weight: &Tensor,
) -> Result<Tensor> {
    state.inplace_op3(proj, weight, &ConvStep)?;
    state.narrow(2, weight.dim(2)?, 1)?.transpose(1, 2)
}

struct TiledDelta<'a> {
    params: &'a Tensor,
    key_heads: usize,
    prefill: RefCell<Option<Tensor>>,
}

impl InplaceOp3 for TiledDelta<'_> {
    fn name(&self) -> &'static str {
        "qwen35-tiled-delta"
    }
    fn cpu_fwd(
        &self,
        _: &mut CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<()> {
        candle_core::bail!("tiled GDN requires CUDA")
    }

    fn cuda_fwd(
        &self,
        state: &mut CudaStorage,
        sl: &Layout,
        mixed: &CudaStorage,
        ml: &Layout,
        proj: &CudaStorage,
        pl: &Layout,
    ) -> Result<()> {
        let (batch, heads, rows, dim) = sl.shape().dims4()?;
        let (pb, seq, width) = pl.shape().dims3()?;
        let (mb, ms, channels) = ml.shape().dims3()?;
        let stride = ml.stride()[2];
        if dim != 128
            || rows != 129
            || self.key_heads == 0
            || !heads.is_multiple_of(self.key_heads)
            || seq == 0
            || mb != batch
            || pb != batch
            || ms != seq
            || channels != (2 * self.key_heads + heads) * dim
            || width != channels + heads * (dim + 2)
            || !pl.is_contiguous()
            || !sl.is_contiguous()
            || (seq > 1 && ml.stride()[1] != channels * stride)
            || (batch > 1 && ml.stride()[0] != seq * channels * stride)
            || self.params.dims() != [2, heads]
            || !self.params.is_contiguous()
        {
            candle_core::bail!("invalid tiled GDN layouts")
        }
        let (params, layout) = self.params.storage_and_layout();
        let Storage::Cuda(params) = &*params else {
            candle_core::bail!("GDN parameters require CUDA")
        };
        let params = params
            .as_cuda_slice::<f32>()?
            .slice(layout.start_offset()..);
        let dev = state.device().clone();
        let f = dev.get_or_load_custom_func(
            &format!("gd_tiled_{}", mixed.dtype().as_str()),
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut state = state
            .as_cuda_slice_mut::<f32>()?
            .slice_mut(sl.start_offset()..);
        let shape = (batch, seq, heads, dim);
        let mut out = if seq == 1 {
            None
        } else {
            Some(unsafe { dev.alloc::<f32>(batch * seq * heads * dim) }?)
        };
        macro_rules! launch {
            ($ty:ty) => {{
                let x = mixed.as_cuda_slice::<$ty>()?.slice(ml.start_offset()..);
                let p = proj.as_cuda_slice::<$ty>()?.slice(pl.start_offset()..);
                let mut args = f.builder();
                args.arg(&mut state).arg(&x).arg(&p).arg(&params);
                let null = 0u64;
                match &mut out {
                    Some(out) => args.arg(out),
                    None => args.arg(&null),
                };
                candle_core::builder_arg!(
                    args,
                    seq as u32,
                    heads as u32,
                    self.key_heads as u32,
                    stride
                );
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: ((batch * heads).try_into()?, 8, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .w()?;
            }};
        }
        dispatch!(mixed.dtype(), launch);
        if let Some(out) = out {
            *self.prefill.borrow_mut() = Some(Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
                shape,
                candle_core::op::BackpropOp::none(),
                false,
            ));
        }
        Ok(())
    }
}

pub(in crate::backbones::qwen3_5) fn tiled_delta(
    state: &Tensor,
    mixed: &Tensor,
    proj: &Tensor,
    params: &Tensor,
    key_heads: usize,
) -> Result<Tensor> {
    let op = TiledDelta {
        params,
        key_heads,
        prefill: RefCell::new(None),
    };
    state.inplace_op3(mixed, proj, &op)?;
    match op.prefill.into_inner() {
        Some(output) => Ok(output),
        None => state.narrow(2, 128, 1)?.transpose(1, 2),
    }
}

pub(in crate::backbones::qwen3_5) struct NormGate {
    pub eps: f32,
}

impl CustomOp3 for NormGate {
    fn name(&self) -> &'static str {
        "qwen35-rmsnorm-gate"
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
        candle_core::bail!("fused RMSNorm-gate requires CUDA")
    }
    fn cuda_fwd(
        &self,
        core: &CudaStorage,
        cl: &Layout,
        proj: &CudaStorage,
        pl: &Layout,
        weight: &CudaStorage,
        wl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (batch, seq, heads, dim) = cl.shape().dims4()?;
        let (pb, ps, width) = pl.shape().dims3()?;
        let channels = width
            .checked_sub(heads * (dim + 2))
            .ok_or_else(|| candle_core::Error::Msg("invalid GDN projection width".into()))?;
        if dim != 128
            || pb != batch
            || seq != ps
            || wl.shape().dims() != [dim]
            || !pl.is_contiguous()
            || !wl.is_contiguous()
            || (seq > 1 && !cl.is_contiguous())
            || (seq == 1
                && (cl.stride()[3] != 1
                    || (heads > 1 && cl.stride()[2] != 129 * 128)
                    || (batch > 1 && cl.stride()[0] != heads * 129 * 128)))
        {
            candle_core::bail!("invalid fused GDN norm layouts")
        }
        let dev = core.device().clone();
        let f = dev.get_or_load_custom_func(
            &format!("gd_norm_{}", proj.dtype().as_str()),
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let x = core.as_cuda_slice::<f32>()?.slice(cl.start_offset()..);
        let rows = batch * seq * heads;
        macro_rules! launch {
            ($ty:ty) => {{
                let p = proj.as_cuda_slice::<$ty>()?.slice(pl.start_offset()..);
                let w = weight.as_cuda_slice::<$ty>()?.slice(wl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$ty>(rows * dim) }?;
                let mut args = f.builder();
                args.arg(&mut out).arg(&x).arg(&p).arg(&w);
                candle_core::builder_arg!(
                    args,
                    heads as u32,
                    channels as u32,
                    seq as u32,
                    self.eps
                );
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: (rows.try_into()?, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .w()?;
                CudaStorage::wrap_cuda_slice(out, dev)
            }};
        }
        let output = dispatch!(proj.dtype(), launch);
        Ok((output, (batch, seq, heads * dim).into()))
    }
}
