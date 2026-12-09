//! CUDA bindings for the 128-wide GDN path. State mutations go through
//! Candle's in-place operations so capture, replay and eager execution all
//! refer to the same storage. Only multi-token prefill needs an output array.

use super::{CUDA_KERNEL_MODULE, PTX};
use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::WrapErr;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::{
    CpuStorage, CudaStorage, CustomOp3, DType, IndexOp, InplaceOp3, Layout, Result, Shape, Storage,
    Tensor,
};
use std::cell::RefCell;

const CHUNK_SIZE: usize = 64;
const CHUNK_THRESHOLD: usize = 32;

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
    if mixed.dim(1)? >= CHUNK_THRESHOLD {
        return chunked_tiled_delta(state, mixed, proj, params, key_heads);
    }
    tiled_delta_sequential(state, mixed, proj, params, key_heads)
}

fn tiled_delta_sequential(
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

struct ChunkPrepOutputs {
    q: Tensor,
    q_exp_g: Tensor,
    k: Tensor,
    k_decay: Tensor,
    u_rhs: Tensor,
    w_rhs: Tensor,
    g_cum: Tensor,
    beta: Tensor,
    chunk_decay: Tensor,
}

fn wrap_f32_cuda(
    slice: candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    dev: &candle_core::CudaDevice,
    shape: impl Into<Shape>,
) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
        shape,
        candle_core::op::BackpropOp::none(),
        false,
    )
}

#[derive(Clone, Copy)]
struct ChunkDims {
    batch: usize,
    seq: usize,
    heads: usize,
    key_heads: usize,
    num_chunks: usize,
}

fn launch_chunk_prep(
    mixed: &Tensor,
    proj: &Tensor,
    params: &Tensor,
    dims: ChunkDims,
) -> Result<ChunkPrepOutputs> {
    let ChunkDims {
        batch,
        seq,
        heads,
        key_heads,
        num_chunks,
    } = dims;
    let (mixed_storage, ml) = mixed.storage_and_layout();
    let (proj_storage, pl) = proj.storage_and_layout();
    let (params_storage, pal) = params.storage_and_layout();
    let (Storage::Cuda(ms), Storage::Cuda(ps), Storage::Cuda(pas)) =
        (&*mixed_storage, &*proj_storage, &*params_storage)
    else {
        candle_core::bail!("chunked GDN requires CUDA tensors")
    };
    if ms.dtype() != ps.dtype() {
        candle_core::bail!("chunked GDN mixed/proj dtype mismatch")
    }
    let stride = ml.stride()[2];
    let channels = (2 * key_heads + heads) * 128;
    let width = channels + heads * 130;
    if ml.shape().dims() != [batch, seq, channels]
        || pl.shape().dims() != [batch, seq, width]
        || !pl.is_contiguous()
        || (seq > 1 && ml.stride()[1] != channels * stride)
        || (batch > 1 && ml.stride()[0] != seq * channels * stride)
        || pal.shape().dims() != [2, heads]
        || !pal.is_contiguous()
        || pas.dtype() != DType::F32
    {
        candle_core::bail!("invalid chunked GDN layouts")
    }

    let dev = ms.device().clone();
    let f = dev.get_or_load_custom_func(
        &format!("gd_chunk_prep_{}", ms.dtype().as_str()),
        CUDA_KERNEL_MODULE,
        PTX,
    )?;
    let bh = batch * heads;
    let blocks = num_chunks * bh;
    let mat_elems = blocks * CHUNK_SIZE * 128;
    let vec_elems = blocks * CHUNK_SIZE;

    let mut q_buf = unsafe { dev.alloc::<f32>(mat_elems) }?;
    let mut q_exp_g_buf = unsafe { dev.alloc::<f32>(mat_elems) }?;
    let mut k_buf = unsafe { dev.alloc::<f32>(mat_elems) }?;
    let mut k_decay_buf = unsafe { dev.alloc::<f32>(mat_elems) }?;
    let mut u_rhs_buf = unsafe { dev.alloc::<f32>(mat_elems) }?;
    let mut w_rhs_buf = unsafe { dev.alloc::<f32>(mat_elems) }?;
    let mut g_cum_buf = unsafe { dev.alloc::<f32>(vec_elems) }?;
    let mut beta_buf = unsafe { dev.alloc::<f32>(vec_elems) }?;
    let mut chunk_decay_buf = unsafe { dev.alloc::<f32>(blocks) }?;
    let params_slice = pas.as_cuda_slice::<f32>()?.slice(pal.start_offset()..);

    macro_rules! launch {
        ($ty:ty) => {{
            let x = ms.as_cuda_slice::<$ty>()?.slice(ml.start_offset()..);
            let p = ps.as_cuda_slice::<$ty>()?.slice(pl.start_offset()..);
            let mut args = f.builder();
            args.arg(&x)
                .arg(&p)
                .arg(&params_slice)
                .arg(&mut q_buf)
                .arg(&mut q_exp_g_buf)
                .arg(&mut k_buf)
                .arg(&mut k_decay_buf)
                .arg(&mut u_rhs_buf)
                .arg(&mut w_rhs_buf)
                .arg(&mut g_cum_buf)
                .arg(&mut beta_buf)
                .arg(&mut chunk_decay_buf);
            candle_core::builder_arg!(
                args,
                batch as u32,
                seq as u32,
                heads as u32,
                key_heads as u32,
                stride
            );
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (blocks.try_into()?, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .w()?;
        }};
    }
    dispatch!(ms.dtype(), launch);

    drop(mixed_storage);
    drop(proj_storage);
    drop(params_storage);

    let mat_shape = (num_chunks, bh, CHUNK_SIZE, 128);
    let vec_shape = (num_chunks, bh, CHUNK_SIZE);
    Ok(ChunkPrepOutputs {
        q: wrap_f32_cuda(q_buf, &dev, mat_shape),
        q_exp_g: wrap_f32_cuda(q_exp_g_buf, &dev, mat_shape),
        k: wrap_f32_cuda(k_buf, &dev, mat_shape),
        k_decay: wrap_f32_cuda(k_decay_buf, &dev, mat_shape),
        u_rhs: wrap_f32_cuda(u_rhs_buf, &dev, mat_shape),
        w_rhs: wrap_f32_cuda(w_rhs_buf, &dev, mat_shape),
        g_cum: wrap_f32_cuda(g_cum_buf, &dev, vec_shape),
        beta: wrap_f32_cuda(beta_buf, &dev, vec_shape),
        chunk_decay: wrap_f32_cuda(chunk_decay_buf, &dev, (num_chunks, bh)),
    })
}

fn launch_chunk_wy_solve(
    kk: &Tensor,
    qk: &Tensor,
    g_cum: &Tensor,
    beta: &Tensor,
    num_chunks: usize,
    bh: usize,
) -> Result<(Tensor, Tensor)> {
    let (kk_s, kkl) = kk.storage_and_layout();
    let (qk_s, qkl) = qk.storage_and_layout();
    let (g_s, gl) = g_cum.storage_and_layout();
    let (b_s, bl) = beta.storage_and_layout();
    let (Storage::Cuda(kks), Storage::Cuda(qks), Storage::Cuda(gs), Storage::Cuda(bs)) =
        (&*kk_s, &*qk_s, &*g_s, &*b_s)
    else {
        candle_core::bail!("chunked WY solve requires CUDA tensors")
    };
    if !kkl.is_contiguous() || !qkl.is_contiguous() || !gl.is_contiguous() || !bl.is_contiguous() {
        candle_core::bail!("chunked WY solve requires contiguous inputs")
    }
    let dev = kks.device().clone();
    let f = dev.get_or_load_custom_func("gd_chunk_wy_solve", CUDA_KERNEL_MODULE, PTX)?;
    let blocks = num_chunks * bh;
    let elems = blocks * CHUNK_SIZE * CHUNK_SIZE;
    let mut m_buf = unsafe { dev.alloc::<f32>(elems) }?;
    let mut qk_out_buf = unsafe { dev.alloc::<f32>(elems) }?;

    let kk_slice = kks.as_cuda_slice::<f32>()?.slice(kkl.start_offset()..);
    let qk_slice = qks.as_cuda_slice::<f32>()?.slice(qkl.start_offset()..);
    let g_slice = gs.as_cuda_slice::<f32>()?.slice(gl.start_offset()..);
    let b_slice = bs.as_cuda_slice::<f32>()?.slice(bl.start_offset()..);

    let mut args = f.builder();
    args.arg(&kk_slice)
        .arg(&qk_slice)
        .arg(&g_slice)
        .arg(&b_slice)
        .arg(&mut m_buf)
        .arg(&mut qk_out_buf);
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (blocks.try_into()?, 1, 1),
            block_dim: (CHUNK_SIZE as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;

    drop(kk_s);
    drop(qk_s);
    drop(g_s);
    drop(b_s);

    let shape = (num_chunks, bh, CHUNK_SIZE, CHUNK_SIZE);
    Ok((
        wrap_f32_cuda(m_buf, &dev, shape),
        wrap_f32_cuda(qk_out_buf, &dev, shape),
    ))
}

/// Chunked WY Gated Delta Rule prefill for `D = 128` on CUDA.
///
/// Replaces `O(seq)` serial token recurrence with parallel `C = 64` intra-chunk
/// WY solves and cuBLAS batched GEMMs, updating `state`'s `[0..128, :]` rows in
/// place so captured decode graphs keep their existing buffer addresses.
fn chunked_tiled_delta(
    state: &Tensor,
    mixed: &Tensor,
    proj: &Tensor,
    params: &Tensor,
    key_heads: usize,
) -> Result<Tensor> {
    let (batch, heads, rows, dim) = state.dims4()?;
    let seq = mixed.dim(1)?;
    if dim != 128
        || rows != 129
        || key_heads == 0
        || !heads.is_multiple_of(key_heads)
        || seq == 0
        || !state.is_contiguous()
        || state.dtype() != DType::F32
    {
        candle_core::bail!("invalid chunked GDN state layout")
    }
    let bh = batch * heads;
    let num_chunks = seq.div_ceil(CHUNK_SIZE);

    let prep = launch_chunk_prep(
        mixed,
        proj,
        params,
        ChunkDims {
            batch,
            seq,
            heads,
            key_heads,
            num_chunks,
        },
    )?;
    let k_t = prep.k.transpose(2, 3)?;
    let kk = prep.k.matmul(&k_t)?.contiguous()?;
    let qk = prep.q.matmul(&k_t)?.contiguous()?;
    let (m_mat, qk_masked) =
        launch_chunk_wy_solve(&kk, &qk, &prep.g_cum, &prep.beta, num_chunks, bh)?;

    let u = m_mat.matmul(&prep.u_rhs)?;
    let w = m_mat.matmul(&prep.w_rhs)?;

    let mut recurrent = state
        .narrow(2, 0, 128)?
        .contiguous()?
        .reshape((bh, 128, 128))?;
    let mut chunk_outputs = Vec::with_capacity(num_chunks);
    for c in 0..num_chunks {
        let u_c = u.i(c)?;
        let w_c = w.i(c)?;
        let q_eg_c = prep.q_exp_g.i(c)?;
        let qk_c = qk_masked.i(c)?;
        let k_dec_c = prep.k_decay.i(c)?;
        let decay_c = prep.chunk_decay.i(c)?.reshape((bh, 1, 1))?;

        let v_new = (u_c - w_c.matmul(&recurrent)?)?;
        let o_inter = q_eg_c.matmul(&recurrent)?;
        let o_intra = qk_c.matmul(&v_new)?;
        chunk_outputs.push((o_inter + o_intra)?);

        let decayed = recurrent.broadcast_mul(&decay_c)?;
        let update = k_dec_c.transpose(1, 2)?.matmul(&v_new)?;
        recurrent = (decayed + update)?;
    }

    let final_state = recurrent.reshape((batch, heads, 128, 128))?.contiguous()?;
    state.slice_set(&final_state, 2, 0)?;

    let padded_seq = num_chunks * CHUNK_SIZE;
    let stacked = if chunk_outputs.len() == 1 {
        chunk_outputs.pop().expect("non-empty chunk outputs")
    } else {
        Tensor::cat(&chunk_outputs, 1)?
    };
    stacked
        .reshape((batch, heads, padded_seq, 128))?
        .narrow(2, 0, seq)?
        .transpose(1, 2)?
        .contiguous()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()
    }

    #[test]
    fn chunked_wy_prefill_matches_sequential_gd_tiled() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let heads = 4usize;
        let key_heads = 2usize;
        let channels = (2 * key_heads + heads) * 128;
        let width = channels + heads * 130;
        let dt_bias: Vec<f32> = (0..heads).map(|h| -0.3 + 0.15 * h as f32).collect();
        let neg_a: Vec<f32> = (0..heads).map(|h| -(0.12 + 0.05 * h as f32)).collect();
        let mut params_vec = dt_bias;
        params_vec.extend_from_slice(&neg_a);
        let params = Tensor::from_vec(params_vec, (2, heads), &device)?;

        for &(batch, seq, dtype) in &[
            (1usize, 32usize, DType::BF16),
            (1, 64, DType::F16),
            (2, 65, DType::BF16),
            (1, 130, DType::F32),
            (1, 256, DType::BF16),
        ] {
            let mixed_data: Vec<f32> = (0..batch * seq * channels)
                .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.015)
                .collect();
            let proj_data: Vec<f32> = (0..batch * seq * width)
                .map(|i| (((i * 43 + 11) % 197) as f32 - 98.0) * 0.012)
                .collect();
            let init_data: Vec<f32> = (0..batch * heads * 129 * 128)
                .map(|i| {
                    let row = (i / 128) % 129;
                    if row == 128 {
                        42.5
                    } else {
                        (((i * 17 + 3) % 193) as f32 - 96.0) * 0.005
                    }
                })
                .collect();

            let mixed =
                Tensor::from_vec(mixed_data, (batch, seq, channels), &device)?.to_dtype(dtype)?;
            let proj =
                Tensor::from_vec(proj_data, (batch, seq, width), &device)?.to_dtype(dtype)?;
            let state_seq = Tensor::from_vec(init_data.clone(), (batch, heads, 129, 128), &device)?;
            let state_chunk = Tensor::from_vec(init_data, (batch, heads, 129, 128), &device)?;

            let out_seq = tiled_delta_sequential(&state_seq, &mixed, &proj, &params, key_heads)?;
            let out_chunk = chunked_tiled_delta(&state_chunk, &mixed, &proj, &params, key_heads)?;

            assert_eq!(out_chunk.dims(), out_seq.dims());
            let out_err = max_abs_diff(&out_chunk, &out_seq)?;
            let state_err = max_abs_diff(
                &state_chunk.narrow(2, 0, 128)?,
                &state_seq.narrow(2, 0, 128)?,
            )?;
            let sentinel_err = max_abs_diff(
                &state_chunk.narrow(2, 128, 1)?,
                &Tensor::full(42.5f32, (batch, heads, 1, 128), &device)?,
            )?;
            assert!(
                out_err <= 2e-4,
                "output mismatch for batch={batch} seq={seq} dtype={dtype:?}: {out_err}"
            );
            assert!(
                state_err <= 2e-4,
                "state mismatch for batch={batch} seq={seq} dtype={dtype:?}: {state_err}"
            );
            assert_eq!(sentinel_err, 0.0, "decode scratch row 128 must stay intact");
        }
        Ok(())
    }
}
