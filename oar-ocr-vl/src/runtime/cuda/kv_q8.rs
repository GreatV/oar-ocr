//! Symmetric per-token, per-head KV storage. Only the attention output and
//! split-K partials leave the kernels, never a dequantized history.
use super::{CUDA_KERNEL_MODULE, PTX};
use candle_core::backend::BackendStorage;
use candle_core::{
    CudaDevice, CudaStorage, DType, Result, Storage, Tensor,
    cuda_backend::{
        WrapErr,
        cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg},
    },
    op::BackpropOp,
};
use half::{bf16, f16};
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Debug)]
struct Buffers {
    keys: CudaSlice<u8>,
    values: CudaSlice<u8>,
    ks: CudaSlice<f16>,
    vs: CudaSlice<f16>,
}

#[derive(Debug, Clone)]
pub(crate) struct CudaQ8Kv {
    device: CudaDevice,
    heads: usize,
    capacity: usize,
    dim: usize,
    // Preserve the shallow clone contract while allowing mutable kernel arguments.
    buffers: Arc<Mutex<Buffers>>,
}

fn launch(x: usize, y: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl CudaQ8Kv {
    pub(crate) fn new(k: &Tensor, capacity: usize) -> Result<Self> {
        let (batch, heads, _, dim) = k.dims4()?;
        let device = k.device().as_cuda_device()?.clone();
        if batch != 1
            || !(1..=65535).contains(&heads)
            || capacity == 0
            || !matches!(dim, 64 | 128)
            || !matches!(k.dtype(), DType::F16 | DType::BF16)
            || capacity > u32::MAX as usize / heads / dim
        {
            candle_core::bail!("invalid CUDA Q8 KV shape");
        }
        let count = heads * capacity;
        let buffers = Buffers {
            keys: device.alloc_zeros(count * dim)?,
            values: device.alloc_zeros(count * dim)?,
            ks: device.alloc_zeros(count)?,
            vs: device.alloc_zeros(count)?,
        };
        Ok(Self {
            device,
            heads,
            capacity,
            dim,
            buffers: Arc::new(Mutex::new(buffers)),
        })
    }

    fn buffers(&self) -> Result<MutexGuard<'_, Buffers>> {
        self.buffers
            .lock()
            .map_err(|_| candle_core::Error::Msg("CUDA Q8 KV lock poisoned".into()))
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn copy_prefix(&mut self, old: &Self, len: usize) -> Result<()> {
        if self.device.id() != old.device.id()
            || self.dim != old.dim
            || self.heads != old.heads
            || len > self.capacity
            || len > old.capacity
        {
            candle_core::bail!("incompatible CUDA Q8 prefix");
        }
        if len == 0 {
            return Ok(());
        }
        // Growth always copies into fresh, unshared storage. Copy directly
        // between head slices to avoid a contiguous temporary of the prefix.
        let dst = Arc::get_mut(&mut self.buffers)
            .ok_or_else(|| candle_core::Error::Msg("shared Q8 prefix destination".into()))?
            .get_mut()
            .map_err(|_| candle_core::Error::Msg("CUDA Q8 KV lock poisoned".into()))?;
        let src = old.buffers()?;
        let stream = self.device.cuda_stream();
        for head in 0..self.heads {
            let from = head * old.capacity;
            let to = head * self.capacity;
            for (s, d) in [(&src.keys, &mut dst.keys), (&src.values, &mut dst.values)] {
                stream
                    .memcpy_dtod(
                        &s.slice(from * self.dim..(from + len) * self.dim),
                        &mut d.slice_mut(to * self.dim..(to + len) * self.dim),
                    )
                    .w()?;
            }
            for (s, d) in [(&src.ks, &mut dst.ks), (&src.vs, &mut dst.vs)] {
                stream
                    .memcpy_dtod(&s.slice(from..from + len), &mut d.slice_mut(to..to + len))
                    .w()?;
            }
        }
        Ok(())
    }

    pub(crate) fn append(&self, k: &Tensor, v: &Tensor, start: usize) -> Result<()> {
        let (batch, heads, seq, dim) = k.dims4()?;
        if batch != 1
            || heads != self.heads
            || dim != self.dim
            || seq == 0
            || seq > self.capacity.saturating_sub(start)
            || k.dims() != v.dims()
            || !matches!(k.dtype(), DType::F16 | DType::BF16)
            || k.dtype() != v.dtype()
            || k.device().as_cuda_device()?.id() != self.device.id()
            || v.device().as_cuda_device()?.id() != self.device.id()
        {
            candle_core::bail!("incompatible CUDA Q8 KV append");
        }
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        let (sk, kl) = k.storage_and_layout();
        let (sv, vl) = v.storage_and_layout();
        let (Storage::Cuda(k), Storage::Cuda(v)) = (&*sk, &*sv) else {
            candle_core::bail!("expected CUDA keys and values")
        };
        let mut buffers = self.buffers()?;
        let Buffers {
            keys,
            values,
            ks,
            vs,
        } = &mut *buffers;
        macro_rules! append {
            ($ty:ty,$name:literal) => {{
                let k = k.as_cuda_slice::<$ty>()?.slice(kl.start_offset()..);
                let v = v.as_cuda_slice::<$ty>()?.slice(vl.start_offset()..);
                let f = self
                    .device
                    .get_or_load_custom_func($name, CUDA_KERNEL_MODULE, PTX)?;
                let mut args = f.builder();
                args.arg(&k).arg(&v).arg(keys).arg(values).arg(ks).arg(vs);
                candle_core::builder_arg!(
                    args,
                    seq as u32,
                    dim as u32,
                    self.capacity as u32,
                    start as u32
                );
                // SAFETY: One warp owns each checked (head, token) destination.
                unsafe { args.launch(launch(seq, heads, 32)) }.w()?;
            }};
        }
        match k.dtype() {
            DType::F16 => append!(f16, "kv_quantize_append_f16"),
            DType::BF16 => append!(bf16, "kv_quantize_append_bf16"),
            dt => candle_core::bail!("unsupported Q8 KV input {dt:?}"),
        }
        Ok(())
    }

    pub(crate) fn attend(&self, q: &Tensor, len: usize, scale: f64) -> Result<Tensor> {
        let (batch, heads, rows, dim) = q.dims4()?;
        if batch != 1
            || heads == 0
            || rows == 0
            || len < rows
            || len > self.capacity
            || dim != self.dim
            || !heads.is_multiple_of(self.heads)
            || heads > 65535 / rows
            || !matches!(q.dtype(), DType::F16 | DType::BF16)
            || q.device().as_cuda_device()?.id() != self.device.id()
        {
            candle_core::bail!("incompatible CUDA Q8 KV attention");
        }
        let count = heads * rows;
        let parts = if len > 1024 { len.div_ceil(256) } else { 1 };
        if parts > u32::MAX as usize / count / (dim + 2) {
            candle_core::bail!("CUDA Q8 partials exceed 32-bit indexing");
        }
        let q = q.contiguous()?;
        let (storage, layout) = q.storage_and_layout();
        let Storage::Cuda(input) = &*storage else {
            candle_core::bail!("expected CUDA query")
        };
        let buffers = self.buffers()?;
        let Buffers {
            keys,
            values,
            ks,
            vs,
        } = &*buffers;
        let kernel = |name| {
            self.device
                .get_or_load_custom_func(name, CUDA_KERNEL_MODULE, PTX)
        };
        macro_rules! attend {
            ($input:expr, $output:expr, $name:expr) => {{
                let f = kernel($name)?;
                let mut args = f.builder();
                args.arg($input)
                    .arg(keys)
                    .arg(values)
                    .arg(ks)
                    .arg(vs)
                    .arg($output);
                candle_core::builder_arg!(
                    args,
                    rows as u32,
                    (heads / self.heads) as u32,
                    dim as u32,
                    self.capacity as u32,
                    len as u32,
                    parts as u32,
                    scale as f32
                );
                // SAFETY: All ranges fit u32. Each block writes a distinct row or partial.
                unsafe { args.launch(launch(parts, count, 256)) }.w()?;
            }};
        }
        macro_rules! dispatch {
            ($ty:ty, $suffix:literal) => {{
                let query = input.as_cuda_slice::<$ty>()?.slice(layout.start_offset()..);
                // SAFETY: The vector or reduction kernel writes all count * dim elements.
                let mut out = unsafe { self.device.alloc::<$ty>(count * dim) }?;
                if parts == 1 {
                    attend!(&query, &mut out, concat!("sdpa_q8_kv_vec_", $suffix));
                } else {
                    // SAFETY: Even empty tiles write all channels, peak and mass.
                    let mut partials =
                        unsafe { self.device.alloc::<f32>(count * parts * (dim + 2)) }?;
                    attend!(&query, &mut partials, concat!("sdpa_q8_kv_split_", $suffix));
                    let f = kernel(concat!("sdpa_q8_kv_reduce_", $suffix))?;
                    let mut args = f.builder();
                    args.arg(&partials).arg(&mut out);
                    candle_core::builder_arg!(args, parts as u32, dim as u32);
                    // SAFETY: One thread per channel reads initialized partials on the same stream.
                    unsafe { args.launch(launch(count, 1, dim)) }.w()?;
                }
                CudaStorage::wrap_cuda_slice(out, self.device.clone())
            }};
        }
        let out = match q.dtype() {
            DType::F16 => dispatch!(f16, "f16"),
            DType::BF16 => dispatch!(bf16, "bf16"),
            dt => candle_core::bail!("unsupported Q8 KV query {dt:?}"),
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(out),
            q.shape().clone(),
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{
        attention::scaled_dot_product_attention_gqa, cache::TrimmableKvCache, cuda::CudaTestDevice,
    };
    use candle_core::Device;

    #[test]
    fn rejects_invalid_appends_and_non_prefix_gathers() -> Result<()> {
        let Ok(device) = CudaTestDevice::new() else {
            return Ok(());
        };
        let kv = Tensor::ones((1, 2, 4, 64), DType::F16, &device)?;
        let mut cache = TrimmableKvCache::new_with_quant(2, 4, crate::KvCacheQuantization::Q8);
        let invalid = [
            kv.narrow(2, 0, 1)?,
            kv.to_dtype(DType::F32)?,
            kv.to_device(&Device::Cpu)?,
        ];
        for len in [0, 4] {
            if len == 4 {
                assert!(cache.append_q8(&kv, &kv, &kv, 0.125)?.is_none());
            }
            for v in &invalid {
                assert!(cache.append_q8(&kv, &kv, v, 0.125).is_err());
                assert_eq!(
                    (cache.current_seq_len(), cache.storage_capacity()),
                    (len, len)
                );
            }
        }
        assert!(cache.storage().is_none());
        assert!(cache.append(&kv, &kv).is_err());
        assert!(
            cache
                .keep_indices(&[0, 2])
                .unwrap_err()
                .to_string()
                .contains("identity prefix")
        );
        assert_eq!(cache.current_seq_len(), 4);
        cache.keep_indices(&[0, 1])?;
        assert_eq!(cache.current_seq_len(), 2);
        cache.keep_indices(&[])?;
        assert_eq!(cache.storage_capacity(), 4);
        assert_eq!(cache.append(&kv, &kv)?.0.dims(), kv.dims());
        let storage = CudaQ8Kv::new(&kv, 4)?;
        assert!(storage.append(&kv, &kv, usize::MAX).is_err());
        assert!(storage.attend(&kv, 3, 0.125).is_err());
        assert!(storage.attend(&kv, 5, 0.125).is_err());
        assert!(storage.attend(&kv.narrow(1, 0, 1)?, 4, 0.125).is_err());
        assert!(CudaQ8Kv::new(&kv, usize::MAX).is_err());
        let zeros = Tensor::cat(&[&kv, &kv.zeros_like()?], 0)?.narrow(0, 1, 1)?;
        storage.append(&zeros, &zeros, 0)?;
        assert!(
            floats(&storage.attend(&kv, 4, 0.125)?)?
                .iter()
                .all(|&x| x == 0.)
        );
        Ok(())
    }

    fn fixture(
        heads: usize,
        seq: usize,
        dim: usize,
        mut seed: u32,
        dtype: DType,
    ) -> Result<Tensor> {
        let values = (0..heads * seq * dim)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1 << 23) as f32 - 0.93
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (1, heads, seq, dim), &Device::Cpu)?.to_dtype(dtype)
    }

    fn floats(t: &Tensor) -> Result<Vec<f32>> {
        t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()
    }

    #[test]
    fn decode_matches_dense_gqa_and_verification_across_split_threshold() -> Result<()> {
        let Ok(device) = CudaTestDevice::new() else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            for dim in [64, 128] {
                let k = fixture(2, 2048, dim, 89, dtype)?;
                let v = fixture(2, 2048, dim, 43, dtype)?;
                let q = fixture(4, 8, dim, 13, dtype)?;
                let scale = (dim as f64).sqrt().recip();
                let (kg, vg) = (k.to_device(&device)?, v.to_device(&device)?);
                // A contiguous view with nonzero offset. The K/V time slices below are strided.
                let qg = Tensor::cat(&[&q.zeros_like()?, &q], 0)?
                    .to_device(&device)?
                    .narrow(0, 1, 1)?;
                for end in [64, 1028, 2048] {
                    let prefill = end - 8;
                    let mut cache = TrimmableKvCache::new_with_quant(
                        2,
                        prefill,
                        crate::KvCacheQuantization::Q8,
                    );
                    let prompt = qg.narrow(2, 0, 1)?.broadcast_as((1, 4, prefill, dim))?;
                    assert!(
                        cache
                            .append_q8(
                                &prompt,
                                &kg.narrow(2, 0, prefill)?,
                                &vg.narrow(2, 0, prefill)?,
                                scale
                            )?
                            .is_none()
                    );
                    assert_eq!(cache.storage_capacity(), prefill);
                    let k8 = kg.narrow(2, prefill, 8)?;
                    let v8 = vg.narrow(2, prefill, 8)?;
                    let block = cache
                        .append_q8(&qg, &k8, &v8, scale)?
                        .unwrap()
                        .to_device(&Device::Cpu)?;
                    assert!(cache.storage_capacity() >= end);
                    cache.trim_to(prefill)?;
                    for row in 0..8 {
                        let one = |x: &Tensor| x.narrow(2, row, 1);
                        let actual = floats(
                            &cache
                                .append_q8(&one(&qg)?, &one(&k8)?, &one(&v8)?, scale)?
                                .unwrap(),
                        )?;
                        assert_eq!(actual, floats(&one(&block)?)?);
                        let live = prefill + row + 1;
                        if matches!(row, 0 | 7) || matches!(live, 1024 | 1025) {
                            let dense = scaled_dot_product_attention_gqa(
                                &one(&q)?.to_dtype(DType::F32)?,
                                &k.narrow(2, 0, live)?.to_dtype(DType::F32)?,
                                &v.narrow(2, 0, live)?.to_dtype(DType::F32)?,
                                None,
                                scale,
                                false,
                                2,
                            )?;
                            let (mut max_err, mut dot, mut aa, mut bb) = (0f32, 0., 0., 0.);
                            for (&a, b) in actual.iter().zip(floats(&dense)?) {
                                max_err = max_err.max((a - b).abs());
                                dot += a * b;
                                aa += a * a;
                                bb += b * b;
                            }
                            let cosine = dot / (aa * bb).sqrt();
                            assert!(
                                max_err <= 0.02 && cosine >= 0.9995,
                                "{dtype:?} dim={dim} len={live} max={max_err} cosine={cosine}"
                            );
                        }
                    }
                    assert_eq!(cache.current_seq_len(), end);
                    cache.reset();
                    let one = |x: &Tensor| x.narrow(2, 0, 1);
                    assert!(
                        cache
                            .append_q8(&one(&qg)?, &one(&kg)?, &one(&vg)?, scale)?
                            .is_some()
                    );
                }
            }
        }
        Ok(())
    }
}
