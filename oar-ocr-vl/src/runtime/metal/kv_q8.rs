//! Per-token, per-head symmetric Q8 storage. The decode kernels consume the
//! byte buffers and their half scales directly, including after rollback.
use super::{Grid, dispatch, load_pipeline};
use candle_core::{DType, MetalStorage, Result, Storage, Tensor, op::BackpropOp};
use objc2_metal::MTLSize;

const SOURCE: &str = concat!(include_str!("half.metal"), include_str!("kv_q8.metal"));

#[derive(Debug, Clone)]
pub(crate) struct MetalQ8Kv {
    keys: Tensor,
    values: Tensor,
    key_scales: Tensor,
    value_scales: Tensor,
}

fn metal(storage: &Storage) -> Result<&MetalStorage> {
    match storage {
        Storage::Metal(s) => Ok(s),
        _ => candle_core::bail!("expected Metal Q8 KV storage"),
    }
}

impl MetalQ8Kv {
    pub(crate) fn new(k: &Tensor, capacity: usize) -> Result<Self> {
        let (batch, heads, _, dim) = k.dims4()?;
        let shape = (batch, heads, capacity, dim);
        u32::try_from(candle_core::Shape::from(shape).elem_count())?;
        let bytes = || Tensor::zeros(shape, DType::U8, k.device());
        let scales = || Tensor::zeros((batch, heads, capacity), DType::F16, k.device());
        Ok(Self {
            keys: bytes()?,
            values: bytes()?,
            key_scales: scales()?,
            value_scales: scales()?,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.keys.dims()[2]
    }

    pub(crate) fn copy_prefix(&self, old: &Self, len: usize) -> Result<()> {
        for (dest, src) in self.buffers().into_iter().zip(old.buffers()) {
            dest.slice_set(&src.narrow(2, 0, len)?.contiguous()?, 2, 0)?;
        }
        Ok(())
    }

    fn buffers(&self) -> [&Tensor; 4] {
        [
            &self.keys,
            &self.values,
            &self.key_scales,
            &self.value_scales,
        ]
    }

    pub(crate) fn append(&self, k: &Tensor, v: &Tensor, start: usize) -> Result<()> {
        let (batch, heads, seq, dim) = k.dims4()?;
        let capacity = self.capacity();
        if k.dims() != v.dims()
            || k.dtype() != v.dtype()
            || !k.device().same_device(v.device())
            || !k.device().same_device(self.keys.device())
            || start + seq > capacity
            || self.keys.dims() != [batch, heads, capacity, dim]
            || !matches!(dim, 64 | 128)
        {
            candle_core::bail!("incompatible Q8 KV append")
        }
        let name = match k.dtype() {
            DType::F16 => "kv_quantize_append_f16",
            DType::BF16 => "kv_quantize_append_bf16",
            dt => candle_core::bail!("unsupported Q8 KV input {dt:?}"),
        };
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        let device = k.device().as_metal_device()?;
        let pipeline = load_pipeline(device, file!(), SOURCE, name)?;
        let guard = device.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(&pipeline);
        for (i, t) in [&k, &v].into_iter().chain(self.buffers()).enumerate() {
            let (s, l) = t.storage_and_layout();
            let offset = l.start_offset() * t.dtype().size_in_bytes();
            if i < 2 {
                enc.set_input_buffer(i, Some(metal(&s)?.buffer()), offset);
            } else {
                enc.set_output_buffer(i, Some(metal(&s)?.buffer()), offset);
            }
        }
        enc.set_bytes(6, &[seq as u32, dim as u32, capacity as u32, start as u32]);
        enc.dispatch_thread_groups(
            MTLSize {
                width: seq,
                height: batch * heads,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }

    pub(crate) fn attend(&self, q: &Tensor, len: usize, scale: f64) -> Result<Tensor> {
        let (batch, heads, rows, dim) = q.dims4()?;
        let (b, kv_heads, capacity, d) = self.keys.dims4()?;
        if batch != 1
            || b != 1
            || rows == 0
            || len < rows
            || len > capacity
            || dim != d
            || !heads.is_multiple_of(kv_heads)
            || !q.device().same_device(self.keys.device())
        {
            candle_core::bail!("incompatible Q8 KV attention")
        }
        let (vector, split, reduce) = match q.dtype() {
            DType::F16 => (
                "sdpa_q8_kv_vec_f16",
                "sdpa_q8_kv_split_f16",
                "sdpa_q8_kv_reduce_f16",
            ),
            DType::BF16 => (
                "sdpa_q8_kv_vec_bf16",
                "sdpa_q8_kv_split_bf16",
                "sdpa_q8_kv_reduce_bf16",
            ),
            dt => candle_core::bail!("unsupported Q8 KV query {dt:?}"),
        };
        let q = q.contiguous()?;
        let parts = if len > 1024 { len.div_ceil(256) } else { 1 };
        #[repr(C)]
        struct Params {
            shape: [u32; 6],
            scale: f32,
        }
        let params = Params {
            shape: [
                rows.try_into()?,
                (heads / kv_heads).try_into()?,
                dim as u32,
                capacity as u32,
                len as u32,
                parts as u32,
            ],
            scale: scale as f32,
        };
        let pipe = |name| load_pipeline(q.device().as_metal_device()?, file!(), SOURCE, name);
        let grid = |width, height, threads| Grid::Threadgroups {
            width,
            height,
            threads,
        };
        let (qs, ql) = q.storage_and_layout();
        let [(ks, kl), (vs, vl), (ss, sl), (ts, tl)] =
            self.buffers().map(Tensor::storage_and_layout);
        let (out, shape) = dispatch(
            &pipe(if parts == 1 { vector } else { split })?,
            [
                (metal(&qs)?, ql),
                (metal(&ks)?, kl),
                (metal(&vs)?, vl),
                (metal(&ss)?, sl),
                (metal(&ts)?, tl),
            ],
            &params,
            if parts == 1 { q.dtype() } else { DType::F32 },
            if parts == 1 {
                q.shape().clone()
            } else {
                (heads, rows, parts, dim + 2).into()
            },
            grid(parts, heads * rows, 256),
        )?;
        let (out, shape) = if parts == 1 {
            (out, shape)
        } else {
            dispatch(
                &pipe(reduce)?,
                [(&out, &candle_core::Layout::contiguous(shape))],
                &params,
                q.dtype(),
                q.shape().clone(),
                grid(heads * rows, 1, dim),
            )?
        };
        Ok(Tensor::from_storage(
            Storage::Metal(out),
            shape,
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{attention::scaled_dot_product_attention_gqa, cache::TrimmableKvCache};
    use candle_core::Device;

    fn fixture(shape: (usize, usize, usize, usize), seed: u32, dt: DType) -> Result<Tensor> {
        let mut state = seed;
        let values: Vec<_> = (0..shape.0 * shape.1 * shape.2 * shape.3)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / (1 << 23) as f32 - 0.93
            })
            .collect();
        Tensor::from_vec(values, shape, &Device::Cpu)?.to_dtype(dt)
    }

    #[test]
    fn q8_cache_rejects_invalid_appends_and_only_keeps_prefixes() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !super::super::supports_apple7(&device) {
            return Ok(());
        }
        let kv = Tensor::ones((1, 1, 4, 64), DType::F16, &device)?;
        let invalid_values = [
            kv.narrow(2, 0, 1)?,
            kv.to_dtype(DType::F32)?,
            kv.to_device(&Device::Cpu)?,
        ];
        let mut cache = TrimmableKvCache::new_with_quant(2, 4, crate::KvCacheQuantization::Q8);
        // Invalid values must neither allocate the initial cache nor grow a full one.
        for len in [0, 4] {
            if len == 4 {
                assert!(cache.append_q8(&kv, &kv, &kv, 0.125)?.is_none());
            }
            for v in &invalid_values {
                assert!(cache.append_q8(&kv, &kv, v, 0.125).is_err());
                assert_eq!(cache.current_seq_len(), len);
                assert_eq!(cache.storage_capacity(), len);
            }
        }
        assert!(cache.append(&kv, &kv).is_err());
        assert_eq!(cache.current_seq_len(), 4);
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
        assert_eq!(cache.storage_capacity(), 4);
        cache.keep_indices(&[])?;
        assert_eq!(cache.current_seq_len(), 0);
        assert_eq!(cache.storage_capacity(), 4);
        let (keys, _) = cache.append(&kv, &kv)?;
        assert_eq!(keys.dims(), kv.dims());
        Ok(())
    }

    #[test]
    fn q8_prefixes_match_reference_and_survive_growth_and_trim() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !super::super::supports_apple7(&device) {
            return Ok(());
        }
        for dt in [DType::F16, DType::BF16] {
            for dim in [64, 128] {
                let k = fixture((1, 2, 8192, dim), 89, dt)?;
                let v = fixture((1, 2, 8192, dim), 43, dt)?;
                let q = fixture((1, 4, 8, dim), 13, dt)?;
                let scale = (dim as f64).sqrt().recip();
                let (km, vm, qm) = (
                    k.to_device(&device)?,
                    v.to_device(&device)?,
                    q.to_device(&device)?,
                );
                for end in [64, 512, 1028, 2048, 8192] {
                    let prefill = end - 8;
                    // A tight initial reservation forces growth on the next append.
                    let mut c = TrimmableKvCache::new_with_quant(
                        2,
                        prefill,
                        crate::KvCacheQuantization::Q8,
                    );
                    let prompt = qm.narrow(2, 0, 1)?.broadcast_as((1, 4, prefill, dim))?;
                    assert!(
                        c.append_q8(
                            &prompt,
                            &km.narrow(2, 0, prefill)?,
                            &vm.narrow(2, 0, prefill)?,
                            scale
                        )?
                        .is_none()
                    );
                    assert_eq!(c.storage_capacity(), prefill);
                    let k8 = km.narrow(2, end - 8, 8)?;
                    let v8 = vm.narrow(2, end - 8, 8)?;
                    let block = c
                        .append_q8(&qm, &k8, &v8, scale)?
                        .unwrap()
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?;
                    c.trim_to(end - 8)?;
                    for row in 0..8 {
                        let live = end - 7 + row;
                        let single = c
                            .append_q8(
                                &qm.narrow(2, row, 1)?,
                                &k8.narrow(2, row, 1)?,
                                &v8.narrow(2, row, 1)?,
                                scale,
                            )?
                            .unwrap();
                        let actual = single
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        assert_eq!(
                            actual,
                            block.narrow(2, row, 1)?.flatten_all()?.to_vec1::<f32>()?
                        );
                        if row == 0 || row == 7 {
                            let reference = scaled_dot_product_attention_gqa(
                                &q.narrow(2, row, 1)?.to_dtype(DType::F32)?,
                                &k.narrow(2, 0, live)?.to_dtype(DType::F32)?,
                                &v.narrow(2, 0, live)?.to_dtype(DType::F32)?,
                                None,
                                scale,
                                false,
                                2,
                            )?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                            let (mut max_err, mut dot, mut aa, mut bb) = (0f32, 0., 0., 0.);
                            for (&a, b) in actual.iter().zip(reference) {
                                max_err = max_err.max((a - b).abs());
                                dot += a * b;
                                aa += a * a;
                                bb += b * b;
                            }
                            let cosine = dot / (aa * bb).sqrt();
                            assert!(
                                max_err <= 0.02 && cosine >= 0.9995,
                                "{dt:?} D={dim} len={live} max={max_err} cosine={cosine}"
                            );
                        }
                    }
                    assert_eq!(c.current_seq_len(), end);
                    c.reset();
                    assert_eq!(c.current_seq_len(), 0);
                    let one = |x: &Tensor| x.narrow(2, 0, 1);
                    assert!(
                        c.append_q8(&one(&qm)?, &one(&km)?, &one(&vm)?, scale)?
                            .is_some()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "latency measurement on an idle Metal device"]
    fn single_token_latency() -> Result<()> {
        let device = Device::new_metal(0)?;
        let q = fixture((1, 16, 1, 128), 13, DType::F16)?.to_device(&device)?;
        let scale = 128f32.sqrt().recip();
        for len in [1024, 4096, 8192] {
            let k = fixture((1, 8, len, 128), 89, DType::F16)?.to_device(&device)?;
            let v = fixture((1, 8, len, 128), 43, DType::F16)?.to_device(&device)?;
            let cache = MetalQ8Kv::new(&k, len)?;
            cache.append(&k, &v, 0)?;
            for q8 in [false, true] {
                let run = || {
                    if q8 {
                        cache.attend(&q, len, scale as f64)
                    } else {
                        candle_nn::ops::sdpa(&q, &k, &v, None, false, scale, 1.)
                    }
                };
                run()?;
                device.synchronize()?;
                let mut samples = Vec::new();
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    for _ in 0..32 {
                        run()?;
                    }
                    device.synchronize()?;
                    samples.push(start.elapsed().as_secs_f64() * 1e6 / 32.);
                }
                samples.sort_by(f64::total_cmp);
                println!("kv_len={len} q8={q8} us={:.2}", samples[2]);
            }
        }
        Ok(())
    }
}
