//! Fixed-capacity, independently addressed Metal KV rows. Only the scheduler
//! owns the cache and all commands use the same Candle device command stream.
use super::{Grid, dispatch, load_pipeline, supports_apple7};
use candle_core::{DType, Device, MetalStorage, Result, Storage, Tensor, op::BackpropOp};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;

pub(crate) const MAX_SLOTS: usize = 8;
const SOURCE: &str = concat!(include_str!("half.metal"), include_str!("slot_kv.metal"));

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct SlotRows {
    ids: [u32; MAX_SLOTS],
    positions: [u32; MAX_SLOTS],
}

impl SlotRows {
    pub(super) fn fits(&self, active: usize, slots: usize, capacity: usize, seq: usize) -> bool {
        (1..=MAX_SLOTS).contains(&active)
            && (0..active).all(|i| {
                let slot = self.ids[i];
                (slot as usize) < slots
                    && !self.ids[..i].contains(&slot)
                    && (self.positions[i] as usize)
                        .checked_add(seq)
                        .is_some_and(|end| end <= capacity)
            })
    }

    pub(super) fn set(&mut self, row: usize, slot: usize, position: usize) -> Result<()> {
        self.ids[row] = slot.try_into()?;
        self.positions[row] = position.try_into()?;
        Ok(())
    }
}

fn metal(s: &Storage) -> Result<&MetalStorage> {
    match s {
        Storage::Metal(m) => Ok(m),
        _ => candle_core::bail!("expected Metal slot storage"),
    }
}

pub(crate) struct SlotKv {
    keys: Tensor,
    values: Tensor,
    write: ComputePipeline,
    sdpa: ComputePipeline,
}

impl SlotKv {
    pub(super) fn new(
        shape: (usize, usize, usize, usize),
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let (slots, heads, capacity, dim) = shape;
        if !(1..=MAX_SLOTS).contains(&slots)
            || heads == 0
            || capacity == 0
            || !(4..=256).contains(&dim)
            || !dim.is_multiple_of(4)
            || !supports_apple7(device)
        {
            candle_core::bail!("unsupported Metal slot cache {shape:?}")
        }
        u32::try_from(heads)?;
        u32::try_from(capacity)?;
        let (write, sdpa) = match dtype {
            DType::BF16 => ("slot_write_bf16", "slot_sdpa_bf16"),
            DType::F16 => ("slot_write_f16", "slot_sdpa_f16"),
            DType::F32 => ("slot_write_f32", "slot_sdpa_f32"),
            _ => candle_core::bail!("unsupported slot dtype {dtype:?}"),
        };
        let pipe = |name| load_pipeline(device.as_metal_device()?, file!(), SOURCE, name);
        Ok(Self {
            keys: Tensor::zeros(shape, dtype, device)?,
            values: Tensor::zeros(shape, dtype, device)?,
            write: pipe(write)?,
            sdpa: pipe(sdpa)?,
        })
    }

    pub(super) fn row(&self, slot: usize) -> Result<(Tensor, Tensor)> {
        Ok((
            self.keys.narrow(0, slot, 1)?,
            self.values.narrow(0, slot, 1)?,
        ))
    }

    fn compatible(&self, x: &Tensor) -> bool {
        x.dtype() == self.keys.dtype() && x.device().same_device(self.keys.device())
    }

    pub(super) fn write_span(&mut self, slot: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        if slot >= self.keys.dim(0)? || k.dim(0)? != 1 || k.dim(2)? > self.keys.dim(2)? {
            candle_core::bail!("invalid slot prefill span")
        }
        let mut rows = SlotRows::default();
        rows.set(0, slot, 0)?;
        self.write_kv(k, v, &rows)
    }

    pub(super) fn append_active(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        starts: &SlotRows,
    ) -> Result<()> {
        if k.dim(2)? != 1 {
            candle_core::bail!("expected one decode token per active slot")
        }
        self.write_kv(k, v, starts)
    }

    pub(super) fn packed_decode(
        &self,
        projection: &crate::runtime::layers::ParallelLinear<3>,
        x: &Tensor,
        rope: &super::packed_qkv::PackedRotary<'_>,
        starts: &SlotRows,
        lengths: &SlotRows,
        scale: f64,
    ) -> Result<Option<Tensor>> {
        let Some(q) = rope.slots(projection, x, &self.keys, &self.values, starts)? else {
            return Ok(None);
        };
        self.decode(&q, lengths, scale).map(Some)
    }

    fn write_kv(&mut self, k: &Tensor, v: &Tensor, rows: &SlotRows) -> Result<()> {
        #[repr(C)]
        struct Params {
            rows: SlotRows,
            shape: [u32; 6],
            k_stride: [u32; 4],
            v_stride: [u32; 4],
        }
        let (slots, heads, capacity, dim) = self.keys.dims4()?;
        let (m, h, seq, d) = k.dims4()?;
        if !(1..=MAX_SLOTS).contains(&m)
            || h != heads
            || d != dim
            || k.shape() != v.shape()
            || !self.compatible(k)
            || !self.compatible(v)
        {
            candle_core::bail!("incompatible Metal slot write")
        }
        if seq == 0 {
            return Ok(());
        }
        let strides = |x: &Tensor| -> Result<[u32; 4]> {
            let mut out = [0; 4];
            for (dst, &stride) in out.iter_mut().zip(x.stride()) {
                *dst = stride.try_into()?;
            }
            Ok(out)
        };
        let count = u32::try_from(k.elem_count())?;
        let params = Params {
            rows: *rows,
            shape: [
                slots as u32,
                heads as u32,
                capacity as u32,
                dim as u32,
                seq as u32,
                count,
            ],
            k_stride: strides(k)?,
            v_stride: strides(v)?,
        };
        let guard = k.device().as_metal_device()?.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(&self.write);
        for (i, t) in [k, v, &self.keys, &self.values].into_iter().enumerate() {
            let (s, l) = t.storage_and_layout();
            let offset = l.start_offset() * t.dtype().size_in_bytes();
            let buffer = metal(&s)?.buffer();
            if i < 2 {
                enc.set_input_buffer(i, Some(buffer), offset);
            } else {
                enc.set_output_buffer(i, Some(buffer), offset);
            }
        }
        enc.set_bytes(4, &params);
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let threads = self.write.max_total_threads_per_threadgroup().min(256);
        enc.dispatch_thread_groups(size((count as usize).div_ceil(threads)), size(threads));
        Ok(())
    }

    pub(super) fn decode(&self, q: &Tensor, lengths: &SlotRows, scale: f64) -> Result<Tensor> {
        #[repr(C)]
        struct Params {
            rows: SlotRows,
            shape: [u32; 6],
            scale: f32,
        }
        let (slots, kv_heads, capacity, dim) = self.keys.dims4()?;
        let (m, heads, seq, d) = q.dims4()?;
        if !(1..=MAX_SLOTS).contains(&m)
            || heads == 0
            || !heads.is_multiple_of(kv_heads)
            || seq != 1
            || d != dim
            || !self.compatible(q)
        {
            candle_core::bail!("incompatible Metal slot attention")
        }
        let q = q.contiguous()?;
        let aligned = [&q, &self.keys, &self.values]
            .iter()
            .all(|t| t.layout().start_offset().is_multiple_of(4));
        let slot = lengths.ids[0] as usize;
        let len = (lengths.positions[0] as usize).min(capacity);
        // Candle has vector entry points for these widths. It selects the
        // two-pass kernel at 1024 tokens and takes the original cache strides.
        if m == 1 && aligned && slot < slots && len > 0 && matches!(dim, 32 | 64 | 96 | 128 | 256) {
            let (k, v) = self.row(slot)?;
            return candle_nn::ops::sdpa(
                &q,
                &k.narrow(2, 0, len)?,
                &v.narrow(2, 0, len)?,
                None,
                false,
                scale as f32,
                1.,
            );
        }
        let (qs, ql) = q.storage_and_layout();
        let (ks, kl) = self.keys.storage_and_layout();
        let (vs, vl) = self.values.storage_and_layout();
        let (out, shape) = dispatch(
            &self.sdpa,
            [(metal(&qs)?, ql), (metal(&ks)?, kl), (metal(&vs)?, vl)],
            &Params {
                rows: *lengths,
                shape: [
                    slots as u32,
                    heads.try_into()?,
                    kv_heads as u32,
                    capacity as u32,
                    dim as u32,
                    u32::from(aligned),
                ],
                scale: scale as f32,
            },
            q.dtype(),
            q.shape().clone(),
            Grid::Threadgroups {
                width: heads,
                height: m,
                threads: 128,
            },
        )?;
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
    use crate::runtime::attention::scaled_dot_product_attention_gqa;
    use crate::runtime::metal::offset_fixture;

    #[test]
    fn vector_tail_uses_the_live_slot_at_short_and_two_pass_lengths() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&device) {
            return Ok(());
        }
        for dt in [DType::F16, DType::BF16, DType::F32] {
            let mut cache = SlotKv::new((3, 2, 1025, 64), dt, &device)?;
            let cpu = |shape: (usize, usize, usize, usize), seed| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                Tensor::from_vec(
                    (0..n)
                        .map(|i| ((i * seed % 631) as f32 - 299.) / 157.)
                        .collect(),
                    shape,
                    &Device::Cpu,
                )?
                .to_dtype(dt)
            };
            let k = cpu((1, 2, 1025, 64), 19)?;
            let v = cpu((1, 2, 1025, 64), 43)?;
            let q = cpu((1, 8, 1, 64), 29)?;
            cache.write_span(2, &k.to_device(&device)?, &v.to_device(&device)?)?;
            for len in [1, 17, 257, 1024, 1025] {
                let mut rows = SlotRows::default();
                rows.set(0, 2, len)?;
                let expected = scaled_dot_product_attention_gqa(
                    &q.to_dtype(DType::F32)?,
                    &k.narrow(2, 0, len)?.to_dtype(DType::F32)?,
                    &v.narrow(2, 0, len)?.to_dtype(DType::F32)?,
                    None,
                    0.125,
                    false,
                    4,
                )?;
                let actual = cache.decode(&q.to_device(&device)?, &rows, 0.125)?;
                let error = actual
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .sub(&expected)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(error < 0.009, "{dt:?} len={len} error={error}");
            }
        }
        Ok(())
    }

    #[test]
    fn ragged_slot_attention_matches_cpu_prefixes() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&device) {
            return Ok(());
        }
        let ids = [5, 1, 7, 0, 4, 2, 6, 3];
        let lens: [usize; 8] = [257, 0, 17, 1, 1025, 2, 15, 63];
        // Each slot has two distinct KV heads, including in the GQA=1 case.
        const KV: usize = 2;
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            for dim in [64, 68, 80, 96, 128, 256] {
                let fixture = |shape, seed| {
                    offset_fixture(shape, dtype, |i| {
                        (((i * 137 + seed * 79 + i / 67) % 997) as f32 - 488.) / 257.
                    })
                };
                let cache_shape = (8, KV, 1025, dim);
                let mut cache = SlotKv::new(cache_shape, dtype, &device)?;
                // Offset the backing tensors as well as Q, K and V.
                cache.keys = offset_fixture(cache_shape, dtype, |_| 42.)?.to_device(&device)?;
                cache.values = offset_fixture(cache_shape, dtype, |_| -42.)?.to_device(&device)?;
                let mut starts = SlotRows::default();
                let mut lengths = SlotRows::default();
                let mut refs = Vec::new();
                let next_k = fixture((8, KV, 1, dim), 300)?;
                let next_v = fixture((8, KV, 1, dim), 997)?;
                for (row, (&slot, &len)) in ids.iter().zip(&lens).enumerate() {
                    let prefix = len.saturating_sub(1);
                    let k = fixture((1, KV, prefix, dim), 2 * slot)?;
                    let v = fixture((1, KV, prefix, dim), 2 * slot + 1)?;
                    if prefix > 0 {
                        cache.write_span(slot, &k.to_device(&device)?, &v.to_device(&device)?)?;
                    }
                    starts.set(row, slot, if len == 0 { 1025 } else { prefix })?;
                    lengths.set(row, slot, len)?;
                    let full = |p: Tensor, new: &Tensor| -> Result<Tensor> {
                        Tensor::cat(&[p, new.narrow(0, row, 1)?], 2)?.to_dtype(DType::F32)
                    };
                    refs.push((full(k, &next_k)?, full(v, &next_v)?));
                }
                let nk = next_k.to_device(&device)?;
                let nv = next_v.to_device(&device)?;
                cache.append_active(&nk, &nv, &starts)?;
                // An invalid ID or start suppresses the write, including on
                // an otherwise live row. Verify sentinel bytes in the empty slot.
                let mut invalid = SlotRows::default();
                invalid.set(0, 8, 0)?;
                invalid.set(1, 1, 1025)?;
                cache.append_active(&nk.narrow(0, 0, 2)?, &nv.narrow(0, 0, 2)?, &invalid)?;
                assert_eq!(
                    cache
                        .values
                        .get(1)?
                        .flatten_all()?
                        .get(0)?
                        .to_dtype(DType::F32)?
                        .to_scalar::<f32>()?,
                    -42.
                );
                for ratio in [1, 2, 4, 8] {
                    let q = fixture((8, KV * ratio, 1, dim), 101)?;
                    let scale = 1. / (dim as f64).sqrt();
                    let mut expected = Vec::new();
                    for (row, (k, v)) in refs.iter().enumerate() {
                        let qr = q.narrow(0, row, 1)?.to_dtype(DType::F32)?;
                        let attn = if lens[row] == 0 {
                            qr.zeros_like()?
                        } else {
                            scaled_dot_product_attention_gqa(&qr, k, v, None, scale, false, ratio)?
                        };
                        expected.extend(attn.flatten_all()?.to_vec1::<f32>()?);
                    }
                    let q = q.to_device(&device)?;
                    for m in [1, 3, 8] {
                        let out = cache.decode(&q.narrow(0, 0, m)?, &lengths, scale)?;
                        assert_eq!(out.dims(), &[m, KV * ratio, 1, dim]);
                        assert_eq!(out.dtype(), dtype);
                        let tol = match dtype {
                            DType::BF16 => 0.008,
                            DType::F16 => 0.001,
                            _ => 0.00002,
                        };
                        for (a, b) in out
                            .flatten_all()?
                            .to_dtype(DType::F32)?
                            .to_vec1::<f32>()?
                            .iter()
                            .zip(&expected)
                        {
                            assert!(
                                (a - b).abs() <= tol,
                                "{dtype:?} dim={dim} m={m} ratio={ratio}: {a} vs {b}"
                            );
                        }
                    }
                }
            }
        }
        device.synchronize()
    }
}
