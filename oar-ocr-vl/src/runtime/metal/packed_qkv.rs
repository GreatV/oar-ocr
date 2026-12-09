//! Packed projection epilogue for Metal decode attention.
use super::{load_pipeline, slot_kv::SlotRows, supports_apple7};
use crate::runtime::{cache::TrimmableKvCache, layers::ParallelLinear};
use candle_core::{DType, MetalStorage, Result, Shape, Storage, Tensor, op::BackpropOp};
use candle_nn::RmsNorm;
use objc2_metal::{MTLComputePipelineState, MTLSize};

pub(crate) struct PackedRotary<'a> {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) dim: usize,
    pub(crate) cos: &'a Tensor,
    pub(crate) sin: &'a Tensor,
    pub(crate) norms: Option<(&'a RmsNorm, &'a RmsNorm)>,
    pub(crate) interleaved: bool,
}

impl PackedRotary<'_> {
    fn supports(&self, x: &Tensor, projection: &ParallelLinear<3>) -> bool {
        let (Some(q), Some(k)) = (
            self.heads.checked_mul(self.dim),
            self.kv_heads.checked_mul(self.dim),
        ) else {
            return false;
        };
        super::compact_half_rows(x)
            && supports_apple7(x.device())
            && matches!(self.dim, 64 | 128)
            && self.heads > 0
            && self.kv_heads > 0
            && matches!(projection, ParallelLinear::Packed {widths,..}
                if *widths == [q,k,k])
    }

    /// A growing cache uses its normal append to allocate the next backing buffer.
    pub(crate) fn eager(
        &self,
        cache: &mut TrimmableKvCache,
        projection: &ParallelLinear<3>,
        x: &Tensor,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        if !self.supports(x, projection) {
            return Ok(None);
        }
        let (batch, seq, _) = x.dims3()?;
        let start = cache.current_seq_len();
        let Some(end) = start
            .checked_add(seq)
            .filter(|&end| end <= cache.storage_capacity())
        else {
            return Ok(None);
        };
        let Some((k, v)) = cache.storage() else {
            return Ok(None);
        };
        if k.dims() != [batch, self.kv_heads, cache.storage_capacity(), self.dim] {
            return Ok(None);
        }
        let mut rows = SlotRows::default();
        for i in 0..batch {
            rows.set(i, i, start)?;
        }
        let Some(q) = self.append(x, &k, &v, &rows, || projection.forward_packed(x))? else {
            return Ok(None);
        };
        cache.set_current_len(end)?;
        Ok(Some((
            q,
            cache.k().unwrap().clone(),
            cache.v().unwrap().clone(),
        )))
    }

    pub(super) fn slots(
        &self,
        projection: &ParallelLinear<3>,
        x: &Tensor,
        k: &Tensor,
        v: &Tensor,
        rows: &SlotRows,
    ) -> Result<Option<Tensor>> {
        if !self.supports(x, projection) {
            return Ok(None);
        }
        self.append(x, k, v, rows, || projection.forward_packed(x))
    }

    // Project only after the cache, rotary tables, and dispatch configuration qualify.
    fn append(
        &self,
        x: &Tensor,
        k: &Tensor,
        v: &Tensor,
        rows: &SlotRows,
        project: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        let (batch, seq, _) = x.dims3()?;
        let &[slots, heads, capacity, dim] = k.dims() else {
            return Ok(None);
        };
        let Some(&rotary) = self.cos.dims().last() else {
            return Ok(None);
        };
        if !rows.fits(batch, slots, capacity, seq) {
            candle_core::bail!("packed decode append exceeds KV slot bounds or repeats a slot")
        }
        let Some(width) = heads
            .checked_mul(2)
            .and_then(|kv| kv.checked_add(self.heads))
            .and_then(|all| all.checked_mul(dim))
        else {
            return Ok(None);
        };
        if dim != self.dim
            || heads != self.kv_heads
            || !matches!(dim, 64 | 128)
            || rotary == 0
            || rotary > dim
            || !rotary.is_multiple_of(2)
            || self.sin.dims().last() != Some(&rotary)
            || k.shape() != v.shape()
            || !k.is_contiguous()
            || !v.is_contiguous()
        {
            return Ok(None);
        }
        let (qw, kw, qe, ke) = self.norms.map_or((x, x, 0., 0.), |(q, k)| {
            (q.weight(), k.weight(), q.eps() as f32, k.eps() as f32)
        });
        if [k, v, self.cos, self.sin, qw, kw]
            .iter()
            .any(|t| t.dtype() != x.dtype() || !t.device().same_device(x.device()))
            || self.norms.is_some()
                && [qw, kw]
                    .iter()
                    .any(|t| t.dims() != [dim] || !t.is_contiguous())
        {
            return Ok(None);
        }
        let shape = (batch, 1, seq, rotary);
        let (Ok(cos), Ok(sin)) = (self.cos.broadcast_as(shape), self.sin.broadcast_as(shape))
        else {
            return Ok(None);
        };
        #[repr(C)]
        struct Params {
            rows: SlotRows,
            shape: [u32; 8],
            cos: [u32; 4],
            sin: [u32; 4],
            eps: [f32; 2],
        }
        let strides = |t: &Tensor| -> Result<[u32; 4]> {
            let [a, b, c, d] = *t.stride() else {
                unreachable!()
            };
            Ok([a.try_into()?, b.try_into()?, c.try_into()?, d.try_into()?])
        };
        let params = Params {
            rows: *rows,
            shape: [
                seq.try_into()?,
                self.heads.try_into()?,
                heads.try_into()?,
                dim.try_into()?,
                capacity.try_into()?,
                rotary.try_into()?,
                self.interleaved.into(),
                self.norms.is_some().into(),
            ],
            cos: strides(&cos)?,
            sin: strides(&sin)?,
            eps: [qe, ke],
        };
        let dev = x.device().as_metal_device()?;
        let name = if x.dtype() == DType::F16 {
            "packed_append_f16"
        } else {
            "packed_append_bf16"
        };
        let pipe = match load_pipeline(dev, file!(), include_str!("packed_qkv.metal"), name) {
            Ok(pipe) => pipe,
            Err(_) if x.dtype() == DType::BF16 => return Ok(None),
            Err(e) => return Err(e),
        };
        let threads = if self.norms.is_some() { dim / 2 } else { 32 };
        if pipe.as_ref().threadExecutionWidth() != 32
            || pipe.max_total_threads_per_threadgroup() < threads
        {
            return Ok(None);
        }
        let packed = project()?;
        if packed.dims() != [batch, seq, width] || !packed.is_contiguous() {
            candle_core::bail!(
                "expected contiguous packed QKV projection of shape [{batch}, {seq}, {width}]"
            )
        }
        let shape = Shape::from((batch, self.heads, seq, dim));
        let n = shape.elem_count();
        let out = MetalStorage::new(
            dev.new_buffer(n, x.dtype(), "rotated decode queries")?,
            dev.clone(),
            n,
            x.dtype(),
        );
        let guard = dev.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        for (i, t) in [&packed, &cos, &sin, qw, kw].into_iter().enumerate() {
            let (s, l) = t.storage_and_layout();
            let Storage::Metal(s) = &*s else {
                unreachable!()
            };
            enc.set_input_buffer(
                i,
                Some(s.buffer()),
                l.start_offset() * t.dtype().size_in_bytes(),
            );
        }
        enc.set_output_buffer(5, Some(out.buffer()), 0);
        for (i, t) in [k, v].into_iter().enumerate() {
            let (s, l) = t.storage_and_layout();
            let Storage::Metal(s) = &*s else {
                unreachable!()
            };
            enc.set_output_buffer(
                i + 6,
                Some(s.buffer()),
                l.start_offset() * t.dtype().size_in_bytes(),
            );
        }
        enc.set_bytes(8, &params);
        let grid = MTLSize {
            width: self.heads + heads,
            height: batch * seq,
            depth: 1,
        };
        enc.dispatch_thread_groups(
            grid,
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        Ok(Some(Tensor::from_storage(
            Storage::Metal(out),
            shape,
            BackpropOp::none(),
            false,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::super::float_bits;
    use super::super::ops;
    use super::*;
    use candle_core::{DType, Device};
    #[test]
    fn packed_append_matches_separate_heads_and_preserves_other_slots() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let mut seed = 77u32;
        let mut f = |sh: Shape, dt| -> Result<Tensor> {
            let values = (0..sh.elem_count())
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 * (4.0 / 16_777_216.) - 2.
                })
                .collect::<Vec<_>>();
            Tensor::from_vec(values, sh, &dev)?.to_dtype(dt)
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        for dtype in [DType::F16, DType::BF16] {
            if dtype == DType::BF16
                && load_pipeline(
                    dev.as_metal_device()?,
                    file!(),
                    include_str!("packed_qkv.metal"),
                    "packed_append_bf16",
                )
                .is_err()
            {
                continue;
            }

            for dim in [64, 128] {
                for &(batch, seq) in &[
                    (1, 1),
                    (1, 2),
                    (1, 3),
                    (1, 4),
                    (1, 5),
                    (1, 6),
                    (1, 7),
                    (1, 8),
                    (2, 1),
                    (4, 1),
                    (8, 1),
                    (3, 2),
                ] {
                    for (interleaved, rotary, norms) in [
                        (false, dim, false),
                        (false, dim, true),
                        (false, dim / 2, true),
                        (true, dim, true),
                        (true, dim / 2, false),
                    ] {
                        let (heads, kv, capacity) = (4, 2, 17);
                        let x = f((batch, seq, (heads + 2 * kv) * dim).into(), dtype)?;
                        let cos = f((batch, 1, seq, rotary).into(), dtype)?;
                        let sin = f((1, 1, seq, rotary).into(), dtype)?;
                        let w = f(dim.into(), dtype)?;
                        let w2 = f(dim.into(), dtype)?;
                        let qnorm = RmsNorm::new(w, 1e-5);
                        let knorm = RmsNorm::new(w2, 1e-6);
                        let config = PackedRotary {
                            heads,
                            kv_heads: kv,
                            dim,
                            cos: &cos,
                            sin: &sin,
                            norms: norms.then_some((&qnorm, &knorm)),
                            interleaved,
                        };
                        let k = Tensor::zeros((batch + 1, kv, capacity, dim), dtype, &dev)?;
                        let v = k.zeros_like()?;
                        let mut rows = SlotRows::default();
                        for b in 0..batch {
                            rows.set(b, batch - b, 1 + b)?;
                        }
                        let q = config.append(&x, &k, &v, &rows, || Ok(x.clone()))?.unwrap();
                        if seq > 1 {
                            let one_k = k.zeros_like()?;
                            let one_v = v.zeros_like()?;
                            let mut qs = Vec::with_capacity(seq);
                            for token in 0..seq {
                                let cos = cos.narrow(2, token, 1)?;
                                let sin = sin.narrow(2, token, 1)?;
                                let one = PackedRotary {
                                    cos: &cos,
                                    sin: &sin,
                                    ..config
                                };
                                let mut starts = SlotRows::default();
                                for b in 0..batch {
                                    starts.set(b, batch - b, 1 + b + token)?;
                                }
                                let token_x = x.narrow(1, token, 1)?.contiguous()?;
                                qs.push(
                                    one.append(&token_x, &one_k, &one_v, &starts, || {
                                        Ok(token_x.clone())
                                    })?
                                    .unwrap(),
                                );
                            }
                            assert_eq!(float_bits(&q)?, float_bits(&Tensor::cat(&qs, 2)?)?);
                            assert_eq!(float_bits(&k)?, float_bits(&one_k)?);
                            assert_eq!(float_bits(&v)?, float_bits(&one_v)?);
                        }
                        let packed = x
                            .reshape((batch, seq, heads + 2 * kv, dim))?
                            .transpose(1, 2)?;
                        let rotate = |start, n, norm: &RmsNorm| -> Result<Tensor> {
                            use candle_nn::Module;
                            let t = packed.narrow(1, start, n)?.contiguous()?;
                            let t = if norms { norm.forward(&t)? } else { t };
                            if interleaved {
                                ops::rotary_interleaved(&t, &cos, &sin)
                            } else {
                                ops::try_rotary_native(&t, &cos, &sin, rotary != dim).unwrap()
                            }
                        };
                        let reference = rotate(0, heads, &qnorm)?;
                        let actual = float_bits(&q)?;
                        let wanted = float_bits(&reference)?;
                        assert!(
                            actual == wanted,
                            "Q {dtype:?} b={batch} s={seq} interleaved={interleaved} norm={norms}: {:?}",
                            actual.iter().zip(&wanted).find(|(a, b)| a != b)
                        );
                        let kk = rotate(heads, kv, &knorm)?;
                        let vv = packed.narrow(1, heads + kv, kv)?;
                        let ek = k.zeros_like()?;
                        let ev = v.zeros_like()?;
                        for b in 0..batch {
                            ek.get(batch - b)?
                                .slice_set(&kk.get(b)?.contiguous()?, 1, 1 + b)?;
                            ev.get(batch - b)?
                                .slice_set(&vv.get(b)?.contiguous()?, 1, 1 + b)?;
                        }
                        assert!(
                            float_bits(&k)? == float_bits(&ek)?,
                            "K {dtype:?} b={batch} s={seq} norm={norms}"
                        );
                        assert!(float_bits(&v)? == float_bits(&ev)?);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_decode_rejects_aliasing_or_out_of_range_slots() -> Result<()> {
        let mut rows = SlotRows::default();
        rows.set(0, 1, 1)?;
        rows.set(1, 0, 2)?;
        assert!(rows.fits(2, 2, 4, 2));
        assert!(!rows.fits(2, 2, 3, 2));
        rows.set(1, 1, 2)?;
        assert!(!rows.fits(2, 2, 4, 1));
        rows.set(1, 2, 0)?;
        assert!(!rows.fits(2, 2, 4, 1));
        Ok(())
    }
    #[test]
    fn incompatible_rotary_tables_decline_before_projection() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        let dim = 64;
        let x = Tensor::zeros((1, 1, dim), DType::F16, &dev)?;
        let table = x.unsqueeze(1)?;
        let cos = Tensor::zeros((1, 1, 2, dim), DType::F16, &dev)?;
        let rotary = PackedRotary {
            heads: 1,
            kv_heads: 1,
            dim,
            cos: &cos,
            sin: &table,
            norms: None,
            interleaved: false,
        };
        // The declared output widths qualify, but projecting x would fail on its input width.
        let weight = Tensor::zeros((3 * dim, dim + 1), DType::F16, &dev)?;
        let projection = ParallelLinear::from_fused(candle_nn::Linear::new(weight, None), [dim; 3]);
        assert!(projection.forward_packed(&x).is_err());
        let mut cache = TrimmableKvCache::new(2, 3);
        cache.initialize_storage(&table)?;
        assert!(rotary.eager(&mut cache, &projection, &x)?.is_none());
        assert_eq!(cache.current_seq_len(), 0);
        let (k, v) = cache.storage().unwrap();
        let mut rows = SlotRows::default();
        rows.set(0, 0, 0)?;
        assert!(rotary.slots(&projection, &x, &k, &v, &rows)?.is_none());
        Ok(())
    }

    #[test]
    fn direct_append_preserves_length_on_growth_and_supports_rollback() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        let dim = 64;
        let dtype = DType::F16;
        let pattern = (0..dim * dim)
            .map(|i| u8::from(i / dim == i % dim) as f32)
            .collect();
        let identity = Tensor::from_vec(pattern, (dim, dim), &dev)?.to_dtype(dtype)?;
        let weight = Tensor::cat(&[&identity, &identity, &identity], 0)?;
        let projection = ParallelLinear::from_fused(candle_nn::Linear::new(weight, None), [dim; 3]);
        let cos = Tensor::ones((1, 1, 1, dim), dtype, &dev)?;
        let sin = cos.zeros_like()?;
        let rotary = PackedRotary {
            heads: 1,
            kv_heads: 1,
            dim,
            cos: &cos,
            sin: &sin,
            norms: None,
            interleaved: false,
        };
        let inputs = Tensor::arange(1u32, 1 + (2 * dim) as u32, &dev)?
            .to_dtype(dtype)?
            .reshape((1, 2, dim))?;
        let mut cache = TrimmableKvCache::new(2, 3);
        assert!(rotary.eager(&mut cache, &projection, &inputs)?.is_none());
        cache.initialize_storage(&cos)?;
        let (q, k, v) = rotary.eager(&mut cache, &projection, &inputs)?.unwrap();
        assert_eq!(cache.current_seq_len(), 2);
        assert_eq!(float_bits(&q)?, float_bits(&k)?);
        assert_eq!(float_bits(&k)?, float_bits(&v)?);
        assert!(rotary.eager(&mut cache, &projection, &inputs)?.is_none());
        assert_eq!(cache.current_seq_len(), 2);
        cache.trim_to(1)?;
        let replacement = Tensor::zeros((1, 1, dim), dtype, &dev)?;
        let (_, k, v) = rotary
            .eager(&mut cache, &projection, &replacement)?
            .unwrap();
        let wanted = Tensor::cat(&[&inputs.narrow(1, 0, 1)?, &replacement], 1)?;
        assert_eq!(float_bits(&wanted)?, float_bits(&k)?);
        assert_eq!(float_bits(&k)?, float_bits(&v)?);
        cache.reset();
        assert_eq!(
            rotary
                .eager(&mut cache, &projection, &replacement)?
                .unwrap()
                .1
                .dims(),
            [1, 1, 1, dim]
        );
        Ok(())
    }
    #[test]
    fn prefill_headroom_supports_first_decode_trim_gather_and_reset() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        let dim = 64;
        let prompt = Tensor::arange(0u32, (4 * dim) as u32, &dev)?
            .reshape((1, 1, 4, dim))?
            .to_dtype(DType::F16)?;
        let mut cache = TrimmableKvCache::new(2, 6);
        cache.append(&prompt, &prompt)?;
        assert_eq!(cache.current_seq_len(), 4);
        assert_eq!(cache.storage_capacity(), 6);
        let (k, v) = cache.storage().unwrap();
        let cos = Tensor::ones((1, 1, 1, dim), DType::F16, &dev)?;
        let sin = cos.zeros_like()?;
        let rotary = PackedRotary {
            heads: 1,
            kv_heads: 1,
            dim,
            cos: &cos,
            sin: &sin,
            norms: None,
            interleaved: false,
        };
        let w = Tensor::zeros((3 * dim, dim), DType::F16, &dev)?;
        let projection = ParallelLinear::from_fused(candle_nn::Linear::new(w, None), [dim; 3]);
        let x = cos.reshape((1, 1, dim))?;
        let (_, keys, _) = rotary
            .eager(&mut cache, &projection, &x)?
            .expect("decode should append in place");
        assert_eq!(float_bits(&keys.narrow(2, 0, 4)?)?, float_bits(&prompt)?);
        cache.trim_to(4)?;
        cache.keep_indices(&[3, 1])?;
        assert_eq!(
            float_bits(&cache.k().unwrap().narrow(2, 0, 1)?)?,
            float_bits(&prompt.narrow(2, 3, 1)?)?
        );
        cache.reset();
        assert_eq!(cache.current_seq_len(), 0);
        let (after_k, after_v) = cache.storage().unwrap();
        assert_eq!((k.id(), v.id()), (after_k.id(), after_v.id()));
        for (limit, length, expected) in [(2, 4, 4), (256, 1, 1)] {
            let mut capped = TrimmableKvCache::new(2, limit);
            let t = prompt.narrow(2, 0, length)?.contiguous()?;
            capped.append(&t, &t)?;
            assert_eq!(capped.storage_capacity(), expected);
        }
        Ok(())
    }
}
