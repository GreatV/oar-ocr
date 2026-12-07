//! Head-layout transforms for the vision attention backbones.
use super::{Grid, SOURCE, SOURCE_KEY, dispatch, load_pipeline};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp1, DType, Layout, MetalStorage, Result, Shape, Storage, Tensor,
};
use candle_metal_kernels::metal::ComputePipeline;
use candle_nn::RmsNorm;
use objc2_metal::MTLComputePipelineState;

#[repr(C)]
#[derive(Default)]
struct HeadParams {
    seq: u32,
    heads: u32,
    batch: u32,
    dim: u32,
    rows: u32,
    stride: [u32; 4],
    eps: f32,
}

struct HeadTransform<'a> {
    pipeline: ComputePipeline,
    params: HeadParams,
    shape: Shape,
    tables: Option<(&'a Tensor, &'a Tensor)>,
    norms: Option<(&'a RmsNorm, &'a RmsNorm)>,
}

impl CustomOp1 for HeadTransform<'_> {
    fn name(&self) -> &'static str {
        "metal-vision-heads"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("vision head transform requires Metal")
    }
    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout) -> Result<(MetalStorage, Shape)> {
        let grid = Grid::Linear(self.params.rows as usize * 32);
        let Some((cos, sin)) = self.tables else {
            return dispatch(
                &self.pipeline,
                [(x, xl)],
                &self.params,
                x.dtype(),
                self.shape.clone(),
                grid,
            );
        };
        let (cs, cl) = cos.storage_and_layout();
        let (ss, sl) = sin.storage_and_layout();
        let (Storage::Metal(cs), Storage::Metal(ss)) = (&*cs, &*ss) else {
            candle_core::bail!("vision rotary tables require Metal")
        };
        let Some((q, k)) = self.norms else {
            return dispatch(
                &self.pipeline,
                [(x, xl), (cs, cl), (ss, sl)],
                &self.params,
                x.dtype(),
                self.shape.clone(),
                grid,
            );
        };
        let (qs, ql) = q.weight().storage_and_layout();
        let (ks, kl) = k.weight().storage_and_layout();
        let (Storage::Metal(qs), Storage::Metal(ks)) = (&*qs, &*ks) else {
            candle_core::bail!("vision RMSNorm weights require Metal")
        };
        dispatch(
            &self.pipeline,
            [(x, xl), (cs, cl), (ss, sl), (qs, ql), (ks, kl)],
            &self.params,
            x.dtype(),
            self.shape.clone(),
            grid,
        )
    }
}

fn head_params(b: usize, h: usize, s: usize, d: usize, parts: usize) -> Option<HeadParams> {
    let rows = b.checked_mul(h)?.checked_mul(s)?.checked_mul(parts)?;
    u32::try_from(rows.checked_mul(32)?).ok()?;
    Some(HeadParams {
        batch: b.try_into().ok()?,
        heads: h.try_into().ok()?,
        seq: s.try_into().ok()?,
        dim: d.try_into().ok()?,
        rows: rows.try_into().ok()?,
        ..Default::default()
    })
}

pub(crate) fn try_merge_heads(x: &Tensor) -> Option<Result<Tensor>> {
    let (b, h, s, d) = x.dims4().ok()?;
    if !x.device().is_metal() {
        return None;
    }
    let name = match x.dtype() {
        DType::BF16 | DType::F16 => "merge_heads_u16",
        DType::F32 => "merge_heads_u32",
        _ => return None,
    };
    let mut params = head_params(b, h, s, d, 1)?;
    for (dst, src) in params.stride.iter_mut().zip(x.stride()) {
        *dst = (*src).try_into().ok()?;
    }
    let shape = Shape::from((b, s, h.checked_mul(d)?));
    Some((|| {
        let pipeline = load_pipeline(x.device().as_metal_device()?, SOURCE_KEY, SOURCE, name)?;
        x.apply_op1_no_bwd(&HeadTransform {
            pipeline,
            params,
            shape,
            tables: None,
            norms: None,
        })
    })())
}

/// Pack `[B,S,3,H,D]` or `[S,3,H,D]` into `[3,B,H,S,D]`.
pub(crate) fn try_pack_qkv(
    x: &Tensor,
    tables: Option<(&Tensor, &Tensor)>,
    norms: Option<(&RmsNorm, &RmsNorm)>,
) -> Option<Result<Tensor>> {
    let (b, s, h, d) = match *x.dims() {
        [b, s, 3, h, d] => (b, s, h, d),
        [s, 3, h, d] => (1, s, h, d),
        _ => return None,
    };
    if !x.device().is_metal() || !x.is_contiguous() {
        return None;
    }
    let mut params = head_params(b, h, s, d, 3)?;
    let compatible = |t: &Tensor, dt: DType, shape: &[usize]| {
        t.dims() == shape
            && t.is_contiguous()
            && t.dtype() == dt
            && x.device().same_device(t.device())
    };
    if let Some((cos, sin)) = tables {
        let dt = if norms.is_some() {
            x.dtype()
        } else {
            DType::F32
        };
        if !d.is_multiple_of(2) || ![cos, sin].iter().all(|t| compatible(t, dt, &[s, d])) {
            return None;
        }
    }
    if let Some((q, k)) = norms {
        // A single token makes the Q/K slices contiguous and selects a different
        // eager RMSNorm rounding path. Leave that shape to the caller.
        if tables.is_none()
            || d != 64
            || b != 1
            || s == 1
            || q.eps() != k.eps()
            || ![q, k]
                .iter()
                .all(|n| compatible(n.weight(), x.dtype(), &[d]))
        {
            return None;
        }
        params.eps = q.eps() as f32;
    }
    let name = match (tables.is_some(), norms.is_some(), x.dtype()) {
        (false, false, DType::F16 | DType::BF16) => "pack_qkv_u16",
        (false, false, DType::F32) => "pack_qkv_u32",
        (true, false, DType::BF16) => "pack_rotary_bf16",
        (true, false, DType::F16) => "pack_rotary_f16",
        (true, false, DType::F32) => "pack_rotary_f32",
        (true, true, DType::BF16) => "pack_norm_rotary_bf16",
        (true, true, DType::F16) => "pack_norm_rotary_f16",
        (true, true, DType::F32) => "pack_norm_rotary_f32",
        _ => return None,
    };
    let pipeline = match load_pipeline(x.device().as_metal_device().ok()?, SOURCE_KEY, SOURCE, name)
    {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    if norms.is_some()
        && (pipeline.as_ref().threadExecutionWidth() != 32
            || !pipeline
                .max_total_threads_per_threadgroup()
                .min(256)
                .is_multiple_of(32))
    {
        return None;
    }
    Some(x.apply_op1_no_bwd(&HeadTransform {
        pipeline,
        params,
        shape: Shape::from((3, b, h, s, d)),
        tables,
        norms,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{metal::offset_fixture, tensor::rotate_half};
    use candle_core::{D, Device, IndexOp, Module};

    fn bits(x: &Tensor) -> Result<Vec<u32>> {
        Ok(x.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn eager_native(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let rotated = rotate_half(x).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        x.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?
    }

    #[test]
    fn metal_native_and_partial_rotary_match_eager_bits() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dt in [DType::BF16, DType::F16, DType::F32] {
            for width in [0, 8, 16] {
                let x = offset_fixture((2, 5, 3, 16), dt, |i| ((i * 17 % 127) as f32 - 64.) / 23.)?
                    .transpose(1, 2)?;
                let c =
                    offset_fixture((1, 1, 5, width), dt, |i| ((i * 37 % 97) as f32 - 48.) / 51.)?;
                let s =
                    offset_fixture((1, 3, 1, width), dt, |i| ((i * 29 % 89) as f32 - 44.) / 47.)?;
                let mx = x.to_device(&dev)?;
                let mc = c.to_device(&dev)?;
                let ms = s.to_device(&dev)?;
                assert_eq!(mx.layout().start_offset(), 1);
                let actual =
                    super::super::try_rotary_native(&mx, &mc, &ms, width != 16).unwrap()?;
                // Align the reference storage before Candle's strided eager copies.
                let ex = x.contiguous()?.to_device(&dev)?;
                let expected = if width == 0 {
                    ex
                } else {
                    let a = eager_native(&ex.narrow(D::Minus1, 0, width)?, &mc, &ms)?;
                    if width == 16 {
                        a
                    } else {
                        Tensor::cat(&[a, ex.narrow(D::Minus1, width, 16 - width)?], D::Minus1)?
                    }
                };
                assert_eq!(bits(&actual)?, bits(&expected)?);
                let empty = Tensor::zeros((0, 3, 5, 16), dt, &dev)?;
                assert_eq!(
                    super::super::try_rotary_native(&empty, &mc, &ms, width != 16)
                        .unwrap()?
                        .dims(),
                    empty.dims()
                );
            }
            let x = offset_fixture((2, 16, 7), dt, |i| (i % 31) as f32 / 13.)?.transpose(1, 2)?;
            let table = offset_fixture((16, 7), dt, |i| (i % 17) as f32 / 5.)?.t()?;
            let expected = eager_native(
                &x.contiguous()?.to_device(&dev)?,
                &table.contiguous()?.to_device(&dev)?,
                &table.contiguous()?.to_device(&dev)?,
            )?;
            let table = table.to_device(&dev)?;
            let actual =
                crate::runtime::tensor::rope_native(&x.to_device(&dev)?, &table, &table, "test")
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_eq!(bits(&actual)?, bits(&expected)?);
        }
        dev.synchronize()
    }

    #[test]
    fn metal_packed_qkv_and_merge_match_eager_bits() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dt in [DType::BF16, DType::F16, DType::F32] {
            let (b, s, h, d) = (2, 7, 3, 64);
            let x = offset_fixture((b, s, 3, h, d), dt, |i| {
                ((i * 173 % 457) as f32 - 228.) / 77.
            })?;
            let mx = x.to_device(&dev)?;
            let cos = offset_fixture((s, d), DType::F32, |i| (i as f32 / 37.).cos())?;
            let sin = offset_fixture((s, d), DType::F32, |i| (i as f32 / 37.).sin())?;
            let mc = cos.to_device(&dev)?;
            let ms = sin.to_device(&dev)?;
            assert_eq!(mx.layout().start_offset(), 1);
            let raw = x.permute((2, 0, 3, 1, 4))?.contiguous()?;
            for rotate in [false, true] {
                let packed = try_pack_qkv(&mx, rotate.then_some((&mc, &ms)), None).unwrap()?;
                for part in 0..3 {
                    let a = raw.get(part)?;
                    let expected = if rotate && part < 2 {
                        eager_native(&a.to_dtype(DType::F32)?, &cos, &sin)?.to_dtype(dt)?
                    } else {
                        a
                    };
                    assert_eq!(bits(&packed.get(part)?)?, bits(&expected)?);
                }
            }
            let heads = offset_fixture((b, h, s, d), dt, |i| i as f32 / 37.)?;
            let merged = try_merge_heads(&heads.to_device(&dev)?).unwrap()?;
            assert_eq!(
                bits(&merged)?,
                bits(&heads.transpose(1, 2)?.reshape((b, s, h * d))?)?
            );
            let strided = heads.transpose(1, 2)?;
            assert_eq!(
                bits(&try_merge_heads(&strided.to_device(&dev)?).unwrap()?)?,
                bits(&heads.reshape((b, h, s * d))?)?
            );

            let x = x.get(0)?;
            let mx = x.to_device(&dev)?;
            let mc = cos.to_dtype(dt)?.to_device(&dev)?;
            let ms = sin.to_dtype(dt)?.to_device(&dev)?;
            let weight = |seed| {
                offset_fixture(d, dt, |i| (i * 31 % 97) as f32 / 83. + seed)?.to_device(&dev)
            };
            let (qn, kn) = (
                RmsNorm::new(weight(0.3)?, 1e-5),
                RmsNorm::new(weight(0.7)?, 1e-5),
            );
            let packed = try_pack_qkv(&mx, Some((&mc, &ms)), Some((&qn, &kn))).unwrap()?;
            let reference = Tensor::from_vec(
                bits(&x)?
                    .into_iter()
                    .map(f32::from_bits)
                    .collect::<Vec<_>>(),
                (s, 3, h, d),
                &Device::Cpu,
            )?
            .to_dtype(dt)?
            .to_device(&dev)?;
            for (part, norm) in [(0, Some(&qn)), (1, Some(&kn)), (2, None)] {
                let a = reference.i((.., part, .., ..))?;
                let expected = if let Some(n) = norm {
                    eager_native(&n.forward(&a)?, &mc.unsqueeze(1)?, &ms.unsqueeze(1)?)?
                } else {
                    a
                };
                let expected = expected.transpose(0, 1)?.unsqueeze(0)?;
                let (actual, reference) = (bits(&packed.get(part)?)?, bits(&expected)?);
                assert!(
                    actual == reference,
                    "{dt:?} part {part}: {} differing channels, first {:?}",
                    actual
                        .iter()
                        .zip(&reference)
                        .filter(|(a, b)| a != b)
                        .count(),
                    actual
                        .iter()
                        .zip(&reference)
                        .enumerate()
                        .find(|(_, (a, b))| a != b)
                );
            }
            let empty = Tensor::zeros((0, 3, h, d), dt, &dev)?;
            let table = Tensor::zeros((0, d), dt, &dev)?;
            assert_eq!(
                try_pack_qkv(&empty, Some((&table, &table)), Some((&qn, &kn)))
                    .unwrap()?
                    .dims(),
                [3, 1, h, 0, d]
            );
            let f32_table = Tensor::zeros((0, d), DType::F32, &dev)?;
            for tables in [None, Some((&f32_table, &f32_table))] {
                assert_eq!(
                    try_pack_qkv(&empty, tables, None).unwrap()?.dims(),
                    [3, 1, h, 0, d]
                );
            }
            let single = mx.narrow(0, 0, 1)?;
            let single_table = mc.narrow(0, 0, 1)?;
            assert!(
                try_pack_qkv(
                    &single,
                    Some((&single_table, &single_table)),
                    Some((&qn, &kn))
                )
                .is_none()
            );
            let empty = Tensor::zeros((0, h, s, d), dt, &dev)?;
            assert_eq!(try_merge_heads(&empty).unwrap()?.dims(), [0, s, h * d]);
            assert!(try_pack_qkv(&mx.transpose(0, 2)?, None, None).is_none());
        }
        dev.synchronize()
    }
}
