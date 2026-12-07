//! Metal kernels for the spatial layouts and decomposed attention in SAM.
use super::{Grid, dispatch, load_pipeline, supports_apple7};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, MetalDevice, MetalStorage, Result,
    Shape, Tensor,
};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLComputePipelineState;

const SOURCE: &str = concat!(
    include_str!("half.metal"),
    include_str!("deep_encoder.metal")
);
const SIMD_WIDTH: usize = 32;

pub(crate) fn supported(x: &Tensor) -> bool {
    // SAM uses Apple7 SIMD-group matrices and their 32-lane layout.
    cfg!(target_arch = "aarch64")
        && matches!(x.dtype(), DType::BF16 | DType::F16)
        && x.is_contiguous()
        && supports_apple7(x.device())
}

fn simd_pipeline(
    device: &MetalDevice,
    name: &'static str,
    min_threads: usize,
) -> Result<ComputePipeline> {
    let pipe = load_pipeline(device, file!(), SOURCE, name)?;
    if pipe.as_ref().threadExecutionWidth() != SIMD_WIDTH
        || pipe.max_total_threads_per_threadgroup() < min_threads
    {
        candle_core::bail!(
            "{name} requires 32-lane SIMD and at least {min_threads} threads per group"
        );
    }
    Ok(pipe)
}

pub(crate) struct ChannelBias;

impl CustomOp2 for ChannelBias {
    fn name(&self) -> &'static str {
        "metal-channel-bias"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("channel bias requires Metal")
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        l: &Layout,
        bias: &MetalStorage,
        bl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let width = l.shape().dim(candle_core::D::Minus1)?;
        if !l.is_contiguous()
            || !bl.is_contiguous()
            || bl.dims() != [width]
            || x.dtype() != bias.dtype()
        {
            candle_core::bail!("invalid Metal channel bias layout");
        }
        let name = match x.dtype() {
            DType::BF16 => "vision_add_bias_bf16",
            DType::F16 => "vision_add_bias_f16",
            other => candle_core::bail!("unsupported channel bias dtype {other:?}"),
        };
        let pipe = load_pipeline(x.device(), file!(), SOURCE, name)?;
        let count = l.shape().elem_count();
        dispatch(
            &pipe,
            [(x, l), (bias, bl)],
            &[u32::try_from(count)?, u32::try_from(width)?],
            x.dtype(),
            l.shape().clone(),
            Grid::Linear(count),
        )
    }
}

struct CopyRows {
    name: &'static str,
    shape: Shape,
    rows: usize,
    params: [u32; 4],
}

impl CustomOp1 for CopyRows {
    fn name(&self) -> &'static str {
        self.name
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} requires Metal", self.name)
    }
    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let pipe = simd_pipeline(x.device(), self.name, SIMD_WIDTH)?;
        dispatch(
            &pipe,
            [(x, l)],
            &self.params,
            x.dtype(),
            self.shape.clone(),
            Grid::Threadgroups {
                width: self.rows,
                height: 1,
                threads: SIMD_WIDTH,
            },
        )
    }
}

fn copy_rows(
    x: &Tensor,
    name: &'static str,
    shape: impl Into<Shape>,
    row_width: usize,
    params: [usize; 4],
) -> Result<Tensor> {
    if !supported(x) {
        candle_core::bail!("{name} requires a contiguous F16 or BF16 Metal tensor");
    }
    let shape = shape.into();
    let [a, b, c, d] = params;
    x.apply_op1_no_bwd(&CopyRows {
        name,
        rows: shape.elem_count().checked_div(row_width).unwrap_or(0),
        shape,
        params: [a.try_into()?, b.try_into()?, c.try_into()?, d.try_into()?],
    })
}

pub(crate) fn patchify(x: &Tensor, p: usize) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if p == 0 || !h.is_multiple_of(p) || !w.is_multiple_of(p) {
        candle_core::bail!("invalid SAM patch {p} for {h}×{w}");
    }
    let width = c * p * p;
    copy_rows(
        x,
        "sam_patchify",
        (b, h / p * (w / p), width),
        width,
        [h, w, p, c],
    )
}

pub(crate) fn partition(x: &Tensor, size: usize) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    if size == 0 {
        candle_core::bail!("SAM window size must be positive");
    }
    copy_rows(
        x,
        "sam_window_partition",
        (b * h.div_ceil(size) * w.div_ceil(size), size, size, c),
        c,
        [h, w, size, c],
    )
}

pub(crate) fn unpartition(x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let (n, size, cols, c) = x.dims4()?;
    if h == 0 || w == 0 || size == 0 || size != cols {
        candle_core::bail!("invalid SAM window or output grid");
    }
    let windows = h.div_ceil(size) * w.div_ceil(size);
    if !n.is_multiple_of(windows) {
        candle_core::bail!("incomplete SAM window grid");
    }
    let b = n / windows;
    copy_rows(
        x,
        "sam_window_unpartition",
        (b, h, w, c),
        c,
        [h, w, size, c],
    )
}

struct RelativeBias([u32; 2]);

impl CustomOp3 for RelativeBias {
    fn name(&self) -> &'static str {
        "sam-relative-bias"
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
        candle_core::bail!("SAM relative bias requires Metal")
    }
    fn metal_fwd(
        &self,
        q: &MetalStorage,
        ql: &Layout,
        rh: &MetalStorage,
        hl: &Layout,
        rw: &MetalStorage,
        wl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (nh, seq, _) = ql.shape().dims3()?;
        let [h, w] = self.0.map(|v| v as usize);
        let name = match q.dtype() {
            DType::BF16 => "sam_relative_bias_bf16",
            _ => "sam_relative_bias_f16",
        };
        let pipe = simd_pipeline(q.device(), name, SIMD_WIDTH)?;
        dispatch(
            &pipe,
            [(q, ql), (rh, hl), (rw, wl)],
            &self.0,
            DType::F32,
            (nh, seq, (self.0[0] + self.0[1]) as usize).into(),
            Grid::Threadgroups {
                width: (h + w) * h.div_ceil(8) * w.div_ceil(8),
                height: nh,
                threads: SIMD_WIDTH,
            },
        )
    }
}

struct SamSoftmax([u32; 2]);

impl SamSoftmax {
    fn threads(seq: usize, pipeline_limit: usize) -> usize {
        // The reduction halves its stride at each step.
        let max_threads = 1usize << pipeline_limit.clamp(1, 1024).ilog2();
        (seq / 2).next_power_of_two().min(max_threads)
    }
}

impl CustomOp2 for SamSoftmax {
    fn name(&self) -> &'static str {
        "sam-biased-softmax"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SAM biased softmax requires Metal")
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        l: &Layout,
        b: &MetalStorage,
        bl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (n, seq, _) = l.shape().dims3()?;
        let name = match x.dtype() {
            DType::BF16 => "sam_softmax_bf16",
            _ => "sam_softmax_f16",
        };
        let pipe = simd_pipeline(x.device(), name, 1)?;
        dispatch(
            &pipe,
            [(x, l), (b, bl)],
            &self.0,
            x.dtype(),
            l.shape().clone(),
            Grid::Threadgroups {
                width: n * seq,
                height: 1,
                threads: Self::threads(seq, pipe.max_total_threads_per_threadgroup()),
            },
        )
    }
}

/// All three projections share one layout conversion. Each score tile stays in
/// the model dtype. The dense F32 logits exist only in threadgroup memory.
pub(crate) fn sam_attention(
    qkv: &Tensor,
    rh: &Tensor,
    rw: &Tensor,
    h: usize,
    w: usize,
) -> Result<Tensor> {
    let (batch, seq, parts, heads, d) = qkv.dims5()?;
    if parts != 3
        || d != 64
        || h.checked_mul(w) != Some(seq)
        || seq > 4096
        || !supported(qkv)
        || rh.dims() != [h, h, d]
        || rw.dims() != [w, w, d]
        || [rh, rw].iter().any(|r| {
            r.dtype() != DType::F32 || !r.is_contiguous() || !qkv.device().same_device(r.device())
        })
    {
        candle_core::bail!("unsupported SAM Metal attention layout");
    }
    if batch == 0 || heads == 0 || seq == 0 {
        return Tensor::zeros((batch, h, w, heads * d), qkv.dtype(), qkv.device());
    }
    let grid = [h.try_into()?, w.try_into()?];
    let packed = copy_rows(
        qkv,
        "sam_pack_qkv",
        (3, batch * heads, seq, d),
        d,
        [seq, heads, batch, d],
    )?;
    let (q, k, v) = (packed.get(0)?, packed.get(1)?, packed.get(2)?);
    let bias = q.apply_op3_no_bwd(rh, rw, &RelativeBias(grid))?;
    // Bound both the low-precision score and probability allocations to 32 MiB each.
    let nh = batch * heads;
    let step = (16 * 1024 * 1024 / (seq * seq)).clamp(1, nh);
    let mut parts = Vec::with_capacity(nh.div_ceil(step));
    for start in (0..nh).step_by(step) {
        let n = step.min(nh - start);
        let scores = q
            .narrow(0, start, n)?
            .matmul(&k.narrow(0, start, n)?.t()?)?;
        let weights = scores.apply_op2_no_bwd(&bias.narrow(0, start, n)?, &SamSoftmax(grid))?;
        parts.push(weights.matmul(&v.narrow(0, start, n)?)?);
    }
    let out = Tensor::cat(&parts, 0)?;
    copy_rows(
        &out,
        "sam_merge_heads",
        (batch, h, w, heads * d),
        d,
        [seq, heads, batch, d],
    )
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::runtime::metal::offset_fixture;
    use candle_core::{Device, IndexOp};

    #[test]
    fn softmax_threads_round_down_non_power_of_two_limits() {
        assert_eq!(SamSoftmax::threads(4096, 768), 512);
        assert_eq!(SamSoftmax::threads(196, 768), 128);
        assert_eq!(SamSoftmax::threads(1, 768), 1);
        assert_eq!(SamSoftmax::threads(4096, 24), 16);
        assert_eq!(SamSoftmax::threads(4096, 2048), 1024);
    }

    fn fixture(shape: impl Into<Shape>, dtype: DType, seed: u32) -> Result<Tensor> {
        offset_fixture(shape, dtype, |i| {
            let hash = (i as u32).wrapping_mul(747796405).wrapping_add(seed);
            let hash = (hash ^ (hash >> 15)).wrapping_mul(277803737);
            (hash >> 8) as f32 / (1 << 24) as f32 - 0.5
        })
    }

    fn close(actual: &Tensor, expected: &Tensor, tol: f32) -> Result<()> {
        assert_eq!(actual.dims(), expected.dims());
        let actual = actual.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let max = actual
            .sub(&expected.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max <= tol, "max error {max}, limit {tol}");
        Ok(())
    }

    #[test]
    fn channel_bias_matches_eager_for_offset_and_empty_tensors() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for ty in [DType::BF16, DType::F16] {
            for shape in [[2, 40, 40, 17], [1, 64, 64, 3], [1, 1, 1, 1]] {
                let x = fixture(&shape, ty, 13)?;
                let b = fixture(shape[3], ty, 83)?;
                let gx = x.to_device(&dev)?;
                let gb = b.to_device(&dev)?;
                let got = gx.apply_op2_no_bwd(&gb, &ChannelBias)?;
                let cpu = x
                    .to_dtype(DType::F32)?
                    .broadcast_add(&b.to_dtype(DType::F32)?)?
                    .to_dtype(ty)?;
                close(&got, &cpu, 0.)?;
                close(&got, &gx.broadcast_add(&gb)?.to_device(&Device::Cpu)?, 0.)?;
            }
            let x = Tensor::zeros((2, 0), ty, &dev)?;
            let b = Tensor::zeros(0, ty, &dev)?;
            assert_eq!(x.apply_op2_no_bwd(&b, &ChannelBias)?.dims(), [2, 0]);
        }
        Ok(())
    }

    #[test]
    fn bias_softmax_and_head_merge_accept_offset_views() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for ty in [DType::BF16, DType::F16] {
            let (n, h, w, d) = (2, 3, 5, 64);
            let seq = h * w;
            let x = fixture((n, seq, d), ty, 37)?;
            let rh = fixture((h, h, d), DType::F32, 39)?;
            let rw = fixture((w, w, d), DType::F32, 43)?;
            let actual = x.to_device(&dev)?.apply_op3_no_bwd(
                &rh.to_device(&dev)?,
                &rw.to_device(&dev)?,
                &RelativeBias([3, 5]),
            )?;
            let mut rows = Vec::new();
            for head in 0..n {
                for token in 0..seq {
                    let q = x.i((head, token, ..))?.to_dtype(DType::F32)?.unsqueeze(0)?;
                    let bh = q.matmul(&rh.get(token / w)?.t()?)?;
                    let bw = q.matmul(&rw.get(token % w)?.t()?)?;
                    rows.push(Tensor::cat(&[bh, bw], 1)?);
                }
            }
            close(
                &actual,
                &Tensor::cat(&rows, 0)?.reshape((n, seq, h + w))?,
                2e-6,
            )?;
            let bias = fixture((n, seq, h + w), DType::F32, 69)?;
            let scores = fixture((n, seq, seq), ty, 77)?;
            let actual = scores
                .to_device(&dev)?
                .apply_op2_no_bwd(&bias.to_device(&dev)?, &SamSoftmax([3, 5]))?;
            let bias = bias
                .narrow(2, 0, h)?
                .unsqueeze(3)?
                .broadcast_add(&bias.narrow(2, h, w)?.unsqueeze(2)?)?
                .reshape((n, seq, seq))?;
            let logits = scores.to_dtype(DType::F32)?.affine(0.125, 0.)?.add(&bias)?;
            close(
                &actual,
                &candle_nn::ops::softmax_last_dim(&logits)?.to_dtype(ty)?,
                0.0001,
            )?;
            let merged = copy_rows(
                &x.to_device(&dev)?,
                "sam_merge_heads",
                (1, h, w, n * d),
                d,
                [seq, n, 1, d],
            )?;
            close(&merged, &x.transpose(0, 1)?.reshape((1, h, w, n * d))?, 0.)?;
        }
        Ok(())
    }

    #[test]
    fn sam_probabilities_preserve_eager_metal_rounding() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            for (h, w) in [(1, 1), (3, 5), (14, 14), (40, 40), (64, 64)] {
                let seq = h * w;
                let q = fixture((1, seq, 64), dtype, 11)?.to_device(&dev)?;
                let rh = fixture((h, h, 64), DType::F32, 37)?.to_device(&dev)?;
                let rw = fixture((w, w, 64), DType::F32, 41)?.to_device(&dev)?;
                let grid = [h as u32, w as u32];
                let bias = q.apply_op3_no_bwd(&rh, &rw, &RelativeBias(grid))?;
                let q = q.to_dtype(DType::F32)?.reshape((h, w, 64))?;
                let bh = q.matmul(&rh.t()?)?.reshape((1, seq, h))?;
                let bw = q
                    .transpose(0, 1)?
                    .contiguous()?
                    .matmul(&rw.t()?)?
                    .transpose(0, 1)?
                    .reshape((1, seq, w))?;
                let expected_bias = Tensor::cat(&[&bh, &bw], 2)?;
                let bias_error = bias
                    .sub(&expected_bias)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    bias_error <= if seq < 196 { 2e-6 } else { 0. },
                    "{dtype:?} {h}×{w} relative bias error {bias_error}"
                );
                let scores = Tensor::randn(0f32, 2., (1, seq, seq), &dev)?.to_dtype(dtype)?;
                let expected_bias = bias
                    .narrow(2, 0, h)?
                    .unsqueeze(3)?
                    .broadcast_add(&bias.narrow(2, h, w)?.unsqueeze(2)?)?
                    .reshape((1, seq, seq))?;
                let logits = scores
                    .affine(0.125, 0.)?
                    .to_dtype(DType::F32)?
                    .add(&expected_bias)?;
                let expected = candle_nn::ops::softmax_last_dim(&logits)?.to_dtype(dtype)?;
                let actual = scores.apply_op2_no_bwd(&bias, &SamSoftmax(grid))?;
                // Keep the comparison on-device for the full 4096-token grid.
                let max = actual
                    .to_dtype(DType::F32)?
                    .sub(&expected.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert_eq!(max, 0., "{dtype:?} {h}×{w} probability rounding");
            }
        }
        Ok(())
    }

    #[test]
    fn relative_attention_matches_cpu_rows_on_padded_and_global_grids() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for ty in [DType::BF16, DType::F16] {
            for (h, w, batch, heads) in [
                (1, 1, 1, 1),
                (3, 5, 2, 3),
                (14, 14, 2, 2),
                (40, 40, 1, 1),
                (64, 64, 1, 1),
            ] {
                let seq = h * w;
                let qkv = fixture((batch, seq, 3, heads, 64), ty, 13)?;
                let rh = fixture((h, h, 64), DType::F32, 17)?;
                let rw = fixture((w, w, 64), DType::F32, 29)?;
                let on_gpu = qkv.to_device(&dev)?;
                assert_ne!(on_gpu.layout().start_offset(), 0);
                let got = sam_attention(&on_gpu, &rh.to_device(&dev)?, &rw.to_device(&dev)?, h, w)?
                    .reshape((batch, seq, heads, 64))?;
                // Whole small grids, and first/interior/last rows of the large grids.
                let rows: Vec<usize> = if seq < 256 {
                    (0..seq).collect()
                } else {
                    vec![0, 1, w - 1, w, seq / 2 + 3, seq - 1]
                };
                let ids = Tensor::new(
                    rows.iter()
                        .map(|&i| i as u32)
                        .collect::<Vec<_>>()
                        .as_slice(),
                    &Device::Cpu,
                )?;
                let qkv = qkv.to_dtype(DType::F32)?;
                for b in 0..batch {
                    for head in 0..heads {
                        let slice = |p| qkv.i((b, .., p, head, ..))?.contiguous();
                        let q = slice(0)?.index_select(&ids, 0)?;
                        let k = slice(1)?;
                        let v = slice(2)?;
                        let mut bias = Vec::new();
                        for (i, &token) in rows.iter().enumerate() {
                            let row = q.narrow(0, i, 1)?;
                            let bh = row.matmul(&rh.get(token / w)?.t()?)?.t()?;
                            let bw = row.matmul(&rw.get(token % w)?.t()?)?;
                            bias.push(bh.broadcast_add(&bw)?.flatten_all()?);
                        }
                        let dot = q
                            .matmul(&k.t()?)?
                            .to_dtype(ty)?
                            .to_dtype(DType::F32)?
                            .affine(0.125, 0.)?
                            .to_dtype(ty)?
                            .to_dtype(DType::F32)?;
                        let prob =
                            candle_nn::ops::softmax_last_dim(&dot.add(&Tensor::stack(&bias, 0)?)?)?
                                .to_dtype(ty)?
                                .to_dtype(DType::F32)?;
                        let expected = prob.matmul(&v)?.to_dtype(ty)?;
                        let actual = got
                            .i((b, .., head, ..))?
                            .to_device(&Device::Cpu)?
                            .contiguous()?
                            .index_select(&ids, 0)?;
                        close(
                            &actual,
                            &expected,
                            if ty == DType::BF16 { 0.002 } else { 0.00025 },
                        )?;
                    }
                }
            }
            let empty = Tensor::zeros((0, 1, 3, 2, 64), ty, &dev)?;
            let table = Tensor::zeros((1, 1, 64), DType::F32, &dev)?;
            assert_eq!(
                sam_attention(&empty, &table, &table, 1, 1)?.dims(),
                [0, 1, 1, 128]
            );
            assert!(sam_attention(&empty, &table, &table, 2, 1).is_err());
        }
        Ok(())
    }
}
