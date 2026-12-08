//! Device-resident routing and active-expert projections for DeepSeek-V2.
use super::load_pipeline;
pub(crate) use super::supports_apple7 as supported;
use crate::Quantization;
use candle_core::{
    DType, Device, MetalDevice, MetalStorage, Result, Shape, Storage, Tensor, op::BackpropOp,
};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLSize};

const SOURCE: &str = concat!(include_str!("half.metal"), include_str!("moe.metal"));
const SIMD_WIDTH: usize = 32;

pub(crate) fn supports_quantization(
    device: &Device,
    dtype: DType,
    format: Quantization,
    hidden: usize,
    intermediate: usize,
) -> bool {
    format != Quantization::None
        && supported(device)
        && matches!(dtype, DType::F16 | DType::BF16)
        && hidden.is_multiple_of(32)
        && intermediate.is_multiple_of(32)
}

#[derive(Debug)]
pub(crate) struct MetalQuantizedExperts {
    quants: Tensor,
    metadata: Tensor,
    shape: (usize, usize, usize),
    dtype: DType,
    format: Quantization,
}

impl MetalQuantizedExperts {
    /// Each expert supplies its contiguous row blocks in checkpoint order
    /// (gate then up, or down alone). Pack directly into their final offsets.
    pub(crate) fn from_experts<const PARTS: usize>(
        device: &Device,
        shape @ (experts, rows, cols): (usize, usize, usize),
        dtype: DType,
        format: Quantization,
        mut load: impl FnMut(usize) -> Result<[Tensor; PARTS]>,
    ) -> Result<Self> {
        if experts == 0
            || rows == 0
            || cols == 0
            || PARTS == 0
            || !rows.is_multiple_of(PARTS)
            || !cols.is_multiple_of(32)
            || !matches!(dtype, DType::F16 | DType::BF16)
            || format == Quantization::None
        {
            candle_core::bail!("invalid Metal expert stack {shape:?}, {format}/{dtype:?}")
        }
        let dev = device.as_metal_device()?;
        let pipe = super::quantized::quantize_pipeline(dev, format, dtype)?;
        let simds = (pipe.max_total_threads_per_threadgroup() / SIMD_WIDTH).clamp(1, 8);
        let block_rows = rows / PARTS;
        if experts
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(cols))
            .is_none()
        {
            candle_core::bail!("Metal expert stack too large: {shape:?}")
        }
        let groups = u32::try_from(block_rows * cols)? / 32;
        let alloc = |width: usize, dtype: DType| -> Result<Tensor> {
            let shape = Shape::from((experts, rows, width));
            let n = shape.elem_count();
            // Long-lived weight buffers get their exact size. The scratch pool
            // would round each 140 MiB Q8 gate/up stack to 256 MiB.
            let buffer = dev
                .metal_device()
                .new_buffer(
                    n * dtype.size_in_bytes(),
                    objc2_metal::MTLResourceOptions::StorageModePrivate,
                )
                .map_err(candle_core::metal_backend::MetalError::from)?;
            let storage = MetalStorage::new(std::sync::Arc::new(buffer), dev.clone(), n, dtype);
            Ok(Tensor::from_storage(
                Storage::Metal(storage),
                shape,
                BackpropOp::none(),
                false,
            ))
        };
        let q4 = format == Quantization::Q4;
        let quants = alloc(if q4 { cols / 2 } else { cols }, DType::U8)?;
        let metadata = alloc(if q4 { cols / 16 } else { cols / 32 }, DType::F16)?;
        for expert in 0..experts {
            let bytes = quants.get(expert)?;
            let meta = metadata.get(expert)?;
            for (part, w) in load(expert)?.into_iter().enumerate() {
                if w.dims() != [block_rows, cols] || w.dtype() != dtype {
                    candle_core::bail!("invalid shape or dtype for expert {expert}, part {part}")
                }
                let w = super::quantized::contiguous(&w)?;
                let start = part * block_rows;
                encode(
                    &pipe,
                    &[&w],
                    &[
                        &bytes.narrow(0, start, block_rows)?,
                        &meta.narrow(0, start, block_rows)?,
                    ],
                    &groups,
                    Grid {
                        groups: size((groups as usize).div_ceil(simds), 1, 1),
                        threads: simds * SIMD_WIDTH,
                        scratch: 0,
                    },
                )?;
            }
            if (expert + 1).is_multiple_of(8) || expert + 1 == experts {
                dev.flush_and_wait_current()?;
            }
        }
        Ok(Self {
            quants,
            metadata,
            shape,
            dtype,
            format,
        })
    }

    #[cfg(test)]
    fn from_dense(w: &Tensor, format: Quantization) -> Result<Self> {
        Self::from_experts(w.device(), w.dims3()?, w.dtype(), format, |e| {
            Ok([w.get(e)?])
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ExpertStack<'a> {
    Dense(&'a Tensor),
    Quantized(&'a MetalQuantizedExperts),
}

impl<'a> From<&'a Tensor> for ExpertStack<'a> {
    fn from(w: &'a Tensor) -> Self {
        Self::Dense(w)
    }
}

impl<'a> ExpertStack<'a> {
    fn dims(self) -> Result<(usize, usize, usize)> {
        match self {
            Self::Dense(w) => w.dims3(),
            Self::Quantized(w) => Ok(w.shape),
        }
    }

    fn dtype(self) -> DType {
        match self {
            Self::Dense(w) => w.dtype(),
            Self::Quantized(w) => w.dtype,
        }
    }

    fn buffers(self) -> (&'a Tensor, &'a Tensor) {
        match self {
            Self::Dense(w) => (w, w),
            Self::Quantized(w) => (&w.quants, &w.metadata),
        }
    }

    fn format(self) -> Quantization {
        match self {
            Self::Dense(_) => Quantization::None,
            Self::Quantized(w) => w.format,
        }
    }

    fn kernels(self) -> Result<[&'static str; 3]> {
        macro_rules! names {
            ($s:literal) => {
                [
                    concat!("moe_gate_up_silu_", $s),
                    concat!("moe_down_weighted_sum_", $s),
                    concat!("moe_grouped_mm_", $s),
                ]
            };
        }
        Ok(match (self.format(), self.dtype()) {
            (Quantization::None, DType::F16) => names!("f16"),
            (Quantization::None, DType::BF16) => names!("bf16"),
            (Quantization::Q8, DType::F16) => names!("q8_f16"),
            (Quantization::Q8, DType::BF16) => names!("q8_bf16"),
            (Quantization::Q4, DType::F16) => names!("q4_f16"),
            (Quantization::Q4, DType::BF16) => names!("q4_bf16"),
            _ => candle_core::bail!("Metal MoE projections need F16 or BF16"),
        })
    }
}

fn output(device: &MetalDevice, shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    let shape = shape.into();
    let n = shape.elem_count();
    let storage = MetalStorage::new(
        device.new_buffer(n, dtype, "MoE")?,
        device.clone(),
        n,
        dtype,
    );
    Ok(Tensor::from_storage(
        Storage::Metal(storage),
        shape,
        BackpropOp::none(),
        false,
    ))
}

fn pipeline(dev: &MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    load_pipeline(dev, file!(), SOURCE, name)
}

struct Grid {
    groups: MTLSize,
    threads: usize,
    scratch: usize,
}

fn encode<P>(
    p: &ComputePipeline,
    inputs: &[&Tensor],
    outputs: &[&Tensor],
    params: &P,
    grid: Grid,
) -> Result<()> {
    if p.as_ref().threadExecutionWidth() != SIMD_WIDTH
        || grid.threads > p.max_total_threads_per_threadgroup()
    {
        candle_core::bail!("Metal MoE needs 32-lane SIMD groups and a supported threadgroup size")
    }
    let device = inputs[0].device();
    if inputs
        .iter()
        .chain(outputs)
        .any(|t| !t.is_contiguous() || !device.same_device(t.device()))
    {
        candle_core::bail!("Metal MoE expects contiguous tensors on the same device")
    }
    let guard = device.as_metal_device()?.command_encoder()?;
    let encoder = guard.as_ref();
    encoder.set_compute_pipeline_state(p);
    for (i, t) in inputs.iter().chain(outputs).enumerate() {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Metal(storage) = &*storage else {
            candle_core::bail!("expected Metal MoE storage")
        };
        let offset = layout.start_offset() * t.dtype().size_in_bytes();
        if i < inputs.len() {
            encoder.set_input_buffer(i, Some(storage.buffer()), offset);
        } else {
            encoder.set_output_buffer(i, Some(storage.buffer()), offset);
        }
    }
    encoder.set_bytes(inputs.len() + outputs.len(), params);
    if grid.scratch != 0 {
        encoder.set_threadgroup_memory_length(0, grid.scratch);
    }
    encoder.dispatch_thread_groups(grid.groups, size(grid.threads, 1, 1));
    Ok(())
}

fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}

pub(crate) fn topk_softmax(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    let (tokens, experts) = logits.dims2()?;
    if logits.dtype() != DType::F32
        || !(1..=256).contains(&experts)
        || !(1..=experts.min(16)).contains(&k)
    {
        candle_core::bail!(
            "invalid Metal MoE router: {:?}, experts={experts}, k={k}",
            logits.dtype()
        )
    }
    let dev = logits.device().as_metal_device()?;
    let ids = output(dev, (tokens, k), DType::U32)?;
    let weights = output(dev, (tokens, k), DType::F32)?;
    if tokens != 0 {
        u32::try_from(tokens)?;
        let p = pipeline(dev, "moe_topk_softmax_f32")?;
        encode(
            &p,
            &[logits],
            &[&ids, &weights],
            &[experts as u32, k as u32],
            Grid {
                groups: size(tokens, 1, 1),
                threads: SIMD_WIDTH,
                scratch: 0,
            },
        )?;
    }
    Ok((ids, weights))
}

pub(crate) fn gate_up_silu<'a>(
    x: &Tensor,
    w: impl Into<ExpertStack<'a>>,
    ids: &Tensor,
) -> Result<Tensor> {
    projection(x, w.into(), ids, None)
}

pub(crate) fn down_weighted_sum<'a>(
    x: &Tensor,
    w: impl Into<ExpertStack<'a>>,
    ids: &Tensor,
    weights: &Tensor,
) -> Result<Tensor> {
    projection(x, w.into(), ids, Some(weights))
}

#[repr(C)]
struct Projection {
    hidden: u32,
    intermediate: u32,
    k: u32,
    experts: u32,
    cached: u32,
    vectorized: u32,
    base: u64,
}

fn projection(
    x: &Tensor,
    w: ExpertStack<'_>,
    ids: &Tensor,
    weights: Option<&Tensor>,
) -> Result<Tensor> {
    let (tokens, k) = ids.dims2()?;
    let (experts, rows, cols) = w.dims()?;
    if w.dtype() != x.dtype()
        || ids.dtype() != DType::U32
        || !(1..=experts).contains(&k)
        || rows == 0
        || cols == 0
    {
        candle_core::bail!("invalid Metal MoE expert weights or indices")
    }
    let name = w.kernels()?[usize::from(weights.is_some())];
    let rows_per_simd = if matches!(w, ExpertStack::Dense(_)) {
        1
    } else {
        4
    };
    let (data, metadata) = w.buffers();
    let (hidden, intermediate, batches, out_rows, shape, cache_bytes) =
        if let Some(weights) = weights {
            if x.dims() != [tokens, k, cols]
                || weights.dims() != ids.dims()
                || weights.dtype() != DType::F32
            {
                candle_core::bail!("Metal MoE down projection shape or weight dtype mismatch")
            }
            // Two slots' IDs and weights fill one 16-byte block before the activations.
            let slot_bytes = k.div_ceil(2).saturating_mul(16);
            let act_bytes = k.saturating_mul(cols).saturating_mul(2);
            (
                rows,
                cols,
                tokens,
                rows,
                Shape::from((tokens, rows)),
                slot_bytes.saturating_add(act_bytes),
            )
        } else {
            if !rows.is_multiple_of(2) || x.dims() != [tokens, cols] {
                candle_core::bail!("Metal MoE gate/up projection shape mismatch")
            }
            (
                cols,
                rows / 2,
                tokens * k,
                rows / 2,
                Shape::from((tokens, k, rows / 2)),
                cols.saturating_mul(2),
            )
        };
    let dev = x.device().as_metal_device()?;
    let out = output(dev, shape, x.dtype())?;
    if tokens == 0 {
        return Ok(out);
    }
    let p = pipeline(dev, name)?;
    let simds = (p.max_total_threads_per_threadgroup() / SIMD_WIDTH).clamp(1, 4);
    let budget = dev
        .metal_device()
        .as_ref()
        .maxThreadgroupMemoryLength()
        .min(32768);
    let scratch = cache_bytes
        .checked_next_multiple_of(16)
        .filter(|&bytes| bytes <= budget);
    let aligned = cols.is_multiple_of(8)
        && [x, data]
            .iter()
            .all(|t| t.layout().start_offset().is_multiple_of(8));
    let mut params = Projection {
        hidden: hidden.try_into()?,
        intermediate: intermediate.try_into()?,
        k: k.try_into()?,
        experts: experts.try_into()?,
        cached: scratch.is_some().into(),
        vectorized: aligned.into(),
        base: 0,
    };
    let down_inputs;
    let inputs: &[&Tensor] = if let Some(weights) = weights {
        down_inputs = [x, data, metadata, ids, weights];
        &down_inputs
    } else {
        &[x, data, metadata, ids]
    };
    for base in (0..batches).step_by(65535) {
        params.base = base as u64;
        encode(
            &p,
            inputs,
            &[&out],
            &params,
            Grid {
                groups: size(
                    out_rows.div_ceil(simds * rows_per_simd),
                    (batches - base).min(65535),
                    1,
                ),
                threads: simds * SIMD_WIDTH,
                // The kernel always declares a dynamic threadgroup argument.
                scratch: scratch.unwrap_or(16),
            },
        )?;
    }
    Ok(out)
}

/// Group both matrix products by expert while keeping the permutation on Metal.
/// Tiles cover complete blocks of 32 input and output channels.
pub(crate) fn grouped<'a>(
    x: &Tensor,
    gu: impl Into<ExpertStack<'a>>,
    down: impl Into<ExpertStack<'a>>,
    ids: &Tensor,
    weights: &Tensor,
) -> Result<Tensor> {
    let (gu, down) = (gu.into(), down.into());
    let dev = x.device().as_metal_device()?;
    let (tokens, k) = ids.dims2()?;
    let (experts, hidden, intermediate) = down.dims()?;
    if hidden == 0
        || intermediate == 0
        || !hidden.is_multiple_of(32)
        || !intermediate.is_multiple_of(32)
        || !(1..=experts).contains(&k)
        || x.dims() != [tokens, hidden]
        || gu.dims()? != (experts, 2 * intermediate, hidden)
        || gu.format() != down.format()
        || ids.dtype() != DType::U32
        || weights.dims() != ids.dims()
        || weights.dtype() != DType::F32
        || gu.dtype() != x.dtype()
        || down.dtype() != x.dtype()
    {
        candle_core::bail!("invalid Metal grouped MoE shapes or dtypes")
    }
    let mm = gu.kernels()?[2];
    let combine = match x.dtype() {
        DType::BF16 => "moe_combine_bf16",
        DType::F16 => "moe_combine_f16",
        _ => candle_core::bail!("Metal grouped MoE needs F16 or BF16"),
    };
    if tokens == 0 {
        return output(dev, (0, hidden), x.dtype());
    }
    let Some(pairs) = tokens.checked_mul(k) else {
        candle_core::bail!("Metal grouped MoE slot count overflows: tokens={tokens}, k={k}")
    };
    u32::try_from(tokens)?;
    let pair_count = u32::try_from(pairs)?;
    let expert_count = u32::try_from(experts)?;
    const TILE_ROWS: usize = 16;
    // The sum of the individual rounded-up tile counts has this upper bound.
    let blocks = pairs.div_ceil(TILE_ROWS) + (experts - 1);
    u32::try_from(blocks)?;

    let project_slots = || {
        let act = gate_up_silu(x, gu, ids)?;
        down_weighted_sum(&act, down, ids, weights)
    };
    // Candle's matrix tile loaders read aligned vectors. A narrowed weight
    // stack or a two-byte input offset takes the scalar-capable projection.
    if (matches!(gu, ExpertStack::Dense(_)) && !x.layout().start_offset().is_multiple_of(8))
        || [gu, down].iter().any(
            |w| matches!(w, ExpertStack::Dense(t) if !t.layout().start_offset().is_multiple_of(8)),
        )
    {
        return project_slots();
    }
    static GEMM_SOURCE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let source = GEMM_SOURCE.get_or_init(|| {
        [
            candle_metal_kernels::source::MLX_GEMM,
            include_str!("unpack.metal"),
            include_str!("moe_gemm.metal"),
        ]
        .join("\n")
    });
    let mm = match load_pipeline(dev, "DeepSeek grouped GEMM", source, mm) {
        Ok(p) => p,
        // Preserve the dense fallback. Older toolchains can also omit BF16 MMA.
        Err(_) if matches!(gu, ExpertStack::Dense(_)) || x.dtype() == DType::BF16 => {
            return project_slots();
        }
        Err(err) => return Err(err),
    };

    let lists = output(dev, (experts, pairs + 1), DType::U32)?;
    encode(
        &pipeline(dev, "moe_expert_slots")?,
        &[ids],
        &[&lists],
        &[pair_count, expert_count],
        Grid {
            groups: size(experts, 1, 1),
            threads: SIMD_WIDTH,
            scratch: 0,
        },
    )?;
    let gather = output(dev, pairs, DType::U32)?;
    let inverse = output(dev, pairs, DType::U32)?;
    let tiles = output(dev, 1 + 3 * blocks, DType::U32)?;
    encode(
        &pipeline(dev, "moe_pack_slots")?,
        &[&lists],
        &[&gather, &inverse, &tiles],
        &[pair_count, expert_count, k.try_into()?, TILE_ROWS as u32],
        Grid {
            groups: size(experts, 1, 1),
            threads: SIMD_WIDTH,
            scratch: 0,
        },
    )?;
    let matmul = |lhs: &Tensor, rhs: ExpertStack<'_>| -> Result<Tensor> {
        let (_, rows, cols) = rhs.dims()?;
        let (data, metadata) = rhs.buffers();
        let dest = output(dev, (pairs, rows), x.dtype())?;
        encode(
            &mm,
            &[lhs, data, metadata, &tiles],
            &[&dest],
            &[u32::try_from(rows)?, cols.try_into()?],
            Grid {
                groups: size(rows.div_ceil(32), blocks, 1),
                threads: 2 * SIMD_WIDTH,
                scratch: 0,
            },
        )?;
        Ok(dest)
    };
    let packed = x.index_select(&gather, 0)?;
    let gate_up = matmul(&packed, gu)?;
    let gate = gate_up.narrow(1, 0, intermediate)?;
    let up = gate_up.narrow(1, intermediate, intermediate)?;
    let act = crate::runtime::layers::silu_mul(&gate, &up)?;
    let rows = matmul(&act, down)?;
    let out = output(dev, (tokens, hidden), x.dtype())?;
    let combine = pipeline(dev, combine)?;
    encode(
        &combine,
        &[&rows, weights, ids, &inverse],
        &[&out],
        &[u32::try_from(k)?, hidden.try_into()?, expert_count],
        Grid {
            groups: size(tokens, 1, 1),
            threads: combine.max_total_threads_per_threadgroup().clamp(1, 256),
            scratch: 0,
        },
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, WithDType};

    /// M1 Pro direct active-expert GEMV versus grouped GEMM at FastMTP widths.
    #[test]
    #[ignore = "hardware crossover benchmark; run in release mode on an idle GPU"]
    fn jina_moe_crossover() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let (hidden, intermediate, experts, top_k) = (1280, 896, 64, 6);
        for dtype in [DType::BF16, DType::F16] {
            let weights = |shape| Tensor::randn(0f32, 0.02, shape, &dev)?.to_dtype(dtype);
            let gu = weights((experts, 2 * intermediate, hidden))?;
            let down = weights((experts, hidden, intermediate))?;
            for tokens in [2, 3, 4, 6, 8, 12, 16] {
                let x = Tensor::randn(0f32, 1., (tokens, hidden), &dev)?.to_dtype(dtype)?;
                let routing = Tensor::randn(0f32, 1., (tokens, experts), &dev)?;
                let (ids, probabilities) = topk_softmax(&routing, top_k)?;
                dev.synchronize()?;
                let mut samples = [Vec::new(), Vec::new()];
                for round in 0..15 {
                    for order in 0..2 {
                        let variant = (round + order) % 2;
                        let start = std::time::Instant::now();
                        let result = if variant == 0 {
                            let act = gate_up_silu(&x, &gu, &ids)?;
                            down_weighted_sum(&act, &down, &ids, &probabilities)?
                        } else {
                            grouped(&x, &gu, &down, &ids, &probabilities)?
                        };
                        dev.synchronize()?;
                        if round >= 2 {
                            samples[variant].push(start.elapsed());
                        }
                        std::hint::black_box(result);
                    }
                }
                let [direct, grouped] = samples.map(|mut times| {
                    times.sort_unstable();
                    times[times.len() / 2].as_secs_f64() * 1e3
                });
                println!("{dtype:?} tokens={tokens} direct_ms={direct:.4} grouped_ms={grouped:.4}");
            }
        }
        Ok(())
    }

    fn view<T: WithDType>(
        mut data: Vec<T>,
        shape: impl Into<Shape>,
        offset: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let n = shape.elem_count();
        data.splice(..0, std::iter::repeat_n(T::from_f64(91.), offset));
        Tensor::from_vec(data, n + offset, dev)?
            .narrow(0, offset, n)?
            .reshape(shape)
    }

    #[test]
    fn metal_router_softmax_keeps_slot_order_and_unnormalized_probabilities() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for (tokens, experts, k) in [(1, 64, 6), (4, 137, 16), (8, 256, 1), (128, 64, 6)]
            .into_iter()
            .chain((1..=16).map(|k| (3, 33, k)))
        {
            let logits: Vec<_> = (0..tokens * experts)
                .map(|i| ((i % experts + i / experts) % 17) as f32 - 40.)
                .collect();
            let x = view(logits.clone(), (tokens, experts), 1, &dev)?;
            let (ids, weights) = topk_softmax(&x, k)?;
            for ((row, ids), weights) in logits
                .chunks_exact(experts)
                .zip(ids.to_vec2::<u32>()?)
                .zip(weights.to_vec2::<f32>()?)
            {
                let mut order: Vec<_> = (0..experts).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                let peak = row[order[0]];
                let sum: f64 = row.iter().map(|&v| f64::from(v - peak).exp()).sum();
                for slot in 0..k {
                    assert_eq!(ids[slot] as usize, order[slot]);
                    let prob = f64::from(row[order[slot]] - peak).exp() / sum;
                    assert!((f64::from(weights[slot]) - prob).abs() < 2e-6);
                }
            }
        }
        Ok(())
    }

    // At checkpoint dimensions use eight nonzeros spread across each weight
    // row. This exercises all 64 expert offsets without a second FP32 stack.
    struct Matrix {
        rows: usize,
        cols: usize,
        seed: usize,
        step: usize,
    }

    impl Matrix {
        fn entries(&self, expert: usize, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
            let start = (self.seed + expert + row) % self.step;
            (start..self.cols).step_by(self.step).map(move |col| {
                let value = ((col * 37 + row * 19 + expert * 13 + self.seed) % 61) as f64 - 30.;
                (col, value / 128.)
            })
        }

        fn tensor<T: WithDType>(
            &self,
            experts: usize,
            offset: usize,
            dev: &Device,
        ) -> Result<Tensor> {
            let n = experts * self.rows * self.cols;
            let mut values = vec![T::from_f64(0.); n + offset];
            for expert in 0..experts {
                for row in 0..self.rows {
                    let start = offset + (expert * self.rows + row) * self.cols;
                    for (col, val) in self.entries(expert, row) {
                        values[start + col] = T::from_f64(val);
                    }
                }
            }
            Tensor::from_vec(values, n + offset, dev)?
                .narrow(0, offset, n)?
                .reshape((experts, self.rows, self.cols))
        }

        fn dot(&self, x: &[f32], expert: usize, row: usize) -> f32 {
            self.entries(expert, row)
                .map(|(col, val)| f64::from(x[col]) * val)
                .sum::<f64>() as f32
        }
    }

    fn projections<T: WithDType>(dev: &Device) -> Result<()> {
        let round = |v: f32| T::from_f64(f64::from(v)).to_f64() as f32;
        for (tokens, h, i, e, k, offset) in [
            (1, 32, 24, 4, 3, 0),
            (4, 64, 16, 4, 3, 1),
            (1, 17, 13, 4, 3, 1),
            (4, 11, 7, 4, 3, 0),
            (1, 9, 8201, 4, 3, 0),
            (1, 16385, 3, 4, 3, 1),
            (1, 1280, 896, 64, 6, 0),
            (2, 1280, 896, 64, 6, 1),
        ] {
            let step = |n: usize| if e == 64 { n.div_ceil(8) } else { 1 };
            let gate = Matrix {
                rows: 2 * i,
                cols: h,
                seed: 3,
                step: step(h),
            };
            let down = Matrix {
                rows: h,
                cols: i,
                seed: 9,
                step: step(i),
            };
            let g = gate.tensor::<T>(e, offset, dev)?;
            let d = down.tensor::<T>(e, offset, dev)?;
            let input: Vec<_> = (0..tokens * h)
                .map(|j| ((j * 17 % 41) as f32 - 20.) / 64.)
                .collect();
            let x = view(
                input.iter().map(|&v| T::from_f64(f64::from(v))).collect(),
                (tokens, h),
                offset,
                dev,
            )?;
            let ids: Vec<_> = (0..tokens * k)
                .map(|n| ((e - 1 + n * 13) % e) as u32)
                .collect();
            let weights: Vec<_> = (0..tokens * k).map(|n| (n % 4 + 1) as f32 / 13.).collect();
            let routes = view(ids.clone(), (tokens, k), 1, dev)?;
            let probs = view(weights.clone(), (tokens, k), 1, dev)?;
            let acts = gate_up_silu(&x, &g, &routes)?;
            let actual = acts.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            // Also give the down kernel an offset activation independent of its weights.
            let acts = view(
                actual
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|&v| T::from_f64(f64::from(v)))
                    .collect(),
                (tokens, k, i),
                offset,
                dev,
            )?;
            let out = down_weighted_sum(&acts, &d, &routes, &probs)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            let check = |got: f32, want: f32| {
                let rel = if T::DTYPE == DType::BF16 {
                    0.008
                } else {
                    0.001
                };
                assert!(
                    (got - want).abs() <= 2e-5 + rel * want.abs(),
                    "{:?} {tokens}x{h}x{i}: {got} vs {want}",
                    T::DTYPE
                );
            };
            for t in 0..tokens {
                let mut total = vec![0f32; h];
                for slot in 0..k {
                    let expert = ids[t * k + slot] as usize;
                    let input = &input[t * h..(t + 1) * h];
                    for (row, &a) in actual[t][slot].iter().enumerate() {
                        let g = gate.dot(input, expert, row);
                        let up = gate.dot(input, expert, i + row);
                        check(a, round((g / (1. + (-g).exp())) * up));
                    }
                    for (row, sum) in total.iter_mut().enumerate() {
                        *sum = weights[t * k + slot]
                            .mul_add(down.dot(&actual[t][slot], expert, row), *sum);
                    }
                }
                for (&got, want) in out[t].iter().zip(total) {
                    check(got, round(want));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn metal_active_expert_projections_match_float_reference() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        projections::<half::f16>(&dev)?;
        projections::<half::bf16>(&dev)
    }

    // Independent unpacker for the dense reference, including signed Q8,
    // little-endian Q4 nibbles and the per-group FP16 scale/min layout.
    fn unpack(w: &MetalQuantizedExperts) -> Result<Tensor> {
        let q = w.quants.flatten_all()?.to_vec1::<u8>()?;
        let m = w.metadata.flatten_all()?.to_vec1::<half::f16>()?;
        let (experts, rows, cols) = w.shape;
        let values = (0..experts * rows * cols)
            .map(|i| {
                let g = i / 32;
                if w.format == Quantization::Q8 {
                    (q[i] as i8) as f32 * m[g].to_f32()
                } else {
                    let nibble = (q[i / 2] >> (4 * (i % 2))) & 15;
                    f32::from(nibble) * m[2 * g].to_f32() + m[2 * g + 1].to_f32()
                }
            })
            .collect();
        Tensor::from_vec(values, w.shape, w.quants.device())?.to_dtype(w.dtype)
    }

    #[test]
    fn quantized_experts_match_dense_and_verify_matches_single_rows() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let (e, h, i, k) = (5, 96, 64, 3);
        let floats = |t: &Tensor| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
        for dtype in [DType::F16, DType::BF16] {
            let fixture = |shape, seed: usize| {
                super::super::offset_fixture(shape, dtype, |j| {
                    (((j * 17 + j / 23 + seed) % 97) as f32 - 42.) / 256.
                })?
                .to_device(&dev)
            };
            let g = fixture((e, 2 * i, h), 7)?;
            let d = fixture((e, h, i), 31)?;
            let x = fixture((1, 37, h), 19)?.squeeze(0)?;
            let ids = view(
                (0..37 * k)
                    .map(|j| [4, 1, u32::MAX, 2, 4, 0, 5][j % 7])
                    .collect(),
                (37, k),
                1,
                &dev,
            )?;
            let p = view(
                (0..37 * k).map(|j| (1 + j % 5) as f32 / 11.).collect(),
                (37, k),
                1,
                &dev,
            )?;
            for format in [Quantization::Q8, Quantization::Q4] {
                let gu = MetalQuantizedExperts::from_experts(
                    &dev,
                    g.dims3()?,
                    dtype,
                    format,
                    |expert| {
                        let both = g.get(expert)?;
                        Ok([both.narrow(0, 0, i)?, both.narrow(0, i, i)?])
                    },
                )?;
                let down = MetalQuantizedExperts::from_dense(&d, format)?;
                let (dg, dd) = (unpack(&gu)?, unpack(&down)?);
                // The fixture spans 96/256. Allow half a quantization step
                // plus one BF16 rounding step, including at expert boundaries.
                let bound = if format == Quantization::Q8 {
                    0.002
                } else {
                    0.014
                };
                for (packed, source) in [(&dg, &g), (&dd, &d)] {
                    assert!(
                        floats(packed)?
                            .into_iter()
                            .zip(floats(source)?)
                            .all(|(a, b)| (a - b).abs() < bound)
                    );
                }
                let (gu, down) = (ExpertStack::Quantized(&gu), ExpertStack::Quantized(&down));
                let atol = if dtype == DType::BF16 { 0.003 } else { 0.0004 };
                let close = |a: &Tensor, b: &Tensor| -> Result<()> {
                    assert_eq!(a.shape(), b.shape());
                    for (a, b) in floats(a)?.into_iter().zip(floats(b)?) {
                        assert!((a - b).abs() <= atol, "{dtype:?}/{format}: {a} vs {b}");
                    }
                    Ok(())
                };
                for n in [1, 4, 37] {
                    let (x, ids, p) =
                        (x.narrow(0, 0, n)?, ids.narrow(0, 0, n)?, p.narrow(0, 0, n)?);
                    let a = gate_up_silu(&x, gu, &ids)?;
                    let y = down_weighted_sum(&a, down, &ids, &p)?;
                    close(&a, &gate_up_silu(&x, &dg, &ids)?)?;
                    close(&y, &down_weighted_sum(&a, &dd, &ids, &p)?)?;
                    if n == 37 {
                        close(
                            &grouped(&x, gu, down, &ids, &p)?,
                            &grouped(&x, &dg, &dd, &ids, &p)?,
                        )?;
                    }
                    if n == 4 {
                        for t in 0..n {
                            let ids = ids.narrow(0, t, 1)?;
                            let ar = gate_up_silu(&x.narrow(0, t, 1)?, gu, &ids)?;
                            let out = down_weighted_sum(&ar, down, &ids, &p.narrow(0, t, 1)?)?;
                            for (single, batch) in [(&ar, &a), (&out, &y)] {
                                assert!(
                                    floats(single)?
                                        .into_iter()
                                        .zip(floats(&batch.get(t)?)?)
                                        .all(|(a, b)| a.to_bits() == b.to_bits())
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn metal_moe_accepts_out_of_range_expert_ids_and_empty_tokens() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let x = Tensor::ones((1, 8), DType::F16, &dev)?;
        let g = Tensor::ones((2, 4, 8), DType::F16, &dev)?;
        let d = Tensor::ones((2, 8, 2), DType::F16, &dev)?;
        let ids = Tensor::new(&[[u32::MAX, 0]], &dev)?;
        let weights = Tensor::new(&[[100f32, 0.5]], &dev)?;
        let act = gate_up_silu(&x, &g, &ids)?;
        let rows = act.to_dtype(DType::F32)?.to_vec3::<f32>()?;
        assert_eq!(rows[0][0], [0., 0.]);
        let got = down_weighted_sum(&act, &d, &ids, &weights)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        assert_eq!(got[0], vec![rows[0][1][0]; 8]);
        let logits = Tensor::zeros((0, 2), DType::F32, &dev)?;
        let (ids, weights) = topk_softmax(&logits, 2)?;
        let act = gate_up_silu(&x.narrow(0, 0, 0)?, &g, &ids)?;
        assert_eq!(act.dims(), &[0, 2, 2]);
        assert_eq!(down_weighted_sum(&act, &d, &ids, &weights)?.dims(), &[0, 8]);
        assert!(topk_softmax(&logits, 0).is_err());
        assert!(topk_softmax(&logits, 3).is_err());
        assert!(topk_softmax(&x, 1).is_err());
        assert!(topk_softmax(&Tensor::zeros((1, 257), DType::F32, &dev)?, 1).is_err());
        assert!(gate_up_silu(&x, &d, &ids).is_err());
        let strided = Tensor::zeros((4, 7), DType::F32, &dev)?.t()?;
        assert!(topk_softmax(&strided, 1).is_err());
        // Each routed slot gets an initialized packed row, even for invalid IDs.
        for dtype in [DType::F16, DType::BF16] {
            let x = Tensor::ones((3, 32), dtype, &dev)?;
            let gu = Tensor::ones((2, 64, 32), dtype, &dev)?;
            let down = Tensor::ones((2, 32, 32), dtype, &dev)?;
            let ids = Tensor::new(&[[u32::MAX, 1], [1, 2], [3, 4]], &dev)?;
            let weights = Tensor::ones((3, 2), DType::F32, &dev)?;
            let out = grouped(&x, &gu, &down, &ids, &weights)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            assert_eq!(out, [vec![32768.; 32], vec![32768.; 32], vec![0.; 32]]);
        }
        Ok(())
    }

    #[test]
    fn metal_moe_handles_dispatches_across_65535() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let n = 65537;
        let logits = Tensor::ones((n, 1), DType::F32, &dev)?;
        let (ids, p) = topk_softmax(&logits, 1)?;
        let x = Tensor::from_vec(
            (0..n)
                .map(|j| half::f16::from_f32((j % 5) as f32))
                .collect(),
            (n, 1),
            &dev,
        )?;
        let g = Tensor::ones((1, 2, 1), DType::F16, &dev)?;
        let d = Tensor::ones((1, 1, 1), DType::F16, &dev)?;
        let act = gate_up_silu(&x, &g, &ids)?;
        let all = down_weighted_sum(&act, &d, &ids, &p)?;
        for pos in [0, 65534, 65535, 65536] {
            let v = (pos % 5) as f32;
            let want = half::f16::from_f32(v * v / (1. + (-v).exp()));
            assert_eq!(all.get(pos)?.to_vec1::<half::f16>()?, [want]);
        }
        Ok(())
    }
}
