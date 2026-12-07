//! Group-32 decoder weights. Quantized bytes and half-precision metadata live in separate Metal buffers.
use super::{Grid, dispatch, load_pipeline};
use crate::Quantization;
use crate::runtime::layers::{add_channel_bias, projection_shape};
use candle_core::backend::BackendStorage;
use candle_core::{
    DType, MetalDevice, MetalStorage, Result, Shape, Storage, Tensor, op::BackpropOp,
};
use candle_metal_kernels::metal::ComputePipeline;
use candle_nn::{Linear, Module};
use objc2_metal::{MTLComputePipelineState, MTLSize};

const SOURCE: &str = concat!(include_str!("half.metal"), include_str!("quantized.metal"));
const GROUP: usize = 32;
const GEMV_MAX_ROWS: usize = 8;
const OUTPUT_ROWS: usize = 4;
const SIMD_GROUPS: usize = 4;

#[derive(Debug, Clone)]
pub(crate) struct MetalQuantizedLinear {
    quants: Tensor,
    metadata: Tensor,
    bias: Option<Tensor>,
    k: usize,
    n: usize,
    format: Quantization,
}

#[derive(Clone, Copy)]
enum Op {
    Quantize,
    Gemv,
    WideGemv,
    BatchedGemv,
    Dequantize,
}

fn pipeline(
    device: &MetalDevice,
    format: Quantization,
    dtype: DType,
    op: Op,
) -> Result<ComputePipeline> {
    macro_rules! names {
        ($q:literal, $t:literal) => {
            [
                concat!("quantize_", $q, "_", $t),
                concat!($q, "_gemv_", $t),
                concat!($q, "_wide_gemv_", $t),
                concat!($q, "_batch_gemv_", $t),
                concat!("dequantize_", $q, "_", $t),
            ]
        };
    }
    let names = match (format, dtype) {
        (Quantization::Q4, DType::BF16) => names!("q4", "bf16"),
        (Quantization::Q4, DType::F16) => names!("q4", "f16"),
        (Quantization::Q4, DType::F32) => names!("q4", "f32"),
        (Quantization::Q8, DType::BF16) => names!("q8", "bf16"),
        (Quantization::Q8, DType::F16) => names!("q8", "f16"),
        (Quantization::Q8, DType::F32) => names!("q8", "f32"),
        _ => candle_core::bail!("unsupported Metal linear format {format} / {dtype:?}"),
    };
    load_pipeline(device, file!(), SOURCE, names[op as usize])
}

fn metal(storage: &Storage) -> Result<&MetalStorage> {
    match storage {
        Storage::Metal(m) => Ok(m),
        _ => candle_core::bail!("expected Metal linear storage"),
    }
}
fn tensor(storage: MetalStorage, shape: Shape) -> Tensor {
    Tensor::from_storage(Storage::Metal(storage), shape, BackpropOp::none(), false)
}

fn contiguous(x: &Tensor) -> Result<Tensor> {
    if x.is_contiguous() {
        return Ok(x.clone());
    }
    // Candle's generic strided copy can require four-byte alignment. A view
    // starting one half into storage is still a valid input to a scalar copy.
    if x.rank() > 4 || x.layout().start_offset().is_multiple_of(2) || x.dtype() == DType::F32 {
        return x.contiguous();
    }
    let mut params = [0u32; 10];
    params[0] = x.elem_count().try_into()?;
    params[1] = x.rank().try_into()?;
    for (i, (&dim, &stride)) in x.dims().iter().zip(x.stride()).enumerate() {
        params[2 + i] = dim.try_into()?;
        params[6 + i] = stride.try_into()?;
    }
    let (s, l) = x.storage_and_layout();
    let s = metal(&s)?;
    let pipe = load_pipeline(s.device(), file!(), SOURCE, "copy_input_u16")?;
    let (out, shape) = dispatch(
        &pipe,
        [(s, l)],
        &params,
        x.dtype(),
        x.shape().clone(),
        Grid::Linear(x.elem_count()),
    )?;
    Ok(tensor(out, shape))
}

impl MetalQuantizedLinear {
    pub(crate) fn new(linear: Linear, format: Quantization) -> Result<Self> {
        let weight = contiguous(linear.weight())?;
        let (n, k) = weight.dims2()?;
        let groups = u32::try_from(weight.elem_count())? / GROUP as u32;
        let device = weight.device().as_metal_device()?.clone();
        let q4 = format == Quantization::Q4;
        let (qtype, qshape, mshape) = if q4 {
            (
                DType::U32,
                Shape::from((n, k / 8)),
                Shape::from((n, k / GROUP, 2)),
            )
        } else {
            (DType::U8, Shape::from((n, k)), Shape::from((n, k / GROUP)))
        };
        let alloc = |shape: &Shape, dtype| -> Result<MetalStorage> {
            Ok(MetalStorage::new(
                device.new_buffer(shape.elem_count(), dtype, "quantized linear weight")?,
                device.clone(),
                shape.elem_count(),
                dtype,
            ))
        };
        let q = alloc(&qshape, qtype)?;
        let m = alloc(&mshape, DType::F16)?;
        if groups > 0 {
            let pipe = pipeline(&device, format, weight.dtype(), Op::Quantize)?;
            if pipe.as_ref().threadExecutionWidth() != GROUP {
                candle_core::bail!("weight quantization requires 32-lane SIMD groups")
            }
            let (src, layout) = weight.storage_and_layout();
            let src = metal(&src)?;
            let guard = device.command_encoder()?;
            let enc = guard.as_ref();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_input_buffer(
                0,
                Some(src.buffer()),
                layout.start_offset() * weight.dtype().size_in_bytes(),
            );
            enc.set_output_buffer(1, Some(q.buffer()), 0);
            enc.set_output_buffer(2, Some(m.buffer()), 0);
            enc.set_bytes(3, &groups);
            let simds = (pipe.max_total_threads_per_threadgroup() / GROUP).clamp(1, 8);
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(
                size((groups as usize).div_ceil(simds)),
                size(simds * GROUP),
            );
        }
        let layer = Self {
            quants: tensor(q, qshape),
            metadata: tensor(m, mshape),
            bias: linear.bias().map(contiguous).transpose()?,
            k,
            n,
            format,
        };
        // A checkpoint upload and a packed QKV/gate temporary can otherwise
        // remain resident until the first token readback. Bound load-time
        // memory to the current projection, including its GPU source buffers.
        drop(weight);
        drop(linear);
        device.flush_and_wait_current()?;
        Ok(layer)
    }

    fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        let pipe = pipeline(
            self.quants.device().as_metal_device()?,
            self.format,
            dtype,
            Op::Dequantize,
        )?;
        let (q, ql) = self.quants.storage_and_layout();
        let (m, ml) = self.metadata.storage_and_layout();
        let words = u32::try_from(self.n * self.k / 8)?;
        let (out, shape) = dispatch(
            &pipe,
            [(metal(&q)?, ql), (metal(&m)?, ml)],
            &words,
            dtype,
            Shape::from((self.n, self.k)),
            Grid::Linear(words as usize),
        )?;
        Ok(tensor(out, shape))
    }

    fn gemv(&self, x: &Tensor, shape: Shape, rows: usize, bias: Option<&Tensor>) -> Result<Tensor> {
        // Longer reductions amortize each metadata load. Q4 also benefits
        // when a large output matrix streams from unified memory.
        let wide = match self.format {
            Quantization::Q8 => self.k >= 4096,
            Quantization::Q4 => self.k >= 2048 || self.n >= 16384,
            Quantization::None => unreachable!(),
        };
        let op = if rows > 1 {
            Op::BatchedGemv
        } else if wide {
            Op::WideGemv
        } else {
            Op::Gemv
        };
        let pipe = pipeline(x.device().as_metal_device()?, self.format, x.dtype(), op)?;
        let simds = SIMD_GROUPS.min(pipe.max_total_threads_per_threadgroup() / GROUP);
        if simds == 0 || pipe.as_ref().threadExecutionWidth() != GROUP {
            candle_core::bail!("quantized GEMV requires 32-lane SIMD groups")
        }
        let params = [
            u32::try_from(self.k)?,
            u32::try_from(self.n)?,
            u32::from(bias.is_some()),
            u32::try_from(rows)?,
        ];
        let (xs, xl) = x.storage_and_layout();
        let (qs, ql) = self.quants.storage_and_layout();
        let (ms, ml) = self.metadata.storage_and_layout();
        let (bs, bl) = bias.unwrap_or(x).storage_and_layout();
        let (out, shape) = dispatch(
            &pipe,
            [
                (metal(&xs)?, xl),
                (metal(&qs)?, ql),
                (metal(&ms)?, ml),
                (metal(&bs)?, bl),
            ],
            &params,
            x.dtype(),
            shape,
            Grid::Threadgroups {
                width: self.n.div_ceil(simds * OUTPUT_ROWS),
                height: rows.div_ceil(4),
                threads: simds * GROUP,
            },
        )?;
        Ok(tensor(out, shape))
    }
}

impl Module for MetalQuantizedLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (shape, rows) = projection_shape(x, self.k, self.n)?;
        if !self.quants.device().same_device(x.device()) {
            candle_core::bail!("quantized linear input and weight must share a Metal device")
        }
        if rows == 0 || self.n == 0 {
            return Tensor::zeros(shape, x.dtype(), x.device());
        }
        if !matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32) {
            candle_core::bail!("Metal quantized linear expects BF16, F16 or F32 activations")
        }
        let x = contiguous(x)?;
        let bias = self
            .bias
            .as_ref()
            .map(|b| b.to_dtype(x.dtype()))
            .transpose()?;
        if rows <= GEMV_MAX_ROWS {
            return self.gemv(&x, shape, rows, bias.as_ref());
        }
        let weight = self.dequantize(x.dtype())?;
        let product = x
            .reshape((rows, self.k))?
            .matmul(&weight.t()?)?
            .reshape(shape)?;
        match bias {
            Some(b) => add_channel_bias(&product, &b),
            None => Ok(product),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use half::{bf16, f16};

    fn rounded(x: f32, dtype: DType) -> f32 {
        match dtype {
            DType::BF16 => bf16::from_f32(x).to_f32(),
            DType::F16 => f16::from_f32(x).to_f32(),
            _ => x,
        }
    }

    // Independent scalar reconstruction also covers constant groups and row tails.
    fn weights(w: &[f32], layer: &MetalQuantizedLinear) -> Result<Vec<f32>> {
        let format = layer.format;
        let codes: Vec<f32> = if format == Quantization::Q4 {
            layer
                .quants
                .flatten_all()?
                .to_vec1::<u32>()?
                .into_iter()
                .flat_map(|word| (0..8).map(move |i| ((word >> (i * 4)) & 15) as f32))
                .collect()
        } else {
            layer
                .quants
                .flatten_all()?
                .to_vec1::<u8>()?
                .into_iter()
                .map(|byte| byte as i8 as f32)
                .collect()
        };
        let mut result = Vec::with_capacity(w.len());
        for group in w.as_chunks::<GROUP>().0 {
            let lo = group.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let (scale, offset) = if format == Quantization::Q8 {
                (hi.abs().max(lo.abs()) / 127., 0.)
            } else {
                ((hi - lo) / 15., lo)
            };
            for v in group {
                let q = codes[result.len()];
                if scale == 0. {
                    assert_eq!(q, 0.);
                } else {
                    // Either adjacent code is valid at an exact half-step.
                    assert!(
                        (q - (*v - offset) / scale).abs() <= 0.50002,
                        "{format} weight {} invalid code {q} for {v}",
                        result.len()
                    );
                }
                result.push(q * rounded(scale, DType::F16) + rounded(offset, DType::F16));
            }
        }
        Ok(result)
    }

    #[test]
    fn quantized_projections_match_scalar_reference() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let (n, k) = (13, 96);
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let input = |row: usize, col: usize| {
                rounded((((col * 7 + row * 3) % 29) as f32 - 14.) / 32., dtype)
            };
            let w: Vec<f32> = (0..n * k)
                .map(|i| {
                    rounded(
                        if i / 32 == 0 {
                            -0.125
                        } else if i / 32 == 1 {
                            0.
                        } else {
                            ((i * 19 % 97) as f32 - 48.) / 64.
                        },
                        dtype,
                    )
                })
                .collect();
            let weight = Tensor::from_vec([&[0.0], w.as_slice()].concat(), n * k + 1, &device)?
                .to_dtype(dtype)?
                .narrow(0, 1, n * k)?
                .reshape((n, k))?;
            let bias_values: Vec<_> = (0..=n).map(|i| rounded(i as f32 / 37., dtype)).collect();
            let bias = Tensor::from_slice(&bias_values, n + 1, &device)?
                .to_dtype(dtype)?
                .narrow(0, 1, n)?;
            for format in [Quantization::Q8, Quantization::Q4] {
                for with_bias in [false, true] {
                    let layer = MetalQuantizedLinear::new(
                        Linear::new(weight.clone(), with_bias.then(|| bias.clone())),
                        format,
                    )?;
                    let reconstructed = weights(&w, &layer)?;
                    for m in [1, 2, 3, 4, 5, 8, 17, 64] {
                        let raw: Vec<_> = (0..m)
                            .flat_map(|row| {
                                std::iter::once(0.).chain((0..k).map(move |col| input(row, col)))
                            })
                            .collect();
                        let x = Tensor::from_vec(raw, (m, k + 1), &device)?
                            .to_dtype(dtype)?
                            .narrow(1, 1, k)?;
                        let x = match m {
                            2 => x.reshape((1, m, k))?,
                            4 => x.reshape((2, 1, 2, k))?,
                            17 => {
                                let raw: Vec<_> = std::iter::once(1.)
                                    .chain((0..m * k).map(|i| input(i / k, i % k)))
                                    .collect();
                                let view = Tensor::from_vec(raw, m * k + 1, &device)?
                                    .to_dtype(dtype)?
                                    .narrow(0, 1, m * k)?
                                    .reshape((1, m, k))?;
                                assert!(view.is_contiguous() && view.layout().start_offset() == 1);
                                view
                            }
                            64 => x.reshape((2, 2, m / 4, k))?,
                            _ => x,
                        };
                        let y = layer.forward(&x)?;
                        assert_eq!(y.dtype(), dtype);
                        if m > GEMV_MAX_ROWS {
                            let first = layer.forward(&x.reshape((m, k))?.narrow(0, 0, 1)?)?;
                            let prefill = y.reshape((m, n))?.narrow(0, 0, 1)?;
                            let delta = (first.to_dtype(DType::F32)?
                                - prefill.to_dtype(DType::F32)?)?
                            .abs()?
                            .flatten_all()?
                            .max(0)?
                            .to_scalar::<f32>()?;
                            let tolerance = match dtype {
                                DType::BF16 => 0.016,
                                DType::F16 => 0.002,
                                _ => 2e-5,
                            };
                            assert!(
                                delta <= tolerance,
                                "{dtype:?} {format}: GEMV/prefill difference {delta}"
                            );
                        }
                        let mut shape = x.dims().to_vec();
                        *shape.last_mut().unwrap() = n;
                        assert_eq!(y.dims(), shape);
                        let flat = y.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                        for (i, actual) in flat.into_iter().enumerate() {
                            let row = i / n;
                            let col = i % n;
                            let expected: f32 = reconstructed[col * k..(col + 1) * k]
                                .iter()
                                .enumerate()
                                .map(|(j, &v)| {
                                    input(row, j)
                                        * if m > GEMV_MAX_ROWS {
                                            rounded(v, dtype)
                                        } else {
                                            v
                                        }
                                })
                                .sum();
                            let expected = if m > GEMV_MAX_ROWS {
                                rounded(expected, dtype)
                            } else {
                                expected
                            };
                            let expected = rounded(
                                expected + if with_bias { bias_values[col + 1] } else { 0. },
                                dtype,
                            );
                            let tolerance = match dtype {
                                DType::BF16 => 0.012,
                                DType::F16 => 0.0015,
                                _ => 2e-5,
                            };
                            assert!(
                                (actual - expected).abs() <= tolerance,
                                "{dtype:?} {format} m={m} row={row} col={col}: {actual} vs {expected}"
                            );
                        }
                    }
                    assert_eq!(
                        layer
                            .forward(&Tensor::zeros((2, 0, 1, k), dtype, &device)?)?
                            .dims(),
                        [2, 0, 1, n]
                    );
                }
                let empty = MetalQuantizedLinear::new(
                    Linear::new(Tensor::zeros((0, k), dtype, &device)?, None),
                    format,
                )?;
                assert_eq!(
                    empty
                        .forward(&Tensor::zeros((3, k), dtype, &device)?)?
                        .dims(),
                    [3, 0]
                );
                let fallback = crate::runtime::layers::LinearLayer::from_linear(
                    Linear::new(Tensor::zeros((2, k - 1), dtype, &device)?, None),
                    format,
                )?;
                assert!(!fallback.is_quantized());
            }
        }
        device.synchronize()
    }

    #[test]
    fn wide_gemv_matches_scalar_reference() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        // One group past 4K exercises both wide kernels and a partial final SIMD reduction.
        let (n, k) = (5, 4096 + GROUP);
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let values = |i: usize| rounded((((i * 29 + i / 31) % 127) as f32 - 63.) / 512., dtype);
            let w: Vec<_> = (0..n * k).map(values).collect();
            let x: Vec<_> = (0..k).map(|i| values(i * 3 + 11)).collect();
            let input = Tensor::from_vec([&[0.], x.as_slice()].concat(), k + 1, &device)?
                .to_dtype(dtype)?
                .narrow(0, 1, k)?
                .reshape((1, k))?;
            let weight = Tensor::from_slice(&w, (n, k), &device)?.to_dtype(dtype)?;
            for format in [Quantization::Q8, Quantization::Q4] {
                let layer = MetalQuantizedLinear::new(Linear::new(weight.clone(), None), format)?;
                let reconstructed = weights(&w, &layer)?;
                let out = layer
                    .forward(&input)?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                for (row, actual) in reconstructed.chunks_exact(k).zip(out) {
                    let reference = rounded(row.iter().zip(&x).map(|(v, a)| v * a).sum(), dtype);
                    let tolerance = match dtype {
                        DType::BF16 => 0.004,
                        DType::F16 => 0.0005,
                        _ => 2e-5,
                    };
                    assert!(
                        (reference - actual).abs() <= tolerance,
                        "{dtype:?} {format}: {actual} vs {reference}"
                    );
                }
            }
        }
        device.synchronize()
    }
}
