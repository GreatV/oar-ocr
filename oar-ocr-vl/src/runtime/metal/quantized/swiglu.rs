use super::{GEMV_MAX_ROWS, metal, tensor};
use crate::Quantization;
use crate::runtime::layers::{LinearLayer, ParallelLinear};
use crate::runtime::metal::{Grid, dispatch, load_pipeline};
use candle_core::{DType, Result, Shape, Tensor};
use objc2_metal::MTLComputePipelineState;

const SOURCE: &str = concat!(
    include_str!("../half.metal"),
    include_str!("../silu.metal"),
    include_str!("../swiglu.metal"),
);

/// Project the two halves of a packed gate/up matrix and multiply in model precision.
pub(crate) fn try_gate_up_silu(
    projection: &ParallelLinear<2>,
    x: &Tensor,
    scale: f64,
) -> Result<Option<Tensor>> {
    let ParallelLinear::Packed {
        linear,
        widths: [gate, up],
    } = projection
    else {
        return Ok(None);
    };
    let &[batch, seq, k] = x.dims() else {
        return Ok(None);
    };
    let rows = match (batch, seq) {
        (1, m @ 1..=GEMV_MAX_ROWS) | (m @ 2..=GEMV_MAX_ROWS, 1) => m,
        _ => return Ok(None),
    };
    if gate != up
        || *gate == 0
        || !x.device().is_metal()
        || !matches!(x.dtype(), DType::F16 | DType::BF16)
        || !x.is_contiguous()
        || !x.layout().start_offset().is_multiple_of(4)
    {
        return Ok(None);
    }
    let (weight, metadata, bias, input, n, format, span) = match linear {
        LinearLayer::MetalQuantized(l) => {
            // The existing batched GEMV is faster for five to eight active regions.
            // Keep speculative tokens on the single-row reduction order.
            if batch > 4 {
                return Ok(None);
            }
            let span = match (l.format, l.wide_gemv()) {
                (Quantization::Q8, true) => 16,
                (Quantization::Q4, true) => 32,
                _ => 8,
            };
            (
                &l.quants,
                &l.metadata,
                l.bias.as_ref(),
                l.k,
                l.n,
                l.format,
                span,
            )
        }
        LinearLayer::Dense(l) => {
            let w = l.weight();
            let (n, input) = w.dims2()?;
            if k == 0
                || !k.is_multiple_of(128)
                || k / 16 >= n
                || n < 4
                || !w.is_contiguous()
                || w.dtype() != x.dtype()
                || !w.layout().start_offset().is_multiple_of(4)
            {
                return Ok(None);
            }
            (w, x, l.bias(), input, n, Quantization::None, 4)
        }
        LinearLayer::CandleQuantized { .. } => return Ok(None),
    };
    if input != k
        || gate.checked_mul(2) != Some(n)
        || !weight.device().same_device(x.device())
        || bias.is_some_and(|b| {
            b.dims() != [n] || !b.is_contiguous() || !b.device().same_device(x.device())
        })
    {
        return Ok(None);
    }
    macro_rules! names {
        ($t:literal, $kind:literal) => {{
            [
                concat!("gate_", $t, $kind, "1"),
                concat!("gate_", $t, $kind, "2"),
                concat!("gate_", $t, $kind, "3"),
                concat!("gate_", $t, $kind, "4"),
                concat!("gate_", $t, $kind, "5"),
                concat!("gate_", $t, $kind, "6"),
                concat!("gate_", $t, $kind, "7"),
                concat!("gate_", $t, $kind, "8"),
            ][rows - 1]
        }};
    }
    macro_rules! function {
        ($t:literal) => {
            match (format, span) {
                (Quantization::None, _) => names!($t, "_0_4_"),
                (Quantization::Q8, 16) => names!($t, "_8_16_"),
                (Quantization::Q8, _) => names!($t, "_8_8_"),
                (Quantization::Q4, 32) => names!($t, "_4_32_"),
                (Quantization::Q4, _) => names!($t, "_4_8_"),
            }
        };
    }
    let name = if x.dtype() == DType::F16 {
        function!("f16")
    } else {
        function!("bf16")
    };
    let pipe = load_pipeline(x.device().as_metal_device()?, file!(), SOURCE, name)?;
    if pipe.as_ref().threadExecutionWidth() != 32 || pipe.max_total_threads_per_threadgroup() < 128
    {
        return Ok(None);
    }
    let bias = bias.map(|b| b.to_dtype(x.dtype())).transpose()?;
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (ms, ml) = metadata.storage_and_layout();
    let (bs, bl) = bias.as_ref().unwrap_or(x).storage_and_layout();
    let params = [
        k.try_into()?,
        (*gate).try_into()?,
        u32::from(bias.is_some()),
        (scale as f32).to_bits(),
    ];
    let shape = Shape::from((batch, seq, *gate));
    let (out, shape) = dispatch(
        &pipe,
        [
            (metal(&xs)?, xl),
            (metal(&ws)?, wl),
            (metal(&ms)?, ml),
            (metal(&bs)?, bl),
        ],
        &params,
        x.dtype(),
        shape,
        Grid::Threadgroups {
            width: gate.div_ceil(4),
            height: 1,
            threads: 128,
        },
    )?;
    Ok(Some(tensor(out, shape)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::layers::silu_mul;
    use crate::runtime::metal::float_bits;
    use candle_core::Device;
    use candle_nn::Linear;

    #[test]
    fn gate_up_silu_matches_independent_scaled_rows() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            let fixture = |len: usize, seed: u32, factor: f32| {
                let mut state = seed;
                let values = (0..len + 4)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 8) as f32 / 8388608. - 1.) * factor
                    })
                    .collect();
                Tensor::from_vec(values, len + 4, &dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 4, len)
            };
            for (k, width) in [(896, 131), (4096, 257)] {
                let w = fixture(2 * width * k, 41, 0.04)?.reshape((2 * width, k))?;
                let bias = fixture(2 * width, 113, 0.8)?;
                let input = fixture(8 * k, 79, 1.5)?.reshape((1, 8, k))?;
                for format in [Quantization::None, Quantization::Q8, Quantization::Q4] {
                    for biased in [false, true] {
                        let linear = Linear::new(w.clone(), biased.then(|| bias.clone()));
                        let projection =
                            ParallelLinear::from_fused_quantized(linear, [width; 2], format)?;
                        for scale in [1., 0.03125, 0.73] {
                            let reference = (0..8)
                                .map(|i| {
                                    let [gate, up] = projection.forward(&input.narrow(1, i, 1)?)?;
                                    let up = if scale == 1. { up } else { (up * scale)? };
                                    silu_mul(&gate, &up)
                                })
                                .collect::<Result<Vec<_>>>()?;
                            let reference = Tensor::cat(&reference, 1)?;
                            for rows in 1..=8 {
                                let x = input.narrow(1, 0, rows)?;
                                let expected = float_bits(&reference.narrow(1, 0, rows)?)?;
                                for shape in [(1, rows, k), (rows, 1, k)] {
                                    let activated =
                                        try_gate_up_silu(&projection, &x.reshape(shape)?, scale)?;
                                    if format != Quantization::None && shape.0 > 4 {
                                        assert!(activated.is_none());
                                        continue;
                                    }
                                    let activated = activated.expect("eligible packed projection");
                                    assert_eq!(activated.dims(), [shape.0, shape.1, width]);
                                    let actual = float_bits(&activated)?;
                                    assert!(
                                        actual == expected,
                                        "{dtype:?} {format} {shape:?} bias={biased} scale={scale} first difference {:?}",
                                        actual.iter().zip(&expected).position(|(a, b)| a != b)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
