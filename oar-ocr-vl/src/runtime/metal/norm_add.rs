use super::{Grid, dispatch, load_pipeline, supports_apple7};
use crate::runtime::layers::residual_rms_norm;
use candle_core::{DType, Result, Shape, Storage, Tensor, op::BackpropOp};
use candle_nn::{Module, RmsNorm};
use objc2_metal::MTLComputePipelineState;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub(crate) enum NextNorm {
    FusedResidual,
    Standalone,
}

/// Add the (optionally normalized) delta to the skip connection, then normalize the sum.
pub(crate) fn norm_add_rms(
    residual: &Tensor,
    delta: &Tensor,
    delta_norm: Option<&RmsNorm>,
    next_norm: &RmsNorm,
    order: NextNorm,
) -> Result<(Tensor, Tensor)> {
    let eager = || {
        let delta = match delta_norm {
            Some(norm) => norm.forward(delta)?,
            None => delta.clone(),
        };
        match order {
            NextNorm::FusedResidual => residual_rms_norm(residual, &delta, next_norm),
            NextNorm::Standalone => {
                let sum = (residual + delta)?;
                let normalized = next_norm.forward(&sum)?;
                Ok((sum, normalized))
            }
        }
    };
    let width = delta.dim(candle_core::D::Minus1)?;
    let count = delta.elem_count();
    let first = delta_norm.unwrap_or(next_norm).weight();
    let next = next_norm.weight();
    if !(512..=4096).contains(&width)
        || count == 0
        || count / width > 8
        || !matches!(delta.dtype(), DType::F16 | DType::BF16)
        || !supports_apple7(delta.device())
        || delta.shape() != residual.shape()
        || first.dims() != [width]
        || next.dims() != [width]
        || ![residual, delta, first, next].iter().all(|t| {
            t.dtype() == delta.dtype()
                && t.device().same_device(delta.device())
                && t.is_contiguous()
        })
    {
        return eager();
    }
    // Candle selects the next power of two above half the row width.
    let threads = (width / 2).next_power_of_two().min(1024);
    let name = match (delta.dtype(), threads) {
        (DType::F16, 256) => "norm_add_rms_f16_256",
        (DType::F16, 512) => "norm_add_rms_f16_512",
        (DType::F16, 1024) => "norm_add_rms_f16_1024",
        (DType::BF16, 256) => "norm_add_rms_bf16_256",
        (DType::BF16, 512) => "norm_add_rms_bf16_512",
        (DType::BF16, 1024) => "norm_add_rms_bf16_1024",
        _ => return eager(),
    };
    static SOURCE: OnceLock<String> = OnceLock::new();
    let source = SOURCE.get_or_init(|| {
        [
            candle_metal_kernels::source::REDUCE,
            include_str!("norm_add.metal"),
        ]
        .join("\n")
    });
    let pipe = match load_pipeline(delta.device().as_metal_device()?, file!(), source, name) {
        Ok(pipe) => pipe,
        Err(_) if delta.dtype() == DType::BF16 => return eager(),
        Err(err) => return Err(err),
    };
    if pipe.as_ref().threadExecutionWidth() != 32
        || pipe.max_total_threads_per_threadgroup() < threads
    {
        return eager();
    }
    let (rs, rl) = residual.storage_and_layout();
    let (ds, dl) = delta.storage_and_layout();
    let (fs, fl) = first.storage_and_layout();
    let (ns, nl) = next.storage_and_layout();
    let (Storage::Metal(rs), Storage::Metal(ds), Storage::Metal(fs), Storage::Metal(ns)) =
        (&*rs, &*ds, &*fs, &*ns)
    else {
        unreachable!()
    };
    let params = [
        width.try_into()?,
        count.try_into()?,
        delta_norm.map_or(0., |n| n.eps() as f32).to_bits(),
        (next_norm.eps() as f32).to_bits(),
        u32::from(matches!(order, NextNorm::Standalone)),
        u32::from(delta_norm.is_some()),
    ];
    let grid = Grid::Threadgroups {
        width: count / width,
        height: 1,
        threads,
    };
    let (out, shape) = dispatch(
        &pipe,
        [(rs, rl), (ds, dl), (fs, fl), (ns, nl)],
        &params,
        delta.dtype(),
        Shape::from(2).extend(delta.dims()),
        grid,
    )?;
    let out = Tensor::from_storage(Storage::Metal(out), shape, BackpropOp::none(), false);
    Ok((out.get(0)?, out.get(1)?))
}

/// Carry the next block's standalone input norm alongside the residual stream.
/// Attention uses the caller's ordinary cache or region scheduler.
pub(crate) fn swiglu_layers<L>(
    inputs: &Tensor,
    layers: &[L],
    final_norm: &RmsNorm,
    parts: impl Fn(&L) -> (&RmsNorm, &RmsNorm, &crate::runtime::layers::SwiGluMlp),
    mut attention: impl FnMut(usize, &L, &Tensor) -> std::result::Result<Tensor, crate::error::Error>,
) -> std::result::Result<Tensor, crate::error::Error> {
    let mut residual = inputs.clone();
    let mut normed = layers
        .first()
        .map_or(final_norm, |l| parts(l).0)
        .forward(inputs)?;
    for (i, layer) in layers.iter().enumerate() {
        let (_, post, mlp) = parts(layer);
        let attn = attention(i, layer, &normed)?;
        let (sum, post) = residual_rms_norm(&residual, &attn, post)?;
        let delta = mlp.forward(&post)?;
        let next = layers.get(i + 1).map_or(final_norm, |l| parts(l).0);
        (residual, normed) = norm_add_rms(&sum, &delta, None, next, NextNorm::Standalone)?;
    }
    Ok(normed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::metal::float_bits;
    use candle_core::Device;
    #[test]
    fn both_glm_norm_boundaries_match_independent_rows() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            let fixture = |len: usize, step: usize| {
                let v = (0..=len)
                    .map(|i| ((i * step % 1021) as f32 - 510.) / 179.)
                    .collect();
                Tensor::from_vec(v, len + 1, &device)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, len)
            };
            for width in [512, 896, 1024, 1536, 2560] {
                let residual = fixture(8 * width, 137)?.reshape((1, 8, width))?;
                let delta = fixture(8 * width, 83)?.reshape((1, 8, width))?;
                let first = RmsNorm::new(fixture(width, 313)?, 1e-5);
                let next = RmsNorm::new(fixture(width, 71)?, 1e-6);
                for (order, first) in [
                    (NextNorm::FusedResidual, Some(&first)),
                    (NextNorm::Standalone, Some(&first)),
                    (NextNorm::Standalone, None),
                ] {
                    let mut sums = Vec::new();
                    let mut normed = Vec::new();
                    for i in 0..8 {
                        let x = residual.narrow(1, i, 1)?;
                        let d = delta.narrow(1, i, 1)?;
                        let d = match first {
                            Some(norm) => norm.forward(&d)?,
                            None => d,
                        };
                        let (sum, norm) = match order {
                            NextNorm::FusedResidual => residual_rms_norm(&x, &d, &next)?,
                            NextNorm::Standalone => {
                                let sum = (&x + &d)?;
                                let normalized = next.forward(&sum)?;
                                (sum, normalized)
                            }
                        };
                        sums.push(sum);
                        normed.push(norm);
                    }
                    let sums = Tensor::cat(&sums, 1)?;
                    let normed = Tensor::cat(&normed, 1)?;
                    for rows in 1..=8 {
                        let x = residual.narrow(1, 0, rows)?;
                        let d = delta.narrow(1, 0, rows)?;
                        for shape in [(1, rows, width), (rows, 1, width)] {
                            let (sum, norm) = norm_add_rms(
                                &x.reshape(shape)?,
                                &d.reshape(shape)?,
                                first,
                                &next,
                                order,
                            )?;
                            assert_eq!(float_bits(&sum)?, float_bits(&sums.narrow(1, 0, rows)?)?);
                            assert_eq!(
                                float_bits(&norm)?,
                                float_bits(&normed.narrow(1, 0, rows)?)?
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
