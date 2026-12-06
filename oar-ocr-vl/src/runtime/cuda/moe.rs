//! Device-only router and active-expert projections for small decoding batches.
use super::{CUDA_KERNEL_MODULE, PTX};
use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaView, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::{CudaDType, WrapErr};
use candle_core::{CudaDevice, DType, Layout, Result, Shape, Storage, Tensor, op::BackpropOp};

// Keep the storage read guard alive in the caller until its launch is enqueued.
fn view<'a, T: CudaDType>(s: &'a Storage, layout: &Layout) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(s) = s else {
        candle_core::bail!("MoE expects CUDA storage")
    };
    let Some((start, end)) = layout.contiguous_offsets() else {
        candle_core::bail!("MoE expects contiguous inputs")
    };
    Ok(s.as_cuda_slice::<T>()?.slice(start..end))
}

fn tensor<T: CudaDType>(data: CudaSlice<T>, shape: impl Into<Shape>, dev: &CudaDevice) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(T::wrap_cuda_slice(data, dev.clone())),
        shape,
        BackpropOp::none(),
        false,
    )
}

pub(crate) fn topk_softmax(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    let (tokens, experts) = logits.dims2()?;
    if !(1..=8).contains(&tokens)
        || !(1..=256).contains(&experts)
        || !(1..=experts.min(16)).contains(&k)
    {
        candle_core::bail!("unsupported MoE router shape {tokens} x {experts}, k={k}")
    }
    let dev = logits.device().as_cuda_device()?;
    let (s, l) = logits.storage_and_layout();
    let x = view::<f32>(&s, l)?;
    // The warp writes all k slots for each validated input row.
    let mut ids = unsafe { dev.alloc::<u32>(tokens * k) }?;
    let mut weights = unsafe { dev.alloc::<f32>(tokens * k) }?;
    let func = dev.get_or_load_custom_func("moe_topk_softmax_f32", CUDA_KERNEL_MODULE, PTX)?;
    let mut args = func.builder();
    args.arg(&x).arg(&mut ids).arg(&mut weights);
    candle_core::builder_arg!(args, experts as u32, k as u32);
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;
    Ok((
        tensor(ids, (tokens, k), dev),
        tensor(weights, (tokens, k), dev),
    ))
}

pub(crate) fn gate_up_silu(x: &Tensor, w: &Tensor, ids: &Tensor) -> Result<Tensor> {
    expert_projection(x, w, ids, None)
}

pub(crate) fn down_weighted_sum(
    act: &Tensor,
    w: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
) -> Result<Tensor> {
    expert_projection(act, w, ids, Some(weights))
}

fn expert_projection(
    x: &Tensor,
    w: &Tensor,
    ids: &Tensor,
    weights: Option<&Tensor>,
) -> Result<Tensor> {
    if ![Some(w), Some(ids), weights]
        .into_iter()
        .flatten()
        .all(|t| t.device().same_device(x.device()))
    {
        candle_core::bail!("MoE input device mismatch")
    }
    match (x.dtype(), weights.is_some()) {
        (DType::F16, false) => {
            launch_projection::<half::f16>(x, w, ids, weights, "moe_gate_up_silu_f16")
        }
        (DType::BF16, false) => {
            launch_projection::<half::bf16>(x, w, ids, weights, "moe_gate_up_silu_bf16")
        }
        (DType::F16, true) => {
            launch_projection::<half::f16>(x, w, ids, weights, "moe_down_weighted_sum_f16")
        }
        (DType::BF16, true) => {
            launch_projection::<half::bf16>(x, w, ids, weights, "moe_down_weighted_sum_bf16")
        }
        _ => candle_core::bail!("unsupported MoE dtype {:?}", x.dtype()),
    }
}

fn launch_projection<T: CudaDType + DeviceRepr>(
    x: &Tensor,
    w: &Tensor,
    ids: &Tensor,
    weights: Option<&Tensor>,
    name: &'static str,
) -> Result<Tensor> {
    let (tokens, k) = ids.dims2()?;
    let (experts, rows, cols) = w.dims3()?;
    if !(1..=8).contains(&tokens)
        || k == 0
        || k > experts
        || rows == 0
        || cols == 0
        || [experts, rows, cols]
            .into_iter()
            .any(|d| d > u32::MAX as usize)
    {
        candle_core::bail!(
            "unsupported MoE sizes: ids {:?}, weights {:?}",
            ids.dims(),
            w.dims()
        )
    }
    let (h, i, groups, output_shape, cache_bytes) = if let Some(weights) = weights {
        if x.dims() != [tokens, k, cols] || weights.dims() != [tokens, k] {
            candle_core::bail!("MoE down shape mismatch")
        }
        (
            rows,
            cols,
            tokens,
            Shape::from((tokens, rows)),
            (k * 8).next_multiple_of(16) + k * cols * 2,
        )
    } else {
        if !rows.is_multiple_of(2) || x.dims() != [tokens, cols] {
            candle_core::bail!("MoE gate/up shape mismatch")
        }
        (
            cols,
            rows / 2,
            tokens * k,
            Shape::from((tokens, k, rows / 2)),
            cols * 2,
        )
    };
    if groups > 65535 {
        candle_core::bail!("MoE grid exceeds CUDA grid.y limit")
    }
    let dev = x.device().as_cuda_device()?;
    let (sx, lx) = x.storage_and_layout();
    let (sw, lw) = w.storage_and_layout();
    let (si, li) = ids.storage_and_layout();
    let x = view::<T>(&sx, lx)?;
    let w = view::<T>(&sw, lw)?;
    let ids = view::<u32>(&si, li)?;
    let weights = weights.map(Tensor::storage_and_layout);
    let weights = weights
        .as_ref()
        .map(|(s, l)| view::<f32>(s, l))
        .transpose()?;
    // Each (group, row) owns and initializes one output element.
    let mut output = unsafe { dev.alloc::<T>(output_shape.elem_count()) }?;
    let func = dev.get_or_load_custom_func(name, CUDA_KERNEL_MODULE, PTX)?;
    let mut args = func.builder();
    args.arg(&x).arg(&w).arg(&ids);
    if let Some(weight) = &weights {
        args.arg(weight);
    }
    args.arg(&mut output);
    candle_core::builder_arg!(args, h as u32, i as u32, k as u32, experts as u32);
    let output_rows = if weights.is_some() { h } else { i };
    let config = LaunchConfig {
        grid_dim: (output_rows.div_ceil(4) as u32, groups as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: if cache_bytes <= 32768 {
            cache_bytes as u32
        } else {
            0
        },
    };
    unsafe { args.launch(config) }.w()?;
    Ok(tensor(output, output_shape, dev))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_softmax_keeps_slot_order_and_unnormalized_probabilities() -> Result<()> {
        let Ok(dev) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        for (tokens, experts, k) in [(1, 64, 6), (4, 137, 16), (8, 256, 1)] {
            // Tied maxima cross warp lanes and include a partial final warp.
            let logits: Vec<_> = (0..tokens * experts)
                .map(|i| ((i % experts + i / experts) % 17) as f32 - 40.)
                .collect();
            let x = Tensor::from_slice(&logits, (tokens, experts), &dev)?;
            let (ids, weights) = topk_softmax(&x, k)?;
            let expected = candle_nn::ops::softmax_last_dim(&x)?.gather(&ids, 1)?;
            assert_eq!(weights.to_vec2::<f32>()?, expected.to_vec2::<f32>()?);
            let ids = ids.to_vec2::<u32>()?;
            let weights = weights.to_vec2::<f32>()?;
            for ((row, ids), weights) in logits.chunks_exact(experts).zip(ids).zip(weights) {
                let mut order: Vec<_> = (0..experts).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                let exp: Vec<_> = row.iter().map(|x| (x - row[order[0]]).exp()).collect();
                let sum: f32 = exp.iter().sum();
                for slot in 0..k {
                    assert_eq!(ids[slot] as usize, order[slot]);
                    assert!((weights[slot] - exp[order[slot]] / sum).abs() < 2e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn active_expert_projections_match_float_reference() -> Result<()> {
        let Ok(dev) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            let round = |v| {
                if dtype == DType::F16 {
                    half::f16::from_f32(v).to_f32()
                } else {
                    half::bf16::from_f32(v).to_f32()
                }
            };
            for (tokens, h, i) in [
                (1, 32, 24),
                (4, 64, 16),
                (1, 17, 13),
                (4, 11, 7),
                (1, 9, 8201),
                (1, 16385, 3),
            ] {
                let (e, k) = (4, 3);
                let data = |len, seed| {
                    (0..len)
                        .map(|n| round((((n * 37 + seed) % 101) as f32 - 50.) / 256.))
                        .collect::<Vec<_>>()
                };
                let input = data(tokens * h, 5);
                let gate_up = data(e * 2 * i * h, 17);
                let down = data(e * h * i, 3);
                let ids: Vec<_> = (0..tokens * k).map(|n| ((n * 3 + 1) % e) as u32).collect();
                let weights: Vec<_> = (0..tokens * k)
                    .map(|n| ((n % 4 + 1) as f32) / 13.)
                    .collect();
                let to_half = |data: &[f32], shape: Shape| {
                    Tensor::from_slice(data, shape, &dev)?.to_dtype(dtype)
                };
                let x = to_half(&input, (tokens, h).into())?;
                let g = to_half(&gate_up, (e, 2 * i, h).into())?;
                let d = to_half(&down, (e, h, i).into())?;
                let routes = Tensor::from_slice(&ids, (tokens, k), &dev)?;
                let probs = Tensor::from_slice(&weights, (tokens, k), &dev)?;
                let act = gate_up_silu(&x, &g, &routes)?;
                let out = down_weighted_sum(&act, &d, &routes, &probs)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?;
                let actual = act.to_dtype(DType::F32)?.to_vec3::<f32>()?;
                let dot = |x: &[f32], w: &[f32]| {
                    x.iter()
                        .zip(w)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>() as f32
                };
                let check = |got: f32, want: f32| {
                    let rel = if dtype == DType::BF16 { 0.008 } else { 0.001 };
                    assert!(
                        (got - want).abs() <= 2e-5 + rel * want.abs(),
                        "{dtype:?} {tokens}x{h}x{i}: {got} vs {want}"
                    );
                };
                for t in 0..tokens {
                    let mut sum = vec![0f32; h];
                    for slot in 0..k {
                        let expert = ids[t * k + slot] as usize;
                        for (row, &activation) in actual[t][slot].iter().enumerate() {
                            let off = (expert * 2 * i + row) * h;
                            let x = &input[t * h..(t + 1) * h];
                            let gate = dot(x, &gate_up[off..off + h]);
                            let up = dot(x, &gate_up[off + i * h..off + (i + 1) * h]);
                            check(activation, round((gate / (1. + (-gate).exp())) * up));
                        }
                        // Isolate the down kernel using its actual rounded input.
                        for (row, total) in sum.iter_mut().enumerate() {
                            let off = (expert * h + row) * i;
                            *total +=
                                weights[t * k + slot] * dot(&actual[t][slot], &down[off..off + i]);
                        }
                    }
                    for (&got, want) in out[t].iter().zip(sum) {
                        check(got, round(want));
                    }
                }
            }
        }
        Ok(())
    }
}
