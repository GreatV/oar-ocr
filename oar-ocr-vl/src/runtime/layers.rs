//! Shared convolution and evaluation normalization layers.

use candle_core::{D, Result, Tensor};
use candle_nn::{BatchNorm, Conv2d, Conv2dConfig, Linear, Module, ModuleT, VarBuilder};

/// Add a bias along the last dimension of a projection.
pub(crate) fn add_channel_bias(x: &Tensor, bias: &Tensor) -> Result<Tensor> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Some(result) = super::metal::ops::try_channel_bias(x, bias, x.rank().saturating_sub(1)) {
        return result;
    }
    x.broadcast_add(bias)
}

/// Preserve the GEMM and its model-dtype rounding before adding the Metal bias.
pub(crate) fn linear_forward(layer: &Linear, x: &Tensor) -> Result<Tensor> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if x.device().is_metal()
        && let Some(bias) = layer.bias()
    {
        let product = if x.elem_count() == 0 && matches!(x.rank(), 3 | 4) {
            // Candle's batched Linear infers the output width by dividing by
            // the number of rows. Supply it explicitly for an empty batch.
            let (width, leading) = x.dims().split_last().unwrap();
            let mut output = leading.to_vec();
            output.push(layer.weight().dim(0)?);
            x.reshape((leading.iter().product::<usize>(), *width))?
                .matmul(&layer.weight().t()?)?
                .reshape(output)?
        } else {
            Linear::new(layer.weight().clone(), None).forward(x)?
        };
        return add_channel_bias(&product, bias);
    }
    layer.forward(x)
}

#[derive(Debug)]
pub(crate) struct ConvNormRelu {
    conv: Conv2d,
    norm: BatchNorm,
}
impl ConvNormRelu {
    pub(crate) fn load(
        input: usize,
        output: usize,
        stride: usize,
        dilation: usize,
        conv: VarBuilder,
        norm: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            conv: candle_nn::conv2d(
                input,
                output,
                3,
                Conv2dConfig {
                    stride,
                    padding: dilation,
                    dilation,
                    ..Default::default()
                },
                conv,
            )?,
            norm: candle_nn::batch_norm(output, 1e-5, norm)?,
        })
    }
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.norm.forward_t(&self.conv.forward(x)?, false)?.relu()
    }
}

/// Projections with a common input. CUDA and Metal consume the concatenated
/// matrix in one GEMM. The CPU path keeps its original GEMM shapes.
#[derive(Clone, Debug)]
pub(crate) enum ParallelLinear<const N: usize> {
    Separate([Linear; N]),
    Packed { linear: Linear, widths: [usize; N] },
}

impl<const N: usize> ParallelLinear<N> {
    pub(crate) fn load(input: usize, parts: [(&str, usize); N], vb: VarBuilder) -> Result<Self> {
        Self::load_with_bias(input, parts, false, vb)
    }

    pub(crate) fn load_with_bias(
        input: usize,
        parts: [(&str, usize); N],
        bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let linears = parts
            .iter()
            .map(|(name, width)| candle_nn::linear_b(input, *width, bias, vb.pp(*name)))
            .collect::<Result<Vec<_>>>()?;
        let linears: [Linear; N] = linears.try_into().expect("one linear per projection");
        if !vb.device().is_cuda() && !vb.device().is_metal() {
            return Ok(Self::Separate(linears));
        }
        // Only this projection group is live while cat copies its logical weights.
        // The temporary linears drop as soon as the packed layer is returned.
        let weights = linears.each_ref().map(Linear::weight);
        let bias = if bias {
            Some(Tensor::cat(
                &linears.each_ref().map(|l| l.bias().expect("loaded bias")),
                0,
            )?)
        } else {
            None
        };
        Self::pack(&weights, bias, parts.map(|(_, width)| width))
    }

    fn pack(weights: &[&Tensor; N], bias: Option<Tensor>, widths: [usize; N]) -> Result<Self> {
        Ok(Self::Packed {
            linear: Linear::new(Tensor::cat(weights, 0)?, bias),
            widths,
        })
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn forward_packed(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Packed { linear, .. } => linear_forward(linear, x),
            Self::Separate(_) => candle_core::bail!("expected packed linear projections"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn weight(&self) -> &Tensor {
        match self {
            Self::Packed { linear, .. } => linear.weight(),
            Self::Separate(linears) => linears[0].weight(),
        }
    }

    pub(crate) fn from_fused(linear: Linear, widths: [usize; N]) -> Self {
        Self::Packed { linear, widths }
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<[Tensor; N]> {
        // Use the stack for the few output views on the decode hot path.
        let mut output = [const { None }; N];
        match self {
            Self::Separate(linears) => {
                for (slot, linear) in output.iter_mut().zip(linears) {
                    *slot = Some(linear.forward(x)?);
                }
            }
            Self::Packed { linear, widths } => {
                let packed = linear_forward(linear, x)?;
                let mut offset = 0;
                for (slot, &width) in output.iter_mut().zip(widths) {
                    *slot = Some(packed.narrow(D::Minus1, offset, width)?);
                    offset += width;
                }
            }
        }
        Ok(output.map(Option::unwrap))
    }
}

/// Shared SwiGLU feed-forward block (`down_proj(silu(gate(x)) * up(x))`).
///
/// Packs `gate_proj` and `up_proj` into one GEMM on CUDA and Metal via [`ParallelLinear`]
/// and fuses `silu * up` for supported dtypes via [`silu_mul`].
#[derive(Clone, Debug)]
pub(crate) struct SwiGluMlp {
    gate_up: ParallelLinear<2>,
    down_proj: Linear,
    intermediate_size: usize,
}

impl SwiGluMlp {
    pub(crate) fn load(hidden: usize, intermediate: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_with_bias(hidden, intermediate, false, vb)
    }

    pub(crate) fn load_with_bias(
        hidden: usize,
        intermediate: usize,
        bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gate_up = ParallelLinear::load_with_bias(
            hidden,
            [("gate_proj", intermediate), ("up_proj", intermediate)],
            bias,
            vb.clone(),
        )?;
        let down_proj = candle_nn::linear_b(intermediate, hidden, bias, vb.pp("down_proj"))?;
        Ok(Self {
            gate_up,
            down_proj,
            intermediate_size: intermediate,
        })
    }

    pub(crate) fn load_fused(hidden: usize, intermediate: usize, vb: VarBuilder) -> Result<Self> {
        let fused = candle_nn::linear_no_bias(hidden, intermediate * 2, vb.pp("gate_up_proj"))?;
        let down_proj = candle_nn::linear_no_bias(intermediate, hidden, vb.pp("down_proj"))?;
        Ok(Self {
            gate_up: ParallelLinear::from_fused(fused, [intermediate, intermediate]),
            down_proj,
            intermediate_size: intermediate,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let [gate, up] = self.gate_up.forward(x)?;
        linear_forward(&self.down_proj, &silu_mul(&gate, &up)?)
    }

    pub(crate) fn forward_with_activation(
        &self,
        x: &Tensor,
        act: candle_nn::Activation,
    ) -> Result<Tensor> {
        if matches!(act, candle_nn::Activation::Silu) {
            return self.forward(x);
        }
        let [gate, up] = self.gate_up.forward(x)?;
        linear_forward(&self.down_proj, &(gate.apply(&act)? * up)?)
    }

    /// Runs row-chunked on non-CUDA devices when `(rows, intermediate)` would
    /// exceed `budget` bytes; keeps single-pass GEMMs on CUDA.
    pub(crate) fn forward_with_budget(&self, x: &Tensor, budget: usize) -> Result<Tensor> {
        let (batch, seq_len, _) = x.dims3()?;
        let row_bytes = self
            .intermediate_size
            .saturating_mul(x.dtype().size_in_bytes());
        let rows_per_chunk = budget.checked_div(row_bytes).unwrap_or(0);
        if x.device().is_cuda()
            || rows_per_chunk == 0
            || batch.saturating_mul(seq_len) <= rows_per_chunk
        {
            return self.forward(x);
        }
        let seq_chunk = (rows_per_chunk / batch.max(1)).max(1);
        let mut chunks = Vec::with_capacity(seq_len.div_ceil(seq_chunk));
        let mut start = 0;
        while start < seq_len {
            let len = seq_chunk.min(seq_len - start);
            chunks.push(self.forward(&x.narrow(1, start, len)?)?);
            start += len;
        }
        Tensor::cat(&chunks, 1)
    }
}

pub(crate) fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if gate.device().is_cuda() && gate.dtype() == candle_core::DType::BF16 {
        return gate.apply_op2_no_bwd(up, &super::cuda::dynamic_kv::FusedSiluMulBf16);
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Some(result) = super::metal::ops::try_silu_mul(gate, up) {
        return result;
    }
    candle_nn::ops::silu(gate)? * up
}

#[cfg(feature = "cuda")]
pub(crate) fn fused_residual_norm(
    x: &Tensor,
    delta: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<Option<(Tensor, Tensor)>> {
    if !x.device().is_cuda() || x.dtype() != candle_core::DType::BF16 {
        return Ok(None);
    }
    let out = x.contiguous()?.apply_op3_no_bwd(
        &delta.contiguous()?,
        weight,
        &super::cuda::dynamic_kv::FusedAddRmsNormBf16 { eps: eps as f32 },
    )?;
    Ok(Some((out.get(0)?, out.get(1)?)))
}

pub(crate) fn residual_rms_norm(
    x: &Tensor,
    delta: &Tensor,
    norm: &candle_nn::RmsNorm,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if let Some(pair) = fused_residual_norm(x, delta, norm.weight(), norm.eps())? {
        return Ok(pair);
    }
    add_rms_norm(x, delta, norm)
}

/// Vision blocks retain their eager residual and RMS normalization on non-Metal devices.
pub(crate) fn add_rms_norm(
    x: &Tensor,
    delta: &Tensor,
    norm: &candle_nn::RmsNorm,
) -> Result<(Tensor, Tensor)> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Some(result) = super::metal::ops::try_residual_rms_norm(x, delta, norm) {
        return result;
    }
    let sum = (x + delta)?;
    let normalized = norm.forward(&sum)?;
    Ok((sum, normalized))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_channel_bias_and_linear_match_eager() -> Result<()> {
        use crate::runtime::metal::offset_fixture;

        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let values = |t: &Tensor| {
            t.to_device(&Device::Cpu)?
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()
        };
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let fixture =
                |shape: &[usize]| offset_fixture(shape, dtype, |i| (i % 17) as f32 / 8. - 1.);
            let bias = fixture(&[5])?;
            let metal_bias = bias.to_device(&device)?;
            let weight = fixture(&[5, 4])?;
            let layer = Linear::new(weight.to_device(&device)?, Some(metal_bias.clone()));
            let packed = ParallelLinear::from_fused(layer.clone(), [3, 2]);
            for leading in [&[7][..], &[2, 3], &[2, 3, 2]] {
                let shape = |width| [leading, &[width]].concat();
                let x = fixture(&shape(5))?;
                let mx = x.to_device(&device)?;
                assert_eq!(mx.layout().start_offset(), 1);
                assert_eq!(metal_bias.layout().start_offset(), 1);
                assert_eq!(
                    values(&add_channel_bias(&mx, &metal_bias)?)?,
                    values(&x.broadcast_add(&bias)?)?
                );

                let x = fixture(&shape(4))?.to_device(&device)?;
                let expected = layer.forward(&x)?;
                let actual = linear_forward(&layer, &x)?;
                assert_eq!(actual.dims(), shape(5));
                assert_eq!(values(&actual)?, values(&expected)?);
                let [a, b] = packed.forward(&x)?;
                assert_eq!(
                    values(&Tensor::cat(&[a, b], D::Minus1)?)?,
                    values(&expected)?
                );
            }
            for shape in [&[0, 5][..], &[2, 0, 5], &[0, 2, 3, 5], &[2, 3, 0]] {
                let x = Tensor::zeros(shape, dtype, &device)?;
                let b = Tensor::zeros(*shape.last().unwrap(), dtype, &device)?;
                assert_eq!(add_channel_bias(&x, &b)?.dims(), shape);
            }
            for shape in [&[0, 4][..], &[2, 0, 4], &[0, 2, 3, 4]] {
                let x = Tensor::zeros(shape, dtype, &device)?;
                let mut expected = shape.to_vec();
                *expected.last_mut().unwrap() = 5;
                assert_eq!(linear_forward(&layer, &x)?.dims(), expected);
            }
            let zero_inner = Linear::new(
                Tensor::zeros((5, 0), dtype, &device)?,
                Some(metal_bias.clone()),
            );
            let x = Tensor::zeros((2, 3, 0), dtype, &device)?;
            assert_eq!(
                values(&linear_forward(&zero_inner, &x)?)?,
                values(&metal_bias.broadcast_as((2, 3, 5))?)?
            );
            let strided = fixture(&[5, 7])?.to_device(&device)?.t()?;
            assert_eq!(
                values(&add_channel_bias(&strided, &metal_bias)?)?,
                values(&strided.broadcast_add(&metal_bias)?)?
            );
        }
        device.synchronize()
    }

    #[test]
    fn packed_projection_slices_match_individual_linears() -> Result<()> {
        let dev = &Device::Cpu;
        let widths = [6, 4, 2, 2];
        let weights: [Tensor; 4] = std::array::from_fn(|i| {
            let n = widths[i];
            let start = (i * 32) as f32;
            Tensor::arange(start, start + (n * 3) as f32, dev)
                .unwrap()
                .reshape((n, 3))
                .unwrap()
        });
        let xs = Tensor::arange(0f32, 18f32, dev)?.reshape((2, 3, 3))?;
        let outputs = ParallelLinear::pack(&weights.each_ref(), None, widths)?.forward(&xs)?;
        for (out, weight) in outputs.iter().zip(weights) {
            let expected = Linear::new(weight, None).forward(&xs)?;
            assert_eq!(out.dims(), expected.dims());
            assert_eq!(
                out.eq(&expected)?
                    .to_dtype(DType::U32)?
                    .sum_all()?
                    .to_scalar::<u32>()? as usize,
                out.elem_count()
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_load_packs_unequal_projections_with_bias() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let parts = [("qkv", 13), ("z", 7), ("b", 2), ("a", 2)];
        let input = 16;
        let values = |len, seed| -> Result<Tensor> {
            Tensor::from_vec(
                (0..len).map(|i| ((i + seed) % 11) as f32 / 8.).collect(),
                len,
                &dev,
            )?
            .to_dtype(DType::BF16)
        };
        let mut tensors = std::collections::HashMap::new();
        for (i, (name, width)) in parts.iter().enumerate() {
            tensors.insert(
                format!("{name}.weight"),
                values(input * width, i)?.reshape((*width, input))?,
            );
            tensors.insert(format!("{name}.bias"), values(*width, i)?);
        }
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &dev);
        let packed = ParallelLinear::load_with_bias(input, parts, true, vb.clone())?;
        assert!(matches!(packed, ParallelLinear::Packed { .. }));
        let x = values(6 * input, 3)?.reshape((2, 3, input))?;
        for (actual, (name, width)) in packed.forward(&x)?.iter().zip(parts) {
            let expected = candle_nn::linear(input, width, vb.pp(name))?.forward(&x)?;
            assert_eq!(actual.dims(), expected.dims());
            // Compare the full logical view, including odd offsets in the packed output.
            let flat = |t: &Tensor| {
                t.to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()
            };
            assert_eq!(flat(actual)?, flat(&expected)?);
        }
        Ok(())
    }

    #[test]
    fn swiglu_chunked_matches_single_pass() -> Result<()> {
        let dev = &Device::Cpu;
        let (hidden, inter) = (16, 32);
        let det = |rows: usize, cols: usize, seed: u32| -> Result<Tensor> {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 10_001;
                    (x as f32 / 10_000.0 - 0.5) * 0.2
                })
                .collect();
            Tensor::from_vec(vals, (rows, cols), dev)
        };
        let mut tensors = std::collections::HashMap::new();
        tensors.insert("gate_proj.weight".to_string(), det(inter, hidden, 1)?);
        tensors.insert("up_proj.weight".to_string(), det(inter, hidden, 2)?);
        tensors.insert("down_proj.weight".to_string(), det(hidden, inter, 3)?);
        let vb = VarBuilder::from_tensors(tensors, DType::F32, dev);
        let mlp = SwiGluMlp::load(hidden, inter, vb)?;
        let xs = det(100, hidden, 4)?.unsqueeze(0)?;
        let single = mlp.forward(&xs)?;
        // 100 * 32 * 4 = 12,800 B > 2,048 B -> forces multi-chunk execution.
        let chunked = mlp.forward_with_budget(&xs, 2048)?;
        let a = chunked.flatten_all()?.to_vec1::<f32>()?;
        let b = single.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(a.len(), b.len());
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "chunked SwiGLU drifted by {max_diff}");
        Ok(())
    }
}
