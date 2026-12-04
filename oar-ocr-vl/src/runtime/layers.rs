//! Shared convolution and evaluation normalization layers.

use candle_core::{D, Result, Tensor};
use candle_nn::{BatchNorm, Conv2d, Conv2dConfig, Linear, Module, ModuleT, VarBuilder};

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

/// Bias-free projections with a common input. CUDA consumes the concatenated
/// matrix in one GEMM. The eager CPU/Metal path keeps its original GEMM shapes.
#[derive(Clone, Debug)]
pub(crate) enum ParallelLinear<const N: usize> {
    Separate([Linear; N]),
    Packed { linear: Linear, widths: [usize; N] },
}

impl<const N: usize> ParallelLinear<N> {
    pub(crate) fn load(input: usize, parts: [(&str, usize); N], vb: VarBuilder) -> Result<Self> {
        let weights = parts
            .iter()
            .map(|(name, width)| {
                candle_nn::linear_no_bias(input, *width, vb.pp(*name)).map(|l| l.weight().clone())
            })
            .collect::<Result<Vec<_>>>()?;
        let weights = weights.try_into().expect("one weight per projection");
        if vb.device().is_cuda() {
            Self::pack(&weights, parts.map(|(_, width)| width))
        } else {
            Ok(Self::Separate(weights.map(|w| Linear::new(w, None))))
        }
    }

    fn pack(weights: &[Tensor; N], widths: [usize; N]) -> Result<Self> {
        Ok(Self::Packed {
            linear: Linear::new(Tensor::cat(weights, 0)?, None),
            widths,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_packed(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Packed { linear, .. } => linear.forward(x),
            Self::Separate(_) => candle_core::bail!("CUDA GDN requires packed projections"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn weight(&self) -> &Tensor {
        match self {
            Self::Packed { linear, .. } => linear.weight(),
            Self::Separate(linears) => linears[0].weight(),
        }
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
                let packed = linear.forward(x)?;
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

pub(crate) fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if gate.device().is_cuda() && gate.dtype() == candle_core::DType::BF16 {
        return gate.apply_op2_no_bwd(up, &super::cuda::dynamic_kv::FusedSiluMulBf16);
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

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn packed_projection_slices_match_individual_linears() -> Result<()> {
        let dev = &Device::Cpu;
        let widths = [6, 4, 2, 2];
        let weights = std::array::from_fn(|i| {
            let n = widths[i];
            let start = (i * 32) as f32;
            Tensor::arange(start, start + (n * 3) as f32, dev)
                .unwrap()
                .reshape((n, 3))
                .unwrap()
        });
        let xs = Tensor::arange(0f32, 18f32, dev)?.reshape((2, 3, 3))?;
        let outputs = ParallelLinear::pack(&weights, widths)?.forward(&xs)?;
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
}
