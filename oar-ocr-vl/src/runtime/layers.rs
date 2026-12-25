//! Shared decoder projections, feed-forward blocks and convolutional layers.

use crate::Quantization;
use candle_core::quantized::{
    GgmlType, QStorage, QTensor,
    k_quants::{BlockQ4_0, BlockQ4K, BlockQ8_0},
};
use candle_core::{D, DType, Device, DeviceLocation, Result, Tensor};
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
    if let Some(result) = super::metal::ops::try_dense_batch(layer, x) {
        return result;
    }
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

// Quantize independent groups of whole GGML blocks. Only non-contiguous
// views need materializing, and then only at the original model precision.
fn quantize_blocks<T: GgmlType + 'static>(weight: &Tensor, target: &Device) -> Result<QTensor> {
    use candle_core::{CpuStorage, Storage};
    use half::slice::HalfFloatSliceExt;
    use rayon::prelude::*;

    let weight = weight.contiguous()?;
    let (storage, layout) = weight.storage_and_layout();
    let Storage::Cpu(data) = &*storage else {
        candle_core::bail!("expected a CPU weight for block quantization");
    };
    let (start, end) = layout.contiguous_offsets().expect("contiguous weight");
    let mut blocks = vec![T::zeros(); (end - start) / T::BLCK_SIZE];
    // 32 KiB scratch for Q8_0/Q4_0, 64 KiB for Q4K. F32 needs none.
    let chunk = (16384 / T::BLCK_SIZE).min(256);
    let convert = |scratch: &mut Vec<f32>, (i, dst): (usize, &mut [T])| {
        let offset = start + i * chunk * T::BLCK_SIZE;
        let len = dst.len() * T::BLCK_SIZE;
        let range = offset..offset + len;
        if let CpuStorage::F32(v) = data {
            return T::from_float(&v[range], dst);
        }
        scratch.resize(len, 0.);
        match data {
            CpuStorage::F16(v) => v[range].convert_to_f32_slice(scratch),
            CpuStorage::BF16(v) => v[range].convert_to_f32_slice(scratch),
            _ => unreachable!("checked by supports_weight"),
        }
        T::from_float(scratch, dst);
    };
    if blocks.len() <= chunk {
        if !blocks.is_empty() {
            convert(&mut Vec::new(), (0, &mut blocks));
        }
    } else {
        blocks
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each_init(Vec::new, convert);
    }

    // Candle exposes the aligned Vec<T> as borrowed bytes for a single upload.
    let packed = QTensor::new(QStorage::Cpu(Box::new(blocks)), weight.shape())?;
    if target.is_cpu() {
        return Ok(packed);
    }
    QTensor::new(
        QStorage::from_data(packed.data()?, target, T::DTYPE)?,
        weight.shape(),
    )
}

/// Decoder projection. Dense layers preserve Candle's original operator selection.
#[derive(Clone, Debug)]
pub(crate) enum LinearLayer {
    Dense(Linear),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    MetalQuantized(super::metal::quantized::MetalQuantizedLinear),
    CandleQuantized {
        #[cfg(feature = "cuda")]
        model_dtype: DType,
        matmul: candle_core::quantized::QMatMul,
        bias: Option<Tensor>,
        in_features: usize,
        out_features: usize,
    },
}

impl LinearLayer {
    fn supports_weight(input: usize, dtype: DType) -> bool {
        input != 0
            && input.is_multiple_of(32)
            && matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
    }

    fn stage_on_cpu(
        input: usize,
        dtype: DType,
        quant: Quantization,
        target: DeviceLocation,
    ) -> bool {
        matches!(target, DeviceLocation::Cuda { .. })
            && quant != Quantization::None
            && Self::supports_weight(input, dtype)
    }

    pub(crate) fn from_linear(linear: Linear, quant: Quantization) -> Result<Self> {
        if quant == Quantization::None {
            return Ok(Self::Dense(linear));
        }
        let weight = linear.weight();
        let (out_features, in_features) = weight.dims2()?;
        if !Self::supports_weight(in_features, weight.dtype())
            || linear.bias().is_some_and(|b| {
                b.dims() != [out_features]
                    || b.dtype() != weight.dtype()
                    || !b.device().same_device(weight.device())
            })
        {
            return Ok(Self::Dense(linear));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if weight.device().is_metal() {
            return Ok(Self::MetalQuantized(
                super::metal::quantized::MetalQuantizedLinear::new(linear, quant)?,
            ));
        }
        // Existing projections (e.g. a tied output head) may already be on
        // CUDA. Transfer at model precision before widening to F32 on CPU.
        let target = weight.device().clone();
        let cpu_weight = weight.to_device(&Device::Cpu)?;
        let bias = linear.bias().cloned();
        drop(linear);
        Self::quantize_onto(cpu_weight, bias, quant, &target)
    }

    fn quantize_onto(
        cpu_weight: Tensor,
        bias: Option<Tensor>,
        quant: Quantization,
        target: &Device,
    ) -> Result<Self> {
        use candle_core::quantized::QMatMul;
        #[cfg(feature = "cuda")]
        let model_dtype = cpu_weight.dtype();
        let (out_features, in_features) = cpu_weight.dims2()?;
        let quantized = match quant {
            Quantization::Q8 => quantize_blocks::<BlockQ8_0>(&cpu_weight, target)?,
            Quantization::Q4 if in_features.is_multiple_of(256) => {
                quantize_blocks::<BlockQ4K>(&cpu_weight, target)?
            }
            Quantization::Q4 => quantize_blocks::<BlockQ4_0>(&cpu_weight, target)?,
            Quantization::None => unreachable!(),
        };
        drop(cpu_weight);
        Ok(Self::CandleQuantized {
            #[cfg(feature = "cuda")]
            model_dtype,
            matmul: QMatMul::QTensor(std::sync::Arc::new(quantized)),
            bias,
            in_features,
            out_features,
        })
    }

    // Load at the builder's compute dtype to preserve rounding before
    // quantization. Only the packed quantized weights and biases reach CUDA.
    fn load_quantized_onto(
        input: usize,
        parts: &[(VarBuilder<'_>, usize)],
        bias: bool,
        quant: Quantization,
        target: &Device,
    ) -> Result<Self> {
        let weights = parts
            .iter()
            .map(|(vb, output)| {
                vb.clone().set_device(Device::Cpu).get_with_hints(
                    (*output, input),
                    "weight",
                    candle_nn::init::DEFAULT_KAIMING_NORMAL,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Candle's cat returns a shallow clone for a single projection.
        let weight = Tensor::cat(&weights, 0)?;
        drop(weights);
        let bias = if bias {
            // Match candle_nn::linear's initialization hints on the target.
            let bound = 1. / (input as f64).sqrt();
            let init = candle_nn::Init::Uniform {
                lo: -bound,
                up: bound,
            };
            let biases = parts
                .iter()
                .map(|(vb, output)| vb.get_with_hints(*output, "bias", init))
                .collect::<Result<Vec<_>>>()?;
            Some(Tensor::cat(&biases, 0)?)
        } else {
            None
        };
        Self::quantize_onto(weight, bias, quant, target)
    }

    pub(crate) fn load_b(
        input: usize,
        output: usize,
        bias: bool,
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        if Self::stage_on_cpu(input, vb.dtype(), quant, vb.device().location()) {
            let target = vb.device().clone();
            return Self::load_quantized_onto(input, &[(vb, output)], bias, quant, &target);
        }
        Self::from_linear(candle_nn::linear_b(input, output, bias, vb)?, quant)
    }

    pub(crate) fn load_no_bias(
        input: usize,
        output: usize,
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_b(input, output, false, quant, vb)
    }

    pub(crate) fn for_lm_head(linear: Linear, quant: Quantization) -> Result<Self> {
        Self::from_linear(
            linear,
            if quant == Quantization::Q4 {
                Quantization::Q8
            } else {
                quant
            },
        )
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn is_quantized(&self) -> bool {
        !matches!(self, Self::Dense(_))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn graph_context(&self) -> Result<(DType, Device)> {
        match self {
            Self::Dense(l) => Ok((l.weight().dtype(), l.weight().device().clone())),
            Self::CandleQuantized {
                matmul: candle_core::quantized::QMatMul::QTensor(w),
                model_dtype,
                ..
            } => Ok((*model_dtype, w.device())),
            _ => candle_core::bail!("unsupported CUDA graph projection"),
        }
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn same_weights(&self, other: &Self) -> bool {
        use candle_core::quantized::QMatMul::QTensor;
        match (self, other) {
            (Self::Dense(a), Self::Dense(b)) => {
                a.weight().id() == b.weight().id()
                    && a.bias().map(Tensor::id) == b.bias().map(Tensor::id)
            }
            (
                Self::CandleQuantized {
                    matmul: QTensor(a),
                    bias: x,
                    ..
                },
                Self::CandleQuantized {
                    matmul: QTensor(b),
                    bias: y,
                    ..
                },
            ) => {
                std::sync::Arc::ptr_eq(a, b)
                    && x.as_ref().map(Tensor::id) == y.as_ref().map(Tensor::id)
            }
            _ => false,
        }
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn supports_cuda_graph(&self, rows: usize) -> bool {
        match self {
            Self::Dense(_) => true,
            Self::CandleQuantized { in_features, .. } => {
                super::decoder_graph::quantized_graph_shape(rows, *in_features)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::MetalQuantized(_) => false,
        }
    }

    fn forward_with_channel_bias(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => linear_forward(l, x),
            _ => self.forward(x),
        }
    }
}

#[cfg(feature = "cuda")]
fn requires_f32(error: &candle_core::Error) -> bool {
    match error {
        candle_core::Error::UnexpectedDType {
            expected: DType::F32,
            ..
        } => true,
        candle_core::Error::WithBacktrace { inner, .. } => requires_f32(inner),
        _ => false,
    }
}

impl Module for LinearLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                if let Some(result) = super::metal::ops::try_dense_batch(l, x) {
                    return result;
                }
                l.forward(x)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::MetalQuantized(l) => l.forward(x),
            Self::CandleQuantized {
                matmul,
                bias,
                in_features,
                out_features,
                ..
            } => {
                let (shape, rows) = projection_shape(x, *in_features, *out_features)?;
                if rows == 0 || *out_features == 0 {
                    return Tensor::zeros(shape, x.dtype(), x.device());
                }
                // CUDA quantized vector loads require an aligned base address.
                let input = if x.device().is_cuda()
                    && !(x.layout().start_offset() * x.dtype().size_in_bytes()).is_multiple_of(16)
                {
                    x.force_contiguous()?
                } else {
                    x.contiguous()?
                }
                .reshape((rows, *in_features))?;
                #[cfg(not(feature = "cuda"))]
                let product = matmul.forward(&input)?;
                // Older CUDA kernels require F32 when the typed MMQ/MMVQ path declines.
                #[cfg(feature = "cuda")]
                let product = if let Some(y) = super::decoder_graph::mmvq::project(matmul, &input)?
                {
                    y
                } else {
                    match matmul.forward(&input) {
                        Err(err) if input.device().is_cuda() && requires_f32(&err) => matmul
                            .forward(&input.to_dtype(DType::F32)?)?
                            .to_dtype(x.dtype()),
                        other => other,
                    }?
                };
                let product = product.reshape(shape)?;
                match bias {
                    Some(bias) => product.broadcast_add(&bias.to_dtype(x.dtype())?),
                    None => Ok(product),
                }
            }
        }
    }
}

pub(crate) fn projection_shape(
    x: &Tensor,
    input: usize,
    output: usize,
) -> Result<(candle_core::Shape, usize)> {
    let Some((&k, leading)) = x.dims().split_last() else {
        candle_core::bail!("linear input must have a feature dimension")
    };
    if k != input {
        candle_core::bail!("linear expects {input} input features, got {k}")
    }
    Ok((
        candle_core::Shape::from(leading).extend(&[output]),
        leading.iter().product(),
    ))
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
    Packed {
        linear: LinearLayer,
        widths: [usize; N],
    },
}

impl<const N: usize> ParallelLinear<N> {
    pub(crate) fn load_quantized(
        input: usize,
        parts: [(&str, usize); N],
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_with_bias_quantized(input, parts, false, quant, vb)
    }

    pub(crate) fn load_with_bias(
        input: usize,
        parts: [(&str, usize); N],
        bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_with_bias_quantized(input, parts, bias, Quantization::None, vb)
    }

    pub(crate) fn load_with_bias_quantized(
        input: usize,
        parts: [(&str, usize); N],
        bias: bool,
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        if LinearLayer::stage_on_cpu(input, vb.dtype(), quant, vb.device().location()) {
            let projections = parts.map(|(name, width)| (vb.pp(name), width));
            return Ok(Self::Packed {
                linear: LinearLayer::load_quantized_onto(
                    input,
                    &projections,
                    bias,
                    quant,
                    vb.device(),
                )?,
                widths: parts.map(|(_, width)| width),
            });
        }
        let linears = parts
            .iter()
            .map(|(name, width)| candle_nn::linear_b(input, *width, bias, vb.pp(*name)))
            .collect::<Result<Vec<_>>>()?;
        let linears: [Linear; N] = linears.try_into().expect("one linear per projection");
        if !vb.device().is_cuda()
            && !vb.device().is_metal()
            && (quant == Quantization::None || !LinearLayer::supports_weight(input, vb.dtype()))
        {
            return Ok(Self::Separate(linears));
        }
        // Release the separate projections before quantizing the packed matrix.
        let weights = linears.each_ref().map(Linear::weight);
        let bias = if bias {
            Some(Tensor::cat(
                &linears.each_ref().map(|l| l.bias().expect("loaded bias")),
                0,
            )?)
        } else {
            None
        };
        let linear = Linear::new(Tensor::cat(&weights, 0)?, bias);
        drop(linears);
        Self::from_fused_quantized(linear, parts.map(|(_, width)| width), quant)
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn forward_packed(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Packed { linear, .. } => linear.forward_with_channel_bias(x),
            Self::Separate(_) => candle_core::bail!("expected packed linear projections"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn graph_context(&self) -> Result<(DType, Device)> {
        match self {
            Self::Packed { linear, .. } => linear.graph_context(),
            Self::Separate(linears) => Ok((
                linears[0].weight().dtype(),
                linears[0].weight().device().clone(),
            )),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn is_quantized(&self) -> bool {
        matches!(self, Self::Packed { linear, .. } if linear.is_quantized())
    }
    pub(crate) fn from_fused(linear: Linear, widths: [usize; N]) -> Self {
        Self::Packed {
            linear: LinearLayer::Dense(linear),
            widths,
        }
    }

    pub(crate) fn from_fused_quantized(
        linear: Linear,
        widths: [usize; N],
        quant: Quantization,
    ) -> Result<Self> {
        if quant == Quantization::None {
            return Ok(Self::from_fused(linear, widths));
        }
        Ok(Self::Packed {
            linear: LinearLayer::from_linear(linear, quant)?,
            widths,
        })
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
                let packed = linear.forward_with_channel_bias(x)?;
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

#[cfg(all(feature = "metal", target_os = "macos"))]
impl ParallelLinear<3> {
    /// Split packed decoder QKV on the head axis. Splitting the output width
    /// first would force Candle to copy each strided view on reshape.
    pub(crate) fn forward_metal_heads(&self, x: &Tensor, dim: usize) -> Result<[Tensor; 3]> {
        let (batch, seq, _) = x.dims3()?;
        let heads = |p: Tensor| {
            let width = p.dim(2)?;
            p.reshape((batch, seq, width / dim, dim))?.transpose(1, 2)
        };
        match self {
            Self::Packed { linear, widths } => {
                let packed = heads(linear.forward_with_channel_bias(x)?)?;
                let [q, k, v] = widths.map(|w| w / dim);
                Ok([
                    packed.narrow(1, 0, q)?,
                    packed.narrow(1, q, k)?,
                    packed.narrow(1, q + k, v)?,
                ])
            }
            Self::Separate(_) => {
                let [q, k, v] = self.forward(x)?;
                Ok([heads(q)?, heads(k)?, heads(v)?])
            }
        }
    }
}

/// Shared SwiGLU feed-forward block (`down_proj(silu(gate(x)) * up(x))`).
///
/// Packs `gate_proj` and `up_proj` into one GEMM on CUDA and Metal via [`ParallelLinear`]
/// and fuses `silu * up` for supported dtypes via [`silu_mul`].
#[derive(Clone, Debug)]
pub(crate) struct SwiGluMlp {
    gate_up: ParallelLinear<2>,
    down_proj: LinearLayer,
    intermediate_size: usize,
}

impl SwiGluMlp {
    pub(crate) fn load(hidden: usize, intermediate: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_quantized(hidden, intermediate, Quantization::None, vb)
    }

    pub(crate) fn load_quantized(
        hidden: usize,
        intermediate: usize,
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_with_bias_quantized(hidden, intermediate, false, quant, vb)
    }

    pub(crate) fn load_with_bias(
        hidden: usize,
        intermediate: usize,
        bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_with_bias_quantized(hidden, intermediate, bias, Quantization::None, vb)
    }

    pub(crate) fn load_with_bias_quantized(
        hidden: usize,
        intermediate: usize,
        bias: bool,
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gate_up = ParallelLinear::load_with_bias_quantized(
            hidden,
            [("gate_proj", intermediate), ("up_proj", intermediate)],
            bias,
            quant,
            vb.clone(),
        )?;
        let down_proj = LinearLayer::load_b(intermediate, hidden, bias, quant, vb.pp("down_proj"))?;
        Ok(Self {
            gate_up,
            down_proj,
            intermediate_size: intermediate,
        })
    }

    pub(crate) fn load_fused_quantized(
        hidden: usize,
        intermediate: usize,
        quant: Quantization,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gate_up = ParallelLinear::Packed {
            linear: LinearLayer::load_no_bias(
                hidden,
                intermediate * 2,
                quant,
                vb.pp("gate_up_proj"),
            )?,
            widths: [intermediate; 2],
        };
        let down_proj = LinearLayer::load_no_bias(intermediate, hidden, quant, vb.pp("down_proj"))?;
        Ok(Self {
            gate_up,
            down_proj,
            intermediate_size: intermediate,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_up_scale(x, 1.0)
    }

    pub(crate) fn forward_with_up_scale(&self, x: &Tensor, scale: f64) -> Result<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(activated) =
            super::metal::quantized::swiglu::try_gate_up_silu(&self.gate_up, x, scale)?
        {
            return self.down_proj.forward_with_channel_bias(&activated);
        }
        let [gate, up] = self.gate_up.forward(x)?;
        let up = if scale == 1.0 { up } else { (up * scale)? };
        self.down_proj
            .forward_with_channel_bias(&silu_mul(&gate, &up)?)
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
        self.down_proj
            .forward_with_channel_bias(&(gate.apply(&act)? * up)?)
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
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};

    fn projection_values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 11 % 73) as f32 - 36.) / 128.)
            .collect()
    }

    fn max_error(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn quantized_graph_replay_matches_eager_after_workspace_growth()
    -> std::result::Result<(), crate::Error> {
        use crate::runtime::decoder_graph::{
            CudaGraphInputs, QUANTIZED_GRAPH_MAX_K, capture_decoder_graph, prewarm_quantized_mmvq,
        };
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        prewarm_quantized_mmvq(&device)?;
        let values = |x: &Tensor| {
            x.to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()
                .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        for (k, quant) in [
            (96, Quantization::Q8),
            (96, Quantization::Q4),
            (256, Quantization::Q4),
        ] {
            for dtype in [DType::F16, DType::BF16, DType::F32] {
                let w = Tensor::from_vec(projection_values(32 * k), (32, k), &device)?
                    .to_dtype(dtype)?;
                let head = LinearLayer::from_linear(Linear::new(w, None), quant)?;
                for rows in [1, 8] {
                    let inputs = CudaGraphInputs::new(
                        "MMVQ",
                        k,
                        rows,
                        1,
                        DType::I64,
                        dtype,
                        rows,
                        None,
                        head.clone(),
                        &device,
                    )?;
                    let graph = capture_decoder_graph(
                        &device,
                        "MMVQ",
                        &(),
                        inputs,
                        |_, i| Ok(vec![i.lm_head.forward(&i.hidden)?]),
                        rows,
                    )?;
                    for shift in [0., 0.375] {
                        let x =
                            Tensor::from_vec(projection_values(k * rows), (1, rows, k), &device)?
                                .affine(1., shift)?
                                .to_dtype(dtype)?;
                        let expected = values(&head.forward(&x)?)?;
                        graph.launch_hidden("MMVQ", &x, rows)?;
                        assert_eq!(values(&graph.outputs[0])?, expected);
                        if shift == 0.
                            && rows == 1
                            && dtype == DType::F16
                            && quant == Quantization::Q8
                        {
                            // Make Candle replace its eager device workspace between replays.
                            let wide = QUANTIZED_GRAPH_MAX_K + 512;
                            let w = Tensor::zeros((1, wide), DType::F32, &Device::Cpu)?;
                            let w = QTensor::quantize_onto(&w, GgmlDType::Q8_0, &device)?;
                            let x = Tensor::ones((8, wide), DType::F32, &device)?;
                            QMatMul::QTensor(std::sync::Arc::new(w)).forward(&x)?;
                        }
                    }
                    graph.dispose();
                }
            }
        }
        Ok(())
    }

    #[test]
    fn graph_weight_identity_and_mmvq_bounds() -> Result<()> {
        use super::super::decoder_graph::{
            QUANTIZED_GRAPH_MAX_K, quantized_graph_shape, supports_graph_rows,
        };
        let w = Tensor::zeros((4, 32), DType::F32, &Device::Cpu)?;
        let make = || {
            Ok::<_, candle_core::Error>(Linear::new(
                w.clone(),
                Some(Tensor::zeros(4, DType::F32, &Device::Cpu)?),
            ))
        };
        let dense = LinearLayer::Dense(make()?);
        assert!(dense.same_weights(&dense.clone()));
        assert!(!dense.same_weights(&LinearLayer::Dense(make()?)));
        assert!(dense.supports_cuda_graph(9));
        for quant in [Quantization::Q4, Quantization::Q8] {
            let a = LinearLayer::from_linear(make()?, quant)?;
            let mut b = a.clone();
            assert!(a.same_weights(&b));
            if let LinearLayer::CandleQuantized { bias, .. } = &mut b {
                *bias = None;
            }
            assert!(!a.same_weights(&b));
            assert!(!a.same_weights(&LinearLayer::from_linear(make()?, quant)?));
            for rows in [0, 1, 8, 9] {
                assert_eq!(a.supports_cuda_graph(rows), matches!(rows, 1 | 8));
                assert_eq!(
                    supports_graph_rows(quant, rows),
                    a.supports_cuda_graph(rows)
                );
            }
        }
        assert!(supports_graph_rows(Quantization::None, 9));
        assert!(quantized_graph_shape(8, QUANTIZED_GRAPH_MAX_K));
        assert!(!quantized_graph_shape(1, QUANTIZED_GRAPH_MAX_K + 32));
        Ok(())
    }

    #[test]
    fn only_supported_cuda_quantization_stages_weights_on_cpu() {
        let stage_on_cpu = LinearLayer::stage_on_cpu;
        let cuda = DeviceLocation::Cuda { gpu_id: 1 };
        assert!(stage_on_cpu(32, DType::BF16, Quantization::Q8, cuda));
        assert!(stage_on_cpu(256, DType::F16, Quantization::Q4, cuda));
        assert!(!stage_on_cpu(32, DType::F32, Quantization::None, cuda));
        assert!(!stage_on_cpu(32, DType::F64, Quantization::Q8, cuda));
        for width in [0, 31] {
            assert!(!stage_on_cpu(width, DType::F32, Quantization::Q4, cuda));
        }
        for device in [DeviceLocation::Cpu, DeviceLocation::Metal { gpu_id: 0 }] {
            assert!(!stage_on_cpu(32, DType::F32, Quantization::Q8, device));
        }
    }

    #[test]
    fn quantize_onto_matches_candle_bytes_for_prefix_views() -> Result<()> {
        let dev = &Device::Cpu;
        for (input, quant, format) in [
            (32, Quantization::Q8, GgmlDType::Q8_0),
            (32, Quantization::Q4, GgmlDType::Q4_0),
            (256, Quantization::Q4, GgmlDType::Q4K),
        ] {
            // Use values that change when rounded to the model dtype.
            let values: Vec<_> = (0..6 * input)
                .map(|i| ((i * 11 % 73) as f32 - 36.) / 137.)
                .collect();
            let full = Tensor::from_slice(&values, (6, input), dev)?;
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                for output in [0, 5] {
                    let logical =
                        Tensor::from_slice(&values[..output * input], (output, input), dev)?
                            .to_dtype(dtype)?;
                    let expected = QTensor::quantize(&logical, format)?;
                    let view = full.to_dtype(dtype)?.narrow(0, 0, output)?;
                    let existing = LinearLayer::from_linear(Linear::new(view, None), quant)?;
                    let mut tensors = std::collections::HashMap::new();
                    tensors.insert("weight".into(), full.narrow(0, 0, output)?);
                    let vb = VarBuilder::from_tensors(tensors, dtype, dev);
                    let staged = LinearLayer::load_quantized_onto(
                        input,
                        &[(vb, output)],
                        false,
                        quant,
                        dev,
                    )?;
                    for layer in [existing, staged] {
                        let LinearLayer::CandleQuantized {
                            matmul: QMatMul::QTensor(w),
                            bias: None,
                            ..
                        } = &layer
                        else {
                            panic!("expected quantized weight");
                        };
                        assert_eq!(w.dtype(), format);
                        assert_eq!(w.shape(), expected.shape());
                        assert_eq!(w.data()?, expected.data()?, "{dtype:?} {format:?}");
                        // Exercise the same byte alignment checks as the CUDA upload,
                        // including the dangling (but aligned) empty slice.
                        let storage = QStorage::from_data(w.data()?, dev, format)?;
                        assert_eq!(QTensor::new(storage, w.shape())?.data()?, expected.data()?);
                        if output == 0 {
                            assert_eq!(
                                layer
                                    .forward(&Tensor::zeros((2, input), dtype, dev)?)?
                                    .dims(),
                                [2, 0]
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn quantize_multichunk_views_matches_candle() -> Result<()> {
        let dev = &Device::Cpu;
        for (width, quant, format) in [
            (96, Quantization::Q8, GgmlDType::Q8_0),
            (96, Quantization::Q4, GgmlDType::Q4_0),
            (256, Quantization::Q4, GgmlDType::Q4K),
        ] {
            let rows = 193;
            let values: Vec<_> = (0..(rows + 2) * width)
                .map(|i| ((i * 13 % 1021) as f32 - 511.) / 137.)
                .collect();
            let full = Tensor::from_slice(&values, (rows + 2, width), dev)?;
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let full = full.to_dtype(dtype)?;
                for view in [
                    full.narrow(0, 1, rows)?,
                    full.reshape((width, rows + 2))?.t()?.narrow(0, 0, rows)?,
                ] {
                    let expected = QTensor::quantize(&view.force_contiguous()?, format)?;
                    let layer = LinearLayer::from_linear(Linear::new(view, None), quant)?;
                    let LinearLayer::CandleQuantized {
                        matmul: QMatMul::QTensor(w),
                        ..
                    } = layer
                    else {
                        panic!("expected quantized weight");
                    };
                    assert_eq!(w.shape(), expected.shape());
                    assert!(w.data()? == expected.data()?, "{dtype:?} {format:?}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn staged_projections_match_parallel_weights_and_bias_order() -> Result<()> {
        let dev = &Device::Cpu;
        let input = 32;
        let parts = [("q", 5), ("k", 3), ("v", 2)];
        let mut tensors = std::collections::HashMap::new();
        for (name, width) in parts {
            tensors.insert(
                format!("{name}.weight"),
                Tensor::from_vec(projection_values(input * width), (width, input), dev)?,
            );
            tensors.insert(
                format!("{name}.bias"),
                Tensor::arange(0f32, width as f32, dev)?,
            );
        }
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, dev);
        let x = Tensor::from_vec(projection_values(2 * input), (2, input), dev)?;
        let projections = parts.map(|(name, width)| (vb.pp(name), width));
        for bias in [false, true] {
            let expected = ParallelLinear::load_with_bias_quantized(
                input,
                parts,
                bias,
                Quantization::Q8,
                vb.clone(),
            )?
            .forward(&x)?;
            let staged =
                LinearLayer::load_quantized_onto(input, &projections, bias, Quantization::Q8, dev)?;
            let packed = Tensor::cat(&expected, D::Minus1)?;
            assert_eq!(max_error(&packed, &staged.forward(&x)?)?, 0.);
        }
        Ok(())
    }

    #[test]
    fn fused_swiglu_preserves_gate_up_order_and_packing() -> Result<()> {
        let dev = &Device::Cpu;
        let (hidden, intermediate) = (32, 64);
        let fused = Tensor::from_vec(
            projection_values(hidden * intermediate * 2),
            (intermediate * 2, hidden),
            dev,
        )?;
        let down = Tensor::from_vec(
            projection_values(hidden * intermediate),
            (hidden, intermediate),
            dev,
        )?;
        let tensors = std::collections::HashMap::from([
            ("gate_proj.weight".into(), fused.narrow(0, 0, intermediate)?),
            (
                "up_proj.weight".into(),
                fused.narrow(0, intermediate, intermediate)?,
            ),
            ("gate_up_proj.weight".into(), fused),
            ("down_proj.weight".into(), down),
        ]);
        let vb = VarBuilder::from_tensors(tensors, DType::F32, dev);
        let x = Tensor::from_vec(projection_values(2 * hidden), (2, hidden), dev)?;
        for quant in [Quantization::None, Quantization::Q8, Quantization::Q4] {
            let fused = SwiGluMlp::load_fused_quantized(hidden, intermediate, quant, vb.clone())?;
            let ParallelLinear::Packed { linear, widths } = &fused.gate_up else {
                panic!("fused gate/up must stay packed");
            };
            assert_eq!(*widths, [intermediate; 2]);
            assert_eq!(linear.is_quantized(), quant != Quantization::None);
            let split = SwiGluMlp::load_quantized(hidden, intermediate, quant, vb.clone())?;
            assert!(max_error(&fused.forward(&x)?, &split.forward(&x)?)? < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn candle_quantized_formats_shapes_and_offsets() -> Result<()> {
        let d = &Device::Cpu;
        for k in [32, 256] {
            let n = 7;
            for format in [Quantization::None, Quantization::Q8, Quantization::Q4] {
                for bias in [None, Some(Tensor::from_slice(&projection_values(n), n, d)?)] {
                    // A contiguous prefix of a larger storage must quantize just its logical rows.
                    let w = Tensor::from_vec(projection_values((n + 1) * k), (n + 1, k), d)?
                        .narrow(0, 0, n)?;
                    let dense = Linear::new(w, bias);
                    let layer = LinearLayer::from_linear(dense.clone(), format)?;
                    if let LinearLayer::CandleQuantized {
                        matmul: QMatMul::QTensor(w),
                        ..
                    } = &layer
                    {
                        assert_eq!(
                            w.dtype(),
                            match (format, k) {
                                (Quantization::Q4, 256) => GgmlDType::Q4K,
                                (Quantization::Q4, _) => GgmlDType::Q4_0,
                                _ => GgmlDType::Q8_0,
                            }
                        );
                    }
                    assert_eq!(layer.is_quantized(), format != Quantization::None);
                    let x = Tensor::from_vec(projection_values(6 * (k + 1)), (6, k + 1), d)?
                        .narrow(1, 1, k)?;
                    for shape in [vec![6, k], vec![2, 3, k], vec![1, 2, 3, k]] {
                        let x = x.reshape(shape)?;
                        let expected = dense.forward(&x)?;
                        assert!(
                            max_error(&expected, &layer.forward(&x)?)?
                                < match format {
                                    Quantization::None => 1e-6,
                                    Quantization::Q8 => 0.06,
                                    _ => 0.35,
                                }
                        );
                    }
                    if layer.is_quantized() {
                        for ty in [DType::BF16, DType::F16, DType::F32] {
                            assert_eq!(layer.forward(&x.to_dtype(ty)?)?.dtype(), ty);
                            assert_eq!(
                                layer.forward(&Tensor::zeros((1, 0, 2, k), ty, d)?)?.dims(),
                                [1, 0, 2, n]
                            );
                        }
                    }
                    if format == Quantization::Q4 {
                        let head = LinearLayer::for_lm_head(dense, format)?;
                        assert!(
                            matches!(head,LinearLayer::CandleQuantized{matmul:QMatMul::QTensor(w),..} if w.dtype()==GgmlDType::Q8_0)
                        );
                    }
                }
            }
        }
        for format in [Quantization::Q8, Quantization::Q4] {
            let unsupported = Linear::new(Tensor::zeros((3, 32), DType::F64, d)?, None);
            assert!(!LinearLayer::from_linear(unsupported, format)?.is_quantized());
            let broadcast_bias = Linear::new(
                Tensor::zeros((3, 32), DType::F32, d)?,
                Some(Tensor::ones(1, DType::F32, d)?),
            );
            let layer = LinearLayer::from_linear(broadcast_bias, format)?;
            assert!(!layer.is_quantized());
            assert_eq!(
                layer
                    .forward(&Tensor::ones((1, 32), DType::F32, d)?)?
                    .to_vec2::<f32>()?,
                [vec![1.; 3]]
            );
            for k in [0, 31] {
                let l = LinearLayer::from_linear(
                    Linear::new(Tensor::zeros((3, k), DType::F32, d)?, None),
                    format,
                )?;
                assert!(!l.is_quantized());
            }
            let zero = LinearLayer::from_linear(
                Linear::new(Tensor::zeros((0, 32), DType::F32, d)?, None),
                format,
            )?;
            assert_eq!(
                zero.forward(&Tensor::zeros((2, 32), DType::F32, d)?)?
                    .dims(),
                [2, 0]
            );
        }
        Ok(())
    }

    #[test]
    fn packed_quantized_projections_and_swiglu() -> Result<()> {
        let d = &Device::Cpu;
        let k = 64;
        let mut params = std::collections::HashMap::new();
        for name in ["gate_proj", "up_proj", "down_proj"] {
            params.insert(
                format!("{name}.weight"),
                Tensor::from_vec(projection_values(k * k), (k, k), d)?,
            );
            params.insert(
                format!("{name}.bias"),
                Tensor::from_vec(projection_values(k), k, d)?,
            );
        }
        let vb = VarBuilder::from_tensors(params, DType::F32, d);
        let x = Tensor::from_vec(projection_values(2 * k), (2, k), d)?;
        for bias in [false, true] {
            let parts = [("gate_proj", k), ("up_proj", k)];
            let dense = SwiGluMlp::load_with_bias(k, k, bias, vb.clone())?.forward(&x)?;
            let gate = candle_nn::linear_b(k, k, bias, vb.pp("gate_proj"))?.forward(&x)?;
            for format in [Quantization::None, Quantization::Q8, Quantization::Q4] {
                let p =
                    ParallelLinear::load_with_bias_quantized(k, parts, bias, format, vb.clone())?;
                assert_eq!(
                    matches!(p, ParallelLinear::Packed { .. }),
                    format != Quantization::None
                );
                assert!(max_error(&gate, &p.forward(&x)?[0])? < 0.15);
                let y = SwiGluMlp::load_with_bias_quantized(k, k, bias, format, vb.clone())?
                    .forward(&x)?;
                assert!(max_error(&dense, &y)? < 0.35);
            }
        }
        Ok(())
    }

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
        let outputs = ParallelLinear::from_fused(
            Linear::new(Tensor::cat(&weights.each_ref(), 0)?, None),
            widths,
        )
        .forward(&xs)?;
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

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn rescaled_swiglu_preserves_a_granite_f16_outlier() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let width = 8;
        let eye = Tensor::eye(width, DType::F32, &device)?;
        let mut tensors = std::collections::HashMap::new();
        for (name, scale) in [
            ("gate_proj", 256.),
            ("up_proj", 512.),
            ("down_proj", 1. / 256.),
        ] {
            tensors.insert(
                format!("{name}.weight"),
                (&eye * scale)?.to_dtype(DType::F16)?,
            );
        }
        let mlp = SwiGluMlp::load(
            width,
            width,
            VarBuilder::from_tensors(tensors, DType::F16, &device),
        )?;
        for rows in [1, 4] {
            let x = Tensor::ones((1, rows, width), DType::F16, &device)?;
            // The F32 intermediate is 131,072. The projected result fits exactly in F16.
            let out = (mlp.forward_with_up_scale(&x, 1. / 32.)? * 32.)?;
            assert_eq!(
                out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                vec![512.; rows * width]
            );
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
