//! Fused tensor operations for Metal inference.

use super::{Grid, dispatch, load_pipeline};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor,
};
use candle_metal_kernels::metal::ComputePipeline;

mod vision;
pub(crate) use vision::{try_merge_heads, try_pack_qkv};

const SOURCE_KEY: &str = file!();
const SOURCE: &str = concat!(
    include_str!("half.metal"),
    include_str!("silu.metal"),
    include_str!("dense_multirow.metal"),
    include_str!("fused.metal")
);

fn half_pipeline(
    input: &MetalStorage,
    bf16: &'static str,
    f16: &'static str,
) -> Result<ComputePipeline> {
    let name = match input.dtype() {
        DType::BF16 => bf16,
        DType::F16 => f16,
        dtype => candle_core::bail!("expected a half-precision Metal input, got {dtype:?}"),
    };
    load_pipeline(input.device(), SOURCE_KEY, SOURCE, name)
}

fn is_metal_half(x: &Tensor) -> bool {
    x.device().is_metal() && matches!(x.dtype(), DType::F16 | DType::BF16)
}

/// Compact decoder rows can occupy either the batch or the sequence axis.
pub(crate) fn try_dense_batch(linear: &candle_nn::Linear, x: &Tensor) -> Option<Result<Tensor>> {
    let (batch, seq, k) = x.dims3().ok()?;
    let m = match (batch, seq) {
        (m @ 2..=8, 1) | (1, m @ 2..=8) => m,
        _ => return None,
    };
    let weight = linear.weight();
    let &[n, wk] = weight.dims() else { return None };
    if k == 0
        || k != wk
        || !k.is_multiple_of(8)
        || n == 0
        || !is_metal_half(x)
        || !super::supports_apple7(x.device())
        || !weight.device().same_device(x.device())
        || weight.dtype() != x.dtype()
        || ![x, weight]
            .iter()
            .all(|t| t.is_contiguous() && t.layout().start_offset().is_multiple_of(8))
        || linear.bias().is_some_and(|b| {
            b.dims() != [n]
                || b.dtype() != x.dtype()
                || !b.device().same_device(x.device())
                || !b.is_contiguous()
        })
    {
        return None;
    }
    if seq > 1 && (!k.is_multiple_of(128) || k / 16 >= n || n < 4) {
        // Each verification row must use the one-token target's reduction order.
        // Zero batch stride shares the weight matrix across native Metal GEMVs.
        return Some((|| {
            let w = weight.broadcast_left(seq)?.t()?;
            let product = x.reshape((seq, 1, k))?.matmul(&w)?.reshape((1, seq, n))?;
            match linear.bias() {
                Some(b) => product.broadcast_add(b),
                None => Ok(product),
            }
        })());
    }
    Some((|| {
        let (xs, xl) = x.storage_and_layout();
        let (ws, wl) = weight.storage_and_layout();
        let (bs, bl) = linear.bias().unwrap_or(x).storage_and_layout();
        let (
            candle_core::Storage::Metal(xs),
            candle_core::Storage::Metal(ws),
            candle_core::Storage::Metal(bs),
        ) = (&*xs, &*ws, &*bs)
        else {
            candle_core::bail!("expected Metal projection storage")
        };
        macro_rules! names {
            ($width:literal) => {
                if seq > 1 {
                    (
                        concat!("dense_sequence", $width, "_gemv_bf16"),
                        concat!("dense_sequence", $width, "_gemv_f16"),
                    )
                } else {
                    (
                        concat!("dense_batch", $width, "_gemv_bf16"),
                        concat!("dense_batch", $width, "_gemv_f16"),
                    )
                }
            };
        }
        let (bf, hf) = match m {
            2 => names!("2"),
            3 => names!("3"),
            4 => names!("4"),
            5 => names!("5"),
            6 => names!("6"),
            7 => names!("7"),
            _ => names!("8"),
        };
        let pipe = half_pipeline(xs, bf, hf)?;
        let (out, shape) = dispatch(
            &pipe,
            [(xs, xl), (ws, wl), (bs, bl)],
            &[
                u32::try_from(k)?,
                u32::try_from(n)?,
                m as u32,
                u32::from(linear.bias().is_some()),
            ],
            x.dtype(),
            (batch, seq, n).into(),
            Grid::Threadgroups {
                width: n.div_ceil(if seq == 1 && m == 2 { 4 } else { 8 }),
                height: 1,
                threads: 128,
            },
        )?;
        Ok(Tensor::from_storage(
            candle_core::Storage::Metal(out),
            shape,
            candle_core::op::BackpropOp::none(),
            false,
        ))
    })())
}

struct ChannelBias {
    kernel: &'static str,
    params: [u32; 4],
}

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
        layout: &Layout,
        bias: &MetalStorage,
        bias_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let pipe = load_pipeline(x.device(), SOURCE_KEY, SOURCE, self.kernel)?;
        dispatch(
            &pipe,
            [(x, layout), (bias, bias_layout)],
            &self.params,
            x.dtype(),
            layout.shape().clone(),
            Grid::Linear(layout.shape().elem_count()),
        )
    }
}

pub(crate) fn try_channel_bias(x: &Tensor, bias: &Tensor, axis: usize) -> Option<Result<Tensor>> {
    try_channel_bias_activation(x, bias, axis, BiasActivation::Identity)
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum BiasActivation {
    Identity,
    Relu,
    Silu,
}

pub(crate) fn try_channel_bias_activation(
    x: &Tensor,
    bias: &Tensor,
    axis: usize,
    act: BiasActivation,
) -> Option<Result<Tensor>> {
    let (&width, trailing) = x.dims().get(axis..)?.split_first()?;
    if !x.device().is_metal()
        || !x.is_contiguous()
        || !bias.is_contiguous()
        || bias.dims() != [width]
        || bias.dtype() != x.dtype()
    {
        return None;
    }
    let kernel = match x.dtype() {
        DType::F32 if act != BiasActivation::Identity => "nchw_bias_activation_f32",
        DType::F16 if act != BiasActivation::Identity => "nchw_bias_activation_f16",
        _ if act != BiasActivation::Identity => return None,
        DType::BF16 => "vision_add_bias_bf16",
        DType::F16 => "vision_add_bias_f16",
        DType::F32 => "vision_add_bias_f32",
        _ => return None,
    };
    let inner = trailing.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
    let params = [
        x.elem_count().try_into().ok()?,
        width.try_into().ok()?,
        inner.try_into().ok()?,
        act as u32,
    ];
    Some(x.apply_op2_no_bwd(bias, &ChannelBias { kernel, params }))
}

pub(crate) enum GeluMetal {
    Tanh,
    Quick,
}

/// Keep the original matmul rounding and combine its channel bias with GELU.
/// Compact rows retain the dense batched projection's reduction order.
pub(crate) fn try_linear_gelu(
    layer: &candle_nn::Linear,
    x: &Tensor,
    activation: GeluMetal,
) -> Option<Result<Tensor>> {
    use candle_nn::Module;
    let bias = layer.bias()?;
    let (&k, leading) = x.dims().split_last()?;
    let &[width, input] = layer.weight().dims() else {
        return None;
    };
    let rows = leading.iter().product::<usize>();
    if input != k
        || width == 0
        || rows <= 8
        || !is_metal_half(x)
        || layer.weight().dtype() != x.dtype()
        || bias.dtype() != x.dtype()
        || bias.dims() != [width]
        || !bias.is_contiguous()
        || ![bias, layer.weight()]
            .iter()
            .all(|t| t.device().same_device(x.device()))
    {
        return None;
    }
    let params = [
        rows.checked_mul(width)?.try_into().ok()?,
        width.try_into().ok()?,
        1,
        u32::from(matches!(activation, GeluMetal::Quick)),
    ];
    let kernel = if x.dtype() == DType::F16 {
        "bias_gelu_f16"
    } else {
        "bias_gelu_bf16"
    };
    Some((|| {
        let product = candle_nn::Linear::new(layer.weight().clone(), None).forward(x)?;
        product.apply_op2_no_bwd(bias, &ChannelBias { kernel, params })
    })())
}

pub(crate) fn try_quick_gelu(x: &Tensor) -> Option<Result<Tensor>> {
    (is_metal_half(x) && x.is_contiguous() && u32::try_from(x.elem_count()).is_ok())
        .then(|| x.apply_op1_no_bwd(&GeluMetal::Quick))
}

impl CustomOp1 for GeluMetal {
    fn name(&self) -> &'static str {
        match self {
            Self::Tanh => "metal-gelu-tanh",
            Self::Quick => "metal-quick-gelu",
        }
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} requires Metal", self.name())
    }

    fn metal_fwd(&self, x: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("{} requires a contiguous input", self.name())
        }
        let shape = layout.shape();
        let count = u32::try_from(shape.elem_count())?;
        let (bf16, f16) = match self {
            Self::Tanh => ("gelu_tanh_bf16", "gelu_tanh_f16"),
            Self::Quick => ("quick_gelu_bf16", "quick_gelu_f16"),
        };
        let pipeline = half_pipeline(x, bf16, f16)?;
        dispatch(
            &pipeline,
            [(x, layout)],
            &count,
            x.dtype(),
            shape.clone(),
            Grid::Linear(count as usize),
        )
    }
}

#[repr(C)]
struct FusedSiluMulMetal {
    count: u32,
    width: u32,
    gate_stride: u32,
    up_stride: u32,
}

/// Row-major outer dimensions with a possibly padded row (packed gate/up).
fn flat_row_stride(layout: &Layout) -> Option<usize> {
    let dims = layout.dims();
    let strides = layout.stride();
    if *strides.last()? != 1 {
        return None;
    }
    if dims.len() == 1 {
        return Some(dims[0]);
    }
    let row = dims.len() - 2;
    let row_stride = strides[row];
    let mut expected = row_stride.checked_mul(dims[row])?;
    for dim in (0..row).rev() {
        if dims[dim] > 1 && strides[dim] != expected {
            return None;
        }
        expected = expected.checked_mul(dims[dim])?;
    }
    Some(row_stride)
}

pub(crate) fn try_silu_mul(gate: &Tensor, up: &Tensor) -> Option<Result<Tensor>> {
    if !is_metal_half(gate) || gate.dtype() != up.dtype() || gate.shape() != up.shape() {
        return None;
    }
    let op = FusedSiluMulMetal {
        count: gate.elem_count().try_into().ok()?,
        width: (*gate.dims().last()?).try_into().ok()?,
        gate_stride: flat_row_stride(gate.layout())?.try_into().ok()?,
        up_stride: flat_row_stride(up.layout())?.try_into().ok()?,
    };
    Some(gate.apply_op2_no_bwd(up, &op))
}

impl CustomOp2 for FusedSiluMulMetal {
    fn name(&self) -> &'static str {
        "metal-silu-mul"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} requires Metal", self.name())
    }

    fn metal_fwd(
        &self,
        gate: &MetalStorage,
        gate_layout: &Layout,
        up: &MetalStorage,
        up_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let pipeline = half_pipeline(gate, "silu_mul_bf16", "silu_mul_f16")?;
        dispatch(
            &pipeline,
            [(gate, gate_layout), (up, up_layout)],
            self,
            gate.dtype(),
            gate_layout.shape().clone(),
            Grid::Linear(self.count as usize),
        )
    }
}

#[repr(C)]
struct FusedAddRmsNormMetal {
    count: u32,
    width: u32,
    eps: f32,
}

pub(crate) fn try_residual_rms_norm(
    x: &Tensor,
    delta: &Tensor,
    norm: &candle_nn::RmsNorm,
) -> Option<Result<(Tensor, Tensor)>> {
    let weight = norm.weight();
    let width = *x.dims().last()?;
    if !is_metal_half(x)
        || x.shape() != delta.shape()
        || weight.dims() != [width]
        || [delta, weight]
            .iter()
            .any(|t| t.dtype() != x.dtype() || !t.is_contiguous())
        || !x.is_contiguous()
    {
        return None;
    }
    let op = FusedAddRmsNormMetal {
        count: x.elem_count().try_into().ok()?,
        width: width.try_into().ok()?,
        eps: norm.eps() as f32,
    };
    Some(
        x.apply_op3_no_bwd(delta, weight, &op)
            .and_then(|out| Ok((out.get(0)?, out.get(1)?))),
    )
}

impl CustomOp3 for FusedAddRmsNormMetal {
    fn name(&self) -> &'static str {
        "metal-add-rms-norm"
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
        candle_core::bail!("{} requires Metal", self.name())
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_layout: &Layout,
        delta: &MetalStorage,
        delta_layout: &Layout,
        weight: &MetalStorage,
        weight_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let pipeline = half_pipeline(x, "add_rms_norm_bf16", "add_rms_norm_f16")?;
        let shape = Shape::from(2).extend(x_layout.dims());
        let grid = Grid::Threadgroups {
            width: self.count.checked_div(self.width).unwrap_or(0) as usize,
            height: 1,
            threads: pipeline.max_total_threads_per_threadgroup().clamp(1, 256),
        };
        dispatch(
            &pipeline,
            [
                (x, x_layout),
                (delta, delta_layout),
                (weight, weight_layout),
            ],
            self,
            x.dtype(),
            shape,
            grid,
        )
    }
}

const MAX_LEADING_DIMS: usize = 4;

#[derive(Default)]
#[repr(C)]
struct RotaryParams {
    count: u32,
    head_dim: u32,
    half_dim: u32,
    leading: u32,
    channel_stride: [u32; 3],
    dims: [u32; MAX_LEADING_DIMS],
    x_stride: [u32; MAX_LEADING_DIMS],
    cos_stride: [u32; MAX_LEADING_DIMS],
    sin_stride: [u32; MAX_LEADING_DIMS],
}

struct Rotary {
    kernel: &'static str,
    params: RotaryParams,
}

pub(crate) fn try_rotary_f32(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Option<Result<Tensor>> {
    try_rotary(x, cos, sin, false, RotaryLayout::Full)
}

pub(crate) fn try_rotary_native(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    partial: bool,
) -> Option<Result<Tensor>> {
    try_rotary(
        x,
        cos,
        sin,
        true,
        if partial {
            RotaryLayout::Partial
        } else {
            RotaryLayout::Full
        },
    )
}

enum RotaryLayout {
    Full,
    Partial,
    Interleaved,
}

/// GLM rotates adjacent channels in the leading rotary prefix.
pub(crate) fn try_rotary_interleaved(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Option<Result<Tensor>> {
    try_rotary(x, cos, sin, true, RotaryLayout::Interleaved)
}

pub(crate) fn rotary_interleaved(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    match try_rotary_interleaved(x, cos, sin) {
        Some(result) => result,
        None => candle_core::bail!("unsupported Metal interleaved RoPE shape"),
    }
}

fn try_rotary(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    native: bool,
    layout: RotaryLayout,
) -> Option<Result<Tensor>> {
    let (&head_dim, leading) = x.dims().split_last()?;
    let &width = cos.dims().last()?;
    if !x.device().is_metal()
        || leading.len() > MAX_LEADING_DIMS
        || (!native && !x.is_contiguous())
        || width > head_dim
        || (matches!(layout, RotaryLayout::Full) && width != head_dim)
        || !width.is_multiple_of(2)
        || [cos, sin].iter().any(|t| {
            t.dtype() != if native { x.dtype() } else { DType::F32 }
                || !x.device().same_device(t.device())
                || t.dims().last() != Some(&width)
                || (!native && t.stride().last() != Some(&1))
        })
    {
        return None;
    }
    let kernel = match (native, x.dtype()) {
        (true, DType::BF16) if matches!(layout, RotaryLayout::Interleaved) => {
            "rotary_interleaved_bf16"
        }
        (true, DType::F16) if matches!(layout, RotaryLayout::Interleaved) => {
            "rotary_interleaved_f16"
        }
        (true, DType::F32) if matches!(layout, RotaryLayout::Interleaved) => {
            "rotary_interleaved_f32"
        }
        (true, DType::BF16) => "rotary_native_bf16",
        (true, DType::F16) => "rotary_native_f16",
        (true, DType::F32) => "rotary_native_f32",
        (false, DType::BF16) => "rotary_f32_bf16",
        (false, DType::F16) => "rotary_f32_f16",
        (false, DType::F32) => "rotary_f32_f32",
        _ => return None,
    };
    let mut rotated_shape = x.dims().to_vec();
    *rotated_shape.last_mut()? = width;
    let shape = Shape::from(rotated_shape);
    let cos_layout = cos.layout().broadcast_as(&shape).ok()?;
    let sin_layout = sin.layout().broadcast_as(&shape).ok()?;
    // An empty rotary prefix is an identity. Its empty table views can start
    // at the end of storage and cannot be bound to a nonempty Metal dispatch.
    if width == 0 {
        return Some(Ok(x.clone()));
    }
    let rows = leading.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
    let mut params = RotaryParams {
        count: rows.checked_mul(head_dim - width / 2)?.try_into().ok()?,
        head_dim: head_dim.try_into().ok()?,
        half_dim: (width / 2).try_into().ok()?,
        channel_stride: [
            (*x.stride().last()?).try_into().ok()?,
            (*cos.stride().last()?).try_into().ok()?,
            (*sin.stride().last()?).try_into().ok()?,
        ],
        ..Default::default()
    };
    for (axis, &dim) in leading
        .iter()
        .enumerate()
        .rev()
        .filter(|&(_, &dim)| dim > 1)
    {
        let i = params.leading as usize;
        params.dims[i] = dim.try_into().ok()?;
        params.x_stride[i] = x.stride()[axis].try_into().ok()?;
        params.cos_stride[i] = cos_layout.stride()[axis].try_into().ok()?;
        params.sin_stride[i] = sin_layout.stride()[axis].try_into().ok()?;
        params.leading += 1;
    }
    Some(x.apply_op3_no_bwd(cos, sin, &Rotary { kernel, params }))
}

impl CustomOp3 for Rotary {
    fn name(&self) -> &'static str {
        self.kernel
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
        candle_core::bail!("{} requires Metal", self.kernel)
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        cos: &MetalStorage,
        cl: &Layout,
        sin: &MetalStorage,
        sl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let pipeline = load_pipeline(x.device(), SOURCE_KEY, SOURCE, self.kernel)?;
        dispatch(
            &pipeline,
            [(x, xl), (cos, cl), (sin, sl)],
            &self.params,
            x.dtype(),
            xl.shape().clone(),
            Grid::Linear(self.params.count as usize),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{layers, metal::offset_fixture, tensor};
    use candle_core::Device;
    use candle_nn::{Module, RmsNorm};

    fn fixture(
        shape: impl Into<Shape>,
        dtype: DType,
        dev: &Device,
        value: impl Fn(usize) -> f32,
    ) -> Result<Tensor> {
        let x = offset_fixture(shape, dtype, value)?.to_device(dev)?;
        assert_eq!(x.layout().start_offset(), 1);
        Ok(x)
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, tolerance: f32) -> Result<()> {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), expected.dtype());
        let values = |x: &Tensor| x.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
        for (i, (a, b)) in values(actual)?
            .into_iter()
            .zip(values(expected)?)
            .enumerate()
        {
            assert!(
                (a - b).abs() <= tolerance,
                "element {i}: {a} vs {b} (tolerance {tolerance}, {:?})",
                actual.dtype()
            );
        }
        Ok(())
    }

    #[test]
    fn vision_bias_gelu_matches_rounded_projection() -> Result<()> {
        use crate::runtime::{layers::linear_forward, metal::float_bits};
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            let fixture = |len: usize, step: usize| {
                let v = (0..=len)
                    .map(|i| ((i * step % 509) as f32 - 254.) / 257.)
                    .collect();
                Tensor::from_vec(v, len + 1, &dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, len)
            };
            for (b, s, k, n) in [(1, 17, 96, 131), (2, 63, 256, 515)] {
                let x = fixture(b * s * k, 83)?.reshape((b, s, k))?;
                let layer = candle_nn::Linear::new(
                    fixture(k * n, 17)?.reshape((n, k))?,
                    Some(fixture(n, 47)?),
                );
                let product = linear_forward(&layer, &x)?;
                for activation in [GeluMetal::Tanh, GeluMetal::Quick] {
                    let expected = product.apply_op1_no_bwd(&activation)?;
                    let actual = try_linear_gelu(&layer, &x, activation)
                        .expect("eligible vision projection")?;
                    assert_eq!(float_bits(&actual)?, float_bits(&expected)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn compact_dense_projection_covers_each_width_and_partial_output_tile() -> Result<()> {
        let Ok(device) = candle_core::Device::new_metal(0) else {
            return Ok(());
        };
        if !super::super::supports_apple7(&device) {
            return Ok(());
        }
        let (n, k) = (13, 72);
        for dt in [DType::F16, DType::BF16] {
            let make = |len: usize, seed: usize| -> Result<Tensor> {
                let v: Vec<f32> = (0..len + 8)
                    .map(|i| ((i * seed % 43) as f32 - 20.) / 32.)
                    .collect();
                Tensor::from_vec(v, len + 8, &device)?
                    .to_dtype(dt)?
                    .narrow(0, 8, len)
            };
            let w = make(n * k, 7)?.reshape((n, k))?;
            let b = make(n, 19)?;
            let bias_values = b.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let round = |v: f32| {
                if dt == DType::F16 {
                    half::f16::from_f32(v).to_f32()
                } else {
                    half::bf16::from_f32(v).to_f32()
                }
            };
            for bias in [false, true] {
                let layer = candle_nn::Linear::new(w.clone(), bias.then(|| b.clone()));
                let x = make(8 * k, 11)?.reshape((8, 1, k))?;
                let cpu_weights = w
                    .to_dtype(DType::F32)?
                    .to_device(&candle_core::Device::Cpu)?;
                for m in 2..=8 {
                    let inp = x.narrow(0, 0, m)?;
                    let reference = inp
                        .reshape((m, k))?
                        .to_dtype(DType::F32)?
                        .to_device(&candle_core::Device::Cpu)?
                        .matmul(&cpu_weights.t()?)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let reference: Vec<_> = reference
                        .into_iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let product = round(x);
                            if bias {
                                round(product + bias_values[i % n])
                            } else {
                                product
                            }
                        })
                        .collect();
                    for (batch, seq) in [(m, 1), (1, m)] {
                        let inp = inp.reshape((batch, seq, k))?;
                        assert_ne!(inp.layout().start_offset(), 0);
                        let actual =
                            try_dense_batch(&layer, &inp).expect("eligible compact rows")?;
                        assert_eq!(actual.dims(), [batch, seq, n]);
                        assert_eq!(
                            actual
                                .flatten_all()?
                                .to_dtype(DType::F32)?
                                .to_vec1::<f32>()?,
                            reference
                        );
                    }
                }
                assert!(try_dense_batch(&layer, &x.narrow(0, 0, 1)?).is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn sequence_dense_matches_single_token_rounding() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !super::super::supports_apple7(&device) {
            return Ok(());
        }
        for dtype in [DType::BF16, DType::F16] {
            let values = |len: usize, seed: usize| {
                let data: Vec<_> = (0..len)
                    .map(|i| {
                        let u = (i as u32).wrapping_mul(2654435761).rotate_left(seed as u32);
                        (u as i32 as f32 / i32::MAX as f32) * 0.33
                    })
                    .collect();
                Tensor::from_vec(data, len, &device)?.to_dtype(dtype)
            };
            // Jina's dense MLP reduces 6,848 channels, ending in a partial 128-wide tile.
            for (n, k) in [(65, 1024), (513, 6848)] {
                let layer = candle_nn::Linear::new(
                    values(n * k, 7)?.reshape((n, k))?,
                    Some(values(n, 17)?),
                );
                let input = values(8 * k, 19)?.reshape((1, 8, k))?;
                for width in 2..=8 {
                    let seq = input.narrow(1, 0, width)?;
                    let batch = try_dense_batch(&layer, &seq).expect("sequence batch")?;
                    for row in 0..width {
                        let ar = candle_core::Module::forward(&layer, &seq.narrow(1, row, 1)?)?;
                        assert_eq!(
                            batch
                                .narrow(1, row, 1)?
                                .flatten_all()?
                                .to_dtype(DType::F32)?
                                .to_vec1::<f32>()?,
                            ar.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn metal_channel_bias_matches_eager_over_spatial_grids() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            for shape in [[2, 40, 40, 17], [1, 64, 64, 3], [1, 1, 1, 1]] {
                let x = fixture(&shape, dtype, &device, |i| {
                    ((i * 131) % 401) as f32 / 53. - 3.
                })?;
                let b = fixture(shape[3], dtype, &device, |i| (i as f32 - 8.) / 17.)?;
                let actual = layers::add_channel_bias(&x, &b)?;
                assert_close(&actual, &x.broadcast_add(&b)?, 0.)?;
                let cpu = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
                assert_close(
                    &actual,
                    &cpu(&x)?.broadcast_add(&cpu(&b)?)?.to_dtype(dtype)?,
                    0.,
                )?;
            }
        }
        device.synchronize()
    }

    #[test]
    fn metal_nchw_bias_preserves_channel_and_batch_order() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let bias = fixture(5, DType::F32, &dev, |i| i as f32 / 7.)?;
        for shape in [[2, 5, 7, 11], [0, 5, 7, 11], [2, 5, 0, 11]] {
            let x = fixture(&shape, DType::F32, &dev, |i| (i % 29) as f32 / 11.)?;
            let actual = try_channel_bias(&x, &bias, 1).unwrap()?;
            assert_eq!(actual.dims(), shape);
            if actual.elem_count() > 0 {
                let expected = x
                    .to_device(&Device::Cpu)?
                    .broadcast_add(&bias.to_device(&Device::Cpu)?.reshape((1, 5, 1, 1))?)?;
                assert_close(&actual, &expected, 0.)?;
            }
        }
        dev.synchronize()
    }

    #[test]
    fn metal_half_channel_bias_activation_matches_f32() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let x = fixture((2, 5, 7, 11), DType::F16, &device, |i| {
            (i % 29) as f32 / 9. - 1.5
        })?;
        let bias = fixture(5, DType::F16, &device, |i| i as f32 / 7. - 0.5)?;
        let cpu = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
        let sum = cpu(&x)?.broadcast_add(&cpu(&bias)?.reshape((1, 5, 1, 1))?)?;
        for (activation, expected) in [
            (BiasActivation::Identity, sum.clone()),
            (BiasActivation::Relu, sum.relu()?),
            (BiasActivation::Silu, candle_nn::ops::silu(&sum)?),
        ] {
            let actual = try_channel_bias_activation(&x, &bias, 1, activation).unwrap()?;
            assert_close(&actual, &expected.to_dtype(DType::F16)?, 1e-3)?;
        }
        Ok(())
    }

    #[test]
    fn metal_gelu_f32_matches_eager() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let x = Tensor::new(&[-8.0f32, -1.5, -0.25, 0.0, 0.75, 2.0, 8.0], &dev)?;
        assert_close(&tensor::gelu_tanh(&x)?, &x.gelu()?, 0.)
    }

    #[test]
    fn metal_gelu_matches_f32_at_offsets_and_extremes() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            let x = fixture(777, dtype, &dev, |i| match i % 17 {
                0 => -200.0,
                1 => 200.0,
                2 => -5.0,
                3 => 5.0,
                4 => 0.0,
                _ => (i as f32 - 388.0) / 87.0,
            })?;
            let expected = x.to_dtype(DType::F32)?.gelu()?.to_dtype(dtype)?;
            assert_close(&tensor::gelu_tanh(&x)?, &expected, 0.00001)?;
        }
        Ok(())
    }

    #[test]
    fn metal_silu_mul_reads_contiguous_and_packed_rows() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for (dtype, tolerance) in [(DType::BF16, 1e-2), (DType::F16, 1e-3)] {
            let width = 67;
            let packed = fixture((2, 3, 2 * width), dtype, &dev, |i| {
                (i as f32 * 0.17).sin() * 2.0
            })?;
            let gate = packed.narrow(2, 0, width)?;
            let up = packed.narrow(2, width, width)?;
            let separate = fixture((2, 3, width), dtype, &dev, |i| (i as f32 * 0.3).cos())?;
            for (g, u) in [
                (&gate, &up),
                (&gate, &separate),
                (&separate, &up),
                (&separate, &separate),
            ] {
                assert!(flat_row_stride(g.layout()).is_some());
                // The eager strided kernel requires four-byte constant-buffer alignment.
                // Build its reference from the identical values at an aligned offset.
                let aligned = |t: &Tensor| {
                    t.to_device(&Device::Cpu)?
                        .force_contiguous()?
                        .to_device(&dev)
                };
                let eager = (candle_nn::ops::silu(&aligned(g)?)? * aligned(u)?)?;
                assert_close(&layers::silu_mul(g, u)?, &eager, tolerance)?;
            }
            let transposed = separate.force_contiguous()?.transpose(0, 1)?;
            assert!(try_silu_mul(&transposed, &transposed).is_none());
            assert_close(
                &layers::silu_mul(&transposed, &transposed)?,
                &(transposed.silu()? * &transposed)?,
                0.,
            )?;
        }
        Ok(())
    }

    #[test]
    fn metal_residual_rms_norm_matches_both_eager_outputs() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            for width in [7, 257, 1024, 1152, 1536, 2048, 3072] {
                let x = fixture((2, 3, width), dtype, &dev, |i| {
                    ((i % 499) as f32 - 249.) / 83.
                })?;
                let delta = fixture((2, 3, width), dtype, &dev, |i| (i as f32 * 0.67).cos())?;
                let weight = fixture(width, dtype, &dev, |i| 1. + (i % 9) as f32 / 17.)?;
                let norm = RmsNorm::new(weight, 1e-6);
                let expected = (&x + &delta)?;
                let (sum, normed) = layers::residual_rms_norm(&x, &delta, &norm)?;
                assert_close(&sum, &expected, 0.)?;
                // A different F32 reduction tree can straddle an F16 midpoint.
                let tolerance = if dtype == DType::F16 { 1e-3 } else { 0. };
                assert_close(&normed, &norm.forward(&expected)?, tolerance)?;
            }
        }
        Ok(())
    }

    fn eager_rotary(x: &Tensor, c: &Tensor, s: &Tensor) -> Result<Tensor> {
        let f = x.to_dtype(DType::F32)?;
        let rotated = tensor::rotate_half(&f).map_err(candle_core::Error::wrap)?;
        (f.broadcast_mul(c)? + rotated.broadcast_mul(s)?)?.to_dtype(x.dtype())
    }

    #[test]
    fn metal_rotary_matches_eager_for_vision_and_text_broadcasts() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            for (xd, cd, sd) in [
                ((1, 17, 3, 18), (1, 17, 1, 18), (1, 17, 1, 18)),
                ((2, 4, 13, 18), (2, 1, 13, 18), (2, 1, 13, 18)),
                ((2, 4, 13, 18), (1, 4, 1, 18), (2, 1, 13, 18)),
            ] {
                let q = fixture(xd, dtype, &dev, |i| (i as f32 * 0.371).sin())?;
                let k = fixture(xd, dtype, &dev, |i| (i as f32 * 0.473).cos())?;
                // Give the two halves and the two tables different values.
                let c = fixture(cd, DType::F32, &dev, |i| (i as f32 * 0.031).cos())?;
                let s = fixture(sd, DType::F32, &dev, |i| (i as f32 * 0.027).sin())?;
                let (qr, kr) = tensor::apply_rotary_f32(&q, &k, &c, &s, "test")
                    .map_err(candle_core::Error::wrap)?;
                assert_close(&qr, &eager_rotary(&q, &c, &s)?, 0.)?;
                assert_close(&kr, &eager_rotary(&k, &c, &s)?, 0.)?;
            }
        }
        Ok(())
    }

    #[test]
    fn metal_vision_qkv_rotary_preserves_attention_head_order() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let cos = fixture((17, 18), DType::F32, &Device::Cpu, |i| (i % 11) as f32 / 8.)?;
        let sin = fixture((17, 18), DType::F32, &Device::Cpu, |i| (i % 7) as f32 / 4.)?;
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let qkv = fixture((17, 3, 5, 18), dtype, &Device::Cpu, |i| {
                ((i % 251) as f32 - 125.) / 32.
            })?
            .force_contiguous()?;
            let (q, k, v) = tensor::vision_qkv_rotary(
                &qkv.to_device(&dev)?,
                &cos.to_device(&dev)?,
                &sin.to_device(&dev)?,
                "test",
            )
            .map_err(candle_core::Error::wrap)?;
            let (qe, ke, ve) = tensor::vision_qkv_rotary(&qkv, &cos, &sin, "test")
                .map_err(candle_core::Error::wrap)?;
            for (actual, expected) in [(q, qe), (k, ke), (v, ve)] {
                assert!(actual.is_contiguous());
                assert_eq!(actual.dims(), [1, 5, 17, 18]);
                assert_close(&actual, &expected, 0.)?;
            }
        }
        Ok(())
    }

    #[test]
    fn metal_rotary_preserves_bf16_ties_and_falls_back_for_strided_input() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        // Multiplication by one moves these F32 midpoints through the BF16 store.
        let x = Tensor::ones((2, 4), DType::BF16, &dev)?;
        let even = 1.0f32 + 1.0 / 256.0;
        let odd = 1.0f32 + 3.0 / 256.0;
        let c = Tensor::new(&[even, odd, -even, -odd], &dev)?;
        let s = Tensor::zeros(4, DType::F32, &dev)?;
        let y = try_rotary_f32(&x, &c, &s).unwrap()?;
        assert_eq!(
            y.get(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            [1., 1.015625, -1., -1.015625]
        );
        let strided = Tensor::arange(0f32, 8., &Device::Cpu)?
            .reshape((4, 2))?
            .to_device(&dev)?
            .t()?;
        assert!(try_rotary_f32(&strided, &c, &s).is_none());
        let (rotated, _) = tensor::apply_rotary_f32(&strided, &x, &c, &s, "test")
            .map_err(candle_core::Error::wrap)?;
        assert_close(&rotated, &eager_rotary(&strided, &c, &s)?, 0.)
    }

    #[test]
    fn metal_fused_ops_accept_empty_outputs() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for shape in [(0, 64), (3, 0)] {
            let x = Tensor::zeros(shape, DType::F16, &dev)?;
            assert_eq!(tensor::gelu_tanh(&x)?.dims(), x.dims());
            assert_eq!(layers::silu_mul(&x, &x)?.dims(), x.dims());
            let w = Tensor::zeros(shape.1, DType::F16, &dev)?;
            let (sum, normed) = layers::residual_rms_norm(&x, &x, &RmsNorm::new(w, 1e-6))?;
            assert_eq!(sum.dims(), x.dims());
            assert_eq!(normed.dims(), x.dims());
            let table = Tensor::zeros(shape.1, DType::F32, &dev)?;
            assert_eq!(
                try_rotary_f32(&x, &table, &table).unwrap()?.dims(),
                x.dims()
            );
        }
        dev.synchronize()
    }
}
