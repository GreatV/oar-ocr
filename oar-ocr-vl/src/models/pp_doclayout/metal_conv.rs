//! Contiguous patch packing for the regular HGNet and FPN convolutions.

use super::layers::Activation;
use crate::runtime::metal::ops::{BiasActivation, try_channel_bias_activation};
use crate::runtime::metal::{Grid, dispatch, load_pipeline};
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_nn::Conv2d;

struct Im2Col {
    kernel: &'static str,
    shape: Shape,
    grid: [u32; 8],
}

impl CustomOp1 for Im2Col {
    fn name(&self) -> &'static str {
        "pp-doclayout-im2col"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Metal im2col requires a Metal input")
    }

    fn metal_fwd(&self, x: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        let pipeline = load_pipeline(
            x.device(),
            file!(),
            include_str!("im2col.metal"),
            self.kernel,
        )?;
        dispatch(
            &pipeline,
            [(x, layout)],
            &self.grid,
            x.dtype(),
            self.shape.clone(),
            Grid::Linear(self.grid[0] as usize),
        )
    }
}

pub(super) fn finish(
    x: &Tensor,
    bias: Option<&Tensor>,
    axis: usize,
    act: Activation,
) -> Result<Tensor> {
    let Some(bias) = bias else {
        return act.forward(x);
    };
    let fused = match act {
        Activation::Identity => BiasActivation::Identity,
        Activation::Relu => BiasActivation::Relu,
        Activation::Silu => BiasActivation::Silu,
        Activation::Gelu => BiasActivation::Identity,
    };
    if let Some(result) = try_channel_bias_activation(x, bias, axis, fused) {
        return if matches!(act, Activation::Gelu) {
            act.forward(&result?)
        } else {
            result
        };
    }
    let mut shape = vec![1; x.rank()];
    shape[axis] = bias.dims1()?;
    act.forward(&x.broadcast_add(&bias.reshape(shape)?)?)
}

pub(super) fn try_conv2d(
    conv: &Conv2d,
    x: &Tensor,
    activation: Activation,
) -> Option<Result<Tensor>> {
    let cfg = conv.config();
    let (batch, channels, height, width) = x.dims4().ok()?;
    let (out_channels, inputs, kh, kw) = conv.weight().dims4().ok()?;
    if !x.device().is_metal()
        || !matches!(x.dtype(), DType::F32 | DType::F16)
        || !x.is_contiguous()
        || conv.weight().dtype() != x.dtype()
        || channels != inputs
        || kh != kw
        || cfg.groups != 1
        || cfg.dilation != 1
        || !(1..=2).contains(&cfg.stride)
        || cfg.padding > 1
    {
        return None;
    }
    let kernel = match (kh, x.dtype()) {
        (2, DType::F32) => "im2col_2x2",
        (3, DType::F32) => "im2col_3x3",
        (2, DType::F16) => "im2col_2x2_f16",
        (3, DType::F16) => "im2col_3x3_f16",
        _ => return None,
    };
    let out = |n: usize| Some(n.checked_add(2 * cfg.padding)?.checked_sub(kh)? / cfg.stride + 1);
    let (out_h, out_w) = (out(height)?, out(width)?);
    if batch == 0 || out_channels == 0 {
        return Some(Tensor::zeros(
            (batch, out_channels, out_h, out_w),
            x.dtype(),
            x.device(),
        ));
    }
    let pixels = out_h.checked_mul(out_w)?;
    let depth = channels.checked_mul(kh * kw)?;
    // A partial F32 GEMM reduction tile can round differently with the
    // transposed multiplication, including the deformation head's 258 inputs.
    if x.dtype() == DType::F32 && !depth.is_multiple_of(8) {
        return None;
    }
    let rows = batch.checked_mul(pixels)?.checked_mul(channels)?;
    let grid = [
        rows.try_into().ok()?,
        channels.try_into().ok()?,
        height.try_into().ok()?,
        width.try_into().ok()?,
        out_h.try_into().ok()?,
        out_w.try_into().ok()?,
        cfg.stride as u32,
        cfg.padding as u32,
    ];
    let op = Im2Col {
        kernel,
        shape: Shape::from((batch, depth, pixels)),
        grid,
    };
    Some((|| {
        let columns = x.apply_op1_no_bwd(&op)?;
        let weight = conv
            .weight()
            .reshape((out_channels, depth))?
            .broadcast_left(batch)?;
        let product = weight
            .matmul(&columns)?
            .reshape((batch, out_channels, out_h, out_w))?;
        finish(&product, conv.bias(), 1, activation)
    })())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::metal::offset_fixture;
    use candle_core::{Device, Module};
    use candle_nn::Conv2dConfig;

    #[test]
    fn native_half_convolutions_match_f32_with_offset_inputs() -> Result<()> {
        use super::super::dw_conv2d::FastConv2d;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let channels = 3;
        let x = offset_fixture((2, channels, 9, 11), DType::F16, |i| {
            (i % 23) as f32 / 32. - 0.25
        })?;
        let mx = x.to_device(&dev)?;
        assert_eq!(mx.layout().start_offset(), 1);
        let bias = offset_fixture(channels, DType::F16, |i| i as f32 / 16. - 0.125)?;
        let x32 = x.to_dtype(DType::F32)?;
        for kernel in [2, 3] {
            for groups in [1, channels] {
                let w = offset_fixture(
                    (channels, channels / groups, kernel, kernel),
                    DType::F16,
                    |i| (i % 19) as f32 / 16. - 0.5,
                )?;
                for (stride, padding) in [(1, 0), (1, 1), (2, 0), (2, 1)] {
                    let cfg = Conv2dConfig {
                        groups,
                        stride,
                        padding,
                        ..Default::default()
                    };
                    for b in [Some(&bias), None] {
                        let cpu = Conv2d::new(
                            w.to_dtype(DType::F32)?,
                            b.map(|b| b.to_dtype(DType::F32)).transpose()?,
                            cfg,
                        );
                        let metal = Conv2d::new(
                            w.to_device(&dev)?,
                            b.map(|b| b.to_device(&dev)).transpose()?,
                            cfg,
                        );
                        let fast = FastConv2d::new(metal.clone())
                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                        for act in [Activation::Identity, Activation::Relu, Activation::Silu] {
                            let y = if groups == 1 {
                                try_conv2d(&metal, &mx, act).expect("native F16 im2col")?
                            } else {
                                fast.forward_with_act(&mx, act)?
                            };
                            assert_eq!(y.dtype(), DType::F16);
                            let reference = act.forward(&cpu.forward(&x32)?)?;
                            let err = (y.to_device(&Device::Cpu)?.to_dtype(DType::F32)?
                                - reference)?
                                .abs()?
                                .max_all()?
                                .to_scalar::<f32>()?;
                            assert!(
                                err < 5e-3,
                                "kernel {kernel}, stride {stride}, groups {groups}, {act:?}: {err}"
                            );
                        }
                        let empty = Tensor::zeros((0, channels, 9, 11), DType::F16, &dev)?;
                        assert_eq!(
                            fast.forward_with_act(&empty, Activation::Relu)?.dims(),
                            [
                                0,
                                channels,
                                (9 + 2 * padding - kernel) / stride + 1,
                                (11 + 2 * padding - kernel) / stride + 1
                            ]
                        );
                    }
                }
            }
        }
        dev.synchronize()
    }
    #[test]
    fn metal_packed_convolutions_match_eager() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let x = offset_fixture((2, 8, 9, 11), DType::F32, |i| (i % 23) as f32 / 16. - 0.5)?;
        let mx = x.to_device(&device)?;
        assert_eq!(mx.layout().start_offset(), 1);
        for kernel in [2, 3] {
            let weight = offset_fixture((5, 8, kernel, kernel), DType::F32, |i| {
                (i % 13) as f32 / 8. - 0.5
            })?;
            let bias = offset_fixture(5, DType::F32, |i| (i + 1) as f32 / 16.)?;
            for (stride, padding) in [(1, 0), (1, 1), (2, 0), (2, 1)] {
                let cfg = Conv2dConfig {
                    stride,
                    padding,
                    ..Default::default()
                };
                for b in [Some(&bias), None] {
                    let cpu = Conv2d::new(weight.clone(), b.cloned(), cfg);
                    let conv = Conv2d::new(
                        weight.to_device(&device)?,
                        b.map(|t| t.to_device(&device)).transpose()?,
                        cfg,
                    );
                    for act in [Activation::Identity, Activation::Relu, Activation::Silu] {
                        let actual = try_conv2d(&conv, &mx, act)
                            .unwrap()?
                            .to_device(&Device::Cpu)?;
                        let native = act.forward(&conv.forward(&mx)?)?.to_device(&Device::Cpu)?;
                        let expected = act.forward(&cpu.forward(&x)?)?;
                        assert_eq!(actual.dims(), expected.dims());
                        assert_eq!(
                            actual.flatten_all()?.to_vec1::<f32>()?,
                            native.flatten_all()?.to_vec1::<f32>()?
                        );
                        assert!((actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()? < 2e-5);
                    }
                    let empty = Tensor::zeros((0, 8, 9, 11), DType::F32, &device)?;
                    let out = try_conv2d(&conv, &empty, Activation::Identity).unwrap()?;
                    assert_eq!(
                        out.dims(),
                        &[
                            0,
                            5,
                            (9 + 2 * padding - kernel) / stride + 1,
                            (11 + 2 * padding - kernel) / stride + 1
                        ]
                    );
                }
            }
        }
        device.synchronize()
    }
    #[test]
    fn metal_regular_convolution_falls_back_for_partial_tiles_and_strided_inputs() -> Result<()> {
        use super::super::dw_conv2d::FastConv2d;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for channels in [3, 8] {
            let weight =
                offset_fixture((5, channels, 3, 3), DType::F32, |i| (i as f32 / 23.).cos())?
                    .to_device(&dev)?;
            let x = offset_fixture((1, channels, 7, 9), DType::F32, |i| (i as f32 / 11.).sin())?
                .to_device(&dev)?;
            let conv = Conv2d::new(weight, None, Conv2dConfig::default());
            let fast = FastConv2d::new(conv.clone())
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            let view = if channels == 3 { x } else { x.transpose(2, 3)? };
            assert!(try_conv2d(&conv, &view, Activation::Relu).is_none());
            assert_eq!(
                fast.forward_with_act(&view, Activation::Relu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                conv.forward(&view)?
                    .relu()?
                    .flatten_all()?
                    .to_vec1::<f32>()?
            );
        }
        dev.synchronize()
    }

    #[test]
    fn metal_padded_empty_convolutions_return_activated_bias() -> Result<()> {
        use super::super::dw_conv2d::FastConv2d;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let empty = Tensor::from_slice(&[1f32], 1, &dev)?.narrow(0, 1, 0)?;
        assert_eq!(empty.layout().start_offset(), 1);
        let bias = [-1f32, 2., -3., 4., -5., 6., -7., 8.];
        let expected: Vec<_> = bias.iter().flat_map(|v| [v.max(0.); 4]).collect();
        for groups in [1, 8] {
            let conv = Conv2d::new(
                Tensor::ones((8, 8 / groups, 2, 2), DType::F32, &dev)?,
                Some(Tensor::from_slice(&bias, 8, &dev)?),
                Conv2dConfig {
                    padding: 1,
                    groups,
                    ..Default::default()
                },
            );
            let fast = FastConv2d::new(conv).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            for (h, w) in [(0, 3), (3, 0)] {
                let x = empty.reshape((1, 8, h, w))?;
                let out = fast.forward_with_act(&x, Activation::Relu)?;
                assert_eq!(out.dims(), [1, 8, h + 1, w + 1]);
                assert_eq!(out.flatten_all()?.to_vec1::<f32>()?, expected);
            }
        }
        dev.synchronize()
    }

    #[test]
    fn metal_pointwise_and_depthwise_activation_parity() -> Result<()> {
        use super::super::dw_conv2d::FastConv2d;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for (kernel, groups, stride, padding) in
            [(1, 1, 1, 0), (3, 3, 1, 1), (3, 3, 2, 0), (2, 3, 2, 1)]
        {
            let cfg = Conv2dConfig {
                groups,
                stride,
                padding,
                ..Default::default()
            };
            let x = offset_fixture((2, 3, 11, 9), DType::F32, |i| (i % 31) as f32 / 16. - 1.)?;
            let w = offset_fixture((3, 3 / groups, kernel, kernel), DType::F32, |i| {
                (i % 19) as f32 / 8. - 1.
            })?;
            let bias = offset_fixture(3, DType::F32, |i| i as f32 / 8.)?;
            for b in [Some(&bias), None] {
                let cpu = Conv2d::new(w.clone(), b.cloned(), cfg);
                let conv = Conv2d::new(
                    w.to_device(&dev)?,
                    b.map(|t| t.to_device(&dev)).transpose()?,
                    cfg,
                );
                let fast =
                    FastConv2d::new(conv).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let mx = x.to_device(&dev)?;
                for act in [Activation::Identity, Activation::Relu, Activation::Silu] {
                    let out = fast.forward_with_act(&mx, act)?;
                    let eager = act.forward(&fast.forward(&mx)?)?;
                    assert_eq!(
                        out.flatten_all()?.to_vec1::<f32>()?,
                        eager.flatten_all()?.to_vec1::<f32>()?
                    );
                    assert!(
                        (out.to_device(&Device::Cpu)? - act.forward(&cpu.forward(&x)?)?)?
                            .abs()?
                            .max_all()?
                            .to_scalar::<f32>()?
                            < 2e-5
                    );
                    let empty = Tensor::zeros((0, 3, 11, 9), DType::F32, &dev)?;
                    assert_eq!(fast.forward_with_act(&empty, act)?.dim(0)?, 0);
                }
            }
        }
        dev.synchronize()
    }
}
