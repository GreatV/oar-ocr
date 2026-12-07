//! Contiguous F32 patch packing for the regular HGNet and FPN convolutions.

use crate::runtime::layers::add_channel_bias;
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
            DType::F32,
            self.shape.clone(),
            Grid::Linear(self.grid[0] as usize),
        )
    }
}

pub(super) fn try_conv2d(conv: &Conv2d, x: &Tensor) -> Option<Result<Tensor>> {
    let cfg = conv.config();
    let (batch, channels, height, width) = x.dims4().ok()?;
    let (out_channels, inputs, kh, kw) = conv.weight().dims4().ok()?;
    if !x.device().is_metal()
        || x.dtype() != DType::F32
        || !x.is_contiguous()
        || conv.weight().dtype() != DType::F32
        || channels != inputs
        || kh != kw
        || cfg.groups != 1
        || cfg.dilation != 1
        || !(1..=2).contains(&cfg.stride)
        || cfg.padding > 1
    {
        return None;
    }
    let kernel = match kh {
        2 => "im2col_2x2",
        3 => "im2col_3x3",
        _ => return None,
    };
    let out = |n: usize| Some(n.checked_add(2 * cfg.padding)?.checked_sub(kh)? / cfg.stride + 1);
    let (out_h, out_w) = (out(height)?, out(width)?);
    let pixels = out_h.checked_mul(out_w)?;
    let depth = channels.checked_mul(kh * kw)?;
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
        shape: Shape::from((batch, pixels, depth)),
        grid,
    };
    Some((|| {
        let columns = x.apply_op1_no_bwd(&op)?;
        // Preserve Candle's (B, OH*OW, C*KH*KW) x W^T GEMM and F32 rounding.
        let weight = conv
            .weight()
            .reshape((out_channels, depth))?
            .t()?
            .broadcast_left(batch)?;
        let product = columns.matmul(&weight)?;
        let out = match conv.bias() {
            Some(bias) => add_channel_bias(&product, bias)?,
            None => product,
        };
        out.transpose(1, 2)?
            .contiguous()?
            .reshape((batch, out_channels, out_h, out_w))
    })())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::metal::offset_fixture;
    use candle_core::{Device, Module};
    use candle_nn::Conv2dConfig;

    #[test]
    fn metal_packed_convolutions_match_eager() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let x = offset_fixture((2, 3, 9, 11), DType::F32, |i| (i % 23) as f32 / 16. - 0.5)?;
        let mx = x.to_device(&device)?;
        assert_eq!(mx.layout().start_offset(), 1);
        for kernel in [2, 3] {
            let weight = offset_fixture((5, 3, kernel, kernel), DType::F32, |i| {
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
                    let actual = try_conv2d(&conv, &mx).unwrap()?.to_device(&Device::Cpu)?;
                    for expected in [
                        cpu.forward(&x)?,
                        conv.forward(&mx)?.to_device(&Device::Cpu)?,
                    ] {
                        assert_eq!(actual.dims(), expected.dims());
                        assert_eq!(
                            actual.flatten_all()?.to_vec1::<f32>()?,
                            expected.flatten_all()?.to_vec1::<f32>()?
                        );
                    }
                    let empty = Tensor::zeros((0, 3, 9, 11), DType::F32, &device)?;
                    let out = try_conv2d(&conv, &empty).unwrap()?;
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
}
