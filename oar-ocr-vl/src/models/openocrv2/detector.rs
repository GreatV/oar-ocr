//! HGNetV2-B4 truncated at stride 16, with modulated deformable adapters.
use crate::Result;
use crate::backbones::hgnetv2::{FastConv2d, HgStage, HgStem, load_folded_conv};
use crate::runtime::image::{image_to_chw, pil_bilinear_resize};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder, conv2d, ops::sigmoid};
use image::RgbImage;

use super::geometry::{Detection, decode};

struct Adapter {
    reduce: FastConv2d,
    offsets: Conv2d,
    project: FastConv2d,
    expand: FastConv2d,
}

impl Adapter {
    fn load(c: usize, v: VarBuilder) -> Result<Self> {
        let d = c / 4;
        let folded = |input, output, k, name, bn| {
            load_folded_conv(
                input,
                output,
                k,
                Conv2dConfig::default(),
                1e-5,
                v.pp(name),
                v.pp(bn),
            )
        };
        Ok(Self {
            reduce: folded(c, d, 1, "reduce", "bn1")?,
            offsets: conv2d(
                d,
                54,
                3,
                Conv2dConfig {
                    padding: 1,
                    ..Default::default()
                },
                v.pp("dcn.conv_offset"),
            )?,
            project: folded(d, d, 3, "dcn", "bn2")?,
            expand: folded(d, c, 1, "expand", "bn3")?,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let x = input.apply(&self.reduce)?.relu()?;
        let columns = sample(&x, &x.apply(&self.offsets)?)?;
        let conv = self.project.conv();
        let d = x.dim(1)?;
        // Each column already contains the nine sampled values per channel.
        // Project directly without asking the convolution backend to unfold it again.
        let kernel = conv.weight().reshape((d, d * 9))?;
        let mut y = kernel
            .matmul(&columns.reshape((d * 9, ()))?)?
            .reshape(x.shape())?;
        if let Some(b) = conv.bias() {
            y = y.broadcast_add(&b.reshape((1, d, 1, 1))?)?;
        }
        Ok((input + y.relu()?.apply(&self.expand)?)?)
    }
}

// One page, two offset groups. Pad by one zero on each side so samples
// outside the map interpolate against zero, including fractional offsets.
fn sample(x: &Tensor, offsets: &Tensor) -> Result<Tensor> {
    let (_, c, h, w) = x.dims4()?;
    let device = x.device();
    let features = x
        .pad_with_zeros(2, 1, 1)?
        .pad_with_zeros(3, 1, 1)?
        .reshape((2, c / 2, h + 2, w + 2))?
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .reshape(((), c / 2))?;
    let base = Tensor::new(&[0., ((h + 2) * (w + 2)) as f32], device)?.reshape((2, 1, 1))?;
    let rows = Tensor::arange(0f32, h as f32, device)?.reshape((1, h, 1))?;
    let cols = Tensor::arange(0f32, w as f32, device)?.reshape((1, 1, w))?;
    // The first 36 channels are interleaved (dy,dx) per tap, then 18 masks.
    let delta = offsets.narrow(1, 0, 36)?.reshape((2, 18, h, w))?;
    let masks = sigmoid(&offsets.narrow(1, 36, 18)?.reshape((2, 9, h, w))?)?;
    let mut taps = Vec::with_capacity(9);
    for tap in 0..9 {
        let coords = |axis: usize, grid: &Tensor, start: usize, bound: usize| -> Result<_> {
            let shifts = delta.narrow(1, 2 * tap + axis, 1)?.squeeze(1)?;
            let pos =
                (shifts.broadcast_add(grid)? + start as f64)?.clamp(0f32, (bound + 1) as f32)?;
            let lo = pos.floor()?.minimum(bound as f32)?;
            let frac = (&pos - &lo)?;
            Ok((lo, frac))
        };
        let (y, fy) = coords(0, &rows, tap / 3, h)?;
        let (x, fx) = coords(1, &cols, tap % 3, w)?;
        let start = ((y * (w + 2) as f64)? + x)?
            .broadcast_add(&base)?
            .flatten_all()?;
        let fetch = |n: usize| -> Result<_> {
            Ok(features.index_select(&(&start + n as f64)?.to_dtype(DType::U32)?, 0)?)
        };
        let lerp = |a: Tensor, b: Tensor, t: &Tensor| -> Result<_> {
            Ok((&a + (&b - &a)?.broadcast_mul(&t.reshape(((), 1))?)?)?)
        };
        let a = lerp(fetch(0)?, fetch(1)?, &fx)?;
        let b = lerp(fetch(w + 2)?, fetch(w + 3)?, &fx)?;
        let mask = masks.narrow(1, tap, 1)?.reshape(((), 1))?;
        taps.push(lerp(a, b, &fy)?.broadcast_mul(&mask)?);
    }
    Ok(Tensor::stack(&taps, 2)?
        .reshape((2, h * w, c / 2, 9))?
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .reshape((1, c * 9, h, w))?)
}

/// Standalone OpenOCRv2 contour detector.
pub struct Detector {
    stem: HgStem,
    stages: [HgStage; 3],
    adapters: [Adapter; 2],
    lateral: FastConv2d,
    projection: Conv2d,
    head: [Conv2d; 2],
    dense: Conv2d,
    sparse: Conv2d,
    coeff: Conv2d,
    basis: Tensor,
    device: Device,
}

impl Detector {
    /// Load only the detector from the OpenOCRv2 repository root.
    pub fn from_dir(dir: impl AsRef<std::path::Path>, device: Device) -> Result<Self> {
        let v = crate::runtime::checkpoint::load_safetensors(
            &[dir.as_ref().join("det/model.safetensors")],
            DType::F32,
            &device,
        )?;

        let features = v.clone().rename_f(|name| {
            format!(
                "model.backbone.features.{}",
                name.replace(".convolution.", ".conv.")
                    .replace(".normalization.", ".bn.")
            )
        });
        let stage = |i| HgStage::load(i, 1e-5, features.pp(format!("stages_{i}")));
        let adapter =
            |i, d| Adapter::load(d, v.pp(format!("model.backbone.dcn_adapters.stages_{i}")));
        let conv = |input, out, name| {
            conv2d(
                input,
                out,
                3,
                Conv2dConfig {
                    padding: 1,
                    ..Default::default()
                },
                v.pp(format!("model.{name}")),
            )
        };
        Ok(Self {
            stem: HgStem::load(1e-5, features.pp("stem"))?,
            stages: [stage(0)?, stage(1)?, stage(2)?],
            adapters: [adapter(1, 512)?, adapter(2, 1024)?],
            lateral: FastConv2d::new(conv2d(
                1024,
                256,
                1,
                Default::default(),
                v.pp("model.neck.lateral_convs.0.conv"),
            )?)?,
            projection: conv(256, 256, "neck.fpn_convs.0.conv")?,
            head: [
                conv(256, 32, "bbox_head.cls_convs.0.conv")?,
                conv(32, 32, "bbox_head.cls_convs.1.conv")?,
            ],
            dense: conv(32, 1, "bbox_head.out_conv_cls_dense")?,
            sparse: conv(32, 1, "bbox_head.out_conv_cls_sparse")?,
            coeff: conv(32, 14, "bbox_head.out_conv_reg_sparse")?,
            basis: v.get((14, 28), "basis")?,
            device: v.device().clone(),
        })
    }
    /// Detect text contours using the 1600-pixel square canvas.
    pub fn detect(&self, image: &RgbImage) -> Result<Vec<Detection>> {
        let size = 1600usize;
        let (w, h) = image.dimensions();
        if w < 2 || h < 2 {
            return Err(crate::Error::invalid_input(
                "OpenOCRv2 needs an image of at least 2 by 2 pixels",
            ));
        }
        let scale = size as f64 / w.max(h) as f64;
        let [cw, ch] = [w, h].map(|d| ((d as f64 * scale).round_ties_even() as usize).max(1));
        let resized = pil_bilinear_resize(image, cw as u32, ch as u32)?;
        let data = image_to_chw(
            &resized,
            &[123.675, 116.28, 103.53],
            &[58.395, 57.12, 57.375],
            None,
        );
        let input = Tensor::from_vec(data, (1, 3, ch, cw), &self.device)?
            .pad_with_zeros(2, 0, size - ch)?
            .pad_with_zeros(3, 0, size - cw)?;
        let mut x = self.stages[0].forward(&self.stem.forward(&input)?)?;
        for (stage, adapter) in self.stages[1..].iter().zip(&self.adapters) {
            x = adapter.forward(&stage.forward(&x)?)?;
        }
        let x = x
            .apply(&self.lateral)?
            .apply(&self.projection)?
            .upsample_bilinear2d(size / 4, size / 4, false)?;
        let x = x
            .apply(&self.head[0])?
            .relu()?
            .apply(&self.head[1])?
            .relu()?;
        let scores = (sigmoid(&x.apply(&self.dense)?)? * sigmoid(&x.apply(&self.sparse)?)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let coefficients = x.apply(&self.coeff)?.reshape((14, ()))?.t()?.contiguous()?;
        decode(
            &scores,
            &coefficients,
            &self.basis,
            size / 4,
            [cw, ch],
            [w, h],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deformable_sampling_uses_grouped_interleaved_offsets_and_zero_padding() -> Result<()> {
        let x = Tensor::new(&[1f32, 3., 5., 7.], &Device::Cpu)?.reshape((1, 2, 1, 2))?;
        let mut offsets = vec![0f32; 108];
        offsets[9 * 2] = 0.5; // horizontal half-pixel shift at first group's center
        offsets[(18 + 8) * 2] = -0.5; // second group, up into padding
        let offsets = Tensor::from_vec(offsets, (1, 54, 1, 2), &Device::Cpu)?;
        let columns = sample(&x, &offsets)?.reshape((18, 2))?.to_vec2::<f32>()?;
        assert_eq!(columns[4], [1., 1.5]);
        assert_eq!(columns[13], [1.25, 3.5]);
        Ok(())
    }
}
