//! `VenusOCRImageProcessor`: smart resize, torchvision bicubic resampling, fused normalization and row-major
//! patches.

use super::MODEL_NAME;
use super::config::VenusOcrImageConfig;
use crate::error::Error;
use crate::runtime::errors::candle_to_ocr_processing;
use crate::runtime::image::torch_bicubic_aa_resize;
use candle_core::{DType, Device, Tensor};
use image::RgbImage;
use std::borrow::Cow;

/// `smart_resize` of `image_processing_venusocr.py`: sides shorter than `factor` are first scaled up to it, the
/// size is rounded to multiples of `factor` (ties to even), then scaled into `[min_pixels, max_pixels]` keeping at
/// least one `factor` per side. Returns `(height, width)`.
pub(crate) fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32), Error> {
    if factor == 0 || height == 0 || width == 0 {
        return Err(Error::InvalidInput {
            message: format!("{MODEL_NAME}: cannot resize {width}x{height} by factor {factor}"),
        });
    }
    let factor = f64::from(factor);
    let (mut height, mut width) = (f64::from(height), f64::from(width));
    if height < factor {
        width = (width * factor / height).round_ties_even();
        height = factor;
    }
    if width < factor {
        height = (height * factor / width).round_ties_even();
        width = factor;
    }
    if height.max(width) / height.min(width) > 200. {
        return Err(Error::InvalidInput {
            message: format!(
                "{MODEL_NAME}: absolute aspect ratio must be smaller than 200, got {:.3}",
                height.max(width) / height.min(width)
            ),
        });
    }
    let mut h_bar = (height / factor).round_ties_even() * factor;
    let mut w_bar = (width / factor).round_ties_even() * factor;
    if h_bar * w_bar > f64::from(max_pixels) {
        let beta = (height * width / f64::from(max_pixels)).sqrt();
        h_bar = factor.max((height / beta / factor).floor() * factor);
        w_bar = factor.max((width / beta / factor).floor() * factor);
    } else if h_bar * w_bar < f64::from(min_pixels) {
        let beta = (f64::from(min_pixels) / (height * width)).sqrt();
        h_bar = (height * beta / factor).ceil() * factor;
        w_bar = (width * beta / factor).ceil() * factor;
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// One image ready for the vision tower.
pub(crate) struct VenusOcrImage {
    /// `(grid_h * grid_w, channels, patch, patch)` pixel patches in row-major grid order.
    pub(crate) pixel_values: Tensor,
    /// Patch grid `(1, grid_h, grid_w)`.
    pub(crate) grid_thw: (usize, usize, usize),
}

/// The resized `(height, width)` of an image under `min_pixels..=max_pixels`.
pub(crate) fn resized_size(
    image: &RgbImage,
    cfg: &VenusOcrImageConfig,
    (min_pixels, max_pixels): (u32, u32),
) -> Result<(u32, u32), Error> {
    let factor = u32::try_from(cfg.patch_size * cfg.merge_size).unwrap_or(u32::MAX);
    smart_resize(
        image.height(),
        image.width(),
        factor,
        min_pixels,
        max_pixels,
    )
}

pub(crate) fn preprocess(
    image: &RgbImage,
    cfg: &VenusOcrImageConfig,
    pixels: (u32, u32),
    device: &Device,
    dtype: DType,
) -> Result<VenusOcrImage, Error> {
    let (height, width) = resized_size(image, cfg, pixels)?;
    let resized = if (width, height) == image.dimensions() {
        Cow::Borrowed(image)
    } else {
        Cow::Owned(torch_bicubic_aa_resize(image, width, height)?)
    };
    let patch = cfg.patch_size;
    let (grid_h, grid_w) = (height as usize / patch, width as usize / patch);
    // Transformers fuses rescale into normalization: (x - mean / factor) / (std / factor) in f32, with the fused
    // mean and std computed in double precision.
    let scale: [(f32, f32); 3] = std::array::from_fn(|c| {
        (
            (cfg.image_mean[c] * (1. / cfg.rescale_factor)) as f32,
            (cfg.image_std[c] * (1. / cfg.rescale_factor)) as f32,
        )
    });
    let raw = resized.as_raw();
    let row = width as usize * 3;
    let mut values = Vec::with_capacity(grid_h * grid_w * 3 * patch * patch);
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            for (c, &(mean, std)) in scale.iter().enumerate() {
                for py in 0..patch {
                    let start = (gy * patch + py) * row + gx * patch * 3 + c;
                    values
                        .extend((0..patch).map(|px| (f32::from(raw[start + px * 3]) - mean) / std));
                }
            }
        }
    }
    let error = |e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            format!("{MODEL_NAME}: pixel patches"),
            e,
        )
    };
    let pixel_values = Tensor::from_vec(values, (grid_h * grid_w, 3, patch, patch), device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(error)?;
    Ok(VenusOcrImage {
        pixel_values,
        grid_thw: (1, grid_h, grid_w),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_the_reference_processor() {
        // Reference: `smart_resize` of image_processing_venusocr.py. 350 / 28 = 12.5 rounds half to even; short
        // sides scale up to 28 first; small and large images scale into the pixel bounds; a strip shrunk below
        // one factor keeps it.
        for ((height, width, min, max), expected) in [
            ((350, 630, 112_896, 1_003_520), (336, 616)),
            ((22, 500, 112_896, 1_003_520), (84, 1624)),
            ((100, 200, 147_384, 1_605_632), (280, 560)),
            ((3000, 2000, 147_384, 1_605_632), (1540, 1008)),
            ((28, 5000, 112_896, 784), (28, 364)),
        ] {
            assert_eq!(
                smart_resize(height, width, 28, min, max).unwrap(),
                expected,
                "{height}x{width}"
            );
        }
        assert!(smart_resize(10, 3000, 28, 112_896, 1_003_520).is_err());
    }
}
