//! The packed page tensor carries separate padded and visible image dimensions.
use crate::Error;
use crate::runtime::image::{
    image_to_merge_grouped_patches, pil_bilinear_resize, pil_box_resize, round_up_to_multiple,
};
use candle_core::{DType, Device, Tensor};
use image::{Rgb, RgbImage, imageops};

#[derive(serde::Deserialize)]
pub(super) struct ProcessorConfig {
    final_size: [u32; 2],
    image_mean: [f32; 3],
    image_std: [f32; 3],
    rescale_factor: f32,
}
pub(super) struct Page {
    pub patches: Tensor,
    pub rows: usize,
    pub cols: usize,
    pub height: usize,
    pub width: usize,
}

impl Page {
    pub fn prepare(
        image: &RgbImage,
        config: &ProcessorConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, Error> {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return Err(Error::invalid_input(
                "Nemotron Parse requires a nonempty image",
            ));
        }
        let aspect = width as f64 / height as f64;
        let (mut w, mut h) = (width, height);
        let [max_height, max_width] = config.final_size;
        if h > max_height {
            h = max_height;
            w = (h as f64 * aspect) as u32;
        }
        if w > max_width {
            w = max_width;
            h = (w as f64 / aspect) as u32;
        }
        let (h, w) = (h.max(1), w.max(1));
        let (ph, pw) = (round_up_to_multiple(h, 16), round_up_to_multiple(w, 64));
        let mut canvas = RgbImage::from_pixel(pw, ph, Rgb([255; 3]));
        if (w, h) == image.dimensions() {
            imageops::replace(&mut canvas, image, 0, 0);
        } else {
            imageops::replace(&mut canvas, &pil_bilinear_resize(image, w, h)?, 0, 0);
        }
        let data = image_to_merge_grouped_patches(
            &canvas,
            &config.image_mean,
            &config.image_std,
            Some(config.rescale_factor),
            16,
            1,
            1,
        );
        let (rows, cols) = ((ph / 16) as usize, (pw / 16) as usize);
        let patches = Tensor::from_vec(data, (rows * cols, 768), device)
            .and_then(|p| p.to_dtype(dtype))
            .map_err(super::infer)?;
        Ok(Self {
            patches,
            rows,
            cols,
            height: h as usize,
            width: w as usize,
        })
    }
}

/// The OpenThai 2.1 blank-sheet test (`is_blank_page`). Only light pages are judged (median grey at least 160).
/// The page is scaled to 1000 px, and a pixel is ink when it differs by more than 25 grey levels from a 1/16-scale
/// background. Ignoring a 6% band on each side, the page is blank when less than 5e-5 of it is ink.
pub(super) fn is_blank_page(image: &RgbImage) -> Result<bool, Error> {
    // An empty image goes on to the encoder's own input error.
    if image.width() == 0 || image.height() == 0 {
        return Ok(false);
    }
    // Pillow's `convert("L")`, kept in three equal channels for the shared resampler.
    let grey = RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b] = image[(x, y)].0.map(u32::from);
        let l = ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16) as u8;
        Rgb([l, l, l])
    });
    let (w, h) = grey.dimensions();
    let s = 1000. / f64::from(w.max(h));
    let grey = if s < 1. {
        let side = |v: u32| ((f64::from(v) * s).round_ties_even() as u32).max(1);
        pil_bilinear_resize(&grey, side(w), side(h))?
    } else {
        grey
    };
    let (w, h) = grey.dimensions();
    let background = pil_bilinear_resize(
        &pil_box_resize(&grey, (w / 16).max(1), (h / 16).max(1))?,
        w,
        h,
    )?;
    let band = |v: u32| (0.06 * f64::from(v)).round_ties_even() as u32;
    let (mx, my) = (band(w), band(h));
    // NumPy's `[m:v - m or None]`.
    let end = |v: u32, m: u32| if v == m { v } else { v.saturating_sub(m) };
    let (xs, ys) = (mx..end(w, mx), my..end(h, my));
    if xs.is_empty() || ys.is_empty() {
        return Ok(true);
    }
    let mut histogram = [0usize; 256];
    let mut ink = 0usize;
    for y in ys.clone() {
        for x in xs.clone() {
            let (a, b) = (grey[(x, y)][0], background[(x, y)][0]);
            histogram[usize::from(a)] += 1;
            ink += usize::from(a.abs_diff(b) > 25);
        }
    }
    let count = xs.len() * ys.len();
    let nth = |k: usize| {
        let mut seen = 0;
        histogram
            .iter()
            .position(|&n| {
                seen += n;
                seen > k
            })
            .unwrap_or(255) as f64
    };
    let median = if count % 2 == 1 {
        nth(count / 2)
    } else {
        (nth(count / 2 - 1) + nth(count / 2)) / 2.
    };
    if median < 160. {
        return Ok(false);
    }
    Ok((ink as f64 / count as f64) < 5e-5)
}
