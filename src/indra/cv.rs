//! The OpenCV operations Indra OCR's reference pipeline uses, on grayscale
//! planes: the gray conversion of `imread`, `resize` with `INTER_LINEAR` and `INTER_AREA`,
//! `warpAffine` rotations, and quarter turns.
//!
//! The models were trained on crops made by OpenCV, so these reproduce its
//! arithmetic (fixed-point linear coefficients, area tables, round half to
//! even) rather than approximating it with the `image` crate's filters.

use image::{GrayImage, RgbImage};
use rayon::prelude::*;

/// RGB to gray as the reference reads a color PNG (`cv2.imread` with
/// `IMREAD_GRAYSCALE`, which lets libpng convert): 0.299 / 0.587 / 0.114 in
/// 15-bit fixed point, truncated, with gray pixels passed through.
pub(crate) fn rgb_to_gray(image: &RgbImage) -> GrayImage {
    let (w, h) = image.dimensions();
    let mut gray = GrayImage::new(w, h);
    let width = (w as usize).max(1);
    gray.par_chunks_mut(width)
        .zip(image.as_raw().as_chunks::<3>().0.par_chunks(width))
        .for_each(|(dst, src)| {
            for (v, &[r, g, b]) in dst.iter_mut().zip(src) {
                *v = ((r as u32 * 9797 + g as u32 * 19234 + b as u32 * 3737) >> 15) as u8;
            }
        });
    gray
}

pub(crate) use crate::processors::raster::{Interp, resize, rotation_matrix};
fn sat_u8(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// `cv2.invertAffineTransform`.
fn inverse_rotation(w: usize, h: usize, degrees: f64) -> [f32; 6] {
    let m = rotation_matrix(w as f64 / 2.0, h as f64 / 2.0, degrees);
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    [
        a11,
        a12,
        -a11 * m[2] - a12 * m[5],
        a21,
        a22,
        -a21 * m[2] - a22 * m[5],
    ]
    .map(|v| v as f32)
}

// Both sinks consume the same rounded pixels: coordinate arithmetic,
// interpolation order, border handling and saturation stay in one place.
#[inline(always)]
fn warp_row(
    src: &[u8],
    w: usize,
    h: usize,
    im: &[f32; 6],
    y: usize,
    replicate: bool,
    mut put: impl FnMut(usize, u8),
) {
    let at = |x: i64, y: i64| {
        if replicate {
            src[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize]
        } else if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            0
        } else {
            src[y as usize * w + x as usize]
        }
    };
    let yf = y as f32;
    let (bx, by) = (yf * im[1] + im[2], yf * im[4] + im[5]);
    let coords = |x: usize| ((x as f32).mul_add(im[0], bx), (x as f32).mul_add(im[3], by));
    let interior = |(x, y)| x >= 0.0 && y >= 0.0 && x < (w - 1) as f32 && y < (h - 1) as f32;
    for start in (0..w).step_by(32) {
        let end = (start + 32).min(w);
        // Affine coordinates are monotone across a row. Check the endpoints once.
        let (first, last) = (coords(start), coords(end - 1));
        if !replicate
            && (first.0.max(last.0) <= -1.0
                || first.1.max(last.1) <= -1.0
                || first.0.min(last.0) >= w as f32
                || first.1.min(last.1) >= h as f32)
        {
            // The zero-initialized plane and the row-sum sink both ignore zeros.
            continue;
        }
        if interior(first) && interior(last) {
            for x in start..end {
                let (sx, sy) = coords(x);
                let (ix, iy) = (sx as usize, sy as usize);
                let i = iy * w + ix;
                let pixels = [src[i], src[i + 1], src[i + w], src[i + w + 1]];
                put(x, interpolate(pixels, sx - ix as f32, sy - iy as f32));
            }
        } else {
            for x in start..end {
                let (sx, sy) = coords(x);
                let (ix, iy) = (sx.floor() as i64, sy.floor() as i64);
                put(
                    x,
                    interpolate(
                        [
                            at(ix, iy),
                            at(ix + 1, iy),
                            at(ix, iy + 1),
                            at(ix + 1, iy + 1),
                        ],
                        sx - ix as f32,
                        sy - iy as f32,
                    ),
                );
            }
        }
    }
}

#[inline(always)]
fn interpolate(pixels: [u8; 4], fx: f32, fy: f32) -> u8 {
    if pixels == [0; 4] {
        return 0;
    }
    let [a, b, c, d] = pixels.map(f32::from);
    let top = a + fx * (b - a);
    let bottom = c + fx * (d - c);
    sat_u8(top + fy * (bottom - top))
}

/// Integer row sums of the zero-bordered rotation, without storing its pixels.
pub(super) fn rotated_row_sums(src: &GrayImage, degrees: f64) -> Vec<i64> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let im = inverse_rotation(w, h, degrees);
    if degrees == 0.0 && w != 0 {
        return src
            .as_raw()
            .chunks_exact(w)
            .take(h)
            .map(|row| row.iter().map(|&v| i64::from(v)).sum())
            .collect();
    }
    // Angles already run in parallel. Keep each profile on one worker.
    #[inline(always)]
    fn sums(src: &[u8], w: usize, h: usize, im: &[f32; 6]) -> Vec<i64> {
        let mut rows = Vec::with_capacity(h);
        for y in 0..h {
            let mut sum = 0;
            warp_row(src, w, h, im, y, false, |_, v| sum += i64::from(v));
            rows.push(sum);
        }
        rows
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        unsafe fn sums_fma(src: &[u8], w: usize, h: usize, im: &[f32; 6]) -> Vec<i64> {
            sums(src, w, h, im)
        }
        // SAFETY: the CPU supports FMA. Both paths use the same fused coordinate rounding.
        return unsafe { sums_fma(src.as_raw(), w, h, &im) };
    }
    sums(src.as_raw(), w, h, &im)
}

/// Rotate about the page center, replicating edges for OCR or using zero ink outside the page.
pub(super) fn rotate(src: &GrayImage, degrees: f64, replicate: bool) -> GrayImage {
    let (w, h) = src.dimensions();
    let (width, height) = (w as usize, h as usize);
    let im = inverse_rotation(width, height, degrees);
    let mut out = GrayImage::new(w, h);
    out.par_chunks_mut(width.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            warp_row(src.as_raw(), width, height, &im, y, replicate, |x, v| {
                row[x] = v
            });
        });
    out
}

/// `np.rot90(img, -k)`: `k` quarter turns clockwise.
pub(crate) fn rot90_cw(src: &GrayImage, k: u32) -> GrayImage {
    match k % 4 {
        1 => image::imageops::rotate90(src),
        2 => image::imageops::rotate180(src),
        3 => image::imageops::rotate270(src),
        _ => src.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_sum_sink_matches_materialized_rotation() {
        let patterned = GrayImage::from_fn(37, 29, |x, y| {
            image::Luma([if x == 0 || y == 28 || (y + x / 4) % 7 < 2 {
                255
            } else {
                ((x * 31 + y * 17) % 256) as u8
            }])
        });
        for ink in [
            GrayImage::new(13, 9),
            GrayImage::from_pixel(13, 9, image::Luma([127])),
            GrayImage::from_pixel(1, 7, image::Luma([255])),
            GrayImage::from_pixel(7, 1, image::Luma([255])),
            patterned,
        ] {
            for a in [-45.0, -3.5, -0.3, 0.0, 0.1, 2.5, 45.0] {
                let rotated = rotate(&ink, a, false);
                let expected: Vec<i64> = rotated
                    .as_raw()
                    .chunks_exact(ink.width() as usize)
                    .map(|row| row.iter().map(|&v| i64::from(v)).sum())
                    .collect();
                assert_eq!(rotated_row_sums(&ink, a), expected, "angle {a}");
            }
        }
    }

    /// Outputs of `cv2.resize` (OpenCV 5.0) on a fixed ramp; the models
    /// expect crops made with OpenCV's exact arithmetic.
    #[test]
    fn resize_matches_opencv() {
        let src: Vec<u8> = (0..35u32).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let a = GrayImage::from_raw(7, 5, src).unwrap();
        let b = image::imageops::crop_imm(&a, 0, 0, 4, 3).to_image();
        let cases: [(&GrayImage, u32, u32, Interp, &[u8]); 4] = [
            (&a, 3, 2, Interp::Linear, &[38, 124, 211, 45, 132, 218]),
            (&a, 3, 2, Interp::Area, &[40, 124, 209, 47, 132, 216]),
            (
                &b,
                6,
                5,
                Interp::Linear,
                &[
                    11, 29, 54, 79, 103, 122, 12, 30, 55, 80, 105, 123, 14, 33, 57, 82, 107, 125,
                    16, 34, 59, 83, 108, 127, 17, 35, 60, 85, 109, 128,
                ],
            ),
            (
                &b,
                6,
                4,
                Interp::Area,
                &[
                    11, 30, 48, 85, 104, 122, 13, 31, 50, 87, 105, 124, 15, 33, 52, 89, 107, 126,
                    17, 36, 54, 91, 110, 128,
                ],
            ),
        ];
        for (src, w, h, interp, expected) in cases {
            assert_eq!(
                resize(src, w, h, interp).as_raw(),
                expected,
                "{w}x{h} {interp:?}"
            );
        }
    }
}
