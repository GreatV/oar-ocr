//! OpenCV-compatible image operations for OCR preprocessing.
use image::{GrayImage, Luma, RgbImage};
use rayon::prelude::*;

#[path = "raster_scalar.rs"]
pub mod scalar;

/// The first level maximising Otsu's between-class variance.
pub(crate) fn otsu(values: impl Iterator<Item = u8>) -> u8 {
    let mut hist = [0f64; 256];
    let mut n = 0f64;
    for v in values {
        hist[v as usize] += 1.0;
        n += 1.0;
    }
    let n = n.max(1.0);
    let (mut w, mut mu) = (0f64, 0f64);
    let mut cum = [(0f64, 0f64); 256];
    for i in 0..256 {
        w += hist[i] / n;
        mu += hist[i] / n * i as f64;
        cum[i] = (w, mu);
    }
    let total = cum[255].1;
    let mut best = (f64::NEG_INFINITY, 0u8);
    for (i, &(w, mu)) in cum.iter().enumerate() {
        let s = (total * w - mu).powi(2) / (w * (1.0 - w));
        if s.is_finite() && s > best.0 {
            best = (s, i as u8);
        }
    }
    best.1
}

/// Interpolation of [`resize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    /// Bilinear interpolation.
    Linear,
    /// Area resampling.
    Area,
}

/// Saturating round half to even, as OpenCV's `saturate_cast<uchar>(float)`.
fn sat_u8(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// `cv2.resize` of an 8-bit plane to `w` x `h`.
pub fn resize(src: &GrayImage, w: u32, h: u32, interp: Interp) -> GrayImage {
    let data = resize_bytes::<false>(src.as_raw(), src.dimensions(), (w, h), 1, interp);
    GrayImage::from_raw(w, h, data).expect("buffer matches dimensions")
}

// Keep OpenCV's scalar and SIMD rounding rules while sharing filtering and row caches.
fn resize_bytes<const SCALAR: bool>(
    src: &[u8],
    (sw, sh): (u32, u32),
    (w, h): (u32, u32),
    ch: usize,
    interp: Interp,
) -> Vec<u8> {
    if (sw, sh) == (w, h) {
        return src.to_vec();
    }
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let scale = |src: u32, dst: u32| {
        if SCALAR {
            src as f64 / dst as f64
        } else {
            1.0 / (dst as f64 / src as f64)
        }
    };
    let (scale_x, scale_y) = (scale(sw, w), scale(sh, h));
    let (kx, ky) = (scale_x.round() as usize, scale_y.round() as usize);
    let integer =
        (scale_x - kx as f64).abs() < f64::EPSILON && (scale_y - ky as f64).abs() < f64::EPSILON;
    let (sw, sh, w, h) = (sw as usize, sh as usize, w as usize, h as usize);
    if scale_x >= 1.0
        && scale_y >= 1.0
        && (interp == Interp::Area || (!SCALAR && integer && (kx, ky) == (2, 2)))
    {
        if integer {
            resize_area_fast::<SCALAR>(src, sw, (w, h), ch, (kx, ky))
        } else {
            resize_area(src, (sw, sh), (w, h), ch, (scale_x, scale_y))
        }
    } else {
        resize_linear::<SCALAR>(src, (sw, sh), (w, h), ch, interp == Interp::Area)
    }
}

/// Adjacent rows in a band share horizontal scratch. Small crops stay serial.
fn row_bands(out: &mut [u8], stride: usize, render: impl Fn(usize, &mut [u8]) + Sync) {
    if out.len() < 32_768 {
        render(0, out);
    } else {
        let rows = (8192usize.div_ceil(stride)).max(4);
        out.par_chunks_mut(stride * rows)
            .enumerate()
            .for_each(|(band, dst)| render(band * rows, dst));
    }
}

/// Fixed-point bilinear resize (`INTER_RESIZE_COEF_BITS` = 11); with
/// `area_mode`, the coefficients OpenCV uses to emulate `INTER_AREA` when
/// upscaling.
fn resize_linear<const SCALAR: bool>(
    s: &[u8],
    (sw, sh): (usize, usize),
    (w, h): (usize, usize),
    ch: usize,
    area_mode: bool,
) -> Vec<u8> {
    const SCALE: f32 = 2048.0;
    let (inv_x, inv_y) = (w as f64 / sw as f64, h as f64 / sh as f64);
    let coef = |d: usize, inv: f64, size: usize, clamp: bool| -> (i64, i32, i32) {
        let scale = 1.0 / inv;
        let (mut sx, mut f) = if area_mode {
            let sx = (d as f64 * scale).floor() as i64;
            let f = ((d + 1) as f64 - (sx + 1) as f64 * inv) as f32;
            (sx, if f <= 0.0 { 0.0 } else { f - f.floor() })
        } else {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let sx = f.floor() as i64;
            (sx, f - sx as f32)
        };
        if clamp {
            if sx < 0 {
                f = 0.0;
                sx = 0;
            }
            if sx >= size as i64 - 1 {
                f = 0.0;
                sx = size as i64 - 1;
            }
        }
        let a0 = ((1.0 - f) * SCALE).round_ties_even() as i32;
        let a1 = (f * SCALE).round_ties_even() as i32;
        (sx, a0, a1)
    };
    let xs: Vec<_> = (0..w)
        .map(|x| {
            let (sx, a, b) = coef(x, inv_x, sw, true);
            let x = sx as usize;
            (x * ch, (x + 1).min(sw - 1) * ch, a, b)
        })
        .collect();
    let stride = w * ch;
    let horizontal = |y: usize, dst: &mut [i32]| {
        let row = &s[y * sw * ch..(y + 1) * sw * ch];
        if ch == 1 {
            for (p, &(x, z, a, b)) in dst.iter_mut().zip(&xs) {
                *p = i32::from(row[x]) * a + i32::from(row[z]) * b;
            }
        } else {
            for (pixel, &(x, z, a, b)) in dst.chunks_exact_mut(ch).zip(&xs) {
                for (c, p) in pixel.iter_mut().enumerate() {
                    *p = i32::from(row[x + c]) * a + i32::from(row[z + c]) * b;
                }
            }
        }
    };
    let mut out = vec![0; stride * h];
    row_bands(&mut out, stride, |first, band| {
        let (mut top, mut bottom) = (vec![0; stride], vec![0; stride]);
        let (mut top_id, mut bottom_id) = (usize::MAX, usize::MAX);
        for (dy, dst) in band.chunks_exact_mut(stride).enumerate() {
            let (sy, b0, b1) = coef(first + dy, inv_y, sh, SCALAR);
            let y0 = sy.clamp(0, sh as i64 - 1) as usize;
            let y1 = (sy + 1).clamp(0, sh as i64 - 1) as usize;
            if top_id != y0 {
                if bottom_id == y0 {
                    std::mem::swap(&mut top, &mut bottom);
                    bottom_id = top_id;
                } else {
                    horizontal(y0, &mut top);
                }
                top_id = y0;
            }
            if bottom_id != y1 && y1 != y0 {
                horizontal(y1, &mut bottom);
                bottom_id = y1;
            }
            let other = if y1 == y0 { &top } else { &bottom };
            for ((p, &a), &b) in dst.iter_mut().zip(&top).zip(other) {
                // Both sums fit i32: the coefficients sum to 2048 and pixels are u8.
                let v = if SCALAR {
                    (a * b0 + b * b1 + (1 << 21)) >> 22
                } else {
                    ((((a >> 4) * b0) >> 16) + (((b >> 4) * b1) >> 16) + 2) >> 2
                };
                *p = v as u8;
            }
        }
    });
    out
}

fn resize_area_fast<const SCALAR: bool>(
    src: &[u8],
    sw: usize,
    (w, h): (usize, usize),
    ch: usize,
    (kx, ky): (usize, usize),
) -> Vec<u8> {
    let area = kx * ky;
    let scale = 1.0f32 / area as f32;
    let stride = w * ch;
    let mut out = vec![0; h * stride];
    row_bands(&mut out, stride, |first, band| {
        for (dy, dst) in band.chunks_exact_mut(stride).enumerate() {
            let base = (first + dy) * ky * sw * ch;
            if (kx, ky, ch) == (2, 2, 1) {
                let (top, bottom) = src[base..base + 2 * sw].split_at(sw);
                for ((p, &[a, b]), &[c, d]) in dst
                    .iter_mut()
                    .zip(top.as_chunks::<2>().0)
                    .zip(bottom.as_chunks::<2>().0)
                {
                    *p = ((a as u16 + b as u16 + c as u16 + d as u16 + 2) >> 2) as u8;
                }
                continue;
            }
            for (x, pixel) in dst.chunks_exact_mut(ch).enumerate() {
                for (c, p) in pixel.iter_mut().enumerate() {
                    let mut sum = 0u32;
                    for y in 0..ky {
                        let start = base + (y * sw + x * kx) * ch + c;
                        for dx in 0..kx {
                            sum += src[start + dx * ch] as u32;
                        }
                    }
                    *p = if (kx, ky) == (2, 2) || (SCALAR && area == 4) {
                        ((sum + 2) >> 2) as u8
                    } else if SCALAR {
                        (sum as f64 * scale as f64).round_ties_even() as u8
                    } else {
                        sat_u8(sum as f32 * scale)
                    };
                }
            }
        }
    });
    out
}

/// `computeResizeAreaTab`: (destination index, source index, weight).
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut tab = Vec::with_capacity(ssize * 2);
    for d in 0..dsize {
        let fs1 = d as f64 * scale;
        let fs2 = fs1 + scale;
        let cell = scale.min(ssize as f64 - fs1);
        let mut s2 = fs2.floor() as i64;
        s2 = s2.min(ssize as i64 - 1);
        let s1 = (fs1.ceil() as i64).min(s2);
        if s1 as f64 - fs1 > 1e-3 {
            tab.push((d, (s1 - 1) as usize, ((s1 as f64 - fs1) / cell) as f32));
        }
        for s in s1..s2 {
            tab.push((d, s as usize, (1.0 / cell) as f32));
        }
        if fs2 - s2 as f64 > 1e-3 {
            tab.push((
                d,
                s2 as usize,
                ((fs2 - s2 as f64).min(1.0).min(cell) / cell) as f32,
            ));
        }
    }
    tab
}

/// INTER_AREA with an explicit scale factor (OpenCV fx/fy). Rounding the
/// output dimensions must not change the boundaries of the sampling cells.
#[cfg(feature = "indra")]
pub(crate) fn shrink_gray(src: &GrayImage, factor: f64) -> GrayImage {
    let [w, h] =
        [src.width(), src.height()].map(|v| (v as f64 * factor).round_ties_even().max(1.) as usize);
    let scale = 1. / factor;
    let data = resize_area(
        src.as_raw(),
        (src.width() as usize, src.height() as usize),
        (w, h),
        1,
        (scale, scale),
    );
    GrayImage::from_raw(w as u32, h as u32, data).expect("buffer matches dimensions")
}

fn resize_area(
    src: &[u8],
    (sw, sh): (usize, usize),
    (w, h): (usize, usize),
    ch: usize,
    (scale_x, scale_y): (f64, f64),
) -> Vec<u8> {
    let mut xt = area_tab(sw, w, scale_x);
    for (dx, sx, _) in &mut xt {
        *dx *= ch;
        *sx *= ch;
    }
    let yt = area_tab(sh, h, scale_y);
    let rows: Vec<_> = yt.chunk_by(|a, b| a.0 == b.0).collect();
    let stride = w * ch;
    let mut out = vec![0; h * stride];
    row_bands(&mut out, stride, |first, band| {
        let mut buf = vec![0.; stride];
        let mut sum = vec![0.; stride];
        let mut cached = usize::MAX;
        for (dst, taps) in band.chunks_exact_mut(stride).zip(&rows[first..]) {
            sum.fill(0.);
            for &(_, sy, beta) in *taps {
                if cached != sy {
                    buf.fill(0.);
                    let row = &src[sy * sw * ch..(sy + 1) * sw * ch];
                    if ch == 1 {
                        for &(dx, sx, a) in &xt {
                            buf[dx] += row[sx] as f32 * a;
                        }
                    } else {
                        for &(dx, sx, a) in &xt {
                            for c in 0..ch {
                                buf[dx + c] += row[sx + c] as f32 * a;
                            }
                        }
                    }
                    cached = sy;
                }
                for (v, b) in sum.iter_mut().zip(&buf) {
                    *v += beta * b;
                }
            }
            for (p, v) in dst.iter_mut().zip(&sum) {
                *p = sat_u8(*v);
            }
        }
    });
    out
}

/// `cv2.getRotationMatrix2D(center, degrees, 1.0)`.
pub fn rotation_matrix(cx: f64, cy: f64, degrees: f64) -> [f64; 6] {
    let a = degrees.to_radians();
    let (alpha, beta) = (a.cos(), a.sin());
    [
        alpha,
        beta,
        (1.0 - alpha) * cx - beta * cy,
        -beta,
        alpha,
        beta * cx + (1.0 - alpha) * cy,
    ]
}
/// Resize an RGB image using the same fixed-point interpolation on each plane.
pub fn resize_rgb(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let data = resize_bytes::<false>(img.as_raw(), img.dimensions(), (w, h), 3, Interp::Linear);
    RgbImage::from_raw(w, h, data).expect("buffer matches dimensions")
}

/// RGB to grayscale with the rounded fixed-point coefficients used by cvtColor.
pub fn grayscale(image: &RgbImage) -> GrayImage {
    GrayImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b] = image[(x, y)].0.map(u32::from);
        Luma([((9798 * r + 19235 * g + 3735 * b + 16384) >> 15) as u8])
    })
}

/// Subtract smoothed column backgrounds and stretch contrast to grayscale.
pub fn flatten(gray: &GrayImage) -> GrayImage {
    let (w, h) = gray.dimensions();
    let margin = (h / 6).max(2).min(h);
    let mut sample = Vec::with_capacity((margin * 2) as usize);
    let bg: Vec<_> = (0..w)
        .map(|x| {
            sample.clear();
            for y in 0..margin {
                sample.push(gray[(x, y)][0]);
                sample.push(gray[(x, h - 1 - y)][0]);
            }
            sample.sort_unstable();
            let mid = sample.len() / 2;
            u8::midpoint(sample[mid], sample[mid - 1])
        })
        .collect();
    let radius = ((h | 1).clamp(3, 255) / 2) as i64;
    let bg: Vec<_> = (0..w)
        .map(|x| {
            sample.clear();
            sample.extend(
                (-radius..=radius).map(|dx| bg[(x as i64 + dx).clamp(0, w as i64 - 1) as usize]),
            );
            *sample.select_nth_unstable(radius as usize).1
        })
        .collect();
    let mut hist = [0_u64; 256];
    let mut d = GrayImage::from_fn(w, h, |x, y| {
        let value = gray[(x, y)][0].abs_diff(bg[x as usize]);
        hist[value as usize] += 1;
        Luma([value])
    });
    let target = (0.98 * (w as f64 * h as f64)).ceil() as u64;
    let mut acc = 0;
    let hi = hist
        .iter()
        .position(|&n| {
            acc += n;
            acc >= target
        })
        .unwrap_or(255)
        .max(24);
    let scale = 255.0 / hi as f32;
    for pixel in d.as_mut() {
        *pixel = (255. - (*pixel as f32 * scale).min(255.)) as u8;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn banded_resize_matches_serial_pixels() {
        // FNV-1a fingerprints of the original serial grayscale and scalar RGB outputs.
        let hash = |s: &[u8]| {
            s.iter().fold(0xcbf29ce484222325u64, |h, &v| {
                (h ^ u64::from(v)).wrapping_mul(0x100000001b3)
            })
        };
        let sample = |x: u32, y: u32| (x * 29 + y * 61 + x * y * 7) as u8;
        for (src, dst, mode, gray_hash, rgb_hash) in [
            (
                (103, 69),
                (301, 207),
                Interp::Linear,
                0x83d27739935247e9,
                0xaac66da5c29b4e62,
            ),
            (
                (383, 317),
                (213, 167),
                Interp::Area,
                0x212ac91761f69ede,
                0xfd4d91897d44f100,
            ),
            (
                (482, 322),
                (241, 161),
                Interp::Linear,
                0x1b51291bea75845e,
                0xb879da1209c690d4,
            ),
            (
                (1, 79),
                (227, 181),
                Interp::Area,
                0x2279d9dda0335782,
                0xd101a51deed779fd,
            ),
        ] {
            let gray = GrayImage::from_fn(src.0, src.1, |x, y| Luma([sample(x, y)]));
            let rgb = RgbImage::from_fn(src.0, src.1, |x, y| {
                Rgb([sample(x, y), sample(x + 1, y), sample(x, y + 1)])
            });
            assert_eq!(hash(&resize(&gray, dst.0, dst.1, mode)), gray_hash);
            assert_eq!(hash(&scalar::resize(&rgb, dst.0, dst.1, mode)), rgb_hash);
        }
    }
}
