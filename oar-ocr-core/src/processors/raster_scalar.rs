//! OpenCV's portable scalar code paths.
//!
//! OpenCV rounds its fixed-point sums differently in its scalar and SIMD builds. The parent module follows the SIMD paths; these follow the scalar ones, which is the arithmetic LiteParse's ocria-nano runtime feeds the OCRia models. Adapted from LiteParse (Apache-2.0). See the NOTICE beside this file.
use super::Interp;
use image::{GrayImage, ImageBuffer, Luma, Pixel, RgbImage};
use std::sync::LazyLock;

/// `cvRound` clamped to a `short`.
fn sat_short(v: f32) -> i32 {
    (v as f64)
        .round_ties_even()
        .clamp(i16::MIN as f64, i16::MAX as f64) as i32
}

/// `cv2.cvtColor(.., COLOR_RGB2GRAY)` with 14-bit weights.
pub fn grayscale(image: &RgbImage) -> GrayImage {
    GrayImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b] = image[(x, y)].0.map(u32::from);
        Luma([((r * 4899 + g * 9617 + b * 1868 + (1 << 13)) >> 14) as u8])
    })
}

/// `cv2.resize` of an 8-bit image to `w` x `h`.
pub fn resize<P>(
    src: &ImageBuffer<P, Vec<u8>>,
    w: u32,
    h: u32,
    interp: Interp,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let data = super::resize_bytes::<true>(
        src.as_raw(),
        src.dimensions(),
        (w, h),
        P::CHANNEL_COUNT as usize,
        interp,
    );
    ImageBuffer::from_raw(w, h, data).expect("buffer matches dimensions")
}

/// `cv2.getPerspectiveTransform(src, dst)`: the row-major homography taking `src` corners to `dst`.
pub fn perspective_transform(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> [f64; 9] {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (src[i][0] as f64, src[i][1] as f64);
        let (u, v) = (dst[i][0] as f64, dst[i][1] as f64);
        a[i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        a[i + 4] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    // Gauss-Jordan elimination with partial pivoting.
    for col in 0..8 {
        let mut pivot = col;
        for row in col + 1..8 {
            // The last of equal pivots, as `Iterator::max_by` picks.
            if a[row][col].abs() >= a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        let d = a[col][col];
        if d.abs() < 1e-300 {
            continue;
        }
        let pivot_row = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let f = row[col] / d;
                if f != 0.0 {
                    for k in col..9 {
                        row[k] -= f * pivot_row[k];
                    }
                }
            }
        }
    }
    let mut m = [0f64; 9];
    for i in 0..8 {
        m[i] = if a[i][i] != 0.0 {
            a[i][8] / a[i][i]
        } else {
            0.0
        };
    }
    m[8] = 1.0;
    m
}

/// Four-point homography with Point2f products and a pivoted double-precision solve.
/// Returns None when the correspondences do not determine a unique transform.
pub fn try_quad_transform(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> Option<[f64; 9]> {
    let mut equations = [[0_f64; 9]; 8];
    for (i, (&[sx, sy], &[u, v])) in src.iter().zip(dst).enumerate() {
        let (x, y) = (f64::from(sx), f64::from(sy));
        // getPerspectiveTransform multiplies its Point2f coordinates before widening.
        equations[i] = [
            x,
            y,
            1.,
            0.,
            0.,
            0.,
            f64::from(-sx * u),
            f64::from(-sy * u),
            f64::from(u),
        ];
        equations[i + 4] = [
            0.,
            0.,
            0.,
            x,
            y,
            1.,
            f64::from(-sx * v),
            f64::from(-sy * v),
            f64::from(v),
        ];
    }
    for i in 0..8 {
        let mut pivot = i;
        for j in i + 1..8 {
            if equations[j][i].abs() > equations[pivot][i].abs() {
                pivot = j;
            }
        }
        if equations[pivot][i].abs() < 100. * f64::EPSILON {
            return None;
        }
        equations.swap(i, pivot);
        let pivot_row = equations[i];
        let inv = -1. / pivot_row[i];
        for row in &mut equations[i + 1..] {
            let factor = row[i] * inv;
            for k in i + 1..9 {
                row[k] += factor * pivot_row[k];
            }
        }
    }
    let mut coefficients = [0.; 8];
    for i in (0..8).rev() {
        let mut value = equations[i][8];
        for (k, &coefficient) in coefficients.iter().enumerate().skip(i + 1) {
            value -= equations[i][k] * coefficient;
        }
        coefficients[i] = value / equations[i][i];
    }
    let [a, b, c, d, e, f, g, h] = coefficients;
    Some([a, b, c, d, e, f, g, h, 1.])
}

/// Invert a row-major 3×3 homography.
pub fn invert_homography(m: &[f64; 9]) -> Option<[f64; 9]> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let d = 1.0 / det;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * d,
        (m[2] * m[7] - m[1] * m[8]) * d,
        (m[1] * m[5] - m[2] * m[4]) * d,
        (m[5] * m[6] - m[3] * m[8]) * d,
        (m[0] * m[8] - m[2] * m[6]) * d,
        (m[2] * m[3] - m[0] * m[5]) * d,
        (m[3] * m[7] - m[4] * m[6]) * d,
        (m[1] * m[6] - m[0] * m[7]) * d,
        (m[0] * m[4] - m[1] * m[3]) * d,
    ])
}

const INTER_BITS: i64 = 5;
const INTER_TAB: i64 = 1 << INTER_BITS;
const REMAP_SCALE: i32 = 1 << 15;

/// OpenCV `interpolateCubic` (A = -0.75).
fn cubic(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

/// OpenCV `initInterTab2D(INTER_CUBIC)`: 32 x 32 sub-pixel positions with 16 weights each, corrected to sum to exactly 2^15.
static CUBIC: LazyLock<Vec<[i32; 16]>> = LazyLock::new(|| {
    let one_d: Vec<[f32; 4]> = (0..INTER_TAB)
        .map(|i| cubic(i as f32 / INTER_TAB as f32))
        .collect();
    let mut tab = Vec::with_capacity((INTER_TAB * INTER_TAB) as usize);
    for vy in &one_d {
        for vx in &one_d {
            let mut t: [i32; 16] =
                std::array::from_fn(|k| sat_short(vy[k / 4] * vx[k % 4] * REMAP_SCALE as f32));
            let diff = t.iter().sum::<i32>() - REMAP_SCALE;
            if diff != 0 {
                let (mut min, mut max) = (10, 10);
                for k in [10, 11, 14, 15] {
                    if t[k] < t[min] {
                        min = k;
                    } else if t[k] > t[max] {
                        max = k;
                    }
                }
                t[if diff < 0 { max } else { min }] -= diff;
            }
            tab.push(t);
        }
    }
    tab
});

/// `cv2.warpPerspective(img, m, (w, h), flags=INTER_CUBIC, borderMode=BORDER_REPLICATE)`.
pub fn warp_perspective_cubic(img: &RgbImage, m: &[f64; 9], w: u32, h: u32) -> RgbImage {
    let inv = invert_homography(m).unwrap_or([0.; 9]);
    let (sw, sh) = (img.width() as i64, img.height() as i64);
    if w == 0 || h == 0 {
        return RgbImage::new(w, h);
    }
    let src = img.as_raw().as_chunks::<3>().0;
    let sample = |x: usize, y: usize| {
        let (xf, yf) = (x as f64, y as f64);
        let x0 = inv[0] * xf + inv[1] * yf + inv[2];
        let y0 = inv[3] * xf + inv[4] * yf + inv[5];
        let den = inv[6] * xf + inv[7] * yf + inv[8];
        let scale = if den != 0.0 {
            INTER_TAB as f64 / den
        } else {
            0.0
        };
        let fixed = |v: f64| {
            (v * scale)
                .clamp(i32::MIN as f64, i32::MAX as f64)
                .round_ties_even() as i64
        };
        let (xi, yi) = (fixed(x0), fixed(y0));
        let (sx, sy) = (xi >> INTER_BITS, yi >> INTER_BITS);
        let phase = ((yi & (INTER_TAB - 1)) * INTER_TAB + (xi & (INTER_TAB - 1))) as usize;
        let at = |x: i64, y: i64| src[(y.clamp(0, sh - 1) * sw + x.clamp(0, sw - 1)) as usize];
        if phase == 0 {
            // At an integer sample the 15-bit weight correction is smaller than half a gray level.
            return at(sx, sy);
        }
        let weights = &CUBIC[phase];
        let mut sum = [0i32; 3];
        for (dy, row) in weights.as_chunks::<4>().0.iter().enumerate() {
            for (dx, &weight) in row.iter().enumerate() {
                let rgb = at(sx - 1 + dx as i64, sy - 1 + dy as i64);
                for c in 0..3 {
                    sum[c] += i32::from(rgb[c]) * weight;
                }
            }
        }
        sum.map(|s| ((s + (1 << 14)) >> 15).clamp(0, 255) as u8)
    };
    let mut out = RgbImage::new(w, h);
    let stride = w as usize * 3;
    super::row_bands(&mut out, stride, |first, band| {
        for (dy, row) in band.chunks_exact_mut(stride).enumerate() {
            for (x, rgb) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *rgb = sample(x, first + dy);
            }
        }
    });
    out
}
