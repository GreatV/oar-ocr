//! Region-crop rectification from a detector's page deformation.
//!
//! Ported from PaddleX 3.8 `components/common/page_rectify.py` and
//! `rectify_shape_crop` / `_rot90_matrix` in `crop_image_regions.py`
//! (Copyright PaddlePaddle Authors, Apache-2.0). The deformation describes
//! the page squashed to the detector's square input, so the page homography
//! is `S_out⁻¹ · T(+c) · U(shear) · R(roll) · P(kx, ky) · T(-c) · S_in`.
//! Bilinear resampling follows OpenCV 4.13 `warpPerspective` (`INTER_LINEAR`,
//! white constant border), including its 1/32-pixel fixed-point grid; the
//! license is in `geometry/LICENSE-OpenCV`.

use crate::document::geometry::{BoundingBox, Point};
use crate::pipeline::layout::{LayoutDeformOptions, PageDeformation};
#[cfg(test)]
use image::Rgb;
use image::RgbImage;

/// A 3x3 row-major projective matrix.
pub(crate) type Matrix = [[f64; 3]; 3];

const IDENTITY: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

/// Smallest projective denominator allowed on the canvas; caps the local
/// magnification near the vanishing line.
const MIN_DENOM: f64 = 0.15;

/// How every region crop of one page is corrected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PageCorrection {
    /// Full rectification, quarter turn included.
    Homography(Matrix),
    /// A bare quarter turn, `np.rot90(crop, k)` with `k` in `1..=3`.
    Rot90(u8),
}

impl PageCorrection {
    /// The page transform used to compare region positions when grouping
    /// crops: the homography, or a quarter turn about the origin.
    pub(crate) fn transform(&self) -> Matrix {
        match *self {
            Self::Homography(m) => m,
            Self::Rot90(k) => (0..k).fold(IDENTITY, |m, _| {
                mul(&[[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], &m)
            }),
        }
    }
}

pub(crate) fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub(super) fn invert(m: &Matrix) -> Option<Matrix> {
    let c =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let adj = [
        [c(1, 2, 1, 2), -c(0, 2, 1, 2), c(0, 1, 1, 2)],
        [-c(1, 2, 0, 2), c(0, 2, 0, 2), -c(0, 1, 0, 2)],
        [c(1, 2, 0, 1), -c(0, 2, 0, 1), c(0, 1, 0, 1)],
    ];
    let det = m[0][0] * adj[0][0] + m[0][1] * adj[1][0] + m[0][2] * adj[2][0];
    (det != 0.).then(|| adj.map(|row| row.map(|v| v / det)))
}

/// `cv2.perspectiveTransform` of one point.
pub(crate) fn project(m: &Matrix, p: [f64; 2]) -> [f64; 2] {
    let x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2];
    let y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2];
    let w = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
    if w.abs() > f64::from(f32::EPSILON) {
        [x / w, y / w]
    } else {
        [0., 0.]
    }
}

fn diag(x: f64, y: f64) -> Matrix {
    [[x, 0., 0.], [0., y, 0.], [0., 0., 1.]]
}

fn projective(kx: f64, ky: f64, w: f64, h: f64) -> Matrix {
    let (mut kx, mut ky) = (kx, ky);
    let half = 0.5 * (kx.abs() + ky.abs());
    if 1. - half < MIN_DENOM && half > 1e-12 {
        // Same factor on both terms: keeps the direction, only weakens it.
        let s = (1. - MIN_DENOM) / half;
        kx *= s;
        ky *= s;
    }
    let mut m = IDENTITY;
    m[2][0] = kx / w;
    m[2][1] = ky / h;
    m
}

/// Rectifying homography in the pixels of a `width x height` page, or `None`
/// when every stage is below its threshold (`build_page_homography`).
fn build_page_homography(
    (height, width): (u32, u32),
    d: [f64; 5],
    min_roll: f64,
    min_shear: f64,
    min_tilt: f64,
    max_tilt: f64,
) -> Option<Matrix> {
    let [roll, _, shear, kx, ky] = d;
    let (w, h) = (f64::from(width), f64::from(height));
    let side = w.max(h);
    // Right to left: projectivity, then roll, then shear (the RQ order).
    let mut m = IDENTITY;
    if (min_tilt..=max_tilt).contains(&kx.abs().max(ky.abs())) {
        m = projective(kx, ky, side, side);
    }
    if roll.abs() >= min_roll {
        let (s, c) = roll.to_radians().sin_cos();
        m = mul(&[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], &m);
    }
    if shear.abs() >= min_shear {
        let t = shear.to_radians().tan();
        m = mul(&[[1., t, 0.], [0., 1., 0.], [0., 0., 1.]], &m);
    }
    // `np.allclose(m, np.eye(3))`.
    if m.iter()
        .flatten()
        .zip(IDENTITY.iter().flatten())
        .all(|(a, b)| (a - b).abs() <= 1e-8 + 1e-5 * b.abs())
    {
        return None;
    }
    // After an odd quarter turn the upright page's width is the input's
    // height, so the output squash swaps the two.
    let odd_quadrant = ((roll / 90.).round_ties_even() as i64).rem_euclid(2) == 1;
    let (out_w, out_h) = if odd_quadrant { (h, w) } else { (w, h) };
    let squash_in = diag(side / w, side / h);
    let unsquash_out = diag(out_w / side, out_h / side);
    let to_centre = [[1., 0., -side / 2.], [0., 1., -side / 2.], [0., 0., 1.]];
    let from_centre = [[1., 0., side / 2.], [0., 1., side / 2.], [0., 0., 1.]];
    Some(mul(
        &mul(&mul(&unsquash_out, &from_centre), &mul(&m, &to_centre)),
        &squash_in,
    ))
}

/// `roll = 90 * q + residual`, `q` in `0..4`, residual in `[-45, 45]`.
fn split_roll(roll: f64) -> (u8, f64) {
    let n = (roll / 90.).round_ties_even();
    ((n as i64).rem_euclid(4) as u8, roll - 90. * n)
}

/// The keystone as the larger tilt it gives the page border, in degrees.
fn keystone_deg((height, width): (u32, u32), kx: f64, ky: f64) -> f64 {
    let (w, h) = (f64::from(width), f64::from(height));
    (kx.abs() * h / (2. * w))
        .atan()
        .max((ky.abs() * w / (2. * h)).atan())
        .to_degrees()
}

/// Decides how to correct one page (`plan_page_correction`): nothing below
/// `conf_thresh`; the full homography when the residual roll, the shear or
/// the keystone reaches its minimum; otherwise a bare quarter turn, if any.
pub(crate) fn plan_page_correction(
    page: (u32, u32),
    deformation: &PageDeformation,
    options: &LayoutDeformOptions,
) -> Option<PageCorrection> {
    let d = [
        deformation.roll,
        deformation.quadrant_conf,
        deformation.shear,
        deformation.kx,
        deformation.ky,
    ]
    .map(f64::from);
    let [roll, conf, shear, kx, ky] = d;
    if !d.iter().all(|v| v.is_finite()) || conf < options.conf_thresh {
        return None;
    }
    let (turns, residual) = split_roll(roll);
    let significant = residual.abs() >= options.min_roll
        || shear.abs() >= options.min_shear
        || keystone_deg(page, kx, ky) >= options.min_keystone;
    if significant && let Some(h) = build_page_homography(page, d, 0., 0., 0., 1.5) {
        return Some(PageCorrection::Homography(h));
    }
    (turns != 0).then(|| PageCorrection::Rot90((4 - turns) % 4))
}

/// Page-to-crop map of `np.rot90(crop, k)` for a `w x h` crop.
pub(crate) fn rot90_matrix(k: u8, w: u32, h: u32) -> Matrix {
    (0..k % 4).fold(IDENTITY, |m, step| {
        let size = f64::from(if step % 2 == 0 { w } else { h });
        mul(&[[0., 1., 0.], [-1., 0., size - 1.], [0., 0., 1.]], &m)
    })
}

/// `np.rot90(image, k)`: `k` counterclockwise quarter turns.
pub(crate) fn rotate_quarter_turns(image: &RgbImage, k: u8) -> RgbImage {
    match k % 4 {
        1 => image::imageops::rotate270(image),
        2 => image::imageops::rotate180(image),
        3 => image::imageops::rotate90(image),
        _ => image.clone(),
    }
}

/// `cv2.contourArea` of points rounded to `float32`.
fn contour_area(points: &[[f64; 2]]) -> f64 {
    let p: Vec<[f64; 2]> = points
        .iter()
        .map(|q| q.map(|v| f64::from(v as f32)))
        .collect();
    (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        .abs()
        / 2.
}

/// Rectifies one region with the page homography and crops it, returning the
/// crop and its page-to-crop matrix, or `None` when the region degenerates.
///
/// The crop is scaled uniformly so the rectified shape covers as many pixels
/// as the original (at most `4x` growth along a side); the area outside the
/// transformed shape and outside the page is white.
pub(crate) fn rectify_shape_crop(
    image: &RgbImage,
    points: &[[f64; 2]],
    homography: &Matrix,
) -> Option<(RgbImage, Matrix)> {
    const MIN_SIZE: i64 = 2;
    const MAX_SCALE: f64 = 4.0;
    let warped: Vec<[f64; 2]> = points.iter().map(|&p| project(homography, p)).collect();
    let (area_src, area_dst) = (contour_area(points), contour_area(&warped));
    let mut scale = if area_src > 0. && area_dst > 0. {
        (area_src / area_dst).sqrt()
    } else {
        1.
    };
    let extent = |p: &[[f64; 2]]| {
        let lo = [0, 1].map(|a| p.iter().map(|q| q[a]).fold(f64::INFINITY, f64::min));
        let hi = [0, 1].map(|a| p.iter().map(|q| q[a]).fold(f64::NEG_INFINITY, f64::max));
        (lo, hi)
    };
    // Compare sides sorted by length: a quarter turn swaps width and height.
    let (src_lo, src_hi) = extent(points);
    let mut in_sides = [0, 1].map(|a| (src_hi[a] - src_lo[a]).max(1.));
    in_sides.sort_by(f64::total_cmp);
    let (dst_lo, dst_hi) = extent(&warped);
    let mut out_sides = [0, 1].map(|a| (dst_hi[a] - dst_lo[a]) * scale);
    out_sides.sort_by(f64::total_cmp);
    let grow = (out_sides[0] / in_sides[0]).max(out_sides[1] / in_sides[1]);
    if grow > MAX_SCALE {
        scale *= MAX_SCALE / grow;
    }

    let warped: Vec<[f64; 2]> = warped.iter().map(|p| p.map(|v| v * scale)).collect();
    let (top_left, bottom_right) = extent(&warped);
    let [width, height] = [0, 1].map(|a| (bottom_right[a] - top_left[a]).round_ties_even() as i64);
    if width < MIN_SIZE || height < MIN_SIZE {
        return None;
    }
    let matrix = mul(
        &[
            [scale, 0., -top_left[0]],
            [0., scale, -top_left[1]],
            [0., 0., 1.],
        ],
        homography,
    );
    let mut crop = warp_perspective(image, &matrix, width as u32, height as u32)?;
    let polygon = BoundingBox::new(
        points
            .iter()
            .map(|&p| {
                let q = project(&matrix, p).map(f64::round_ties_even);
                Point::new(q[0] as f32, q[1] as f32)
            })
            .collect(),
    );
    super::geometry::polygon::mask_crop(&mut crop, &polygon, (0, 0));
    Some((crop, matrix))
}

/// `cv2.warpPerspective(image, matrix, (width, height), INTER_LINEAR,
/// BORDER_CONSTANT, white)` with OpenCV's 5-bit coordinate grid and 15-bit
/// fixed-point bilinear weights, computed in parallel over output rows.
pub(super) fn warp_perspective(
    image: &RgbImage,
    matrix: &Matrix,
    width: u32,
    height: u32,
) -> Option<RgbImage> {
    use rayon::prelude::*;
    const BITS: i64 = 5;
    const SIZE: f64 = (1 << BITS) as f64;
    let m = invert(matrix)?;
    let (src_w, src_h) = (i64::from(image.width()), i64::from(image.height()));
    let raw = image.as_raw();
    let pixel = |x: i64, y: i64| -> [i64; 3] {
        if (0..src_w).contains(&x) && (0..src_h).contains(&y) {
            let at = ((y * src_w + x) * 3) as usize;
            [raw[at], raw[at + 1], raw[at + 2]].map(i64::from)
        } else {
            [255; 3]
        }
    };
    let mut out = RgbImage::new(width, height);
    if width == 0 || height == 0 {
        return Some(out);
    }
    let stride = width as usize * 3;
    out.as_mut()
        .par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = y as f64;
            for (x, value) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let fx = x as f64;
                let w = m[2][0] * fx + m[2][1] * fy + m[2][2];
                let w = if w != 0. { SIZE / w } else { 0. };
                let fixed = |r: usize| -> i64 {
                    ((m[r][0] * fx + m[r][1] * fy + m[r][2]) * w)
                        .clamp(f64::from(i32::MIN), f64::from(i32::MAX))
                        .round_ties_even() as i64
                };
                let (gx, gy) = (fixed(0), fixed(1));
                let (sx, sy) = (gx >> BITS, gy >> BITS);
                let (ax, ay) = (gx & 31, gy & 31);
                if sx >= src_w || sx + 1 < 0 || sy >= src_h || sy + 1 < 0 {
                    value.fill(255);
                    continue;
                }
                let weights = [
                    (32 - ax) * (32 - ay) * 32,
                    ax * (32 - ay) * 32,
                    (32 - ax) * ay * 32,
                    ax * ay * 32,
                ];
                let corners = [
                    pixel(sx, sy),
                    pixel(sx + 1, sy),
                    pixel(sx, sy + 1),
                    pixel(sx + 1, sy + 1),
                ];
                for (c, v) in value.iter_mut().enumerate() {
                    let sum: i64 = corners.iter().zip(weights).map(|(p, w)| p[c] * w).sum();
                    *v = ((sum + (1 << 14)) >> 15).clamp(0, 255) as u8;
                }
            }
        });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Matrix, b: &Matrix) -> bool {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .all(|(x, y)| (x - y).abs() < 1e-9)
    }

    /// Low confidence and sub-threshold fine deformation leave the crops
    /// alone; a confident quarter turn alone is undone losslessly; a
    /// significant residual roll, shear or keystone selects the homography.
    #[test]
    fn plans_the_page_correction() {
        let options = LayoutDeformOptions::default().with_enabled(true);
        let page = (100, 200);
        let plan = |roll, conf, shear, kx, ky| {
            plan_page_correction(
                page,
                &PageDeformation::new(roll, conf, shear, kx, ky),
                &options,
            )
        };
        assert_eq!(plan(30.0, 0.5, 0.0, 0.0, 0.0), None);
        assert_eq!(plan(1.0, 0.95, 1.0, 0.0, 0.0), None);
        assert_eq!(
            plan(90.5, 0.95, 0.0, 0.0, 0.0),
            Some(PageCorrection::Rot90(3))
        );
        assert_eq!(
            plan(-90.0, 0.95, 0.0, 0.0, 0.0),
            Some(PageCorrection::Rot90(1))
        );
        assert_eq!(plan(f32::NAN, 0.95, 0.0, 0.0, 0.0), None);
        for (roll, shear, kx) in [(3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 0.2)] {
            assert!(matches!(
                plan(roll, 0.95, shear, kx, 0.0),
                Some(PageCorrection::Homography(_))
            ));
        }
    }

    /// A quarter turn maps the page onto its upright frame with swapped
    /// sides, shear and keystone keep the page centre fixed, and the bare
    /// quarter-turn matrix matches `np.rot90`.
    #[test]
    fn builds_page_homographies() {
        // 90 degrees on a 200 x 100 (w x h) page: the upright page is 100 x 200.
        let h = build_page_homography((100, 200), [90., 1., 0., 0., 0.], 0., 0., 0., 1.5).unwrap();
        let corners = [[0., 0.], [200., 0.], [200., 100.], [0., 100.]].map(|p| project(&h, p));
        let xs = corners.map(|c| c[0]);
        let ys = corners.map(|c| c[1]);
        let span = |v: [f64; 4]| {
            v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - v.iter().copied().fold(f64::INFINITY, f64::min)
        };
        assert!((span(xs) - 100.).abs() < 1e-9 && (span(ys) - 200.).abs() < 1e-9);

        let h =
            build_page_homography((100, 200), [0., 1., 10., 0.3, -0.2], 0., 0., 0., 1.5).unwrap();
        let centre = project(&h, [100., 50.]);
        assert!((centre[0] - 100.).abs() < 1e-9 && (centre[1] - 50.).abs() < 1e-9);
        assert!(
            build_page_homography((100, 200), [0.1, 1., 0.1, 0., 0.], 0.3, 0.3, 0.005, 1.5)
                .is_none()
        );

        // np.rot90 on a 3 x 2 crop sends (x, y) to (y, w - 1 - x).
        let m = rot90_matrix(1, 3, 2);
        assert!(close(&m, &[[0., 1., 0.], [-1., 0., 2.], [0., 0., 1.]]));
        let image = RgbImage::from_fn(3, 2, |x, y| Rgb([(x + 3 * y) as u8, 0, 0]));
        let turned = rotate_quarter_turns(&image, 1);
        for (x, y) in [(0u32, 0u32), (2, 1), (1, 0)] {
            let p = project(&m, [f64::from(x), f64::from(y)]);
            assert_eq!(
                turned.get_pixel(p[0] as u32, p[1] as u32),
                image.get_pixel(x, y)
            );
        }
        let full = rot90_matrix(4, 3, 2);
        assert!(close(&full, &IDENTITY));
    }

    /// A pure translation homography crops the region exactly, and pixels
    /// outside the region's shape turn white.
    #[test]
    fn rectifies_region_crops() {
        let image = RgbImage::from_fn(40, 30, |x, y| Rgb([x as u8, y as u8, 7]));
        let (crop, matrix) = rectify_shape_crop(
            &image,
            &[[10., 5.], [30., 5.], [30., 25.], [10., 25.]],
            &IDENTITY,
        )
        .unwrap();
        assert_eq!(crop.dimensions(), (20, 20));
        assert!(close(
            &matrix,
            &[[1., 0., -10.], [0., 1., -5.], [0., 0., 1.]]
        ));
        assert_eq!(crop.get_pixel(3, 4).0, [13, 9, 7]);

        // A triangle: the corner opposite the hypotenuse is kept, the other
        // half is whited out.
        let (crop, _) =
            rectify_shape_crop(&image, &[[10., 5.], [30., 5.], [10., 25.]], &IDENTITY).unwrap();
        assert_eq!(crop.get_pixel(1, 1).0, [11, 6, 7]);
        assert_eq!(crop.get_pixel(18, 18).0, [255; 3]);
        assert!(
            rectify_shape_crop(&image, &[[10., 5.], [11., 5.], [11., 6.]], &IDENTITY).is_none()
        );
    }
}
