//! Low-rank contour decoding and perspective rectification.
use crate::Result;
use crate::document::geometry::{BoundingBox, Point};
use crate::pipeline::geometry::{bbox_iou, minimum_quad};
use crate::runtime::image::cv2_cubic_weights;
use candle_core::Tensor;
use image::{Rgb, RgbImage, imageops};

pub use oar_ocr_core::domain::ocr::LineDetection as Detection;

fn dimensions([a, b, c, d]: [Point; 4]) -> [u32; 2] {
    let distance = |p: Point, q: Point| (p.x - q.x).hypot(p.y - q.y);
    [
        distance(a, b).max(distance(c, d)) as u32,
        distance(a, d).max(distance(b, c)) as u32,
    ]
}

pub(super) fn decode(
    scores: &[f32],
    coefficients: &Tensor,
    basis: &Tensor,
    side: usize,
    content: [usize; 2],
    image: [u32; 2],
) -> Result<Vec<Detection>> {
    const STRIDE: usize = 4;
    let [w, h] = content;
    let mut ids: Vec<_> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| {
            (s > 0.2 && i % side * STRIDE < w && i / side * STRIDE < h).then_some(i as u32)
        })
        .collect();
    ids.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
    ids.truncate(2000);
    if ids.is_empty() {
        return Ok(vec![]);
    }
    // Project only candidates that survived both padding and score filters.
    let indices = Tensor::from_slice(&ids, ids.len(), basis.device())?;
    let offsets = coefficients
        .index_select(&indices, 0)?
        .matmul(basis)?
        .to_vec2::<f32>()?;
    let mut kept = Vec::new();
    let mut regions = Vec::new();
    for (i, row) in ids.into_iter().zip(offsets) {
        let i = i as usize;
        let points = row
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                Point::new(
                    (p[0] + (i % side) as f32) * STRIDE as f32,
                    (p[1] + (i / side) as f32) * STRIDE as f32,
                )
            })
            .collect();
        let mut polygon = BoundingBox::new(points);
        let rect = [
            polygon.x_min(),
            polygon.y_min(),
            polygon.x_max(),
            polygon.y_max(),
        ];
        if kept.iter().any(|&prev| bbox_iou(rect, prev, 0.) > 0.5) {
            continue;
        }
        kept.push(rect);
        if polygon.width() < 4. || polygon.height() < 4. {
            continue;
        }
        let [iw, ih] = image.map(|d| d as f32);
        for p in &mut polygon.points {
            p.x = (p.x.clamp(0., (w - 1) as f32) * iw / w as f32).min(iw - 1.);
            p.y = (p.y.clamp(0., (h - 1) as f32) * ih / h as f32).min(ih - 1.);
        }
        let Some(mut corners) = minimum_quad(&polygon) else {
            continue;
        };
        let points = &mut corners.points;
        points.sort_by(|a, b| a.x.total_cmp(&b.x));
        for pair in points.as_chunks_mut::<2>().0 {
            pair.sort_by(|a, b| a.y.total_cmp(&b.y));
        }
        let quad = [points[0], points[2], points[3], points[1]]
            .map(|p| Point::new(p.x.clamp(0., iw - 1.), p.y.clamp(0., ih - 1.)));
        if dimensions(quad).into_iter().min().unwrap_or(0) < 2 {
            continue;
        }
        regions.push(Detection::new(polygon, quad, scores[i]));
    }
    regions.sort_by(|a, b| {
        a.quad[0]
            .y
            .total_cmp(&b.quad[0].y)
            .then(a.quad[0].x.total_cmp(&b.quad[0].x))
    });
    Ok(regions)
}

// Inverse perspective map from the unit square. Clipping a rotated rectangle
// to the page can make opposite edges nonparallel.
pub(super) fn crop(image: &RgbImage, quad: [Point; 4]) -> Option<RgbImage> {
    let [w, h] = dimensions(quad);
    let [a, b, c, d] = quad;
    let (bx, by, dx, dy) = (b.x - c.x, b.y - c.y, d.x - c.x, d.y - c.y);
    let (sx, sy) = (a.x - b.x + c.x - d.x, a.y - b.y + c.y - d.y);
    let det = bx * dy - by * dx;
    if det.abs() < 1e-6 || w < 2 || h < 2 {
        return None;
    }
    let g = (sx * dy - sy * dx) / det;
    let k = (bx * sy - by * sx) / det;
    if g.min(0.) + k.min(0.) <= -1. {
        return None;
    }
    let out = RgbImage::from_fn(w, h, |x, y| {
        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
        let z = 1. + g * u + k * v;
        let project =
            |a: f32, b: f32, d: f32| ((1. - u - v) * a + u * (1. + g) * b + v * (1. + k) * d) / z;
        cubic(image, project(a.x, b.x, d.x), project(a.y, b.y, d.y))
    });
    Some(if h as f32 >= w as f32 * 1.5 {
        imageops::rotate270(&out)
    } else {
        out
    })
}

fn cubic(image: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let taps = |t: f32, n: u32| {
        let t = (t * 32.).round_ties_even() / 32.;
        let base = t.floor();
        let weights = cv2_cubic_weights(t - base);
        std::array::from_fn::<_, 4, _>(|i| {
            (
                (base as i64 + i as i64 - 1).clamp(0, n as i64 - 1) as u32,
                weights[i],
            )
        })
    };
    let xs = taps(x, image.width());
    let mut rgb = [0f32; 3];
    for (y, wy) in taps(y, image.height()) {
        for (x, wx) in xs {
            for (sum, &v) in rgb.iter_mut().zip(image.get_pixel(x, y).0.iter()) {
                *sum += v as f32 * wx * wy;
            }
        }
    }
    Rgb(rgb.map(|v| v.round() as u8))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_is_excluded_before_nms_and_vertices_are_rescaled() -> Result<()> {
        use candle_core::Device;
        let scores = [0.6, 0.8, 0.99, 0.];
        let basis = Tensor::new(&[[0f32, 0., 4., 0., 4., 2., 0., 2.]], &Device::Cpu)?;
        let coeff = Tensor::new(&[[1f32]; 4], &Device::Cpu)?;
        let boxes = decode(&scores, &coeff, &basis, 2, [8, 4], [16, 8])?;
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].score, 0.8);
        assert_eq!(boxes[0].polygon.x_min(), 8.);
        assert_eq!(boxes[0].polygon.y_max(), 6.);
        Ok(())
    }
}
