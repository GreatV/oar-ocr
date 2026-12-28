//! Line detection pre- and post-processing: the page as a padded ink map,
//! and line boxes from the core-band probability and the top / bottom
//! distance maps.

use super::cv::{Interp, resize};
use image::GrayImage;
use rayon::prelude::*;

/// Output stride of the detector.
const OUT_STRIDE: usize = 2;
/// Input height and width must divide by this.
const INPUT_MULTIPLE: usize = 32;
/// The core band is shorter than the line by this fraction of its height at
/// each end.
const CORE_X_SHRINK: f64 = 0.15;

/// The page scaled so its long side is `long_side` and padded to a multiple
/// of 32: the `[H, W]` ink map (0 = white), `H`, `W`, and the scale.
pub(super) fn page_to_input(gray: &GrayImage, long_side: usize) -> (Vec<f32>, usize, usize, f64) {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let scale = long_side as f64 / w.max(h) as f64;
    let nh = ((h as f64 * scale).round_ties_even() as usize).max(1);
    let nw = ((w as f64 * scale).round_ties_even() as usize).max(1);
    let interp = if scale < 1.0 {
        Interp::Area
    } else {
        Interp::Linear
    };
    let scaled = resize(gray, nw as u32, nh as u32, interp);
    let ph = nh.div_ceil(INPUT_MULTIPLE) * INPUT_MULTIPLE;
    let pw = nw.div_ceil(INPUT_MULTIPLE) * INPUT_MULTIPLE;
    let mut out = vec![0f32; ph * pw];
    out.par_chunks_mut(pw)
        .zip(scaled.as_raw().par_chunks(nw))
        .for_each(|(dst, src)| {
            for (o, &v) in dst.iter_mut().zip(src) {
                *o = 1.0 - v as f32 / 255.0;
            }
        });
    (out, ph, pw, scale)
}

/// Line boxes `[x0, y0, x1, y1, score]` in input pixels from one page's
/// `[3, h, w]` output (core logit, top distance, bottom distance).
pub(super) fn decode(out: &[f32], h: usize, w: usize) -> Vec<[f32; 5]> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let stride = w + 2;
    let mut mask = vec![false; (h + 2) * stride];
    for (row, logits) in mask[stride..]
        .chunks_exact_mut(stride)
        .zip(out[..h * w].chunks_exact(w))
    {
        for (ink, &v) in row[1..].iter_mut().zip(logits) {
            // Tiny positive logits can still round to exactly 0.5 in float32.
            *ink = v > f32::EPSILON || (v > 0.0 && sigmoid(v) > 0.5);
        }
    }

    // Consume a horizontal run. The empty one-pixel border terminates each scan.
    let take_run = |mask: &mut [bool], i: usize| {
        let (mut lo, mut hi) = (i, i + 1);
        while mask[lo - 1] {
            lo -= 1;
        }
        while mask[hi] {
            hi += 1;
        }
        mask[lo..hi].fill(false);
        (lo, hi)
    };
    let mut boxes = Vec::new();
    let mut runs = Vec::new();
    for seed in stride..(h + 1) * stride {
        if !mask[seed] {
            continue;
        }
        runs.clear();
        runs.push(take_run(&mut mask, seed));
        let mut next = 0;
        while next < runs.len() {
            let (lo, hi) = runs[next];
            next += 1;
            for start in [lo - stride, lo + stride] {
                let mut i = start;
                while i < start + (hi - lo) {
                    if mask[i] {
                        let run = take_run(&mut mask, i);
                        i = run.1;
                        runs.push(run);
                    } else {
                        i += 1;
                    }
                }
            }
        }
        if runs.len() == 1 && runs[0].1 - runs[0].0 == 1 {
            continue;
        }
        // Match the reference's float accumulation and component numbering in raster order.
        runs.sort_unstable();
        let (mut left, mut right, mut area) = (w, 0, 0);
        let (mut top, mut bottom, mut score) = (0.0, 0.0, 0.0);
        for &(lo, hi) in &runs {
            let (y, x) = (lo / stride - 1, lo % stride - 1);
            let len = hi - lo;
            left = left.min(x);
            right = right.max(x + len);
            area += len;
            let ys = (y as f32 + 0.5) * OUT_STRIDE as f32;
            for i in y * w + x..y * w + x + len {
                top += f64::from(ys - out[h * w + i]);
                bottom += f64::from(ys + out[2 * h * w + i]);
                score += f64::from(sigmoid(out[i]));
            }
        }
        let (y0, y1) = (top / area as f64, bottom / area as f64);
        let ex = CORE_X_SHRINK * (y1 - y0).max(1.0);
        boxes.push([
            (left as f64 * OUT_STRIDE as f64 - ex) as f32,
            y0 as f32,
            (right as f64 * OUT_STRIDE as f64 + ex) as f32,
            y1 as f32,
            (score / area as f64) as f32,
        ]);
    }
    boxes
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

pub(super) struct Pass {
    pub boxes: Vec<[f32; 5]>,
    pub scale: f64,
    pub region: Option<GrayImage>,
    pub preview: Option<GrayImage>,
}

/// Small print on very large drawings can remain unreadable even at the
/// adaptive limit. Keep the centre of each overlapping tile, then join
/// fragments from adjacent tiles along a common baseline.
pub(super) fn tiles(
    engine: &super::Engine,
    gray: &GrayImage,
    region: &GrayImage,
    scale: f64,
) -> Result<Vec<[f32; 5]>, super::OCRError> {
    const TILE: usize = 1024;
    const OVERLAP: usize = 128;
    const STEP: usize = TILE - OVERLAP;
    const SCALE: f64 = 0.75;
    let axis = |size: u32| {
        let end = ((size as f64 * SCALE).ceil() as usize)
            .saturating_sub(OVERLAP)
            .max(1);
        (0..end).step_by(STEP).map(move |pos| {
            let lo = pos as f64 / SCALE;
            let hi = ((pos + TILE) as f64 / SCALE).min(size as f64);
            let margin = OVERLAP as f64 * 0.5 / SCALE;
            let from = if pos == 0 {
                f32::NEG_INFINITY
            } else {
                (lo + margin) as f32
            };
            let to = if pos + STEP >= end {
                f32::INFINITY
            } else {
                (hi - margin) as f32
            };
            (lo, hi, from, to)
        })
    };
    let mut boxes = Vec::new();
    let mut edge = Vec::new();
    let mut tile = 0;
    for (y, b, top, bottom) in axis(gray.height()) {
        for (x, r, left, right) in axis(gray.width()) {
            // A 5x5 dilation of the coarse detection mask is equivalent to
            // expanding the region queried here by two pixels on each side.
            let span = |a: f64, z: f64, max: u32| {
                let k = scale / OUT_STRIDE as f64;
                ((a * k) as u32).saturating_sub(2)..((z * k).ceil() as u32 + 3).min(max)
            };
            if !span(y, b, region.height())
                .any(|j| span(x, r, region.width()).any(|i| region[(i, j)][0] != 0))
            {
                continue;
            }
            let w = r.ceil() as u32 - x as u32;
            let h = b.ceil() as u32 - y as u32;
            let crop = image::imageops::crop_imm(gray, x as u32, y as u32, w, h).to_image();
            let pass =
                engine.detect_at(&crop, (w.max(h) as f64 * SCALE).round_ties_even() as usize)?;
            for mut rect in pass.boxes {
                for (i, v) in rect[..4].iter_mut().enumerate() {
                    *v = *v / pass.scale as f32 + if i % 2 == 0 { x as f32 } else { y as f32 };
                }
                let [x0, y0, x1, y1, _] = rect;
                if !(left..right).contains(&((x0 + x1) / 2.))
                    || !(top..bottom).contains(&((y0 + y1) / 2.))
                {
                    continue;
                }
                let lh = y1 - y0;
                if x0 < left + lh || x1 > right - lh || y0 < top + lh || y1 > bottom - lh {
                    edge.push((boxes.len(), tile));
                }
                boxes.push(rect);
            }
            tile += 1;
        }
    }
    let mut alive = vec![true; boxes.len()];
    for &(i, a) in &edge {
        if !alive[i] {
            continue;
        }
        for &(j, b) in &edge {
            if a == b || !alive[j] {
                continue;
            }
            let [l, t, r, z, p] = boxes[i];
            let [x, y, u, v, q] = boxes[j];
            let h = (z - t).min(v - y);
            if h > 0. && z.min(v) - t.max(y) > 0.5 * h && l.max(x) - r.min(u) < h {
                boxes[i] = [l.min(x), t.min(y), r.max(u), z.max(v), p.max(q)];
                alive[j] = false;
            }
        }
    }
    Ok(boxes
        .into_iter()
        .zip(alive)
        .filter_map(|(b, keep)| keep.then_some(b))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_decode_matches_dense_sigmoid() {
        let logits = [
            [3.0, 0.1, f32::MIN_POSITIVE, -0.0, 7.0, -9.0],
            [2.0, -1.0, f32::NAN, f32::EPSILON, -0.4, 0.0],
            [-2.0, 4.0, -1.0, f32::INFINITY, 0.6, -1.0],
        ];
        let mut out = logits.as_flattened().to_vec();
        let prob: Vec<_> = out.iter().copied().map(sigmoid).collect();
        out.extend((0..36).map(|i| i as f32 / 7.0));
        let boxes = decode(&out, 3, 6);
        assert_eq!(boxes.len(), 2);
        // Pixels in the two surviving 4-connected components of the dense reference.
        for (bbox, indices) in boxes.iter().zip([[0, 1, 6], [9, 15, 16]]) {
            let mean = |v: [f32; 3]| (v.map(f64::from).iter().sum::<f64>() / 3.0) as f32;
            let ys = |i: usize| (i / 6) as f32 * 2.0 + 1.0;
            assert_eq!(
                bbox[1].to_bits(),
                mean(indices.map(|i| ys(i) - out[18 + i])).to_bits()
            );
            assert_eq!(
                bbox[3].to_bits(),
                mean(indices.map(|i| ys(i) + out[36 + i])).to_bits()
            );
            assert_eq!(bbox[4].to_bits(), mean(indices.map(|i| prob[i])).to_bits());
        }
    }
}
