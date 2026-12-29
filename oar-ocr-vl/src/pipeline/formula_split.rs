//! Conservative display-formula line splitting after document overlap filtering.
//! Adapted from PaddleX 3.8 layout_analysis/formula_split.py (Apache-2.0,
//! Copyright PaddlePaddle Authors). Work in the detector quad's coordinate
//! system so page rotation does not turn gaps between symbols into row cuts.

use super::page_rectify::{Matrix, invert, project, warp_perspective};
use crate::{BoundingBox, LayoutDetectionElement, LayoutPrediction, Point};
use image::RgbImage;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
struct InkBox {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    count: usize,
}

impl InkBox {
    fn new(x: usize, y: usize) -> Self {
        Self {
            left: x,
            top: y,
            right: x + 1,
            bottom: y + 1,
            count: 0,
        }
    }
    fn add(&mut self, x: usize, y: usize) {
        self.left = self.left.min(x);
        self.right = self.right.max(x + 1);
        self.top = self.top.min(y);
        self.bottom = self.bottom.max(y + 1);
        self.count += 1;
    }
    fn height(self) -> usize {
        self.bottom - self.top
    }
    fn width(self) -> usize {
        self.right - self.left
    }
    fn satellite(self, ch: f64) -> bool {
        (self.height() as f64) < 0.72 * ch
            || (self.count as f64) < 0.85 * ch * ch
            || ((self.height() as f64) < 1.15 * ch && (self.width() as f64) < 1.8 * ch)
    }
}

// Sliding maximum/minimum along one axis, transposing for the next pass.
fn extrema(src: &[u8], w: usize, radius: usize, max: bool) -> Vec<u8> {
    let h = src.len() / w;
    let mut dst = vec![0; src.len()];
    let mut queue = VecDeque::<usize>::new();
    for (y, row) in src.chunks_exact(w).enumerate() {
        queue.clear();
        let mut next = 0;
        for x in 0..w {
            while next < w && next <= x + radius {
                while queue.back().is_some_and(|&i| {
                    if max {
                        row[i] <= row[next]
                    } else {
                        row[i] >= row[next]
                    }
                }) {
                    queue.pop_back();
                }
                queue.push_back(next);
                next += 1;
            }
            while queue[0] + radius < x {
                queue.pop_front();
            }
            dst[x * h + y] = row[queue[0]];
        }
    }
    dst
}

fn binarize(image: &RgbImage) -> Option<Vec<bool>> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let gray: Vec<_> = image
        .pixels()
        .map(|p| {
            let [r, g, b] = p.0.map(u32::from);
            ((4899 * r + 9617 * g + 1868 * b + 8192) >> 14) as u8
        })
        .collect();
    if gray.iter().max()? - gray.iter().min()? < 20 {
        return None;
    }
    let radius = (w.min(h) / 8).max(15) / 2;
    let mut paper = gray.clone();
    for max in [true, false] {
        paper = extrema(&extrema(&paper, w, radius, max), h, radius, max);
    }
    let mut histogram = [0usize; 256];
    let norm: Vec<_> = gray
        .iter()
        .zip(paper)
        .map(|(&v, b)| {
            let n = (f64::from(v) * 255. / f64::from(b.max(1))).round_ties_even() as u8;
            histogram[n as usize] += 1;
            n
        })
        .collect();
    // Otsu's between-class variance.
    let total = norm.iter().map(|&v| v as f64).sum::<f64>();
    let (mut n, mut sum, mut best, mut threshold) = (0, 0., 0., 0);
    for (i, count) in histogram.into_iter().enumerate() {
        n += count;
        sum += (i * count) as f64;
        if n == 0 || n == norm.len() {
            continue;
        }
        let delta = sum * norm.len() as f64 - total * n as f64;
        let score = delta * delta / (n as f64 * (norm.len() - n) as f64);
        if score > best {
            best = score;
            threshold = i as u8;
        }
    }
    let ink: Vec<_> = norm.into_iter().map(|p| p <= threshold).collect();
    (ink.iter().filter(|&&v| v).count() * 100 <= 45 * ink.len()).then_some(ink)
}

fn components(ink: &[bool], w: usize) -> Vec<InkBox> {
    let h = ink.len() / w;
    let mut seen = vec![false; ink.len()];
    let mut stack = vec![];
    let mut boxes = vec![];
    for i in 0..ink.len() {
        if !ink[i] || seen[i] {
            continue;
        }
        seen[i] = true;
        stack.push(i);
        let mut b = InkBox::new(i % w, i / w);
        while let Some(k) = stack.pop() {
            let (x, y) = (k % w, k / w);
            b.add(x, y);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    if ink[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        boxes.push(b);
    }
    boxes
}

fn char_height(boxes: &[InkBox]) -> Option<f64> {
    let mut heights: Vec<_> = boxes
        .iter()
        .filter_map(|b| {
            let (w, h) = (b.width(), b.height());
            (h >= 5 && w <= 3 * h && b.count >= 4 && !(w >= 2 * h && h <= 6)).then_some(h as f64)
        })
        .collect();
    if heights.len() < 4 {
        return None;
    }
    heights.sort_by(f64::total_cmp);
    let p = 0.75 * (heights.len() - 1) as f64;
    let q = heights[p.floor() as usize] * (1. - p.fract()) + heights[p.ceil() as usize] * p.fract();
    let body = &heights[heights.partition_point(|&v| v < 0.4 * q)..];
    let hs = if body.len() >= 4 { body } else { &heights };
    Some((hs[hs.len() / 2] + hs[(hs.len() - 1) / 2]) / 2.)
}

fn line_boxes(crop: &RgbImage) -> Option<Vec<InkBox>> {
    let w = crop.width() as usize;
    let h = crop.height() as usize;
    let ink = binarize(crop)?;
    let boxes = components(&ink, w);
    let ch = char_height(&boxes)?;
    let mut occupied = vec![false; h];
    for b in &boxes {
        if b.count > (0.04 * ch * ch).max(1.) as usize {
            occupied[b.top..b.bottom].fill(true);
        }
    }
    let mut edges = vec![0];
    let mut start = 0;
    for (y, &used) in occupied.iter().enumerate() {
        if !used {
            continue;
        }
        if start > 0 && (y - start) as f64 >= (0.6 * ch).max(3.) {
            edges.push((start + y) / 2);
        }
        start = y + 1;
    }
    if edges.len() < 2 {
        return None;
    }
    // Protect numerator/denominator gaps around horizontal fraction bars.
    let reach = (1.5 * ch).round_ties_even() as usize;
    for b in &boxes {
        if (b.width() as f64) < 0.8 * ch
            || b.height() as f64 > (0.35 * ch).max(3.)
            || b.width() < 2 * b.height()
        {
            continue;
        }
        let row_ink = |y: usize| {
            ink[y * w + b.left..y * w + b.right]
                .iter()
                .filter(|&&v| v)
                .count()
        };
        let above = b.top.saturating_sub(reach)..b.top;
        let below = b.bottom..(b.bottom + reach).min(h);
        let min = ch
            * ch
            * if b.width() as f64 >= 2. * ch {
                0.07
            } else {
                0.15
            };
        if (above.clone().map(row_ink).sum::<usize>() as f64) < min
            || (below.clone().map(row_ink).sum::<usize>() as f64) < min
        {
            continue;
        }
        let top = above.rev().find(|&y| row_ink(y) > 0)?;
        let bottom = below.into_iter().find(|&y| row_ink(y) > 0)?;
        if (b.top - top - 1).min(bottom - b.bottom) as f64 <= 0.75 * ch {
            edges.retain(|&y| y <= top || y >= bottom);
        }
    }
    edges.push(h);
    let summary = |a: usize, b: usize| {
        let mut result = None;
        for y in a..b {
            for x in 0..w {
                if ink[y * w + x] {
                    result.get_or_insert_with(|| InkBox::new(x, y)).add(x, y);
                }
            }
        }
        result
    };
    let mut lines = edges
        .windows(2)
        .map(|p| summary(p[0], p[1]))
        .collect::<Option<Vec<_>>>()?;
    // Attach detached limits and accents to the closest line.
    while lines.len() > 1 {
        let Some(i) = lines.iter().position(|b| b.satellite(ch)) else {
            break;
        };
        let up = i > 0
            && (i + 1 == lines.len()
                || lines[i].top - lines[i - 1].bottom <= lines[i + 1].top - lines[i].bottom);
        let j = if up { i - 1 } else { i };
        edges.remove(j + 1);
        lines.remove(j + 1);
        lines[j] = summary(edges[j], edges[j + 1])?;
    }
    if lines.len() < 2 {
        return None;
    }
    let pad = (0.12 * ch).round_ties_even().max(1.) as usize;
    for (b, edge) in lines.iter_mut().zip(edges.windows(2)) {
        b.left = b.left.saturating_sub(pad);
        b.right = (b.right + pad).min(w);
        b.top = b.top.saturating_sub(pad).max(edge[0]);
        b.bottom = (b.bottom + pad).min(edge[1]);
    }
    Some(lines)
}

// Unit square to a convex quadrilateral, scaled to the crop pixel grid.
fn mapping(p: [[f64; 2]; 4], width: u32, height: u32) -> Option<Matrix> {
    let delta = |i: usize, j: usize| [p[i][0] - p[j][0], p[i][1] - p[j][1]];
    let cross = |[x, y]: [f64; 2], [u, v]: [f64; 2]| x * v - y * u;
    if (0..4).any(|i| cross(delta((i + 1) % 4, i), delta((i + 2) % 4, (i + 1) % 4)) <= 0.) {
        return None;
    }
    let (a, b) = (delta(1, 2), delta(3, 2));
    let c = [0, 1].map(|i| p[0][i] - p[1][i] + p[2][i] - p[3][i]);
    let (g, h) = (cross(c, b) / cross(a, b), cross(a, c) / cross(a, b));
    let (w, t) = (f64::from(width - 1), f64::from(height - 1));
    let row = |i: usize| {
        [
            (p[1][i] * (1. + g) - p[0][i]) / w,
            (p[3][i] * (1. + h) - p[0][i]) / t,
            p[0][i],
        ]
    };
    Some([row(0), row(1), [g / w, h / t, 1.]])
}

struct Split {
    to_crop: Matrix,
    width: u32,
    lines: Vec<(InkBox, BoundingBox)>,
}

fn split(image: &RgbImage, quad: &BoundingBox) -> Option<Split> {
    let points: [_; 4] = quad.points.as_slice().try_into().ok()?;
    let p = points.map(|v: Point| [f64::from(v.x), f64::from(v.y)]);
    let dist = |i: usize, j: usize| (p[i][0] - p[j][0]).hypot(p[i][1] - p[j][1]);
    let w = dist(0, 1).max(dist(3, 2)).round_ties_even() as u32;
    let h = dist(0, 3).max(dist(1, 2)).round_ties_even() as u32;
    if w.min(h) < 8
        || u64::from(w) * u64::from(h) > 4 * u64::from(image.width()) * u64::from(image.height())
    {
        return None;
    }
    let to_page = mapping(p, w, h)?;
    let to_crop = invert(&to_page)?;
    let crop = warp_perspective(image, &to_crop, w, h)?;
    let mut lines = vec![];
    for line in line_boxes(&crop)? {
        let (x, y, r, b) = (line.left, line.top, line.right - 1, line.bottom - 1);
        let pts = [(x, y), (r, y), (r, b), (x, b)].map(|(x, y)| {
            let [u, v] = project(&to_page, [x as f64, y as f64]);
            Point::new(
                u.clamp(0., image.width() as f64) as f32,
                v.clamp(0., image.height() as f64) as f32,
            )
        });
        let polygon = BoundingBox::new(pts.into());
        if polygon.width() < 1. || polygon.height() < 1. {
            return None;
        }
        lines.push((line, polygon));
    }
    Some(Split {
        to_crop,
        width: w,
        lines,
    })
}

// Match each equation number to the closest aligned row, without crossing
// a neighboring text column or taking a number from an unsplit formula.
fn number_row(
    index: usize,
    boxes: &[LayoutDetectionElement],
    splits: &[Option<Split>],
) -> Option<(usize, usize)> {
    let n = &boxes[index].bbox;
    let center = [
        (n.x_min() + n.x_max()) as f64 / 2.,
        (n.y_min() + n.y_max()) as f64 / 2.,
    ];
    let mut best = (f64::INFINITY, f64::INFINITY);
    let mut owner = None;
    for (i, s) in splits.iter().enumerate() {
        let Some(s) = s else { continue };
        let [x, y] = project(&s.to_crop, center);
        let dx = (-x).max(x - s.width as f64).max(0.);
        if dx > (s.width as f64 * 1.5).max(400.) {
            continue;
        }
        let p = &boxes[i].bbox;
        let gap = |b: &BoundingBox| (b.x_min() - n.x_max()).max(n.x_min() - b.x_max()).max(0.);
        let left = n.x_max().min(p.x_max());
        let right = n.x_min().max(p.x_min());
        if boxes.iter().enumerate().any(|(j, e)| {
            let b = &e.bbox;
            i != j
                && e.element_type != "formula_number"
                && b.y_min() < n.y_max()
                && b.y_max() > n.y_min()
                && ((right > left + 2.
                    && b.x_min() < right
                    && b.x_max() > left
                    && b.x_min() >= n.x_min().min(p.x_min())
                    && b.x_max() <= n.x_max().max(p.x_max()))
                    || (e.element_type == "display_formula"
                        && splits[j].is_none()
                        && gap(b) < gap(p)))
        }) {
            continue;
        }
        let avg =
            s.lines.iter().map(|(b, _)| b.height()).sum::<usize>() as f64 / s.lines.len() as f64;
        for (row, (b, _)) in s.lines.iter().enumerate() {
            let dy = (y - (b.top + b.bottom) as f64 / 2.).abs();
            if dy <= 0.95 * b.height() as f64 && (dx, dy / avg) < best {
                best = (dx, dy / avg);
                owner = Some((i, row));
            }
        }
    }
    owner
}

pub(super) fn split_formulas(image: &RgbImage, prediction: &mut LayoutPrediction) {
    let boxes = &prediction.detections.elements;
    if !prediction.quad_polygons || boxes.len() != prediction.polygons.len() {
        return;
    }
    let splits: Vec<_> = boxes
        .iter()
        .zip(&prediction.polygons)
        .map(|(e, quad)| {
            if e.element_type != "display_formula" {
                return None;
            }
            split(image, quad.as_ref()?)
        })
        .collect();
    if splits.iter().all(Option::is_none) {
        return;
    }
    let numbers: Vec<_> = boxes
        .iter()
        .enumerate()
        .map(|(i, e)| {
            if e.element_type == "formula_number" {
                number_row(i, boxes, &splits)
            } else {
                None
            }
        })
        .collect();
    let mut elements = vec![];
    let mut polygons = vec![];
    for (i, s) in splits.into_iter().enumerate() {
        if numbers[i].is_some() {
            continue;
        }
        if let Some(s) = s {
            for (row, (_, quad)) in s.lines.into_iter().enumerate() {
                let bbox = BoundingBox::from_coords(
                    quad.x_min().floor(),
                    quad.y_min().floor(),
                    quad.x_max().ceil(),
                    quad.y_max().ceil(),
                );
                elements.push(LayoutDetectionElement {
                    bbox,
                    ..boxes[i].clone()
                });
                polygons.push(Some(quad));
                for (j, &owner) in numbers.iter().enumerate() {
                    if owner == Some((i, row)) {
                        elements.push(boxes[j].clone());
                        polygons.push(prediction.polygons[j].clone());
                    }
                }
            }
        } else {
            elements.push(boxes[i].clone());
            polygons.push(prediction.polygons[i].clone());
        }
    }
    prediction.detections.elements = elements;
    prediction.polygons = polygons;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_separated_ink_rows_and_pairs_their_numbers() {
        let mut page = RgbImage::from_pixel(120, 80, image::Rgb([255; 3]));
        for y in [10, 45] {
            for x in [10, 25, 40, 55] {
                for i in x..x + 6 {
                    for j in y..y + 10 {
                        page.put_pixel(i, j, image::Rgb([0; 3]));
                    }
                }
            }
        }
        let mut prediction = LayoutPrediction {
            quad_polygons: true,
            ..Default::default()
        };
        for (name, bbox) in [
            (
                "display_formula",
                BoundingBox::from_coords(0., 0., 80., 70.),
            ),
            (
                "formula_number",
                BoundingBox::from_coords(90., 10., 100., 20.),
            ),
            (
                "formula_number",
                BoundingBox::from_coords(90., 45., 100., 55.),
            ),
        ] {
            prediction.polygons.push(Some(bbox.clone()));
            prediction.detections.elements.push(LayoutDetectionElement {
                bbox,
                element_type: name.into(),
                score: 0.9,
            });
        }
        let mut single = prediction.clone();
        split_formulas(&page, &mut prediction);
        assert_eq!(
            prediction
                .detections
                .elements
                .iter()
                .map(|e| e.element_type.as_str())
                .collect::<Vec<_>>(),
            [
                "display_formula",
                "formula_number",
                "display_formula",
                "formula_number"
            ]
        );
        for y in 10..55 {
            page.put_pixel(75, y, image::Rgb([0; 3]));
        }
        split_formulas(&page, &mut single);
        assert_eq!(single.detections.elements.len(), 3);
    }
}
