//! Shared detector and document layout selection.
//!
//! PaddleX layout_analysis/processors.py and object_detection/processors.py
//! (Copyright PaddlePaddle Authors, Apache-2.0) define the detector stages.

use super::{
    bbox_iou,
    polygon::{intersection as polygon_intersection, polygon_overlap, shoelace_area},
};
use crate::document::geometry::BoundingBox;
use crate::pipeline::layout::{ContainmentMode, LayoutPostprocessOptions, LayoutPrediction};

#[derive(Debug, Clone)]
pub(crate) struct LayoutCandidate {
    pub bbox: [f32; 4],
    pub label: String,
    pub class_id: usize,
    pub score: f32,
    pub query: usize,
    pub rank: usize,
    /// Detector quadrilateral (TL, TR, BR, BL) in page pixels, for models
    /// that predict one (PP-DocLayoutV4) outside rectangle mode.
    pub quad: Option<Quad>,
}

/// Four page-pixel corners, TL, TR, BR, BL.
pub(crate) type Quad = [[f64; 2]; 4];

/// A quad with its bounding box, area and (when convex) positively oriented
/// corners, computed once per region before the pairwise filters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QuadGeom {
    quad: Quad,
    aabb: [f64; 4],
    area: f64,
    convex: Option<Quad>,
}

impl QuadGeom {
    pub(crate) fn new(quad: Quad) -> Self {
        let aabb = quad.iter().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |e, p| {
                [
                    e[0].min(p[0]),
                    e[1].min(p[1]),
                    e[2].max(p[0]),
                    e[3].max(p[1]),
                ]
            },
        );
        let signed: f64 = (0..4)
            .map(|i| cross(quad[i], quad[(i + 1) % 4]))
            .sum::<f64>()
            / 2.;
        let turns = std::array::from_fn::<f64, 4, _>(|i| {
            let (a, b, c) = (quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]);
            cross([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]])
        });
        let convex = if signed > 0. && turns.iter().all(|&t| t >= 0.) {
            Some(quad)
        } else if signed < 0. && turns.iter().all(|&t| t <= 0.) {
            Some([quad[3], quad[2], quad[1], quad[0]])
        } else {
            None
        };
        Self {
            quad,
            aabb,
            area: signed.abs(),
            convex,
        }
    }

    /// Shoelace area.
    pub(crate) fn area(&self) -> f64 {
        self.area
    }

    /// Intersection area; disjoint or edge-touching bounding boxes share
    /// none. Convex pairs clip on the stack (Sutherland–Hodgman); concave or
    /// self-intersecting quads use the general polygon intersection.
    pub(crate) fn intersection(&self, other: &Self) -> f64 {
        let (a, b) = (self.aabb, other.aabb);
        if a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1] {
            return 0.;
        }
        match (&self.convex, &other.convex) {
            (Some(a), Some(b)) => convex_intersection(a, b),
            _ => polygon_intersection(&self.quad, &other.quad),
        }
    }
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Area of the intersection of two positively oriented convex quads by
/// Sutherland–Hodgman clipping in fixed stack buffers.
fn convex_intersection(subject: &Quad, clip: &Quad) -> f64 {
    const CAP: usize = 16;
    let mut polygon = [[0f64; 2]; CAP];
    polygon[..4].copy_from_slice(subject);
    let mut len = 4;
    let mut next = [[0f64; 2]; CAP];
    for edge in 0..4 {
        let (p, q) = (clip[edge], clip[(edge + 1) % 4]);
        let side = |v: [f64; 2]| cross([q[0] - p[0], q[1] - p[1]], [v[0] - p[0], v[1] - p[1]]);
        let mut count = 0;
        for i in 0..len {
            let (previous, current) = (polygon[(i + len - 1) % len], polygon[i]);
            let (sp, sc) = (side(previous), side(current));
            let crossing = |count: &mut usize, next: &mut [[f64; 2]; CAP]| {
                let t = sp / (sp - sc);
                next[*count] = [
                    previous[0] + t * (current[0] - previous[0]),
                    previous[1] + t * (current[1] - previous[1]),
                ];
                *count += 1;
            };
            if count + 2 > CAP {
                return polygon_intersection(subject, clip);
            }
            if sc >= 0. {
                if sp < 0. {
                    crossing(&mut count, &mut next);
                }
                next[count] = current;
                count += 1;
            } else if sp > 0. {
                // A previous vertex on the edge was already kept; only a
                // strictly inside one needs the crossing.
                crossing(&mut count, &mut next);
            }
        }
        if count < 3 {
            return 0.;
        }
        polygon = next;
        len = count;
    }
    shoelace_area(&polygon[..len])
}

fn area(b: [f32; 4]) -> f64 {
    (f64::from(b[2]) - f64::from(b[0])).max(0.) * (f64::from(b[3]) - f64::from(b[1])).max(0.)
}

fn intersection(a: [f32; 4], b: [f32; 4]) -> f64 {
    (f64::from(a[2].min(b[2])) - f64::from(a[0].max(b[0]))).max(0.)
        * (f64::from(a[3].min(b[3])) - f64::from(a[1].max(b[1]))).max(0.)
}

pub(crate) fn filter_candidates(
    mut boxes: Vec<LayoutCandidate>,
    width: u32,
    height: u32,
    options: &LayoutPostprocessOptions,
) -> Vec<LayoutCandidate> {
    if options.round_boxes {
        for candidate in &mut boxes {
            candidate.bbox = candidate.bbox.map(f32::round_ties_even);
        }
    }
    let geometry = |boxes: &[LayoutCandidate]| -> Vec<Option<QuadGeom>> {
        boxes.iter().map(|b| b.quad.map(QuadGeom::new)).collect()
    };
    if options.nms_same_class.is_some() || options.nms_cross_class.is_some() {
        let geoms = geometry(&boxes);
        let mut indices: Vec<_> = (0..boxes.len()).collect();
        indices.sort_by(|&a, &b| boxes[b].score.total_cmp(&boxes[a].score).then(b.cmp(&a)));
        let mut kept = Vec::new();
        for i in indices {
            let suppressed = kept.iter().any(|&j: &usize| {
                let threshold = if boxes[i].class_id == boxes[j].class_id {
                    options.nms_same_class
                } else {
                    options.nms_cross_class
                };
                threshold.is_some_and(|t| {
                    let iou = match (&geoms[i], &geoms[j]) {
                        (Some(a), Some(b)) => {
                            let inter = a.intersection(b);
                            let union = a.area() + b.area() - inter;
                            if union > 0. { inter / union } else { 0. }
                        }
                        _ => bbox_iou(boxes[i].bbox, boxes[j].bbox, 1.),
                    };
                    iou >= t
                })
            });
            if !suppressed {
                kept.push(i);
            }
        }
        boxes = kept.into_iter().map(|i| boxes[i].clone()).collect();
    }
    if boxes.len() > 1 {
        let limit = if width > height {
            options.landscape_image_ratio
        } else {
            options.portrait_image_ratio
        };
        if let Some(limit) = limit {
            let page_area = f64::from(width) * f64::from(height);
            let retained: Vec<_> = boxes
                .iter()
                .filter(|candidate| {
                    let b = candidate.bbox;
                    let region_area = match candidate.quad {
                        Some(quad) => QuadGeom::new(quad).area(),
                        None => area([
                            b[0].max(0.),
                            b[1].max(0.),
                            b[2].min(width as f32),
                            b[3].min(height as f32),
                        ]),
                    };
                    candidate.label != "image" || region_area <= limit * page_area
                })
                .cloned()
                .collect();
            if !retained.is_empty() {
                boxes = retained;
            }
        }
    }
    let mut keep = vec![true; boxes.len()];
    let geoms = geometry(&boxes);
    // Each class policy observes the same candidate set.
    for rule in &options.containment_rules {
        if rule.mode == ContainmentMode::Union {
            continue;
        }
        let mut contains = vec![false; boxes.len()];
        let mut contained = vec![false; boxes.len()];
        for (i, inner) in boxes.iter().enumerate() {
            if options.preserved_labels.contains(&inner.label) {
                continue;
            }
            let inner_area = geoms[i].map_or_else(|| area(inner.bbox), |g| g.area());
            if inner_area <= 0. {
                continue;
            }
            for (j, outer) in boxes.iter().enumerate() {
                if i == j {
                    continue;
                }
                let eligible = match rule.mode {
                    ContainmentMode::Large => outer.class_id == rule.class_id,
                    ContainmentMode::Small => inner.class_id == rule.class_id,
                    ContainmentMode::Union => false,
                };
                if !eligible {
                    continue;
                }
                let shared = match (&geoms[i], &geoms[j]) {
                    (Some(a), Some(b)) => a.intersection(b),
                    _ => intersection(inner.bbox, outer.bbox),
                };
                if shared / inner_area >= options.containment_ratio {
                    contained[i] = true;
                    contains[j] = true;
                }
            }
        }
        for i in 0..boxes.len() {
            keep[i] &= match rule.mode {
                ContainmentMode::Large => !contained[i],
                ContainmentMode::Small => !contains[i] || contained[i],
                ContainmentMode::Union => true,
            };
        }
    }
    boxes = boxes
        .into_iter()
        .zip(keep)
        .filter_map(|(b, keep)| keep.then_some(b))
        .collect();
    boxes.sort_by_key(|b| b.rank);
    boxes
}

pub(crate) fn filter_document_layout(
    prediction: &mut LayoutPrediction,
    options: &LayoutPostprocessOptions,
) {
    let boxes = &prediction.detections.elements;
    // Detector quads replace the rectangles in the overlap test (PaddleX
    // `filter_boxes` on 4-point models): the overlap is relative to the
    // smaller quad, and the larger quad survives.
    let quads: Option<Vec<QuadGeom>> = (prediction.quad_polygons
        && prediction.polygons.len() == boxes.len())
    .then(|| {
        prediction
            .polygons
            .iter()
            .map(|p| {
                let p = p.as_ref().filter(|p| p.points.len() == 4)?;
                Some(QuadGeom::new(std::array::from_fn(|k| {
                    [f64::from(p.points[k].x), f64::from(p.points[k].y)]
                })))
            })
            .collect()
    })
    .flatten();
    let mut dropped: Vec<_> = boxes
        .iter()
        .map(|b| options.drop_labels.contains(&b.element_type))
        .collect();
    for i in 0..boxes.len() {
        let a = &boxes[i];
        dropped[i] |= f64::from(a.bbox.x_max() - a.bbox.x_min()) < options.min_size
            || f64::from(a.bbox.y_max() - a.bbox.y_min()) < options.min_size;
        for j in i + 1..boxes.len() {
            if dropped[i] || dropped[j] {
                continue;
            }
            let b = &boxes[j];
            let bounds = |b: &BoundingBox| [b.x_min(), b.y_min(), b.x_max(), b.y_max()];
            let (a_box, b_box) = (bounds(&a.bbox), bounds(&b.bbox));
            let min_area = area(a_box).min(area(b_box));
            let ratio = if let Some(quads) = &quads {
                let small = quads[i].area().min(quads[j].area());
                if small > 0. {
                    quads[i].intersection(&quads[j]) / small
                } else {
                    0.
                }
            } else if options.single_precision_overlap {
                f64::from(super::calculate_overlap_ratio(&a.bbox, &b.bbox, "small"))
            } else if min_area > 0. {
                intersection(a_box, b_box) / min_area
            } else {
                0.
            };
            if options.inline_formula_overlap.is_some_and(|t| ratio > t) {
                if a.element_type == "inline_formula" {
                    dropped[i] = true;
                    continue;
                }
                if b.element_type == "inline_formula" {
                    dropped[j] = true;
                    continue;
                }
            }
            let threshold = options.overlap_threshold.map(|t| {
                if options.single_precision_overlap {
                    f64::from(t as f32)
                } else {
                    t
                }
            });
            if !threshold.is_some_and(|t| ratio > t) {
                continue;
            }
            let visual_a = options.visual_labels.contains(&a.element_type);
            let visual_b = options.visual_labels.contains(&b.element_type);
            let table_pair = a.element_type == "table" || b.element_type == "table";
            if a.element_type != b.element_type
                && (visual_a || visual_b)
                && (!options.table_visual_exemption || !table_pair || (visual_a && visual_b))
            {
                continue;
            }
            if let Some(threshold) = options.polygon_overlap_threshold
                && quads.is_none()
                && let Some(Some(polygon_a)) = prediction.polygons.get(i)
            {
                let polygon_b = prediction
                    .polygons
                    .get(j)
                    .and_then(Option::as_ref)
                    .unwrap_or(&b.bbox);
                let overlap = polygon_overlap(polygon_a, polygon_b, false);
                if if options.polygon_overlap_strict {
                    overlap <= threshold
                } else {
                    overlap < threshold
                } {
                    continue;
                }
            }
            let area_order = if let Some(quads) = &quads {
                quads[i].area() >= quads[j].area()
            } else if options.single_precision_overlap {
                super::calculate_bbox_area(&a.bbox) >= super::calculate_bbox_area(&b.bbox)
            } else {
                area(a_box) >= area(b_box)
            };
            if area_order {
                dropped[j] = true;
            } else {
                dropped[i] = true;
            }
        }
    }
    let elements = std::mem::take(&mut prediction.detections.elements);
    prediction.detections.elements = elements
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| (!dropped[i]).then_some(b))
        .collect();
    let polygons = std::mem::take(&mut prediction.polygons);
    prediction.polygons = polygons
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| (!dropped.get(i).copied().unwrap_or(true)).then_some(p))
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::layout::{ContainmentRule, LayoutDetectionElement, LayoutDetections};

    fn candidate(query: usize, class_id: usize, bbox: [f32; 4], score: f32) -> LayoutCandidate {
        LayoutCandidate {
            query,
            rank: query,
            class_id,
            label: if class_id == 14 { "image" } else { "text" }.into(),
            bbox,
            score,
            quad: None,
        }
    }

    #[test]
    fn detector_and_document_filters_keep_reference_stage_order() {
        let boundary = vec![
            super::super::DetectedBox {
                bbox: BoundingBox::from_coords(0., 0., 10., 10.),
                label: "text".into(),
                score: 0.9,
            },
            super::super::DetectedBox {
                bbox: BoundingBox::from_coords(3., 0., 13., 10.),
                label: "text".into(),
                score: 0.8,
            },
        ];
        assert_eq!(super::super::filter_overlap_boxes(boundary, 0.7).len(), 2);
        let options = LayoutPostprocessOptions::paddlex();
        let boxes = vec![
            candidate(0, 22, [0., 0., 100., 100.], 0.8),
            candidate(1, 22, [0., 0., 100., 100.], 0.9),
            candidate(2, 21, [0., 0., 100., 100.], 0.7),
            candidate(3, 22, [150., 0., 180., 30.], 0.6),
        ];
        let retained = filter_candidates(boxes, 200, 200, &options);
        assert_eq!(
            retained.iter().map(|b| b.query).collect::<Vec<_>>(),
            vec![1, 3]
        );
        let options = LayoutPostprocessOptions::default()
            .with_containment_ratio(0.8)
            .with_containment_rules(vec![
                ContainmentRule::default()
                    .with_class_id(21)
                    .with_mode(ContainmentMode::Large),
            ]);
        let boxes = vec![
            candidate(0, 22, [0., 0., 10., 10.], 0.9),
            candidate(1, 21, [2., 0., 12., 10.], 0.8),
        ];
        assert_eq!(filter_candidates(boxes, 100, 100, &options)[0].query, 1);
        // An all-image page keeps its candidates when the size filter removes all.
        let boxes = vec![
            candidate(0, 14, [0., 0., 100., 100.], 0.9),
            candidate(1, 14, [0., 0., 100., 100.], 0.8),
        ];
        let options = LayoutPostprocessOptions::default().with_portrait_image_ratio(Some(0.93));
        assert_eq!(filter_candidates(boxes, 100, 100, &options).len(), 2);

        let mut prediction = LayoutPrediction::from(LayoutDetections::new(vec![
            LayoutDetectionElement {
                bbox: BoundingBox::from_coords(0., 0., 30., 30.),
                element_type: "text".into(),
                score: 0.9,
            },
            LayoutDetectionElement {
                bbox: BoundingBox::from_coords(5., 5., 20., 20.),
                element_type: "inline_formula".into(),
                score: 0.9,
            },
            LayoutDetectionElement {
                bbox: BoundingBox::from_coords(40., 0., 45., 20.),
                element_type: "text".into(),
                score: 0.9,
            },
        ]));
        prediction.polygons = vec![None, Some(BoundingBox::from_coords(5., 5., 20., 20.)), None];
        filter_document_layout(&mut prediction, &LayoutPostprocessOptions::paddlex());
        assert_eq!(prediction.detections.elements.len(), 1);
        assert_eq!(prediction.polygons.len(), 1);
    }

    /// Rotated quads whose rectangles overlap heavily but whose areas barely
    /// do survive NMS, containment and the document filter; quads that do
    /// overlap are suppressed by their own IoU.
    #[test]
    fn quads_replace_rectangles_in_every_overlap_test() {
        // Two thin diagonal strips sharing nearly the same bounding box.
        let strip = |offset: f64| -> Quad {
            [
                [offset, 0.],
                [offset + 10., 0.],
                [offset + 100., 90.],
                [offset + 90., 90.],
            ]
        };
        let bounds = |q: &Quad| {
            [
                q.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min) as f32,
                q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min) as f32,
                q.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max) as f32,
                q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) as f32,
            ]
        };
        let with_quad = |query, class_id, quad: Quad, score| LayoutCandidate {
            quad: Some(quad),
            ..candidate(query, class_id, bounds(&quad), score)
        };
        let (a, b) = (strip(0.), strip(20.));
        assert!(bbox_iou(bounds(&a), bounds(&b), 1.) > 0.6);
        let options = LayoutPostprocessOptions::paddlex();
        let kept = filter_candidates(
            vec![with_quad(0, 22, a, 0.9), with_quad(1, 22, b, 0.8)],
            200,
            200,
            &options,
        );
        assert_eq!(kept.len(), 2);
        let kept = filter_candidates(
            vec![with_quad(0, 22, a, 0.9), with_quad(1, 22, strip(1.), 0.8)],
            200,
            200,
            &options,
        );
        assert_eq!(kept.iter().map(|c| c.query).collect::<Vec<_>>(), vec![0]);
        // Containment: a paragraph title (class 17, Large) inside a text quad.
        let inner: Quad = [[40., 40.], [50., 40.], [50., 50.], [40., 50.]];
        let outer: Quad = [[0., 0.], [100., 0.], [100., 100.], [0., 100.]];
        let kept = filter_candidates(
            vec![with_quad(0, 22, inner, 0.9), with_quad(1, 17, outer, 0.8)],
            200,
            200,
            &options,
        );
        assert_eq!(kept.iter().map(|c| c.query).collect::<Vec<_>>(), vec![1]);

        let element = |q: &Quad| {
            let b = bounds(q);
            LayoutDetectionElement {
                bbox: BoundingBox::from_coords(b[0], b[1], b[2], b[3]),
                element_type: "text".into(),
                score: 0.9,
            }
        };
        let polygon = |q: &Quad| {
            Some(BoundingBox::new(
                q.iter()
                    .map(|p| crate::document::geometry::Point::new(p[0] as f32, p[1] as f32))
                    .collect(),
            ))
        };
        let mut prediction =
            LayoutPrediction::from(LayoutDetections::new(vec![element(&a), element(&b)]));
        prediction.polygons = vec![polygon(&a), polygon(&b)];
        prediction.quad_polygons = true;
        filter_document_layout(&mut prediction, &options);
        assert_eq!(prediction.detections.elements.len(), 2);
        prediction.quad_polygons = false;
        filter_document_layout(
            &mut prediction,
            &options.clone().with_polygon_overlap_threshold(None),
        );
        assert_eq!(prediction.detections.elements.len(), 1);
    }

    /// The stack Sutherland–Hodgman path agrees with the general polygon
    /// intersection on rotated, partial, contained, disjoint and degenerate
    /// convex quads, and concave or self-intersecting quads fall back to it.
    #[test]
    fn convex_quad_intersection_matches_the_polygon_sweep() {
        let rotate = |q: Quad, angle: f64, c: [f64; 2]| -> Quad {
            let (s, k) = angle.sin_cos();
            q.map(|p| {
                let (x, y) = (p[0] - c[0], p[1] - c[1]);
                [c[0] + x * k - y * s, c[1] + x * s + y * k]
            })
        };
        let square = |x: f64, y: f64, side: f64| -> Quad {
            [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]
        };
        let cases: Vec<(Quad, Quad)> = vec![
            (square(0., 0., 10.), square(5., 5., 10.)),
            (square(0., 0., 10.), square(2., 2., 3.)),
            (square(0., 0., 10.), square(20., 0., 5.)),
            (
                square(0., 0., 10.),
                rotate(square(0., 0., 10.), 0.4, [5., 5.]),
            ),
            (
                rotate(square(3., 1., 8.), -0.7, [7., 5.]),
                square(0., 0., 10.),
            ),
            // Clockwise corners are re-oriented.
            (
                square(0., 0., 10.),
                [[4., 4.], [4., 14.], [14., 14.], [14., 4.]],
            ),
            (
                square(0., 0., 10.),
                [[1., 1.], [5., 1.], [9., 1.], [3., 1.]],
            ),
        ];
        for (a, b) in cases {
            let (ga, gb) = (QuadGeom::new(a), QuadGeom::new(b));
            let fast = ga.intersection(&gb);
            let reference = polygon_intersection(&a, &b);
            assert!(
                (fast - reference).abs() < 1e-9,
                "{a:?} {b:?}: {fast} vs {reference}"
            );
        }
        // Concave (dart) and bowtie quads take the general path.
        let dart: Quad = [[0., 0.], [10., 5.], [0., 10.], [4., 5.]];
        let bowtie: Quad = [[0., 0.], [10., 10.], [10., 0.], [0., 10.]];
        for quad in [dart, bowtie] {
            let geom = QuadGeom::new(quad);
            assert!(geom.convex.is_none());
            let other = square(2., 2., 6.);
            assert_eq!(
                geom.intersection(&QuadGeom::new(other)),
                polygon_intersection(&quad, &other)
            );
        }
    }
}
