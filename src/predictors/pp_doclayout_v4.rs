//! PP-DocLayoutV4 post-processing: quad geometry, D²RO reading order and
//! quad-aware filtering.
//!
//! Ported from PaddleX 3.8 `layout_analysis/utils.py` (reading order) and the
//! quad path of `LayoutAnalysisProcess.apply` in `layout_analysis/processors.py`
//! (Copyright PaddlePaddle Authors, Apache-2.0).

use crate::predictors::MergeBboxMode;
use std::collections::HashMap;

/// Settings for one image's post-processing.
pub(super) struct V4Params<'a> {
    /// Threshold for classes without their own entry; scores must exceed it.
    pub score_threshold: f32,
    /// Per-class thresholds by class ID.
    pub class_thresholds: Option<&'a HashMap<usize, f32>>,
    pub num_classes: usize,
    pub layout_nms: bool,
    pub image_class_id: Option<usize>,
    pub formula_class_id: Option<usize>,
    pub merge_modes: Option<&'a HashMap<usize, MergeBboxMode>>,
}

/// One image's slice of the model outputs.
pub(super) struct V4Image<'a> {
    /// Rows `[class, score, x1, y1, ..., x4, y4]`, flattened.
    pub boxes: &'a [f32],
    /// Decoder query of each row.
    pub qi: &'a [i64],
    /// Row-major `num_queries x num_queries` relative-order logits.
    pub rel_logits: &'a [f32],
    /// Row-major `num_queries x num_queries` successor logits.
    pub roor_logits: &'a [f32],
    pub num_queries: usize,
    pub width: f32,
    pub height: f32,
}

/// A detection that survived filtering, in reading order.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct V4Detection {
    pub class_id: usize,
    pub score: f32,
    /// Rounded enclosing box `[x1, y1, x2, y2]` of the quad, not yet clipped.
    pub aabb: [f32; 4],
}

type Point = [f64; 2];
type Quad = [Point; 4];

const ROW: usize = 10;

/// Filters one image's rows and returns the survivors sorted by decoded
/// reading order.
pub(super) fn postprocess_image(image: &V4Image<'_>, params: &V4Params<'_>) -> Vec<V4Detection> {
    let rows: Vec<&[f32]> = image
        .boxes
        .as_chunks::<ROW>()
        .0
        .iter()
        .map(|r| r.as_slice())
        .collect();
    let passes = |r: usize| {
        let (class, score) = (rows[r][0], rows[r][1]);
        if !class.is_finite() || class < 0.0 || class as usize >= params.num_classes {
            return false;
        }
        let threshold = params
            .class_thresholds
            .and_then(|t| t.get(&(class as usize)).copied())
            .unwrap_or(params.score_threshold);
        score > threshold
    };
    let mut keep: Vec<usize> = (0..rows.len()).filter(|&r| passes(r)).collect();
    // A threshold dict selects one class at a time, in ascending class order.
    if params.class_thresholds.is_some() {
        keep.sort_by_key(|&r| rows[r][0] as usize);
    }
    if keep.is_empty() {
        return Vec::new();
    }

    let classes: Vec<usize> = keep.iter().map(|&r| rows[r][0] as usize).collect();
    let scores: Vec<f32> = keep.iter().map(|&r| rows[r][1]).collect();
    let quads: Vec<QuadGeom> = keep
        .iter()
        .map(|&r| {
            let row = rows[r];
            QuadGeom::new(std::array::from_fn(|k| {
                [f64::from(row[2 + 2 * k]), f64::from(row[3 + 2 * k])]
            }))
        })
        .collect();
    let queries: Vec<usize> = keep.iter().map(|&r| image.qi[r] as usize).collect();
    let ranks = reading_order(
        &queries,
        image.rel_logits,
        image.roor_logits,
        image.num_queries,
    );

    // Indices into the thresholded boxes.
    let mut alive: Vec<usize> = (0..keep.len()).collect();

    if params.layout_nms {
        alive = nms_quad(&alive, &classes, &scores, &quads);
    }

    if let Some(image_class) = params.image_class_id
        && alive.len() > 1
    {
        let threshold = if image.width > image.height {
            0.82
        } else {
            0.93
        };
        let limit = threshold * f64::from(image.width) * f64::from(image.height);
        let is_large = |&i: &usize| classes[i] == image_class && quads[i].area > limit;
        if !alive.iter().all(is_large) {
            alive.retain(|i| !is_large(i));
        }
    }

    if let Some(merge_modes) = params.merge_modes {
        let mut retained = vec![true; alive.len()];
        for (&category, &mode) in merge_modes {
            if mode == MergeBboxMode::Union {
                continue;
            }
            let (contains, contained) = containment(
                &alive,
                &classes,
                &quads,
                params.formula_class_id,
                category,
                mode,
            );
            for k in 0..alive.len() {
                retained[k] &= match mode {
                    MergeBboxMode::Large => !contained[k],
                    MergeBboxMode::Small => !contains[k] || contained[k],
                    MergeBboxMode::Union => true,
                };
            }
        }
        alive = alive
            .into_iter()
            .zip(retained)
            .filter_map(|(i, keep)| keep.then_some(i))
            .collect();
    }

    alive.sort_by_key(|&i| ranks[i]);
    alive
        .into_iter()
        .map(|i| V4Detection {
            class_id: classes[i],
            score: scores[i],
            // The f32 corners' extent, as PaddleX rounds it.
            aabb: quads[i].aabb.map(|v| (v as f32).round_ties_even()),
        })
        .collect()
}

/// A quad with the geometry every pairwise test needs, computed once.
#[derive(Debug, Clone)]
struct QuadGeom {
    points: Quad,
    /// `[x_min, y_min, x_max, y_max]`.
    aabb: [f64; 4],
    /// Shoelace area.
    area: f64,
    /// The corners in counter-clockwise order when the quad is convex.
    convex: Option<Quad>,
}

impl QuadGeom {
    fn new(points: Quad) -> Self {
        let aabb = points.iter().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |acc, p| {
                [
                    acc[0].min(p[0]),
                    acc[1].min(p[1]),
                    acc[2].max(p[0]),
                    acc[3].max(p[1]),
                ]
            },
        );
        let signed = signed_area(&points);
        let turns: [f64; 4] = std::array::from_fn(|i| {
            let (a, b, c) = (points[i], points[(i + 1) % 4], points[(i + 2) % 4]);
            (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        });
        let convex =
            (turns.iter().all(|&t| t >= 0.0) || turns.iter().all(|&t| t <= 0.0)) && signed != 0.0;
        Self {
            points,
            aabb,
            area: signed.abs(),
            convex: convex.then(|| {
                let mut ccw = points;
                if signed < 0.0 {
                    ccw.reverse();
                }
                ccw
            }),
        }
    }
}

fn signed_area(points: &[Point]) -> f64 {
    (0..points.len())
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % points.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
}

/// Intersection area of two quads. Disjoint (or edge-touching) bounding boxes
/// share no area. Convex quads are clipped directly; anything else is
/// measured as a simple polygon by its winding, where shapely would first
/// repair a self-intersecting quad.
fn quad_intersection(a: &QuadGeom, b: &QuadGeom) -> f64 {
    let (ea, eb) = (a.aabb, b.aabb);
    if ea[2] <= eb[0] || eb[2] <= ea[0] || ea[3] <= eb[1] || eb[3] <= ea[1] {
        return 0.0;
    }
    match (&a.convex, &b.convex) {
        (Some(a), Some(b)) => convex_intersection_area(a, b),
        _ => polygon_intersection_area(&a.points, &b.points),
    }
}

/// Sutherland–Hodgman clipping of one counter-clockwise convex quad by
/// another. Each half-plane adds at most one vertex in exact arithmetic; the
/// buffers leave room for rounding noise and fall back to the general
/// intersection rather than overflow.
fn convex_intersection_area(subject: &Quad, clip: &Quad) -> f64 {
    const CAP: usize = 16;
    let mut polygon = [[0.0; 2]; CAP];
    let mut clipped = [[0.0; 2]; CAP];
    polygon[..4].copy_from_slice(subject);
    let mut len = 4;
    for k in 0..4 {
        let (p, q) = (clip[k], clip[(k + 1) % 4]);
        // Positive on the inner (left) side of the edge p -> q.
        let side = |v: Point| (q[0] - p[0]) * (v[1] - p[1]) - (q[1] - p[1]) * (v[0] - p[0]);
        let crossing = |a: Point, b: Point, sa: f64, sb: f64| {
            let t = sa / (sa - sb);
            [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
        };
        let mut out = 0;
        for i in 0..len {
            let (previous, current) = (polygon[(i + len - 1) % len], polygon[i]);
            let (sp, sc) = (side(previous), side(current));
            if out + 2 > CAP {
                return polygon_intersection_area(subject, clip);
            }
            if sc >= 0.0 {
                if sp < 0.0 {
                    clipped[out] = crossing(previous, current, sp, sc);
                    out += 1;
                }
                clipped[out] = current;
                out += 1;
            } else if sp > 0.0 {
                // A previous vertex on the edge was already kept; only a
                // strictly inside one needs the crossing.
                clipped[out] = crossing(previous, current, sp, sc);
                out += 1;
            }
        }
        if out == 0 {
            return 0.0;
        }
        polygon[..out].copy_from_slice(&clipped[..out]);
        len = out;
    }
    signed_area(&polygon[..len]).abs()
}

/// Area shared by two simple polygons, integrated over vertical slabs whose
/// boundaries are every vertex and edge crossing, so the covered intervals
/// change linearly inside each slab and the midpoint length is exact.
fn polygon_intersection_area(a: &[Point], b: &[Point]) -> f64 {
    let edges = |p: &[Point]| -> Vec<(Point, Point)> {
        (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).collect()
    };
    let (edges_a, edges_b) = (edges(a), edges(b));
    let all: Vec<_> = edges_a.iter().chain(&edges_b).copied().collect();
    let mut xs: Vec<f64> = a.iter().chain(b).map(|p| p[0]).collect();
    for (i, &(p, q)) in all.iter().enumerate() {
        let r = [q[0] - p[0], q[1] - p[1]];
        for &(s, t) in &all[i + 1..] {
            let d = [t[0] - s[0], t[1] - s[1]];
            let denominator = r[0] * d[1] - r[1] * d[0];
            if denominator.abs() < 1e-12 {
                continue;
            }
            let sp = [s[0] - p[0], s[1] - p[1]];
            let u = (sp[0] * d[1] - sp[1] * d[0]) / denominator;
            let v = (sp[0] * r[1] - sp[1] * r[0]) / denominator;
            if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                xs.push(p[0] + u * r[0]);
            }
        }
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|x, y| (*x - *y).abs() < 1e-10);

    // Interior intervals of a polygon on the vertical line through `x`.
    let intervals = |edges: &[(Point, Point)], x: f64| {
        let mut crossings: Vec<f64> = edges
            .iter()
            .filter(|(p, q)| x > p[0].min(q[0]) && x < p[0].max(q[0]))
            .map(|(p, q)| p[1] + (x - p[0]) * (q[1] - p[1]) / (q[0] - p[0]))
            .collect();
        crossings.sort_by(f64::total_cmp);
        crossings.as_chunks::<2>().0.to_vec()
    };
    xs.windows(2)
        .map(|w| {
            let x = (w[0] + w[1]) / 2.0;
            let (ia, ib) = (intervals(&edges_a, x), intervals(&edges_b, x));
            let overlap: f64 = ia
                .iter()
                .flat_map(|s| {
                    ib.iter()
                        .map(move |t| (s[1].min(t[1]) - s[0].max(t[0])).max(0.0))
                })
                .sum();
            overlap * (w[1] - w[0])
        })
        .sum()
}

/// `nms_quad`: greedy suppression by quad IoU, 0.6 within a class and 0.98
/// across classes.
fn nms_quad(
    candidates: &[usize],
    classes: &[usize],
    scores: &[f32],
    quads: &[QuadGeom],
) -> Vec<usize> {
    let mut order = candidates.to_vec();
    // Descending score; ties take the later box first, like a reversed argsort.
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(b.cmp(&a)));
    let mut selected = Vec::new();
    while !order.is_empty() {
        let current = order.remove(0);
        selected.push(current);
        order.retain(|&other| {
            let intersection = quad_intersection(&quads[current], &quads[other]);
            let union = quads[current].area + quads[other].area - intersection;
            let iou = if union > 0.0 {
                intersection / union
            } else {
                0.0
            };
            let threshold = if classes[current] == classes[other] {
                0.6
            } else {
                0.98
            };
            iou < threshold
        });
    }
    selected
}

/// `check_containment_quad` over the boxes in `alive`, returning
/// `(contains_other, contained_by_other)` flags aligned with `alive`.
fn containment(
    alive: &[usize],
    classes: &[usize],
    quads: &[QuadGeom],
    formula_class: Option<usize>,
    category: usize,
    mode: MergeBboxMode,
) -> (Vec<bool>, Vec<bool>) {
    let n = alive.len();
    let mut contains = vec![false; n];
    let mut contained = vec![false; n];
    for (i, &bi) in alive.iter().enumerate() {
        for (j, &bj) in alive.iter().enumerate() {
            if i == j {
                continue;
            }
            if formula_class.is_some_and(|f| classes[bi] == f && classes[bj] != f) {
                continue;
            }
            let eligible = match mode {
                MergeBboxMode::Large => classes[bj] == category,
                MergeBboxMode::Small => classes[bi] == category,
                MergeBboxMode::Union => false,
            };
            if eligible
                && quads[bi].area > 0.0
                && quad_intersection(&quads[bi], &quads[bj]) / quads[bi].area >= 0.9
            {
                contained[i] = true;
                contains[j] = true;
            }
        }
    }
    (contains, contained)
}

/// `compute_reading_order`: 0-based ranks for boxes whose decoder queries are
/// `queries`. A query kept under several labels appears once in the decode and
/// gives all of its boxes the same rank.
fn reading_order(
    queries: &[usize],
    rel_logits: &[f32],
    roor_logits: &[f32],
    num_queries: usize,
) -> Vec<usize> {
    if queries.len() <= 1 {
        return vec![0; queries.len()];
    }
    let mut unique = queries.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let n = unique.len();
    // Only the kept queries' submatrix is read.
    let sub = |m: &[f32]| -> Vec<f32> {
        unique
            .iter()
            .flat_map(|&i| unique.iter().map(move |&j| m[i * num_queries + j]))
            .collect()
    };
    let positions = decode_order(&sub(roor_logits), &sub(rel_logits), n);
    queries
        .iter()
        .map(|q| positions[unique.binary_search(q).expect("query is in unique set")])
        .collect()
}

/// `_get_order_single_image`: decodes `pos[node]` from row-major `n x n`
/// successor (`roor`) and relative-order (`rel`) logits.
fn decode_order(roor: &[f32], rel: &[f32], n: usize) -> Vec<usize> {
    // Positive successor logits, in row-major order.
    let mut edges: Vec<(usize, usize, f32)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j && roor[i * n + j] > 0.0 {
                edges.push((i, j, roor[i * n + j]));
            }
        }
    }
    remove_cycles(n, &mut edges);
    let components = connected_components(n, &edges);

    // Numerically stable sigmoid; masked entries reach +-1e4.
    let rel_scores: Vec<f32> = (0..n * n)
        .map(|k| {
            if k / n == k % n {
                return 0.0;
            }
            let x = rel[k];
            let e = (-x.abs()).exp();
            if x >= 0.0 {
                1.0 / (1.0 + e)
            } else {
                e / (1.0 + e)
            }
        })
        .collect();
    // Votes and component means accumulate in f64.
    let votes: Vec<f64> = (0..n)
        .map(|j| (0..n).map(|i| f64::from(rel_scores[i * n + j])).sum())
        .collect();

    let sequences: Vec<Vec<usize>> = components
        .iter()
        .map(|component| {
            if component.len() == 1 {
                return component.clone();
            }
            // Components list their nodes in ascending order already.
            let local = |node: usize| component.binary_search(&node).ok();
            let local_edges: Vec<(usize, usize)> = edges
                .iter()
                .filter_map(|&(u, v, _)| Some((local(u)?, local(v)?)))
                .collect();
            let m = component.len();
            let local_rel: Vec<f32> = component
                .iter()
                .flat_map(|&a| component.iter().map(move |&b| (a, b)))
                .map(|(a, b)| rel_scores[a * n + b])
                .collect();
            topological_sort(m, &local_edges, &local_rel)
                .into_iter()
                .map(|i| component[i])
                .collect()
        })
        .collect();

    let mut by_votes: Vec<(f64, usize)> = components
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            (
                c.iter().map(|&node| votes[node]).sum::<f64>() / c.len() as f64,
                ci,
            )
        })
        .collect();
    by_votes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut positions = vec![0; n];
    for (rank, node) in by_votes
        .iter()
        .flat_map(|&(_, ci)| sequences[ci].iter().copied())
        .enumerate()
    {
        positions[node] = rank;
    }
    positions
}

/// `_remove_cycles`: repeatedly drops the weakest edge of the first cycle a
/// DFS finds until the graph is acyclic.
fn remove_cycles(n: usize, edges: &mut Vec<(usize, usize, f32)>) {
    while let Some(cycle) = find_cycle(n, edges) {
        let mut weakest: Option<(usize, f32)> = None;
        for k in 0..cycle.len() {
            let (i, j) = (cycle[k], cycle[(k + 1) % cycle.len()]);
            if let Some(position) = edges.iter().position(|&(u, v, _)| (u, v) == (i, j)) {
                let confidence = edges[position].2;
                if weakest.is_none_or(|(_, c)| confidence < c) {
                    weakest = Some((position, confidence));
                }
            }
        }
        match weakest {
            Some((position, _)) => {
                edges.remove(position);
            }
            None => break,
        }
    }
}

/// `_find_cycle`: the first cycle found by a DFS from each unvisited node in
/// ascending order, following edges in insertion order.
fn find_cycle(n: usize, edges: &[(usize, usize, f32)]) -> Option<Vec<usize>> {
    let mut graph = vec![Vec::new(); n];
    for &(i, j, _) in edges {
        graph[i].push(j);
    }
    struct Search<'a> {
        graph: &'a [Vec<usize>],
        visited: Vec<bool>,
        on_stack: Vec<bool>,
        path: Vec<usize>,
    }
    impl Search<'_> {
        fn visit(&mut self, vertex: usize) -> Option<Vec<usize>> {
            self.visited[vertex] = true;
            self.on_stack[vertex] = true;
            self.path.push(vertex);
            for &next in &self.graph[vertex] {
                if !self.visited[next] {
                    if let Some(cycle) = self.visit(next) {
                        return Some(cycle);
                    }
                } else if self.on_stack[next] {
                    let start = self.path.iter().position(|&p| p == next)?;
                    return Some(self.path[start..].to_vec());
                }
            }
            self.path.pop();
            self.on_stack[vertex] = false;
            None
        }
    }
    let mut search = Search {
        graph: &graph,
        visited: vec![false; n],
        on_stack: vec![false; n],
        path: Vec::new(),
    };
    for node in 0..n {
        if !search.visited[node] {
            search.path.clear();
            if let Some(cycle) = search.visit(node) {
                return Some(cycle);
            }
        }
    }
    None
}

/// `_find_connected_components` of the undirected graph, each listed in
/// ascending node order and ordered by its first node.
fn connected_components(n: usize, edges: &[(usize, usize, f32)]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(i, j, _) in edges {
        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
        if ri != rj {
            parent[ri] = rj;
        }
    }
    let mut slot_of_root: HashMap<usize, usize> = HashMap::new();
    let mut components: Vec<Vec<usize>> = Vec::new();
    for node in 0..n {
        let root = find(&mut parent, node);
        let slot = *slot_of_root.entry(root).or_insert_with(|| {
            components.push(Vec::new());
            components.len() - 1
        });
        components[slot].push(node);
    }
    components
}

/// `_topological_sort`: Kahn's algorithm that, among the nodes without a
/// remaining predecessor, takes the one with the highest Borda count over the
/// other candidates (ties to the smaller index).
fn topological_sort(m: usize, edges: &[(usize, usize)], rel: &[f32]) -> Vec<usize> {
    let mut in_degree = vec![0usize; m];
    let mut graph = vec![Vec::new(); m];
    for &(i, j) in edges {
        graph[i].push(j);
        in_degree[j] += 1;
    }
    let mut candidates: Vec<usize> = (0..m).filter(|&i| in_degree[i] == 0).collect();
    let mut result = Vec::with_capacity(m);
    while !candidates.is_empty() {
        let best = if candidates.len() == 1 {
            candidates[0]
        } else {
            let mut best: Option<(usize, f32)> = None;
            for &c in &candidates {
                let score: f32 = candidates
                    .iter()
                    .filter(|&&o| o != c)
                    .map(|&o| rel[c * m + o])
                    .sum();
                if best.is_none_or(|(b, s)| score > s || (score == s && c < b)) {
                    best = Some((c, score));
                }
            }
            best.expect("candidates are non-empty").0
        };
        let position = candidates
            .iter()
            .position(|&c| c == best)
            .expect("best is a candidate");
        candidates.remove(position);
        result.push(best);
        for &next in &graph[best] {
            in_degree[next] -= 1;
            if in_degree[next] == 0 {
                candidates.push(next);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(n: usize, entries: &[(usize, usize, f32)], fill: f32) -> Vec<f32> {
        let mut m = vec![fill; n * n];
        for &(i, j, v) in entries {
            m[i * n + j] = v;
        }
        m
    }

    // Keep these D²RO fixtures in sync across the classic and VL predictors.
    #[test]
    fn d2ro_boundary_ranks() {
        let rank =
            |queries: &[usize], n, rel: &[(usize, usize, f32)], succ: &[(usize, usize, f32)]| {
                let relative = matrix(n, rel, 0.0);
                let successor = matrix(n, succ, 0.0);
                reading_order(queries, &relative, &successor, n)
            };
        // Equal cycle weights drop the first DFS edge, 0 -> 1.
        let cycle = [(0, 1, 2.0), (1, 2, 2.0), (2, 0, 2.0)];
        assert_eq!(rank(&[0, 1, 2], 3, &[], &cycle), [2, 0, 1]);
        // Only the retained subgraph contributes, even with repeated queries.
        assert_eq!(rank(&[0, 2, 0, 2], 3, &[], &cycle), [1, 0, 1, 0]);

        let components = [(0, 1, 1.0), (3, 2, 1.0)];
        let all = [0, 1, 2, 3];
        assert_eq!(rank(&all, 4, &[], &components), [0, 1, 3, 2]);
        assert_eq!(rank(&all, 4, &[(2, 0, 1e-6)], &components), [2, 3, 1, 0]);

        let diagonal = [
            (0, 0, f32::INFINITY),
            (1, 1, f32::NEG_INFINITY),
            (2, 2, 2.0),
        ];
        assert_eq!(rank(&[0, 1, 2], 3, &diagonal, &diagonal), [0, 1, 2]);
        let edges = [
            (0, 2, f32::INFINITY),
            (1, 2, 1.0),
            (0, 1, f32::NAN),
            (1, 0, f32::NEG_INFINITY),
        ];
        let votes = [(0, 1, f32::NEG_INFINITY), (1, 0, f32::INFINITY)];
        assert_eq!(rank(&[0, 1, 2], 3, &votes, &edges), [1, 0, 2]);
        // NaN makes the two ready nodes' scores unordered. Classic keeps the first.
        assert_eq!(rank(&[0, 1, 2], 3, &[(0, 1, f32::NAN)], &edges), [0, 1, 2]);
    }

    /// A successor cycle 0 -> 1 -> 2 -> 0 loses its weakest edge (2 -> 0), and
    /// the unlinked query 3 is placed by its relative-order votes: it reads
    /// before the chain because every other query "comes after" it.
    #[test]
    fn decodes_reading_order_through_cycles_and_components() {
        let n = 4;
        let mut roor = vec![-5.0f32; n * n];
        roor[1] = 5.0; // 0 -> 1
        roor[n + 2] = 3.0; // 1 -> 2
        roor[2 * n] = 1.0; // 2 -> 0
        let mut rel = vec![0.0f32; n * n];
        for j in 0..3 {
            rel[3 * n + j] = 8.0;
            rel[j * n + 3] = -8.0;
        }
        let ranks = reading_order(&[0, 1, 2, 3], &rel, &roor, n);
        assert_eq!(ranks, vec![1, 2, 3, 0]);

        // Only 2 -> 0 is a successor edge among queries {0, 2}; a query
        // surfacing under two labels gets one rank for both boxes.
        let ranks = reading_order(&[2, 0, 2], &rel, &roor, n);
        assert_eq!(ranks, vec![0, 1, 0]);
    }

    /// Without successor edges, Kahn's candidates are all nodes and the Borda
    /// count orders them; equal counts fall back to the smaller index.
    #[test]
    fn borda_count_breaks_ties_between_unlinked_candidates() {
        let rel = [0.0, 0.9, 0.2, 0.1, 0.0, 0.2, 0.8, 0.8, 0.0];
        assert_eq!(topological_sort(3, &[(0, 1)], &rel), vec![2, 0, 1]);
        assert_eq!(topological_sort(2, &[], &[0.0, 0.5, 0.5, 0.0]), vec![0, 1]);
    }

    /// The convex clipping fast path agrees with the slab integration, and
    /// concave or self-intersecting quads take the slab path.
    #[test]
    fn convex_clipping_matches_the_polygon_fallback() {
        let square: Quad = [[0., 0.], [2., 0.], [2., 2.], [0., 2.]];
        let rotate = |q: Quad, degrees: f64, shift: Point| -> Quad {
            let (sin, cos) = degrees.to_radians().sin_cos();
            q.map(|[x, y]| [x * cos - y * sin + shift[0], x * sin + y * cos + shift[1]])
        };
        let cases: [(Quad, Quad, Option<f64>); 5] = [
            // Diamond over the square, missing four 0.125 corners.
            (
                square,
                [[1., -0.5], [2.5, 1.], [1., 2.5], [-0.5, 1.]],
                Some(3.5),
            ),
            // Rotated partial overlap, clockwise subject.
            (
                rotate(square, 30., [1., 0.5]),
                [square[3], square[2], square[1], square[0]],
                None,
            ),
            // Contained.
            (
                square,
                [[0.5, 0.5], [1., 0.5], [1., 1.], [0.5, 1.]],
                Some(0.25),
            ),
            // Overlapping bounding boxes, disjoint shapes.
            (
                [[0., 0.], [2., 0.], [0., 2.], [0., 2.]],
                [[1.5, 1.5], [2.5, 1.5], [2.5, 2.5], [1.5, 2.5]],
                Some(0.),
            ),
            // Degenerate (zero-area) quad.
            (square, [[0., 0.], [1., 1.], [2., 2.], [1., 1.]], Some(0.)),
        ];
        for (a, b, expected) in cases {
            let (ga, gb) = (QuadGeom::new(a), QuadGeom::new(b));
            let fast = quad_intersection(&ga, &gb);
            let slab = polygon_intersection_area(&a, &b);
            assert!((fast - slab).abs() < 1e-9, "{a:?} {b:?}: {fast} vs {slab}");
            if let Some(expected) = expected {
                assert!((fast - expected).abs() < 1e-9, "{a:?} {b:?}: {fast}");
            }
        }

        let arrowhead = QuadGeom::new([[0., 0.], [4., 0.], [1., 1.], [0., 4.]]);
        let bowtie = QuadGeom::new([[0., 0.], [2., 2.], [2., 0.], [0., 2.]]);
        assert!(arrowhead.convex.is_none() && bowtie.convex.is_none());
        let big = QuadGeom::new([[0., 0.], [4., 0.], [4., 4.], [0., 4.]]);
        assert!((quad_intersection(&arrowhead, &big) - 4.0).abs() < 1e-9);
    }

    fn row(class: f32, score: f32, quad: [f32; 8]) -> Vec<f32> {
        let mut row = vec![class, score];
        row.extend(quad);
        row
    }

    /// Strict thresholding, quad NMS within a class, `large` containment and
    /// the rounded enclosing box of a tilted quad.
    #[test]
    fn filters_quads_like_paddlex() {
        let rows = [
            // Tilted text block; a near-duplicate below it is suppressed.
            row(22., 0.9, [10.4, 10., 50., 12., 49., 30., 9.6, 28.]),
            row(22., 0.8, [11., 10., 50., 12., 49., 30., 10., 28.]),
            // Exactly at the threshold: dropped.
            row(22., 0.3, [60., 60., 70., 60., 70., 70., 60., 70.]),
            // Paragraph title holding a text box: the text box goes.
            row(17., 0.7, [100., 100., 200., 100., 200., 150., 100., 150.]),
            row(22., 0.6, [110., 110., 150., 110., 150., 140., 110., 140.]),
        ]
        .concat();
        let order = vec![0.0f32; 25];
        let merge_modes = HashMap::from([(17, MergeBboxMode::Large), (22, MergeBboxMode::Union)]);
        let params = V4Params {
            score_threshold: 0.3,
            class_thresholds: None,
            num_classes: 25,
            layout_nms: true,
            image_class_id: Some(14),
            formula_class_id: None,
            merge_modes: Some(&merge_modes),
        };
        let image = V4Image {
            boxes: &rows,
            qi: &[0, 1, 2, 3, 4],
            rel_logits: &order,
            roor_logits: &order,
            num_queries: 5,
            width: 300.,
            height: 300.,
        };
        let kept = postprocess_image(&image, &params);
        let summary: Vec<_> = kept.iter().map(|d| (d.class_id, d.aabb)).collect();
        assert_eq!(
            summary,
            vec![(22, [10., 10., 50., 30.]), (17, [100., 100., 200., 150.])]
        );
    }
}
