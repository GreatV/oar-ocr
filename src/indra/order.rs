//! Reading order: the order model's line features, the decoding of its
//! pairwise logits, and the XY-cut and top-down baselines it falls back on
//! inside blocks.

use super::argmax;
use rayon::prelude::*;

/// Block classes of the order model's layout head.
pub(super) const BLOCK_CLASSES: [&str; 10] = [
    "Text",
    "Section-Header",
    "Page-Header",
    "Page-Footer",
    "List-Group",
    "Table",
    "Caption",
    "Footnote",
    "Table-Of-Contents",
    "Form",
];
pub(super) const N_FEATS: usize = 16;
/// Table, Table-Of-Contents and Form blocks read row by row.
pub(super) const GRID_CLASSES: [usize; 3] = [5, 8, 9];

/// A square matrix of logits, row-major.
pub(super) struct Square<'a> {
    pub n: usize,
    pub data: &'a [f32],
}

impl Square<'_> {
    pub(super) fn at(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.n + j]
    }
}

pub(super) use crate::utils::math::{is_digit, median_f32};

/// Characters that end a sentence, Latin and CJK.
const SENTENCE_END: &str = ".!?:;。！？：；．";

/// East Asian Wide and Fullwidth code point ranges (Unicode 15.0, as
/// Python's `unicodedata` reports them to the reference).
const WIDE: [(u32, u32); 121] = [
    (0x1100, 0x115F),
    (0x231A, 0x231B),
    (0x2329, 0x232A),
    (0x23E9, 0x23EC),
    (0x23F0, 0x23F0),
    (0x23F3, 0x23F3),
    (0x25FD, 0x25FE),
    (0x2614, 0x2615),
    (0x2648, 0x2653),
    (0x267F, 0x267F),
    (0x2693, 0x2693),
    (0x26A1, 0x26A1),
    (0x26AA, 0x26AB),
    (0x26BD, 0x26BE),
    (0x26C4, 0x26C5),
    (0x26CE, 0x26CE),
    (0x26D4, 0x26D4),
    (0x26EA, 0x26EA),
    (0x26F2, 0x26F3),
    (0x26F5, 0x26F5),
    (0x26FA, 0x26FA),
    (0x26FD, 0x26FD),
    (0x2705, 0x2705),
    (0x270A, 0x270B),
    (0x2728, 0x2728),
    (0x274C, 0x274C),
    (0x274E, 0x274E),
    (0x2753, 0x2755),
    (0x2757, 0x2757),
    (0x2795, 0x2797),
    (0x27B0, 0x27B0),
    (0x27BF, 0x27BF),
    (0x2B1B, 0x2B1C),
    (0x2B50, 0x2B50),
    (0x2B55, 0x2B55),
    (0x2E80, 0x2E99),
    (0x2E9B, 0x2EF3),
    (0x2F00, 0x2FD5),
    (0x2FF0, 0x2FFB),
    (0x3000, 0x303E),
    (0x3041, 0x3096),
    (0x3099, 0x30FF),
    (0x3105, 0x312F),
    (0x3131, 0x318E),
    (0x3190, 0x31E3),
    (0x31F0, 0x321E),
    (0x3220, 0x3247),
    (0x3250, 0x4DBF),
    (0x4E00, 0xA48C),
    (0xA490, 0xA4C6),
    (0xA960, 0xA97C),
    (0xAC00, 0xD7A3),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE19),
    (0xFE30, 0xFE52),
    (0xFE54, 0xFE66),
    (0xFE68, 0xFE6B),
    (0xFF01, 0xFF60),
    (0xFFE0, 0xFFE6),
    (0x16FE0, 0x16FE4),
    (0x16FF0, 0x16FF1),
    (0x17000, 0x187F7),
    (0x18800, 0x18CD5),
    (0x18D00, 0x18D08),
    (0x1AFF0, 0x1AFF3),
    (0x1AFF5, 0x1AFFB),
    (0x1AFFD, 0x1AFFE),
    (0x1B000, 0x1B122),
    (0x1B132, 0x1B132),
    (0x1B150, 0x1B152),
    (0x1B155, 0x1B155),
    (0x1B164, 0x1B167),
    (0x1B170, 0x1B2FB),
    (0x1F004, 0x1F004),
    (0x1F0CF, 0x1F0CF),
    (0x1F18E, 0x1F18E),
    (0x1F191, 0x1F19A),
    (0x1F200, 0x1F202),
    (0x1F210, 0x1F23B),
    (0x1F240, 0x1F248),
    (0x1F250, 0x1F251),
    (0x1F260, 0x1F265),
    (0x1F300, 0x1F320),
    (0x1F32D, 0x1F335),
    (0x1F337, 0x1F37C),
    (0x1F37E, 0x1F393),
    (0x1F3A0, 0x1F3CA),
    (0x1F3CF, 0x1F3D3),
    (0x1F3E0, 0x1F3F0),
    (0x1F3F4, 0x1F3F4),
    (0x1F3F8, 0x1F43E),
    (0x1F440, 0x1F440),
    (0x1F442, 0x1F4FC),
    (0x1F4FF, 0x1F53D),
    (0x1F54B, 0x1F54E),
    (0x1F550, 0x1F567),
    (0x1F57A, 0x1F57A),
    (0x1F595, 0x1F596),
    (0x1F5A4, 0x1F5A4),
    (0x1F5FB, 0x1F64F),
    (0x1F680, 0x1F6C5),
    (0x1F6CC, 0x1F6CC),
    (0x1F6D0, 0x1F6D2),
    (0x1F6D5, 0x1F6D7),
    (0x1F6DC, 0x1F6DF),
    (0x1F6EB, 0x1F6EC),
    (0x1F6F4, 0x1F6FC),
    (0x1F7E0, 0x1F7EB),
    (0x1F7F0, 0x1F7F0),
    (0x1F90C, 0x1F93A),
    (0x1F93C, 0x1F945),
    (0x1F947, 0x1F9FF),
    (0x1FA70, 0x1FA7C),
    (0x1FA80, 0x1FA88),
    (0x1FA90, 0x1FABD),
    (0x1FABF, 0x1FAC5),
    (0x1FACE, 0x1FADB),
    (0x1FAE0, 0x1FAE8),
    (0x1FAF0, 0x1FAF8),
    (0x20000, 0x2FFFD),
    (0x30000, 0x3FFFD),
];

/// Length with East Asian wide characters counted twice, so a full CJK
/// line does not read as a short table cell.
fn display_len(chars: &[char]) -> usize {
    chars
        .iter()
        .map(|&c| {
            let c = c as u32;
            let i = WIDE.partition_point(|&(_, end)| end < c);
            let wide = WIDE.get(i).is_some_and(|&(start, _)| start <= c);
            1 + wide as usize
        })
        .sum()
}

/// `[N, 4]` boxes and their texts -> `[N, N_FEATS]` order-model features.
pub(super) fn line_features(boxes: &[[f32; 4]], page_wh: (u32, u32), texts: &[String]) -> Vec<f32> {
    let n = boxes.len();
    let (pw, ph) = (page_wh.0 as f32, page_wh.1 as f32);
    let mut heights: Vec<f32> = boxes.iter().map(|b| (b[3] - b[1]).max(1e-3)).collect();
    let med_h = median_f32(&mut heights);
    let mut out = Vec::with_capacity(n * N_FEATS);
    for (b, t) in boxes.iter().zip(texts) {
        let w = (b[2] - b[0]).max(1e-3);
        let h = (b[3] - b[1]).max(1e-3);
        out.extend_from_slice(&[
            b[0] / pw,
            b[1] / ph,
            b[2] / pw,
            b[3] / ph,
            (b[0] + b[2]) / (2.0 * pw),
            (b[1] + b[3]) / (2.0 * ph),
            w / pw,
            (h / med_h).ln(),
            (w / h).ln() / 4.0,
            (med_h as f64 / ph as f64 * 20.0) as f32,
        ]);
        let t = t.trim();
        let chars: Vec<char> = t.chars().collect();
        if chars.is_empty() {
            out.extend_from_slice(&[0.0; 6]);
            continue;
        }
        let len = chars.len() as f64;
        let display = display_len(&chars) as f64;
        let head: String = chars.iter().take(3).collect();
        let head = head.trim_end_matches(['.', ')']);
        let numbered = !head.is_empty() && head.chars().all(is_digit) && chars.len() > 3;
        let last = chars[chars.len() - 1];
        out.extend_from_slice(&[
            (display.ln_1p() / 5.0) as f32,
            (chars.iter().filter(|c| is_digit(**c)).count() as f64 / len) as f32,
            ("•-–▪◦*·→".contains(chars[0]) || numbered) as u8 as f32,
            t.ends_with('-') as u8 as f32,
            SENTENCE_END.contains(last) as u8 as f32,
            chars[0].is_uppercase() as u8 as f32,
        ]);
    }
    out
}

/// `numpy.logaddexp(0, x)` in float32.
fn log1p_exp(x: f32) -> f32 {
    if x == 0.0 {
        std::f32::consts::LN_2
    } else if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Order from a pairwise logit matrix (`a[i][j] > 0`: i before j): the
/// row-sum ranking, then up to `sweeps` rounds of insertion moves that each
/// put one line where it most raises the summed log-probability.
pub(super) fn decode_order(a: &Square, sweeps: usize) -> Vec<usize> {
    let n = a.n;
    if n <= 1 {
        return (0..n).collect();
    }
    let lp: Vec<f32> = a.data.iter().map(|&v| -log1p_exp(-v)).collect();
    let score: Vec<f32> = (0..n)
        .map(|i| {
            let row: f64 = (0..n).map(|j| lp[i * n + j] as f64).sum();
            let col: f64 = (0..n).map(|j| lp[j * n + i] as f64).sum();
            -(row as f32) + col as f32
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| score[i].total_cmp(&score[j]));
    let mut gains = vec![0f32; n];
    let mut snapshot = Vec::with_capacity(n);
    let mut rest = Vec::with_capacity(n - 1);
    for _ in 0..sweeps {
        let mut improved = false;
        snapshot.clear();
        snapshot.extend_from_slice(&order);
        for &x in &snapshot {
            rest.clear();
            let mut cur = 0;
            for (idx, &v) in order.iter().enumerate() {
                if v == x {
                    cur = idx;
                } else {
                    rest.push(v);
                }
            }
            // gains[k] = sum(lp[rest[..k], x]) + sum(lp[x, rest[k..]])
            let mut acc = 0f32;
            gains[0] = 0.0;
            for (k, &r) in rest.iter().enumerate() {
                acc += lp[r * n + x];
                gains[k + 1] = acc;
            }
            let mut acc = 0f32;
            for k in (0..rest.len()).rev() {
                acc += lp[x * n + rest[k]];
                gains[k] += acc;
            }
            let k = argmax(&gains[..n]);
            if gains[k] > gains[cur] + 1e-6 {
                order.clear();
                order.extend_from_slice(&rest[..k]);
                order.push(x);
                order.extend_from_slice(&rest[k..]);
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    order
}

/// Rows top to bottom (centers within half a line height share a row),
/// left to right.
pub(super) fn order_top_down(boxes: &[[f32; 4]]) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let h = median_height(boxes);
    let unit = (h * 0.5).max(1e-3);
    let key = |b: &[f32; 4]| (((b[1] + b[3]) / 2.0 / unit).round_ties_even() as i64, b[0]);
    let mut idx: Vec<usize> = (0..boxes.len()).collect();
    idx.sort_by(|&i, &j| {
        let (ri, xi) = key(&boxes[i]);
        let (rj, xj) = key(&boxes[j]);
        ri.cmp(&rj).then(xi.total_cmp(&xj))
    });
    idx
}

fn best_cut(boxes: &[[f32; 4]], ids: &[usize], axis_y: bool) -> (f32, usize, Vec<usize>) {
    let (lo, hi) = if axis_y { (1, 3) } else { (0, 2) };
    let mut o = ids.to_vec();
    o.sort_by(|&i, &j| boxes[i][lo].total_cmp(&boxes[j][lo]));
    let mut end = boxes[o[0]][hi];
    let (mut best_gap, mut best_k) = (0f32, 0usize);
    for k in 1..o.len() {
        let gap = boxes[o[k]][lo] - end;
        if gap > best_gap {
            best_gap = gap;
            best_k = k;
        }
        end = end.max(boxes[o[k]][hi]);
    }
    (best_gap, best_k, o)
}

/// Split at the widest gap, visiting the upper or left group first.
fn xycut(boxes: &[[f32; 4]], ids: Vec<usize>, min_gap: f32, leaf: &mut impl FnMut(Vec<usize>)) {
    if ids.len() > 1 {
        let y = best_cut(boxes, &ids, true);
        let x = best_cut(boxes, &ids, false);
        let (gap, k, mut sorted) = if y.0 >= x.0 { y } else { x };
        if k != 0 && gap >= min_gap {
            let right = sorted.split_off(k);
            xycut(boxes, sorted, min_gap, leaf);
            xycut(boxes, right, min_gap, leaf);
            return;
        }
    }
    leaf(ids);
}

/// With no whitespace gap left, read the remaining lines top down.
fn ordered_lines(boxes: &[[f32; 4]], ids: Vec<usize>) -> Vec<usize> {
    let mut lines = Vec::with_capacity(ids.len());
    xycut(boxes, ids, 0.0, &mut |ids| {
        let sub: Vec<_> = ids.iter().map(|&i| boxes[i]).collect();
        lines.extend(order_top_down(&sub).into_iter().map(|k| ids[k]));
    });
    lines
}

/// Vertical pages use gaps of at least one median line height as block boundaries.
pub(super) fn xycut_blocks(boxes: &[[f32; 4]]) -> Vec<Vec<usize>> {
    let mut blocks = Vec::new();
    if !boxes.is_empty() {
        xycut(
            boxes,
            (0..boxes.len()).collect(),
            median_height(boxes),
            &mut |ids| blocks.push(ordered_lines(boxes, ids)),
        );
    }
    blocks
}

pub(super) fn median_height(boxes: &[[f32; 4]]) -> f32 {
    median_f32(&mut boxes.iter().map(|b| b[3] - b[1]).collect::<Vec<_>>())
}

/// Average-linkage clustering of pairwise "same group" logits: merge the two
/// groups with the highest mean logit while that mean is positive.
pub(super) fn cluster(logits: &Square) -> Vec<Vec<usize>> {
    let n = logits.n;
    if n == 0 {
        return Vec::new();
    }
    let mut s: Vec<f64> = logits.data.iter().map(|&v| v as f64).collect();
    for i in 0..n {
        s[i * n + i] = 0.0;
    }
    let mut size = vec![1f64; n];
    let mut alive = vec![true; n];
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut m = s.clone();
    for i in 0..n {
        m[i * n + i] = f64::NEG_INFINITY;
    }
    let row_argmax = |m: &[f64], i: usize| argmax(&m[i * n..(i + 1) * n]);
    let mut best: Vec<usize> = (0..n).map(|i| row_argmax(&m, i)).collect();
    let mut best_v: Vec<f64> = (0..n).map(|i| m[i * n + best[i]]).collect();
    for _ in 0..n.saturating_sub(1) {
        let a = argmax(&best_v);
        let b = best[a];
        if best_v[a] <= 0.0 {
            break;
        }
        let (a, b) = (a.min(b), a.max(b));
        for j in 0..n {
            s[a * n + j] += s[b * n + j];
        }
        for i in 0..n {
            s[i * n + a] += s[i * n + b];
        }
        s[a * n + a] = 0.0;
        size[a] += size[b];
        alive[b] = false;
        let moved = std::mem::take(&mut members[b]);
        members[a].extend(moved);
        let row: Vec<f64> = (0..n)
            .map(|j| {
                if !alive[j] || j == a {
                    f64::NEG_INFINITY
                } else {
                    s[a * n + j] / (size[a] * size[j])
                }
            })
            .collect();
        for j in 0..n {
            m[a * n + j] = row[j];
            m[j * n + a] = row[j];
            m[b * n + j] = f64::NEG_INFINITY;
            m[j * n + b] = f64::NEG_INFINITY;
        }
        best_v[b] = f64::NEG_INFINITY;
        best[a] = row_argmax(&m, a);
        best_v[a] = row[best[a]];
        for j in 0..n {
            if alive[j] && j != a && (best[j] == a || best[j] == b) {
                best[j] = row_argmax(&m, j);
                best_v[j] = m[j * n + best[j]];
            }
        }
        for j in 0..n {
            if alive[j] && j != a && row[j] > best_v[j] {
                best[j] = a;
                best_v[j] = row[j];
            }
        }
    }
    (0..n)
        .filter(|&i| alive[i])
        .map(|i| {
            let mut g = members[i].clone();
            g.sort_unstable();
            g
        })
        .collect()
}

/// Sums the class logits of a group of lines and returns the winning class.
pub(super) fn group_class(cls: &[f32], ids: &[usize]) -> usize {
    let nc = BLOCK_CLASSES.len();
    let mut sum = vec![0f32; nc];
    for &i in ids {
        for (c, s) in sum.iter_mut().enumerate() {
            *s += cls[i * nc + c];
        }
    }
    argmax(&sum)
}

/// Reading order with the layout heads: blocks from clustering the
/// same-block logits, lines inside a block by XY-cut (row by row in grid
/// blocks), blocks by the mean pairwise order logit between them.
pub(super) fn decode_blocks_order(
    a: &Square,
    same: &Square,
    boxes: &[[f32; 4]],
    cls: &[f32],
) -> Vec<usize> {
    let n = a.n;
    if n <= 1 {
        return (0..n).collect();
    }
    let blocks = cluster(same);
    let inner: Vec<Vec<usize>> = blocks
        .iter()
        .map(|b| {
            let bx: Vec<[f32; 4]> = b.iter().map(|&i| boxes[i]).collect();
            let local = if GRID_CLASSES.contains(&group_class(cls, b)) {
                order_top_down(&bx)
            } else {
                ordered_lines(&bx, (0..bx.len()).collect())
            };
            local.into_iter().map(|k| b[k]).collect()
        })
        .collect();
    // Mean order logit between blocks p < q, made antisymmetric.
    let m = blocks.len();
    let mut up = vec![0f64; m * m];
    for p in 0..m {
        for q in p + 1..m {
            let mut sum = 0f64;
            for &i in &blocks[p] {
                for &j in &blocks[q] {
                    sum += a.at(i, j) as f64;
                }
            }
            up[p * m + q] = sum / (blocks[p].len() * blocks[q].len()) as f64;
        }
    }
    let ab: Vec<f32> = (0..m * m)
        .map(|k| {
            let (p, q) = (k / m, k % m);
            (up[p * m + q] - up[q * m + p]) as f32
        })
        .collect();
    decode_order(&Square { n: m, data: &ab }, 4)
        .into_iter()
        .flat_map(|k| inner[k].clone())
        .collect()
}

/// Ink thumbnails use original image coordinates even for mirrored RTL layout.
pub(super) fn thumbnails(gray: &image::GrayImage, boxes: &[[f32; 4]], linear: bool) -> Vec<f32> {
    use super::cv::{Interp, resize};
    let mut out = vec![0.; boxes.len() * 12 * 48];
    let planes = out.as_chunks_mut::<{ 12 * 48 }>().0;
    let render = |(plane, b): (&mut [f32; 12 * 48], &[f32; 4])| {
        let [x0, y0, x1, y1] = b.map(f64::from);
        let pad = (y1 - y0).max(2.) * 0.25;
        let x = x0 as u32;
        let y = (y0 - pad) as u32;
        let w = (x1 as u32).min(gray.width()).saturating_sub(x);
        let h = ((y1 + pad) as u32).min(gray.height()).saturating_sub(y);
        if w < 1 || h < 2 {
            return;
        }
        let width = (w as f64 * 12. / h as f64).round_ties_even().clamp(1., 48.) as u32;
        let crop = image::imageops::crop_imm(gray, x, y, w, h).to_image();
        let thumb = resize(
            &crop,
            width,
            12,
            if linear { Interp::Linear } else { Interp::Area },
        );
        for (row, pixels) in plane
            .as_chunks_mut::<48>()
            .0
            .iter_mut()
            .zip(thumb.as_raw().chunks_exact(width as usize))
        {
            for (dst, &v) in row.iter_mut().zip(pixels) {
                *dst = (255 - v) as f32 / 255.;
            }
        }
    };
    if boxes.len() > 1 {
        planes.par_iter_mut().zip(boxes).for_each(render);
    } else {
        planes.iter_mut().zip(boxes).for_each(render);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_order_reuses_buffers_and_improves_skewed_rankings() {
        // Construct a 5-element pairwise matrix where element 4 strongly belongs at index 0
        // and 2 before 1, exercising multiple insertion moves across sweeps.
        let n = 5;
        let desired = [4usize, 0, 2, 1, 3];
        let mut pos = [0usize; 5];
        for (rank, &item) in desired.iter().enumerate() {
            pos[item] = rank;
        }
        let mut data = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    data[i * n + j] = if pos[i] < pos[j] { 3.0 } else { -3.0 };
                }
            }
        }
        // Perturb non-adjacent pairs so the row-sum ranking ([4, 2, 0, 3, 1]) requires
        // multiple insertion moves across sweeps ([4, 2, 3, 0, 1] -> [2, 4, 3, 0, 1]).
        data[2 * n + 4] = 2.5;
        data[4 * n + 2] = -2.5;
        data[3 * n] = 4.0;
        data[3] = -4.0;
        let ordered = decode_order(&Square { n, data: &data }, 4);
        assert_eq!(ordered, [2, 4, 3, 0, 1]);
    }
}
