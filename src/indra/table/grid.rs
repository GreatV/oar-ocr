//! Decode word affinities into cells, then rows and columns. A merged cell
//! extends into adjacent groups with positive mean affinity.
use super::{
    Word, layout,
    order::{Square, cluster, median_f32},
};
use regex::Regex;
use std::fmt::Write;
use std::sync::LazyLock;

fn groups(logits: &[f32], n: usize) -> Vec<Vec<usize>> {
    // Average linkage cannot merge across disconnected positive components.
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut ids = vec![start];
        seen[start] = true;
        let mut next = 0;
        while next < ids.len() {
            let i = ids[next];
            next += 1;
            for j in 0..n {
                if !seen[j] && logits[i * n + j] > 0. {
                    seen[j] = true;
                    ids.push(j);
                }
            }
        }
        ids.sort_unstable();
        if ids.len() <= 2 {
            out.push(ids);
            continue;
        }
        let data: Vec<_> = ids
            .iter()
            .flat_map(|&i| ids.iter().map(move |&j| logits[i * n + j]))
            .collect();
        for group in cluster(&Square {
            n: ids.len(),
            data: &data,
        }) {
            out.push(group.into_iter().map(|k| ids[k]).collect());
        }
    }
    out
}

fn bands(
    logits: &[f32],
    n: usize,
    cells: &[Vec<usize>],
    boxes: &[[f32; 4]],
    axis: usize,
    learned: bool,
) -> (usize, Vec<(usize, usize)>) {
    let m = cells.len();
    let mut mean = vec![0f32; m * m];
    for (i, a) in cells.iter().enumerate() {
        for (j, b) in cells.iter().enumerate() {
            if i == j {
                continue;
            }
            let sum = a
                .iter()
                .flat_map(|&u| b.iter().map(move |&v| f64::from(logits[u * n + v])))
                .sum::<f64>();
            mean[i * m + j] = (sum / (a.len() * b.len()) as f64) as f32;
        }
    }
    let groups = groups(&mean, m);
    let median = |g: &[usize], idx: usize| {
        median_f32(&mut g.iter().map(|&i| boxes[i][idx]).collect::<Vec<_>>())
    };
    let mut centers: Vec<_> = groups
        .into_iter()
        .map(|g| {
            let mut centers: Vec<_> = g
                .iter()
                .map(|&i| (boxes[i][axis] + boxes[i][axis + 2]) * 0.5)
                .collect();
            (median_f32(&mut centers), g)
        })
        .collect();
    centers.sort_by(|a, b| a.0.total_cmp(&b.0));
    let groups: Vec<_> = centers.into_iter().map(|p| p.1).collect();
    let mut spans = vec![(0, 0); m];
    for (k, g) in groups.iter().enumerate() {
        for &i in g {
            spans[i] = (k, k);
        }
    }
    if learned {
        for (i, (lo, hi)) in spans.iter_mut().enumerate() {
            let matches = |k: usize| groups[k].iter().map(|&j| mean[i * m + j]).sum::<f32>() > 0.;
            while *lo > 0 && matches(*lo - 1) {
                *lo -= 1;
            }
            while *hi + 1 < groups.len() && matches(*hi + 1) {
                *hi += 1;
            }
        }
    } else {
        for (k, g) in groups.iter().enumerate() {
            let (a, b) = (median(g, axis), median(g, axis + 2));
            for ((lo, hi), rect) in spans.iter_mut().zip(boxes) {
                if rect[axis + 2].min(b) - rect[axis].max(a) > 0.5 * (b - a) {
                    *lo = (*lo).min(k);
                    *hi = (*hi).max(k);
                }
            }
        }
    }
    (groups.len(), spans)
}

fn text(words: &[Word], ids: &mut [usize]) -> String {
    static LEADER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\s+[.·…]+)+$").unwrap());
    ids.sort_by(|&i, &j| {
        words[i]
            .line
            .cmp(&words[j].line)
            .then_with(|| words[i].rect[0].total_cmp(&words[j].rect[0]))
    });
    let full = ids
        .iter()
        .map(|&i| words[i].text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = LEADER.replace(&full, "");
    if trimmed.is_empty() {
        full
    } else {
        trimmed.into_owned()
    }
}

pub(super) fn decode(words: &[Word], pair: &[f32], tags: &[f32], spans: &str) -> Option<String> {
    let n = words.len();
    let (keep, mut outside): (Vec<_>, Vec<_>) = (0..n).partition(|&i| tags[2 * i + 1] <= 0.);
    if keep.len() < 2 {
        return None;
    }
    let sub: Vec<_> = keep
        .iter()
        .flat_map(|&i| keep.iter().map(move |&j| pair[i * n + j]))
        .collect();
    let cells: Vec<Vec<_>> = groups(&sub, keep.len())
        .into_iter()
        .map(|g| g.into_iter().map(|i| keep[i]).collect())
        .collect();
    let boxes: Vec<_> = words.iter().map(|w| w.rect).collect();
    let cb: Vec<_> = cells.iter().map(|c| layout::bounds(c, &boxes)).collect();
    let (rows, rs) = bands(&pair[n * n..], n, &cells, &cb, 1, spans == "rel2");
    let (cols, mut cs) = bands(
        &pair[2 * n * n..],
        n,
        &cells,
        &cb,
        0,
        matches!(spans, "rel" | "rel2"),
    );
    if rows < 2 && cols < 2 {
        return None;
    }
    let mut heads = vec![false; rows];
    let mut counts = vec![0; rows];
    for (cell, &(r, end)) in cells.iter().zip(&rs) {
        heads[r] |= cell.iter().map(|&i| tags[2 * i]).sum::<f32>() > 0.;
        for c in &mut counts[r..=end] {
            *c += 1;
        }
    }
    let headers = heads.iter().take(rows - 1).take_while(|&&v| v).count();
    let mut occupied: Vec<Option<usize>> = vec![None; rows * cols];
    let mut anchors: Vec<(usize, usize, usize, Vec<usize>)> = Vec::new();
    for ((words_in_cell, (r, mut bottom)), (c, right)) in cells.into_iter().zip(rs).zip(&mut cs) {
        if r >= headers
            && counts[r] == 1
            && cols >= 3
            && r == bottom
            && *c > 0
            && words_in_cell
                .iter()
                .any(|&i| words[i].text.chars().any(crate::indra::rtl::is_letter))
        {
            *c = 0;
            *right = cols - 1;
        }
        let start = r * cols + *c;
        if let Some(idx) = occupied[start] {
            anchors[idx].3.extend(words_in_cell);
            continue;
        }
        if (r..=bottom).any(|j| {
            occupied[j * cols + *c..=j * cols + *right]
                .iter()
                .any(Option::is_some)
        }) {
            bottom = r;
            *right = *c;
        }
        for j in r..=bottom {
            occupied[j * cols + *c..=j * cols + *right].fill(Some(anchors.len()));
        }
        anchors.push((start, bottom - r + 1, *right - *c + 1, words_in_cell));
    }
    let mut html = String::new();
    if !outside.is_empty() {
        html.push_str(&text(words, &mut outside));
        html.push_str("\n\n");
    }
    html.push_str("<table>\n");
    for r in 0..rows {
        let tag = if r < headers { "th" } else { "td" };
        html.push_str("<tr>");
        for c in 0..cols {
            let pos = r * cols + c;
            let Some(idx) = occupied[pos] else {
                write!(html, "<{tag}></{tag}>").unwrap();
                continue;
            };
            let (start, h, w, ids) = &mut anchors[idx];
            if pos != *start {
                continue;
            }
            write!(html, "<{tag}").unwrap();
            if *h > 1 {
                write!(html, " rowspan=\"{h}\"").unwrap();
            }
            if *w > 1 {
                write!(html, " colspan=\"{w}\"").unwrap();
            }
            write!(html, ">{}</{tag}>", layout::escape_html(&text(words, ids))).unwrap();
        }
        html.push_str("</tr>\n");
    }
    html.push_str("</table>");
    Some(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_header_keeps_both_columns_in_the_body() {
        let word = |text: &str, rect, line| Word {
            text: text.into(),
            rect,
            line,
            pos: 0,
            count: 1,
        };
        let words = [
            word("A & B", [0., 0., 30., 10.], 0),
            word("A", [0., 15., 10., 25.], 1),
            word("B", [20., 15., 30., 25.], 1),
        ];
        let mut pair = [-5.; 27];
        // Three cells, with the bottom two sharing a row and both
        // belonging to columns covered by the first cell.
        for (plane, a, b) in [(1, 1, 2), (2, 0, 1), (2, 0, 2)] {
            pair[9 * plane + a * 3 + b] = 2.;
            pair[9 * plane + b * 3 + a] = 2.;
        }
        let html = decode(&words, &pair, &[1., 0., 0., 0., 0., 0.], "rel2").unwrap();
        assert_eq!(
            html,
            "<table>\n<tr><th colspan=\"2\">A &amp; B</th></tr>\n<tr><td>A</td><td>B</td></tr>\n</table>"
        );
    }
}
