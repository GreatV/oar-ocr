//! Logistic rejection of tables that are more likely to be prose or graphics.
use super::{GrayImage, OCRError, Path, layout, order};
use crate::indra::Layout;
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Debug, Clone, serde::Deserialize)]
pub(in crate::indra) struct Verifier {
    features: Vec<String>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    weights: Vec<f64>,
    bias: f64,
    threshold: f64,
}

pub(in crate::indra) struct Candidate<'a> {
    pub gray: &'a GrayImage,
    pub boxes: &'a [[f32; 4]],
    pub img_bbox: [f32; 4],
    pub ids: &'a [usize],
    pub texts: &'a [String],
    pub layout: &'a Layout,
    pub table_count: usize,
    pub html: &'a str,
    pub learned: bool,
}

fn cv(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return 0.;
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let mad = v.iter().map(|x| x.abs()).sum::<f64>() / v.len() as f64;
    (v.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / mad.max(1e-6)
}

fn ruling(gray: &GrayImage, [l, t, r, b]: [f32; 4]) -> [f64; 2] {
    let (x, y) = ((l - 4.) as u32, (t - 4.) as u32);
    let w = ((r + 4.) as u32).min(gray.width()).saturating_sub(x);
    let h = ((b + 4.) as u32).min(gray.height()).saturating_sub(y);
    if w.min(h) < 4 {
        return [0.; 2];
    }
    let mut pixels = image::imageops::crop_imm(gray, x, y, w, h)
        .to_image()
        .into_raw();
    let n = pixels.len();
    let (left, &mut mid, _) = pixels.select_nth_unstable(n / 2);
    let median = if n.is_multiple_of(2) {
        ((u16::from(mid) + u16::from(*left.iter().max().unwrap())) / 2) as u8
    } else {
        mid
    };
    let threshold = median.saturating_sub(30).min(160);
    [false, true].map(|vertical| {
        let (rows, cols) = if vertical { (w, h) } else { (h, w) };
        let length = (cols / 3).max(8);
        let count = (0..rows)
            .filter(|&j| {
                let mut run = 0;
                for i in 0..cols {
                    let p = if vertical {
                        (x + j, y + i)
                    } else {
                        (x + i, y + j)
                    };
                    if gray[p][0] >= threshold {
                        run = 0;
                        continue;
                    }
                    run += 1;
                    if run >= length || (run == i + 1 && run >= length.div_ceil(2)) {
                        return true;
                    }
                }
                run == cols || run > length / 2
            })
            .count();
        count as f64 / rows as f64
    })
}

fn parse(html: &str) -> Vec<Vec<String>> {
    static CELL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(?s)<t[hd]([^>]*)>(.*?)</t[hd]>"#).unwrap());
    html.split("<tr>")
        .skip(1)
        .map(|row| {
            let mut cells = Vec::new();
            for m in CELL.captures_iter(row.split("</tr>").next().unwrap()) {
                let span = m[1]
                    .split_once("colspan=\"")
                    .and_then(|(_, v)| v.split('"').next()?.parse::<usize>().ok())
                    .unwrap_or(1);
                cells.push(
                    m[2].trim()
                        .replace("&lt;", "<")
                        .replace("&gt;", ">")
                        .replace("&amp;", "&"),
                );
                cells.extend(std::iter::repeat_n(String::new(), span.saturating_sub(1)));
            }
            cells
        })
        .collect()
}

impl Verifier {
    pub fn load(dir: &Path) -> Result<Option<Self>, OCRError> {
        let path = dir.join("table_verify.json");
        if !path.is_file() {
            return Ok(None);
        }
        let model: Self = serde_json::from_value(crate::indra::read_json(&path)?)
            .map_err(|e| OCRError::config_error(format!("table_verify.json: {e}")))?;
        let n = model.features.len();
        if model.mean.len() != n
            || model.weights.len() != n
            || model.scale.len() != n
            || model.scale.contains(&0.)
        {
            return Err(OCRError::config_error(
                "Invalid table_verify.json feature dimensions or scale",
            ));
        }
        Ok(Some(model))
    }

    pub fn reject(&self, c: &Candidate<'_>) -> bool {
        if c.ids.is_empty() {
            return false;
        }
        static NUMBER: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"^[\s$€£¥%()+\-–.,:/0-9]+$").unwrap());
        static MATH: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"\$|\\[a-zA-Z]+|[=+×÷±∑∫√∞≤≥≠≈^_{}]").unwrap());
        static WHOLE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\$[^$]+\$$").unwrap());
        let n = c.ids.len() as f64;
        let texts: Vec<_> = c.ids.iter().map(|&i| c.texts[i].trim()).collect();
        let all = texts.join(" ");
        let boxes: Vec<_> = c.ids.iter().map(|&i| c.boxes[i]).collect();
        let bbox = layout::bounds(c.ids, c.boxes);
        let width = (bbox[2] - bbox[0]) as f64;
        let h = order::median_height(&boxes).max(1e-6);
        let heights: Vec<_> = boxes.iter().map(|b| (b[3] - b[1]) as f64).collect();
        let widths: Vec<_> = boxes.iter().map(|b| (b[2] - b[0]) as f64).collect();
        let geo = layout::rows(&boxes);
        let mut gaps: Vec<_> = geo
            .iter()
            .flat_map(|row| row.windows(2))
            .map(|ij| ((boxes[ij[1]][0] - boxes[ij[0]][2]) / h) as f64)
            .collect();
        let edges = |axis: usize| {
            let mut vals: Vec<_> = boxes.iter().map(|b| b[axis]).collect();
            vals.sort_by(f32::total_cmp);
            (1 + vals.windows(2).filter(|p| p[1] - p[0] > 0.5 * h).count()) as f64 / n
        };
        let rows = parse(c.html);
        let nr = rows.len();
        let mut sizes: Vec<_> = rows.iter().map(|r| r.len() as f64).collect();
        let max = rows.iter().map(Vec::len).max().unwrap_or(0);
        let cells: Vec<_> = rows.iter().flatten().filter(|s| !s.is_empty()).collect();
        let count = cells.len().max(1) as f64;
        let kv = if max == 2 {
            rows.iter()
                .filter(|r| {
                    r.len() == 2
                        && !r[0].is_empty()
                        && !r[1].is_empty()
                        && (r[0].ends_with(':')
                            || (r[0].chars().count() <= 40 && !NUMBER.is_match(&r[0])))
                })
                .count() as f64
                / nr as f64
        } else {
            0.
        };
        let heads = c.layout.tab.as_ref().is_some_and(|tab| {
            let size = c.boxes.len();
            let data: Vec<_> = c
                .ids
                .iter()
                .flat_map(|&i| c.ids.iter().map(move |&j| tab[(2 * size + i) * size + j]))
                .collect();
            n > 1.
                && layout::heads_plausible(
                    &boxes,
                    &order::cluster(&order::Square {
                        n: c.ids.len(),
                        data: &data,
                    }),
                )
        });
        let log = |i: usize| (i as f64).ln_1p();
        let med = |v: &mut [f64]| {
            if v.is_empty() {
                0.
            } else {
                layout::median_f64(v)
            }
        };
        let mut features = HashMap::from([
            (
                "area",
                width * f64::from(bbox[3] - bbox[1])
                    / (f64::from(c.gray.width()) * f64::from(c.gray.height())),
            ),
            ("width", width / f64::from(c.gray.width())),
            ("cells", log(rows.iter().map(Vec::len).sum())),
            (
                "chars_line",
                (texts.iter().map(|s| s.chars().count()).sum::<usize>() as f64 / n).ln_1p(),
            ),
            ("cols", med(&mut sizes).ln_1p()),
            ("cols_2", f64::from(max == 2)),
            ("fill", cells.len() as f64 / (nr * max).max(1) as f64),
            ("g_gap_cv", cv(&gaps)),
            ("g_gap", med(&mut gaps).max(0.).ln_1p()),
            ("g_left_edges", edges(0)),
            ("g_right_edges", edges(2)),
            ("g_lines_row", n / geo.len() as f64),
            (
                "g_multi_rows",
                geo.iter().filter(|row| row.len() > 1).count() as f64 / geo.len() as f64,
            ),
            ("g_rows", log(geo.len())),
            (
                "g_wide_lines",
                widths.iter().filter(|&&w| w > 0.6 * width).count() as f64 / n,
            ),
            ("g_width_cv", cv(&widths)),
            ("heads_ok", f64::from(heads)),
            ("kv2", kv),
            ("lh_cv", cv(&heights)),
            (
                "lh_rel",
                f64::from(h / order::median_height(c.boxes).max(1e-6)),
            ),
            ("lines", n.ln_1p()),
            (
                "math_tok",
                MATH.find_iter(&all).count() as f64 / all.split_whitespace().count().max(1) as f64,
            ),
            ("maxcols", log(max)),
            (
                "num_cells",
                cells.iter().filter(|s| NUMBER.is_match(s)).count() as f64 / count,
            ),
            ("rows", log(nr)),
            ("rows_le3", f64::from(nr <= 3)),
            (
                "sent_end",
                texts
                    .iter()
                    .filter(|s| s.ends_with(['.', '!', '?', '。', '！', '？']))
                    .count() as f64
                    / n,
            ),
            ("tables_page", log(c.table_count)),
            ("tsr", f64::from(c.learned)),
            (
                "whole_math",
                texts.iter().filter(|s| WHOLE.is_match(s)).count() as f64 / n,
            ),
            (
                "words_cell",
                (cells
                    .iter()
                    .map(|s| s.split_whitespace().count())
                    .sum::<usize>() as f64
                    / count)
                    .ln_1p(),
            ),
        ]);
        let mut logits = [0f32; order::BLOCK_CLASSES.len()];
        for &i in c.ids {
            for (k, v) in logits.iter_mut().enumerate() {
                *v += c.layout.cls[i * order::BLOCK_CLASSES.len() + k];
            }
        }
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p = logits.map(|v| (v - peak).exp());
        let sum = p.iter().sum::<f32>();
        for (k, key) in [
            "cls_0", "cls_1", "cls_2", "cls_3", "cls_4", "cls_5", "cls_6", "cls_7", "cls_8",
            "cls_9",
        ]
        .into_iter()
        .enumerate()
        {
            features.insert(key, f64::from(p[k] / sum));
        }
        let decision = |[h, v]: [f64; 2]| {
            let z = self.bias
                + self
                    .features
                    .iter()
                    .enumerate()
                    .map(|(i, name)| {
                        let x = match name.as_str() {
                            "rule_h" => h,
                            "rule_v" => v,
                            key => features.get(key).copied().unwrap_or(0.),
                        };
                        (x - self.mean[i]) * self.weights[i] / self.scale[i]
                    })
                    .sum::<f64>();
            1. / (1. + (-z).exp()) >= self.threshold
        };
        let result = decision([0., 0.]);
        if [[1., 0.], [0., 1.], [1., 1.]]
            .into_iter()
            .all(|r| decision(r) == result)
        {
            result
        } else {
            decision(ruling(c.gray, c.img_bbox))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtl_verifier_samples_ruling_from_unmirrored_image_bbox() {
        let mut gray = GrayImage::from_pixel(200, 80, image::Luma([255]));
        for y in (12..70).step_by(4) {
            for x in 120..190 {
                gray.put_pixel(x, y, image::Luma([0]));
            }
        }
        let verifier = Verifier {
            features: vec!["rule_h".to_string()],
            mean: vec![0.0],
            scale: vec![1.0],
            weights: vec![-10.0],
            bias: 1.0,
            threshold: 0.5,
        };
        // Mirrored RTL boxes lie on the left while the table pixels sit on the right.
        let geo_boxes = [[10.0, 10.0, 80.0, 35.0], [10.0, 45.0, 80.0, 70.0]];
        let img_boxes = [[120.0, 10.0, 190.0, 35.0], [120.0, 45.0, 190.0, 70.0]];
        let ids = [0, 1];
        let texts = [String::from("a"), String::from("b")];
        let layout = Layout {
            order: vec![0, 1],
            cls: vec![0.0; 2 * order::BLOCK_CLASSES.len()],
            same: vec![0.0; 4],
            tab: None,
        };
        let make = |img_bbox| Candidate {
            gray: &gray,
            boxes: &geo_boxes,
            img_bbox,
            ids: &ids,
            texts: &texts,
            layout: &layout,
            table_count: 1,
            html: "<table><tr><td>a</td></tr><tr><td>b</td></tr></table>",
            learned: true,
        };
        assert!(!verifier.reject(&make(layout::bounds(&ids, &img_boxes))));
        assert!(verifier.reject(&make(layout::bounds(&ids, &geo_boxes))));
    }
}
