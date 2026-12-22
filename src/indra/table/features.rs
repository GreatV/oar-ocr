//! Inputs to the word relation and refinement models.
use super::{
    GrayImage, OCRError, OrtInfer, Tensor, Word, input_error,
    order::{is_digit, median_f32},
    run,
};
use crate::indra::{
    cv::{Interp, resize},
    rtl::is_letter,
};
use regex::Regex;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

pub(super) fn word_id(s: &str, vocab: u32) -> i64 {
    static NON_LATIN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[\p{Letter}&&\P{Latin}]").unwrap());
    static DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d").unwrap());
    let norm = s.nfkc().collect::<String>().to_lowercase();
    if NON_LATIN.is_match(&norm) {
        return 0;
    }
    i64::from(crc32fast::hash(DIGIT.replace_all(&norm, "0").as_bytes()) % (vocab - 1) + 1)
}

pub(super) fn refinement(s: &str) -> [f32; 13] {
    static NUM: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^[(\[]?[-+−–]?[$€£¥]?[(\[]?\d[\d,.\s]*[%)\]]*\*{0,3}$").unwrap()
    });
    let norm: String = s.nfkc().collect();
    let t = norm.trim();
    let n = t.chars().count() as f32;
    if n == 0. {
        return [0.; 13];
    }
    let digits = t.chars().filter(|&c| is_digit(c)).count();
    let mut letters = t.chars().filter(|&c| is_letter(c));
    let count = letters.clone().count();
    let dash = matches!(
        t.to_lowercase().as_str(),
        "-" | "–" | "—" | "−" | "n/a" | "na" | "nd" | "n.a." | "nr" | "…" | "..." | "·"
    );
    let mark = matches!(t, "*" | "**" | "***" | "†" | "‡" | "§" | "¶" | "#")
        || (n == 1. && count == 1 && t.chars().all(char::is_lowercase));
    [
        f32::from(digits > 0),
        digits as f32 / n,
        count as f32 / n,
        f32::from(NUM.is_match(t)),
        f32::from(letters.clone().next().is_some_and(char::is_uppercase)),
        f32::from(count >= 2 && letters.all(char::is_uppercase)),
        n.ln_1p() / 3.,
        f32::from(t.ends_with(':')),
        f32::from(t.contains('%')),
        f32::from(t.contains(['$', '€', '£', '¥'])),
        f32::from(t.contains(['(', ')', '[', ']'])),
        f32::from(dash),
        f32::from(mark),
    ]
}

fn clipped(gray: &GrayImage, [x, y, r, b]: [f32; 4]) -> [u32; 4] {
    [
        x as u32,
        y as u32,
        (r.ceil() as u32).min(gray.width()),
        (b.ceil() as u32).min(gray.height()),
    ]
}

fn density(gray: &GrayImage, rect: [f32; 4]) -> f32 {
    let [x, y, r, b] = clipped(gray, rect);
    if x >= r || y >= b {
        return 0.;
    }
    let mut sum = 0;
    for j in y..b {
        for i in x..r {
            sum += u64::from(gray[(i, j)][0] < 128);
        }
    }
    sum as f32 / ((r - x) as f32 * (b - y) as f32)
}

fn rule(gray: &GrayImage, rect: [f32; 4], bounds: [u32; 4]) -> Option<(f32, f32)> {
    let [l, t, right, bottom] = bounds;
    let [x, y, r, b] = clipped(gray, rect);
    if r.saturating_sub(x) < 2 || y >= b {
        return None;
    }
    let mut best = (0, y);
    for j in y..b {
        let cover = (x..r).filter(|&i| gray[(i, j)][0] < 128).count();
        if cover > best.0 {
            best = (cover, j);
        }
    }
    if (best.0 as f32) < 0.7 * (r - x) as f32 {
        return None;
    }
    let ink = |i| {
        (best.1.saturating_sub(1).max(t)..(best.1 + 2).min(bottom)).any(|j| gray[(i, j)][0] < 128)
    };
    let mid = x + (r - x) / 2;
    if !ink(mid) {
        return None;
    }
    let mut a = mid;
    let mut z = mid + 1;
    while a > l && ink(a - 1) {
        a -= 1;
    }
    while z < right && ink(z) {
        z += 1;
    }
    Some((a as f32, z as f32))
}

struct Separators {
    prob: Vec<f32>,
    width: usize,
    height: usize,
    stride: usize,
    plane: usize,
    scale: f32,
    x: f32,
    y: f32,
}
impl Separators {
    fn load(
        model: &OrtInfer,
        gray: &GrayImage,
        [l, t, r, b]: [f32; 4],
        height: f32,
    ) -> Result<Option<Self>, OCRError> {
        let m = height * 1.5;
        let [x, y, x1, y1] = clipped(gray, [l - m, t - m, r + m, b + m]);
        if x1 <= x || y1 <= y {
            return Ok(None);
        }
        let (w, h) = (x1 - x, y1 - y);
        let s = (12. / f64::from(height.max(1.))).min(1024. / f64::from(w.max(h)));
        let [nw, nh] = [w, h].map(|v| (v as f64 * s).round_ties_even() as usize);
        if nw.min(nh) < 16 {
            return Ok(None);
        }
        let crop = image::imageops::crop_imm(gray, x, y, w, h).to_image();
        let small = resize(
            &crop,
            nw as u32,
            nh as u32,
            if s < 1. { Interp::Area } else { Interp::Linear },
        );
        let [pw, ph] = [nw, nh].map(|n| n.div_ceil(32) * 32);
        let mut data = vec![0f32; pw * ph];
        for (row, src) in data
            .chunks_exact_mut(pw)
            .zip(small.as_raw().chunks_exact(nw))
        {
            for (dst, &v) in row.iter_mut().zip(src) {
                *dst = 1. - v as f32 / 255.;
            }
        }
        let prob = run(
            model,
            ort::inputs!["x"=>Tensor::from_array(([1,1,ph,pw],data)).map_err(input_error)?],
            |o| {
                let (_, z) = o["logits"].try_extract_tensor::<f32>()?;
                if z.len() != 3 * ph * pw / 4 {
                    return Err(ort::Error::new("Unexpected tsr_split output size"));
                }
                Ok(z.iter().map(|&v| 1. / (1. + (-v).exp())).collect())
            },
        )?;
        Ok(Some(Self {
            prob,
            width: nw.div_ceil(2),
            height: nh.div_ceil(2),
            stride: pw / 2,
            plane: pw * ph / 4,
            scale: s as f32 / 2.,
            x: x as f32,
            y: y as f32,
        }))
    }

    fn features(&self, [l, t, r, b]: [f32; 4]) -> [f32; 8] {
        let [x, z] = [l, r].map(|x| (x - self.x) * self.scale);
        let [y, v] = [t, b].map(|y| (y - self.y) * self.scale);
        let h = (v - y).max(1.);
        // Maximum mean separator probability over eight scanlines per band.
        let band = |k: usize, a: f32, b: f32, lo: f32, hi: f32| {
            let (w, h) = if k == 1 {
                (self.height, self.width)
            } else {
                (self.width, self.height)
            };
            let start = (lo as usize).min(w);
            let end = (hi.ceil() as usize).max(start + 1).min(w);
            let mut best = 0f32;
            for step in 0..8 {
                let row = (a + (b - a) * ((step as f32 + 0.5) / 8.)).floor();
                if row < 0. || row >= h as f32 || start >= end {
                    continue;
                }
                let sum = (start..end)
                    .map(|col| {
                        let (i, j) = if k == 1 {
                            (row as usize, col)
                        } else {
                            (col, row as usize)
                        };
                        self.prob[k * self.plane + j * self.stride + i]
                    })
                    .sum::<f32>();
                best = best.max(sum / (end - start) as f32);
            }
            best
        };
        [
            band(0, v - 0.1 * h, v + 0.8 * h, x, z),
            band(0, y - 0.8 * h, y + 0.1 * h, x, z),
            band(1, x - 2. * h, x + 0.1 * h, y, v),
            band(1, z - 0.1 * h, z + 2. * h, y, v),
            band(0, y + 0.3 * h, v - 0.3 * h, x, z),
            band(1, x + 0.2 * h, z - 0.2 * h, y, v),
            band(2, y, v, x, z),
            1.,
        ]
    }
}

pub(super) fn encode(
    gray: &GrayImage,
    words: &[Word],
    split: Option<&OrtInfer>,
    nf: usize,
) -> Result<(Vec<f32>, Vec<f32>), OCRError> {
    let mut heights: Vec<_> = words.iter().map(|w| w.rect[3] - w.rect[1]).collect();
    let max_h = heights.iter().copied().fold(1., f32::max);
    let hm = median_f32(&mut heights).max(1.);
    let boxes: Vec<_> = words.iter().map(|w| w.rect).collect();
    let bbox = super::layout::bounds(&(0..words.len()).collect::<Vec<_>>(), &boxes);
    let [l, t, r, b] = bbox;
    let bounds = clipped(gray, [l - max_h, t - max_h, r + max_h, b + max_h]);
    let (tw, th) = ((r - l).max(1.), (b - t).max(1.));
    let maps = split
        .map(|model| Separators::load(model, gray, bbox, hm))
        .transpose()?
        .flatten();
    let mut features = Vec::with_capacity(nf * words.len());
    let mut rects = Vec::with_capacity(4 * words.len());
    for (i, w) in words.iter().enumerate() {
        let [x, y, z, v] = w.rect;
        let h = (v - y).max(1.);
        rects.extend([(x - l) / hm, (y - t) / hm, (z - l) / hm, (v - t) / hm]);
        let mut f = [0f32; 41];
        f[..8].copy_from_slice(&[
            (x - l) / tw,
            (y - t) / th,
            (z - l) / tw,
            (v - t) / th,
            (x - l) / hm / 50.,
            (y - t) / hm / 50.,
            (z - x) / hm / 20.,
            h / hm,
        ]);
        let n = w.text.chars().count() as f32;
        f[8] = n.ln_1p() / 4.;
        for c in w.text.chars() {
            let cat = c.general_category_group();
            for (dst, flag) in f[9..14].iter_mut().zip([
                is_digit(c),
                is_letter(c),
                c.is_uppercase(),
                cat == GeneralCategoryGroup::Punctuation,
                cat == GeneralCategoryGroup::Symbol,
            ]) {
                *dst += f32::from(flag) / n;
            }
            if c as u32 > 0x2e7f {
                f[25] = 1.;
            }
        }
        f[14] = f32::from(w.text.starts_with(is_digit));
        f[15] = f32::from(w.text.ends_with(':'));
        f[16] = w.pos as f32 / (w.count - 1).max(1) as f32;
        f[17] = f32::from(w.pos == 0);
        f[18] = f32::from(w.pos + 1 == w.count);
        f[19] = if w.pos == 0 {
            1.
        } else {
            ((x - words[i - 1].rect[2]) / h).min(10.) / 10.
        };
        f[20] = if w.pos + 1 == w.count {
            1.
        } else {
            ((words[i + 1].rect[0] - z) / h).min(10.) / 10.
        };
        f[21] = density(gray, [x, y - 0.45 * h, z, y - 0.1 * h]);
        f[22] = density(gray, [x, v + 0.1 * h, z, v + 0.45 * h]);
        f[23] = density(gray, [x - 0.5 * h, y, x - 0.1 * h, v]);
        f[24] = density(gray, [z + 0.1 * h, y, z + 0.5 * h, v]);
        for (k, rect) in [
            [x, v + 0.05 * h, z, v + 0.8 * h],
            [x, y - 0.8 * h, z, y - 0.05 * h],
        ]
        .into_iter()
        .enumerate()
        {
            if let Some((a, b)) = rule(gray, rect, bounds) {
                let j = 26 + 3 * k;
                f[j] = 1.;
                f[j + 1] = ((x - a) / tw).min(1.);
                f[j + 2] = ((b - z) / tw).min(1.);
            }
        }
        f[32] = 1.;
        if let Some(maps) = &maps {
            f[33..].copy_from_slice(&maps.features(w.rect));
        }
        features.extend_from_slice(&f[..nf]);
    }
    Ok((features, rects))
}
