//! Optional second pass for quarter-turned labels on an upright page.
use super::{
    Engine, GrayImage, LineText, MIN_CONF, OCRError, Tensor,
    cv::{self, Interp},
    input_error,
    order::median_f32,
    run,
};
use crate::processors::raster::otsu;

/// Visit contiguous ink runs on both axes to identify long straight rules,
/// or vertically to dilate the remaining ink across word gaps.
fn runs(
    ink: &[bool],
    size: (usize, usize),
    vertical: bool,
    length: usize,
    open: bool,
    out: &mut [bool],
) {
    let (w, h) = size;
    let (rows, cols, step) = if vertical { (w, h, w) } else { (h, w, 1) };
    let anchor = length / 2;
    let tail = length - 1 - anchor;
    for j in 0..rows {
        let offset = if vertical { j } else { j * w };
        let mut start = 0;
        for i in 0..=cols {
            if i < cols && ink[offset + i * step] {
                continue;
            }
            if start < i {
                let mut lo = start;
                let mut hi = i;
                if open {
                    if lo != 0 {
                        lo += anchor;
                    }
                    if hi != cols {
                        hi = hi.saturating_sub(tail);
                    }
                }
                if lo < hi {
                    for x in lo.saturating_sub(tail)..(hi + anchor).min(cols) {
                        out[offset + x * step] = true;
                    }
                }
            }
            start = i + 1;
        }
    }
}

fn candidates(
    gray: &GrayImage,
    boxes: &[[f32; 5]],
    lines: &[LineText],
    height: f32,
    detection: &super::detect::Pass,
) -> Vec<[f32; 5]> {
    use crate::processors::raster::shrink_gray;
    let target = (8. / f64::from(height.max(1.))).min(1.);
    let resized;
    let (small, f) = if let Some(source) = &detection.preview
        && detection.scale >= target
    {
        let small = if detection.scale > 1.5 * target {
            resized = shrink_gray(source, target / detection.scale);
            &resized
        } else {
            source
        };
        (small, small.width() as f32 / gray.width() as f32)
    } else if target < 1. {
        resized = shrink_gray(gray, target);
        (&resized, target as f32)
    } else {
        (gray, 1.)
    };
    let (w, h) = (small.width() as usize, small.height() as usize);
    let threshold = otsu(small.as_raw().iter().copied());
    let mut ink: Vec<_> = small.as_raw().iter().map(|&v| v <= threshold).collect();
    let lh = height * f;
    let pad = 0.25 * lh;
    for (&[x, y, r, b, _], line) in boxes.iter().zip(lines) {
        if line.text.trim().is_empty() || line.conf < MIN_CONF {
            continue;
        }
        let l = ((x * f - pad) as usize).min(w);
        let right = ((r * f + pad + 1.) as usize).clamp(l, w);
        for j in (y * f - pad) as usize..((b * f + pad + 1.) as usize).min(h) {
            ink[j * w + l..j * w + right].fill(false);
        }
    }
    let mut mask = vec![false; w * h];
    for vertical in [false, true] {
        runs(
            &ink,
            (w, h),
            vertical,
            (3. * lh).round_ties_even().max(3.) as usize,
            true,
            &mut mask,
        );
    }
    for (p, &rule) in ink.iter_mut().zip(&mask) {
        *p &= !rule;
    }
    mask.fill(false);
    runs(
        &ink,
        (w, h),
        true,
        (1.5 * lh).round_ties_even().max(1.) as usize,
        false,
        &mut mask,
    );
    // Eight-connected components of the dilated foreground.
    let mut stack = Vec::new();
    let mut columns = Vec::new();
    for start in 0..mask.len() {
        if !std::mem::take(&mut mask[start]) {
            continue;
        }
        stack.push(start);
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
            for row in y.saturating_sub(1)..(y + 2).min(h) {
                for col in x.saturating_sub(1)..(x + 2).min(w) {
                    let j = row * w + col;
                    if std::mem::take(&mut mask[j]) {
                        stack.push(j);
                    }
                }
            }
        }
        if (b - t) as f32 >= (2.5 * (r - l) as f32).max(2. * lh) {
            columns.push((
                std::cmp::Reverse((r - l) * (b - t)),
                [l as f32 / f, t as f32 / f, r as f32 / f, b as f32 / f, 1.],
            ));
        }
    }
    columns.sort_by_key(|c| c.0);
    columns.into_iter().take(64).map(|c| c.1).collect()
}

pub(super) fn read(
    engine: &Engine,
    gray: &GrayImage,
    boxes: &mut Vec<[f32; 5]>,
    lines: &mut Vec<LineText>,
    detection: &super::detect::Pass,
) -> Result<(), OCRError> {
    let height = median_f32(&mut boxes.iter().map(|b| b[3] - b[1]).collect::<Vec<_>>());
    let mut columns = candidates(gray, boxes, lines, height, detection);
    if !columns.is_empty()
        && let Some(model) = &engine.rot_cls
    {
        let margin = height * 0.2;
        let mut input = vec![0f32; columns.len() * 16 * 64];
        for (dst, &[x, y, r, b, _]) in input
            .as_chunks_mut::<{ 16 * 64 }>()
            .0
            .iter_mut()
            .zip(&columns)
        {
            let (l, t) = ((x - margin) as u32, (y - margin) as u32);
            let w = ((r + margin) as u32).min(gray.width()).saturating_sub(l);
            let h = ((b + margin) as u32).min(gray.height()).saturating_sub(t);
            if w.min(h) < 2 {
                continue;
            }
            let crop = image::imageops::crop_imm(gray, l, t, w, h).to_image();
            let thumb = cv::resize(&cv::rot90_cw(&crop, 3), 64, 16, Interp::Area);
            for (p, &v) in dst.iter_mut().zip(thumb.as_raw()) {
                *p = 1. - v as f32 / 255.;
            }
        }
        let logits = run(
            model,
            ort::inputs!["x"=>Tensor::from_array(([columns.len(),1,16,64],input)).map_err(input_error)?],
            |o| Ok(o["logit"].try_extract_tensor::<f32>()?.1.to_vec()),
        )?;
        columns = columns
            .into_iter()
            .zip(logits)
            .filter_map(|(b, z)| (1. / (1. + (-z).exp()) >= 0.3).then_some(b))
            .collect();
    }
    if columns.is_empty() {
        return Ok(());
    }
    let (w, h) = (gray.width() as f32, gray.height() as f32);
    let recognize = |k| {
        let rects: Vec<_> = columns
            .iter()
            .map(|&[x, y, r, b, _]| {
                if k == 3 {
                    [y, w - r, b, w - x, 0.]
                } else {
                    [h - b, x, h - y, r, 0.]
                }
            })
            .collect();
        engine.recognize(&cv::rot90_cw(gray, k), &rects, false)
    };
    let mut remove = vec![false; boxes.len()];
    let left = recognize(3)?;
    let right = recognize(1)?;
    for (col, (a, b)) in columns.into_iter().zip(left.into_iter().zip(right)) {
        let (mut best, other) = if a.conf >= b.conf { (a, b) } else { (b, a) };
        if best.conf < 0.9
            || other.conf >= 0.9
            || best.text.chars().filter(|c| c.is_alphanumeric()).count() < 3
        {
            continue;
        }
        for (i, rect) in boxes.iter().take(remove.len()).enumerate() {
            if (col[0]..col[2]).contains(&((rect[0] + rect[2]) / 2.))
                && (col[1]..col[3]).contains(&((rect[1] + rect[3]) / 2.))
                && (lines[i].conf < MIN_CONF || lines[i].text.trim().is_empty())
            {
                remove[i] = true;
            }
        }
        for tok in &mut best.tokens {
            tok.x = f64::from(col[0] + col[2]) / 2.;
        }
        boxes.push(col);
        lines.push(best);
    }
    for (i, drop) in remove.into_iter().enumerate().rev() {
        if drop {
            boxes.remove(i);
            lines.remove(i);
        }
    }
    Ok(())
}
