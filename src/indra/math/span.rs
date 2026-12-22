//! Inline formulas in non-Latin lines. The image tagger marks columns in
//! the one-band crop and the math decoder reads each marked region.
use super::{
    GrayImage, LineText, MATH_MIN_CONF, MathReader, ModelInferenceConfig, OCRError, OrtInfer, Path,
    Token, batch_inputs, crop_line, has_math, is_dark_line, model, recognize, reload_model, run,
};
#[derive(Debug)]
pub(super) struct Tagger {
    session: OrtInfer,
    height: usize,
    stride: usize,
    threshold: f32,
    merge: usize,
    min: usize,
    plain: bool,
}
impl Tagger {
    pub fn load(dir: &Path, common: &ModelInferenceConfig) -> Result<Option<Self>, OCRError> {
        let path = dir.join("math_span_img.json");
        if !path.is_file() || !dir.join("math_span_img.onnx").is_file() {
            return Ok(None);
        }
        let meta = crate::indra::read_json(&path)?;
        let size = |name: &str, d: u64| meta[name].as_u64().unwrap_or(d) as usize;
        let height = size("height", 32);
        let stride = size("stride", 4);
        if height == 0 || stride == 0 {
            return Err(OCRError::config_error("Invalid math span dimensions"));
        }
        Ok(Some(Self {
            session: model(dir, "math_span_img.onnx", common)?,
            height,
            stride,
            threshold: meta["threshold"].as_f64().unwrap_or(0.5) as f32,
            merge: size("merge_cols", 1),
            min: size("min_cols", 2),
            plain: meta["accept_plain"].as_bool().unwrap_or(false),
        }))
    }
    pub fn new_worker(&self, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
        Ok(Self {
            session: reload_model(&self.session, common)?,
            ..*self
        })
    }
    pub fn apply(
        &self,
        reader: &MathReader,
        gray: &GrayImage,
        boxes: &[[f32; 5]],
        lines: &mut [LineText],
        indices: &[usize],
    ) -> Result<(), OCRError> {
        let crops: Vec<_> = indices
            .iter()
            .map(|&i| {
                let [x, y, r, b, _] = boxes[i];
                let rect = [x, y, r, b];
                crop_line(gray, rect, self.height, 1, is_dark_line(gray, rect))
            })
            .collect();
        let mut jobs = Vec::new();
        for idx in recognize::line_batches(&crops) {
            let batch: Vec<_> = idx.iter().map(|&j| &crops[j]).collect();
            let (_, inputs) = batch_inputs(&batch, self.height)?;
            run(&self.session, inputs, |o| {
                let (shape, p) = o["prob"].try_extract_tensor::<f32>()?;
                if shape.len() != 2 || shape[0] as usize != idx.len() || shape[1] <= 0 {
                    return Err(ort::Error::new("Invalid math_span_img output shape"));
                }
                for (&j, row) in idx.iter().zip(p.chunks_exact(shape[1] as usize)) {
                    let i = indices[j];
                    let [x, y, r, b, _] = boxes[i];
                    let pad = recognize::PAD_X * (f64::from(b) - f64::from(y)).max(1.);
                    let left = (f64::from(x) - pad).floor();
                    let step = ((f64::from(r) + pad).ceil() - left) * self.stride as f64
                        / crops[j].width as f64;
                    let mut runs: Vec<(usize, usize)> = Vec::new();
                    for (col, &v) in row.iter().take(crops[j].width / self.stride).enumerate() {
                        if v < self.threshold {
                            continue;
                        }
                        if let Some((_, end)) = runs.last_mut()
                            && col - *end <= self.merge
                        {
                            *end = col + 1;
                        } else {
                            runs.push((col, col + 1));
                        }
                    }
                    for (a, z) in runs {
                        if z - a >= self.min {
                            jobs.push((
                                i,
                                [
                                    (left + a as f64 * step) as f32,
                                    y,
                                    (left + z as f64 * step) as f32,
                                    b,
                                ],
                            ));
                        }
                    }
                }
                Ok(())
            })?;
        }
        let regions: Vec<_> = jobs.iter().map(|j| j.1).collect();
        for ((i, [x, _, r, _]), (text, conf)) in jobs.into_iter().zip(reader.read(gray, &regions)?)
        {
            if conf < MATH_MIN_CONF
                || !text.starts_with('$')
                || !text.ends_with('$')
                || text.matches('$').count() != 2
                || !(self.plain || has_math(&text))
            {
                continue;
            }
            splice(&mut lines[i], f64::from(x), f64::from(r), &text);
        }
        Ok(())
    }
}

fn splice(line: &mut LineText, left: f64, right: f64, text: &str) {
    // Keep the glyph positions used by column and cell gap detection.
    for token in &mut line.tokens {
        if (left..=right).contains(&token.x) {
            let original = std::mem::take(&mut token.text);
            if original == " " {
                token.text.push(' ');
            }
            token.original = Some(original.into_boxed_str());
        }
    }
    for (x, s) in [(left, " "), ((left + right) / 2., text), (right, " ")] {
        line.tokens.push(Token {
            text: s.into(),
            x,
            original: Some("".into()),
        });
    }
    line.tokens.sort_by(|a, b| a.x.total_cmp(&b.x));
    line.char_tokens = true;
    line.text = line.tokens.iter().map(|t| t.text.as_str()).collect();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inline_formula_keeps_layout_glyphs_and_latex_direction() {
        let mut line = LineText {
            tokens: "בא xyz"
                .chars()
                .enumerate()
                .map(|(i, c)| Token {
                    text: c.to_string(),
                    x: i as f64,
                    original: None,
                })
                .collect(),
            char_tokens: true,
            ..Default::default()
        };
        let original = recognize::decode(&line.tokens, true, true);
        splice(&mut line, 3., 5., "$x+y$");
        assert_eq!(line.order_text(true), original);
        assert!(recognize::decode(&line.tokens, true, true).contains("$x+y$"));
    }
}
