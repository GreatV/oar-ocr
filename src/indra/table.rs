//! Word-level table relations, optional separator maps, tag refinement and
//! false-table verification. Geometry remains the fallback for unreadable grids.
mod features;
mod grid;
mod verify;

use super::{
    GrayImage, LineText, ModelInferenceConfig, OCRError, OrtInfer, Path, Tensor, input_error,
    layout, model, order, outputs, recognize, reload_model, run,
};
pub(super) use verify::Candidate;

#[derive(Debug)]
pub(super) struct Reader {
    rel: Option<OrtInfer>,
    split: Option<OrtInfer>,
    refine: Option<OrtInfer>,
    spans: String,
    pub verifier: Option<verify::Verifier>,
}

struct Word {
    text: String,
    rect: [f32; 4],
    line: usize,
    pos: usize,
    count: usize,
}

fn words(boxes: &[[f32; 4]], lines: &[LineText], ids: &[usize], mirror: Option<f32>) -> Vec<Word> {
    let mut words = Vec::new();
    for (line, &i) in ids.iter().enumerate() {
        let start = words.len();
        let [l, t, r, b] = boxes[i];
        let h = f64::from((b - t).max(1.));
        for part in lines[i].unspliced().split(|tok| tok.text == " ") {
            let text = recognize::decode(part, lines[i].char_tokens, mirror.is_some());
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let lo = part.iter().map(|t| t.x).fold(f64::INFINITY, f64::min);
            let hi = part.iter().map(|t| t.x).fold(f64::NEG_INFINITY, f64::max);
            let mut x0 = ((lo - 0.35 * h) as f32).max(l);
            let mut x1 = ((hi + 0.35 * h) as f32).min(r);
            if x1 <= x0 {
                x0 = (lo - 0.3 * h) as f32;
                x1 = (hi + 0.3 * h) as f32;
            }
            if let Some(width) = mirror {
                (x0, x1) = (width - x1, width - x0);
            }
            words.push(Word {
                text: text.into(),
                rect: [x0, t, x1, b],
                line,
                pos: 0,
                count: 0,
            });
        }
        let row = &mut words[start..];
        if mirror.is_some() {
            row.sort_by(|a, b| a.rect[0].total_cmp(&b.rect[0]));
        }
        let count = row.len();
        for (pos, w) in row.iter_mut().enumerate() {
            w.pos = pos;
            w.count = count;
        }
    }
    words
}

impl Reader {
    pub fn load(
        dir: &Path,
        meta: &serde_json::Value,
        common: &ModelInferenceConfig,
    ) -> Result<Self, OCRError> {
        let rel = dir.join("tsr_rel.onnx").is_file();
        let optional = |file: &str| {
            (rel && dir.join(file).is_file())
                .then(|| model(dir, file, common))
                .transpose()
        };
        Ok(Self {
            rel: optional("tsr_rel.onnx")?,
            split: optional("tsr_split.onnx")?,
            refine: optional("tsr_refine.onnx")?,
            spans: meta["tsr_rel_span"].as_str().unwrap_or("geo").into(),
            verifier: verify::Verifier::load(dir)?,
        })
    }
    pub fn new_worker(&self, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
        let reload = |m: &Option<OrtInfer>| m.as_ref().map(|s| reload_model(s, common)).transpose();
        Ok(Self {
            rel: reload(&self.rel)?,
            split: reload(&self.split)?,
            refine: reload(&self.refine)?,
            spans: self.spans.clone(),
            verifier: self.verifier.clone(),
        })
    }
    pub fn read(
        &self,
        gray: &GrayImage,
        boxes: &[[f32; 4]],
        lines: &[LineText],
        ids: &[usize],
        rtl: bool,
    ) -> Result<Option<String>, OCRError> {
        let Some(rel) = &self.rel else {
            return Ok(None);
        };
        if ids.len() < 2 {
            return Ok(None);
        }
        let words = words(boxes, lines, ids, rtl.then_some(gray.width() as f32));
        let n = words.len();
        if n < 2 {
            return Ok(None);
        }
        let flipped;
        let gray = if rtl {
            flipped = image::imageops::flip_horizontal(gray);
            &flipped
        } else {
            gray
        };
        let nf = rel
            .primary_input_shape()
            .and_then(|v| v.last().copied())
            .unwrap_or(41) as usize;
        if !matches!(nf, 26 | 33 | 41) {
            return Err(OCRError::config_error("Unknown Indra table word features"));
        }
        let split = if nf == 41 { self.split.as_ref() } else { None };
        let (features, rects) = features::encode(gray, &words, split, nf)?;
        let feat = Tensor::from_array(([1, n, nf], features)).map_err(input_error)?;
        let rects = Tensor::from_array(([1, n, 4], rects)).map_err(input_error)?;
        let mut inputs = ort::inputs!["feat"=>&feat,"box"=>&rects];
        if rel.input_names_from_model().iter().any(|s| s == "wid") {
            let vocab = rel
                .get_session()?
                .metadata()
                .map_err(input_error)?
                .custom("n_vocab")
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&v| v > 1)
                .ok_or_else(|| OCRError::config_error("tsr_rel.onnx missing n_vocab"))?;
            let wid: Vec<i64> = words
                .iter()
                .map(|w| features::word_id(&w.text, vocab))
                .collect();
            inputs.push((
                "wid".into(),
                Tensor::from_array(([1, n], wid))
                    .map_err(input_error)?
                    .into(),
            ));
        }
        let [pair, mut tag] = run(rel, inputs, |mut o| outputs(&mut o, ["pair", "tag"]))?;
        if let Some(refine) = &self.refine
            && nf == 41
        {
            let text: Vec<f32> = words
                .iter()
                .flat_map(|w| features::refinement(&w.text))
                .collect();
            [tag] = run(
                refine,
                ort::inputs!["pair"=>&pair,"tag"=>tag,"feat"=>feat,"box"=>rects,
                "tfeat"=>Tensor::from_array(([1,n,13],text)).map_err(input_error)?],
                |mut o| outputs(&mut o, ["tag_out"]),
            )?;
        }
        let (_, pairs) = pair.try_extract_tensor::<f32>().map_err(input_error)?;
        let (_, tags) = tag.try_extract_tensor::<f32>().map_err(input_error)?;
        if pairs.len() != 3 * n * n || tags.len() != 2 * n {
            return Err(OCRError::config_error(
                "Indra table relation dimensions do not match word count",
            ));
        }
        Ok(grid::decode(&words, pairs, tags, &self.spans))
    }
}
