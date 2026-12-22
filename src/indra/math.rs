//! Math lines: a classifier flags lines that hold math, and an attention
//! decoder reads a taller crop of each as text with inline LaTeX
//! (`we have $x _ { i } \leq 1$`), one token per step with cached keys and
//! values.

mod gate;
mod prose;
mod span;
use super::recognize::{
    self, Crop, LineText, Token, batch_inputs, crop_line, is_dark_line, width_batches,
};
use super::{argmax, input_error, model, outputs, reload_model, run};
use crate::core::OCRError;
use crate::core::config::ModelInferenceConfig;
use crate::core::inference::OrtInfer;
use image::GrayImage;
use ort::value::{DynValue, Tensor, TensorRef};
use rayon::prelude::*;
use regex::Regex;
use std::path::Path;
use std::sync::{Arc, LazyLock};

/// Classifier probability above which a line is read as math.
const MATH_MIN: f32 = 0.5;
/// A math reading replaces a line only at this mean token probability.
pub(super) const MATH_MIN_CONF: f64 = 0.9;
/// Decoding stops after 8 tokens once the mean probability is this far
/// below `MATH_MIN_CONF`: the reading would be rejected anyway.
const EARLY_STOP_MARGIN: f64 = 0.1;
const BOS: i64 = 1;
const EOS: i64 = 2;
const N_SPECIAL: i64 = 4;

/// Keep the plain recognizer's reading for numbers, escaped punctuation and
/// styling alone. A subscript, superscript or math command selects MathRec.
pub(super) fn has_math(text: &str) -> bool {
    // Consume formatting commands, plain symbols and escapes (including an escaped
    // dollar) as whole tokens. A remaining backslash starts a math command.
    static TOKEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"\\(?:mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|boldsymbol|textbf|textit|",
            r"textrm|text|operatorname|q?quad|pm|mp|times|cdot|div|leq?|geq?|neq?|approx|",
            r"sim|simeq|equiv|rightarrow|leftarrow|to|uparrow|downarrow|longrightarrow|circ|",
            r"degree|ldots|cdots|dots|prime|bullet|star|ast|mid|vert|Rightarrow|Leftarrow|",
            r"Leftrightarrow|leftrightarrow)\b|\\[,;:! %#&$]|[\\$_^]",
        ))
        .unwrap()
    });
    let mut in_math = false;
    for token in TOKEN.find_iter(text) {
        match token.as_str() {
            "$" => in_math = !in_math,
            "\\" | "^" | "_" if in_math => return true,
            _ => {}
        }
    }
    false
}

/// The math models and their vocabulary.
#[derive(Debug)]
pub(super) struct MathReader {
    split: bool,
    filters: Arc<gate::Filters>,
    span: Option<span::Tagger>,
    cls: OrtInfer,
    enc: OrtInfer,
    init: OrtInfer,
    step: OrtInfer,
    height: usize,
    max_tokens: usize,
    layers: usize,
    heads: usize,
    head_dim: usize,
    /// Token strings by id; the special ids map to empty strings.
    itos: Arc<[String]>,
}

impl MathReader {
    pub(super) fn load(
        dir: &Path,
        common: &ModelInferenceConfig,
    ) -> Result<Option<Self>, OCRError> {
        let meta = super::read_json(&dir.join("math_meta.json"))?;
        let cfg = &meta["config"];
        let get = |key: &str| {
            cfg[key]
                .as_u64()
                .filter(|&v| v > 0)
                .map(|v| v as usize)
                .ok_or_else(|| {
                    OCRError::config_error(format!(
                        "math_meta.json: config.{key} must be a positive integer"
                    ))
                })
        };
        let mut itos = vec![String::new(); N_SPECIAL as usize];
        itos.extend(super::string_list(
            &meta["tokens"],
            "math_meta.json: tokens",
        )?);
        let heads = get("dec_heads")?;
        let (channels, max_tokens) = (get("channels")?, get("max_tokens")?);
        if channels % heads != 0 || max_tokens < 2 {
            return Err(OCRError::config_error(
                "math_meta.json: config.channels must be a multiple of dec_heads, \
                 and max_tokens at least 2",
            ));
        }
        let split = dir.join("math_dec_step_kv.onnx").is_file();
        let step = model(
            dir,
            if split {
                "math_dec_step_kv.onnx"
            } else {
                "math_dec_step.onnx"
            },
            common,
        )?;
        // The v1.2 repository retains a v1.1 stacked decoder. It cannot
        // decode the new, much larger vocabulary when the KV file is absent.
        if step.output_shapes().iter().any(|(name, shape)| {
            name == "logits"
                && shape
                    .last()
                    .is_some_and(|&n| n > 0 && n as usize != itos.len())
        }) {
            if !split {
                tracing::warn!(
                    "Indra math decoder does not match math_meta.json. Restore math_dec_step_kv.onnx to enable math. Using text OCR."
                );
                return Ok(None);
            }
            return Err(OCRError::config_error(
                "Indra KV decoder vocabulary does not match math_meta.json",
            ));
        }
        Ok(Some(Self {
            split,
            step,
            filters: Arc::new(gate::Filters::load(dir, &itos)?),
            span: span::Tagger::load(dir, common)?,
            cls: model(dir, "mathcls.onnx", common)?,
            enc: model(dir, "math_enc.onnx", common)?,
            init: model(dir, "math_dec_init.onnx", common)?,
            height: get("height")?,
            max_tokens,
            layers: get("dec_layers")?,
            heads,
            head_dim: channels / heads,
            itos: itos.into(),
        }))
    }

    pub(super) fn new_worker(&self, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
        Ok(Self {
            split: self.split,
            filters: self.filters.clone(),
            span: self
                .span
                .as_ref()
                .map(|s| s.new_worker(common))
                .transpose()?,
            cls: reload_model(&self.cls, common)?,
            enc: reload_model(&self.enc, common)?,
            init: reload_model(&self.init, common)?,
            step: reload_model(&self.step, common)?,
            height: self.height,
            max_tokens: self.max_tokens,
            layers: self.layers,
            heads: self.heads,
            head_dim: self.head_dim,
            itos: Arc::clone(&self.itos),
        })
    }

    pub(super) fn apply(
        &self,
        gray: &GrayImage,
        boxes: &[[f32; 5]],
        lines: &mut [LineText],
        crops: &[Crop],
        height: usize,
        vertical: bool,
    ) -> Result<(), OCRError> {
        let mut spans = Vec::new();
        let mut flagged = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if self.filters.can_read(&line.text) {
                flagged.push(i);
            } else if !line.tokens.is_empty() && line.text.chars().any(super::rtl::is_letter) {
                spans.push(i);
            }
        }
        let candidates = flagged.len();
        let probs = recognize::classify(&self.cls, crops, &flagged, height)?;
        flagged.retain(|&i| probs[i] > MATH_MIN);
        let count = flagged.len();
        let max = flagged.iter().map(|&i| probs[i]).fold(0., f32::max);
        flagged.retain(|&i| {
            self.filters
                .read(&lines[i].text, probs[i], count, max, candidates)
        });
        let regions: Vec<_> = flagged
            .iter()
            .map(|&i| {
                let [x, y, r, b, _] = boxes[i];
                [x, y, r, b]
            })
            .collect();
        for (i, (text, conf)) in flagged.into_iter().zip(self.read(gray, &regions)?) {
            let Some((text, keep_in_table)) = self.filters.accept(text, conf, &lines[i]) else {
                continue;
            };
            let x = f64::from(boxes[i][0] + boxes[i][2]) / 2.;
            let draft = (!keep_in_table).then(|| Box::new(std::mem::take(&mut lines[i])));
            lines[i] = LineText {
                text: text.clone(),
                tokens: vec![Token {
                    text,
                    x,
                    original: None,
                }],
                conf: 1.,
                char_tokens: true,
                draft,
            };
        }
        if !vertical && let Some(tagger) = &self.span {
            tagger.apply(self, gray, boxes, lines, &spans)?;
        }
        Ok(())
    }

    /// `(text with inline LaTeX, mean token probability)` per line box.
    pub(super) fn read(
        &self,
        gray: &GrayImage,
        boxes: &[[f32; 4]],
    ) -> Result<Vec<(String, f64)>, OCRError> {
        let crops: Vec<Crop> = boxes
            .par_iter()
            .map(|&b| crop_line(gray, b, self.height, 1, is_dark_line(gray, b)))
            .collect();
        let mut out = vec![(String::new(), 0.0); crops.len()];
        // Few, wide batches: each is one decoding loop, and a step costs about
        // the same for 8 lines as for 40.
        let widths: Vec<usize> = crops.iter().map(|c| c.width).collect();
        for idx in width_batches(&widths, 64, 4.0, 16 * 64 * 640) {
            let batch: Vec<&Crop> = idx.iter().map(|&j| &crops[j]).collect();
            for (k, reading) in self.decode_batch(&batch)?.into_iter().enumerate() {
                out[idx[k]] = reading;
            }
        }
        Ok(out)
    }

    fn decode_batch(&self, batch: &[&Crop]) -> Result<Vec<(String, f64)>, OCRError> {
        let b = batch.len();
        let (_, inputs) = batch_inputs(batch, self.height)?;
        let [memory, mut mask] = run(&self.enc, inputs, |mut o| {
            outputs(&mut o, ["memory", "mask"])
        })?;
        let [ck, cv] = run(&self.init, ort::inputs!["memory" => memory], |mut o| {
            outputs(&mut o, ["cross_k", "cross_v"])
        })?;
        let layers = if self.split { self.layers } else { 1 };
        let suffix = |i: usize| {
            if self.split {
                i.to_string()
            } else {
                String::new()
            }
        };
        let mut cross = Vec::new();
        let mut cache = Vec::new();
        for (kind, values) in [("k", ck), ("v", cv)] {
            if self.split {
                let (shape, buf) = values.try_extract_tensor::<f32>().map_err(input_error)?;
                if shape.len() != 5 || shape[0] as usize != self.layers {
                    return Err(OCRError::config_error(
                        "Indra cross-attention cache shape mismatch",
                    ));
                }
                let t = shape[3] as usize;
                for i in 0..layers {
                    let size = buf.len() / layers;
                    let tensor = Tensor::from_array((
                        [b, self.heads, t, self.head_dim],
                        buf[i * size..(i + 1) * size].to_vec(),
                    ))
                    .map_err(input_error)?;
                    cross.push((format!("cross_{kind}{i}"), tensor.into_dyn()));
                }
            } else {
                cross.push((format!("cross_{kind}"), values));
            }
            for i in 0..layers {
                let mut shape = vec![b, self.heads, 0, self.head_dim];
                if !self.split {
                    shape.insert(0, self.layers);
                }
                let empty = Tensor::from_array((shape, Vec::<f32>::new())).map_err(input_error)?;
                cache.push((
                    format!("self_{kind}{}", suffix(i)),
                    format!("new_{kind}{}", suffix(i)),
                    empty.into_dyn(),
                ));
            }
        }
        let mut tok = vec![BOS; b];
        let mut seqs: Vec<Vec<i64>> = vec![Vec::new(); b];
        let mut probs = vec![(0.0, 0usize); b];
        let mut active: Vec<_> = (0..b).collect();
        let mut in_math = vec![false; b];
        for t in 0..self.max_tokens.saturating_sub(1) {
            let b = active.len();
            let mut inputs = ort::inputs![
                "token" => TensorRef::from_array_view(([b], tok.as_slice())).map_err(input_error)?,
                "pos" => Tensor::from_array(((), vec![t as i64])).map_err(input_error)?,
                "mask"=>&mask,
            ];
            for (name, value) in &cross {
                inputs.push((name.as_str().into(), value.into()));
            }
            for (name, _, value) in &cache {
                inputs.push((name.as_str().into(), value.into()));
            }
            let (logits, next) = run(&self.step, inputs, |mut o| {
                let [logits] = outputs(&mut o, ["logits"])?;
                let next = cache
                    .iter()
                    .map(|(_, name, _)| {
                        o.remove(name.as_str())
                            .ok_or_else(|| ort::Error::new(format!("missing {name}")))
                    })
                    .collect::<ort::Result<Vec<DynValue>>>()?;
                Ok((logits, next))
            })?;
            for ((_, _, slot), value) in cache.iter_mut().zip(next) {
                *slot = value;
            }
            let (_, logits) = logits.try_extract_tensor::<f32>().map_err(|e| {
                OCRError::inference_error(self.step.model_name(), "reading logits", e)
            })?;
            let n_vocab = logits.len() / b;
            if n_vocab != self.itos.len() {
                return Err(OCRError::config_error(format!(
                    "Indra math decoder scores {n_vocab} tokens, math_meta.json lists {}",
                    self.itos.len()
                )));
            }
            let mut live = Vec::with_capacity(b);
            for (i, &line) in active.iter().enumerate() {
                let row = &logits[i * n_vocab..(i + 1) * n_vocab];
                let arg = argmax(row);
                tok[i] = arg as i64;
                let top = 1. / row.iter().map(|v| (v - row[arg]).exp()).sum::<f32>();
                let (sum, count) = &mut probs[line];
                *sum += f64::from(top);
                *count += 1;
                let mean = *sum / *count as f64;
                if tok[i] == EOS || (*count >= 8 && mean < MATH_MIN_CONF - EARLY_STOP_MARGIN) {
                    continue;
                }
                if tok[i] >= N_SPECIAL {
                    let token = &self.itos[arg];
                    if token == "$" {
                        in_math[line] = !in_math[line];
                    } else if !in_math[line]
                        && token
                            .strip_prefix('\\')
                            .is_some_and(|s| s.starts_with(char::is_alphabetic))
                    {
                        // A command outside math cannot pass the accept gate.
                        seqs[line].clear();
                        continue;
                    }
                    seqs[line].push(tok[i]);
                }
                live.push(i);
            }
            if live.is_empty() {
                break;
            }
            if live.len() != b {
                for (j, &i) in live.iter().enumerate() {
                    active[j] = active[i];
                    tok[j] = tok[i];
                }
                active.truncate(live.len());
                tok.truncate(live.len());
                compact(&mut mask, &live, 0)?;
                let axis = usize::from(!self.split);
                for (_, v) in &mut cross {
                    compact(v, &live, axis)?;
                }
                for (_, _, v) in &mut cache {
                    compact(v, &live, axis)?;
                }
            }
        }
        Ok(seqs
            .iter()
            .zip(&probs)
            .map(|(seq, &(sum, count))| {
                let tokens: Vec<&str> = seq
                    .iter()
                    .map(|&i| self.itos[i as usize].as_str())
                    .collect();
                let conf = sum / count.max(1) as f64;
                (detokenize(&tokens), conf)
            })
            .collect())
    }
}

/// Keep only unfinished batch rows. Old caches have a leading layer axis,
/// whereas the new decoder exports one tensor per layer.
fn compact(value: &mut DynValue, rows: &[usize], axis: usize) -> Result<(), OCRError> {
    let (dims, data) = value.try_extract_tensor::<f32>().map_err(input_error)?;
    let mut shape: Vec<usize> = dims.iter().map(|&n| n as usize).collect();
    if shape.len() <= axis || rows.iter().any(|&i| i >= shape[axis]) {
        return Err(OCRError::config_error(
            "Invalid Indra math cache batch dimension",
        ));
    }
    let stride: usize = shape[axis + 1..].iter().product();
    let layers: usize = shape[..axis].iter().product();
    let mut keep = Vec::with_capacity(layers * rows.len() * stride);
    for layer in 0..layers {
        for &i in rows {
            let offset = (layer * shape[axis] + i) * stride;
            keep.extend_from_slice(&data[offset..offset + stride]);
        }
    }
    shape[axis] = rows.len();
    *value = Tensor::from_array((shape, keep))
        .map_err(input_error)?
        .into_dyn();
    Ok(())
}

/// Tokens -> text; inside math (between `$` tokens) they join with spaces.
fn detokenize(tokens: &[&str]) -> String {
    let mut out = String::new();
    let mut math: Vec<&str> = Vec::new();
    let mut in_math = false;
    for &t in tokens {
        if t == "$" {
            if in_math {
                out.push_str(&format!("${}$", math.join(" ")));
                math.clear();
            }
            in_math = !in_math;
        } else if in_math {
            math.push(t);
        } else {
            out.push_str(t);
        }
    }
    if in_math && !math.is_empty() {
        out.push_str(&format!("${}$", math.join(" ")));
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finishing_a_line_keeps_other_rows_in_each_cache_layer() {
        let mut cache = Tensor::from_array((
            [2, 3, 1, 1, 2],
            (0..12).map(|i| i as f32).collect::<Vec<_>>(),
        ))
        .unwrap()
        .into_dyn();
        compact(&mut cache, &[0, 2], 1).unwrap();
        let (shape, values) = cache.try_extract_tensor::<f32>().unwrap();
        assert_eq!(&shape[..], &[2, 2, 1, 1, 2]);
        assert_eq!(values, &[0., 1., 4., 5., 6., 7., 10., 11.]);
    }

    #[test]
    fn math_requires_structure_beyond_escaped_symbols() {
        for value in ["1", "80", "100"] {
            assert!(!has_math(&detokenize(&["$", value, r"\%", "$"])));
        }
        assert!(!has_math(r"$\text{A} \, \; \: \! \ \# \& \$ \pm 5$"));
        assert!(has_math(r"$80 \%$ of $\frac{1}{2}$"));
        assert!(has_math(r"$x_i^2$"));
    }
}
