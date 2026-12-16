//! Math lines: a classifier flags lines that hold math, and an attention
//! decoder reads a taller crop of each as text with inline LaTeX
//! (`we have $x _ { i } \leq 1$`), one token per step with cached keys and
//! values.

use super::recognize::{Crop, batch_inputs, crop_line, is_dark_line, line_batches, width_batches};
use super::{argmax, input_error, model, outputs, reload_model, run};
use crate::core::OCRError;
use crate::core::config::ModelInferenceConfig;
use crate::core::inference::OrtInfer;
use image::GrayImage;
use ort::value::{Tensor, TensorRef};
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
    pub(super) fn load(dir: &Path, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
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
        Ok(Self {
            cls: model(dir, "mathcls.onnx", common)?,
            enc: model(dir, "math_enc.onnx", common)?,
            init: model(dir, "math_dec_init.onnx", common)?,
            step: model(dir, "math_dec_step.onnx", common)?,
            height: get("height")?,
            max_tokens,
            layers: get("dec_layers")?,
            heads,
            head_dim: channels / heads,
            itos: itos.into(),
        })
    }

    pub(super) fn new_worker(&self, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
        Ok(Self {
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

    /// Per line crop (the recognizer's crop): does it hold math?
    pub(super) fn flags(&self, crops: &[Crop], height: usize) -> Result<Vec<bool>, OCRError> {
        let mut out = vec![false; crops.len()];
        for idx in line_batches(crops) {
            let batch: Vec<&Crop> = idx.iter().map(|&j| &crops[j]).collect();
            let (_, inputs) = batch_inputs(&batch, height)?;
            let p = run(&self.cls, inputs, |o| {
                Ok(o["p"].try_extract_tensor::<f32>()?.1.to_vec())
            })?;
            for (k, &j) in idx.iter().enumerate() {
                out[j] = p[k] > MATH_MIN;
            }
        }
        Ok(out)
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
        let [memory, mask] = run(&self.enc, inputs, |mut o| {
            outputs(&mut o, ["memory", "mask"])
        })?;
        let [ck, cv] = run(&self.init, ort::inputs!["memory" => memory], |mut o| {
            outputs(&mut o, ["cross_k", "cross_v"])
        })?;
        let empty_cache = || {
            Tensor::from_array((
                [self.layers, b, self.heads, 0, self.head_dim],
                Vec::<f32>::new(),
            ))
            .map(|v| v.into_dyn())
            .map_err(input_error)
        };
        let (mut sk, mut sv) = (empty_cache()?, empty_cache()?);
        let mut tok = vec![BOS; b];
        let mut seqs: Vec<Vec<i64>> = vec![Vec::new(); b];
        let mut probs = vec![(0.0, 0usize); b];
        let mut done = vec![false; b];
        for t in 0..self.max_tokens.saturating_sub(1) {
            let [logits, nk, nv] = run(
                &self.step,
                ort::inputs![
                    "token" => TensorRef::from_array_view(([b], tok.as_slice())).map_err(input_error)?,
                    "pos" => Tensor::from_array(((), vec![t as i64])).map_err(input_error)?,
                    "self_k" => &sk, "self_v" => &sv,
                    "cross_k" => &ck, "cross_v" => &cv, "mask" => &mask,
                ],
                |mut o| outputs(&mut o, ["logits", "new_k", "new_v"]),
            )?;
            (sk, sv) = (nk, nv);
            let (_, logits) = logits.try_extract_tensor::<f32>().map_err(|e| {
                OCRError::inference_error(self.step.model_name(), "reading logits", e)
            })?;
            let n_vocab = logits.len() / b;
            if n_vocab != self.itos.len() {
                return Err(OCRError::config_error(format!(
                    "math_dec_step.onnx scores {n_vocab} tokens, math_meta.json lists {}",
                    self.itos.len()
                )));
            }
            for i in 0..b {
                let row = &logits[i * n_vocab..(i + 1) * n_vocab];
                let arg = argmax(row);
                tok[i] = arg as i64;
                if done[i] {
                    continue;
                }
                // Softmax probability of the argmax token.
                let max = row[arg];
                let top = 1.0 / row.iter().map(|v| (v - max).exp()).sum::<f32>();
                let (sum, count) = &mut probs[i];
                *sum += f64::from(top);
                *count += 1;
                let mean = *sum / *count as f64;
                if tok[i] == EOS || (*count >= 8 && mean < MATH_MIN_CONF - EARLY_STOP_MARGIN) {
                    done[i] = true;
                } else if tok[i] >= N_SPECIAL {
                    seqs[i].push(tok[i]);
                }
            }
            if done.iter().all(|&d| d) {
                break;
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
    fn math_requires_structure_beyond_escaped_symbols() {
        for value in ["1", "80", "100"] {
            assert!(!has_math(&detokenize(&["$", value, r"\%", "$"])));
        }
        assert!(!has_math(r"$\text{A} \, \; \: \! \ \# \& \$ \pm 5$"));
        assert!(has_math(r"$80 \%$ of $\frac{1}{2}$"));
        assert!(has_math(r"$x_i^2$"));
    }
}
