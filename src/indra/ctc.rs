//! Greedy CTC confidence and optional language-model inputs. Older exports
//! return probabilities and top-k tensors, v1.2 returns unnormalized logits.
use super::{Inputs, MIN_CONF, Recognizer, lm, mean_f32, outputs, run};
use crate::core::OCRError;
use rayon::prelude::*;

type Reading = (Vec<i64>, Vec<usize>, f64);

fn peak(row: &[f32], scratch: &mut Vec<f32>) -> (f32, f32) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    scratch.clear();
    scratch.extend(row.iter().map(|x| (x - max).exp()));
    (max, super::pairwise(scratch))
}

// Only uncertain lines need the blank log probability and top eight classes.
// Keep the lower class first on ties, including at the cutoff.
fn rescore(
    logits: &[f32],
    classes: usize,
    floor: f64,
    cached: impl Iterator<Item = (usize, (f32, f32))>,
    scratch: &mut Vec<f32>,
) -> (Vec<f32>, Vec<f32>, Vec<i64>) {
    let k = classes.min(8);
    let len = logits.len() / classes;
    let mut blank = Vec::with_capacity(len);
    let mut topv = vec![f32::NEG_INFINITY; len * k];
    let mut topi = vec![0i64; len * k];
    // Greedy positions are in time order, so only gaps need a fresh softmax.
    let mut cached = cached.peekable();
    for (t, row) in logits.chunks_exact(classes).enumerate() {
        let (max, sum) = cached
            .next_if(|&(step, _)| step == t)
            .map_or_else(|| peak(row, scratch), |(_, peak)| peak);
        let log = sum.ln();
        blank.push(row[0] - max - log);
        let v = &mut topv[t * k..][..k];
        let ids = &mut topi[t * k..][..k];
        for (i, &x) in row.iter().enumerate() {
            let value = x - max - log;
            if f64::from(value) < floor || value <= v[k - 1] {
                continue;
            }
            let pos = v.partition_point(|&p| p >= value);
            v.copy_within(pos..k - 1, pos + 1);
            ids.copy_within(pos..k - 1, pos + 1);
            v[pos] = value;
            ids[pos] = i as i64;
        }
    }
    (blank, topv, topi)
}

pub(super) fn read(
    rec: &Recognizer,
    inputs: Inputs<'_>,
) -> Result<(usize, Vec<Reading>), OCRError> {
    // Release the session before dispatching beam search to Rayon.
    let scores = if rec.logits { "logits" } else { "conf" };
    let (main, legacy) = run(&rec.model, inputs, |mut o| {
        let main = outputs(&mut o, ["ids", "lengths", scores])?;
        let legacy = (!rec.logits && rec.lm.is_some())
            .then(|| outputs(&mut o, ["blank", "topv", "topi"]))
            .transpose()?;
        Ok((main, legacy))
    })?;
    let extract = || -> ort::Result<_> {
        let [ids, lengths, values] = &main;
        let (shape, ids) = ids.try_extract_tensor::<i64>()?;
        let (_, lengths) = lengths.try_extract_tensor::<i64>()?;
        let (dims, values) = values.try_extract_tensor::<f32>()?;
        if shape.len() != 2 || (rec.logits && dims.len() != 3) {
            return Err(ort::Error::new("Invalid Indra CTC output rank"));
        }
        let (batch, steps) = (shape[0] as usize, shape[1] as usize);
        let classes = if rec.logits { dims[2] as usize } else { 1 };
        if classes == 0 || values.len() != ids.len() * classes || lengths.len() != batch {
            return Err(ort::Error::new("Inconsistent Indra CTC output shapes"));
        }
        let legacy = if let Some([blank, topv, topi]) = &legacy {
            let (_, blank) = blank.try_extract_tensor::<f32>()?;
            let (shape, topv) = topv.try_extract_tensor::<f32>()?;
            let (_, topi) = topi.try_extract_tensor::<i64>()?;
            if shape.len() != 3
                || blank.len() != ids.len()
                || topv.len() != topi.len()
                || topv.len() != ids.len() * shape[2] as usize
            {
                return Err(ort::Error::new("Inconsistent Indra top-k output shapes"));
            }
            Some((blank, topv, topi, shape[2] as usize))
        } else {
            None
        };
        let reads = (0..batch)
            .into_par_iter()
            .map(|i| {
                let len = (lengths[i].max(0) as usize).min(steps);
                let start = i * steps;
                let seq = &ids[start..start + len];
                let row = &values[start * classes..(start + len) * classes];
                let keep: Vec<_> = (0..len)
                    .filter(|&t| seq[t] != 0 && (t == 0 || seq[t] != seq[t - 1]))
                    .collect();
                let mut scratch = Vec::new();
                let mut peaks =
                    (rec.logits && rec.lm.is_some()).then(|| Vec::with_capacity(keep.len()));
                let conf = if keep.is_empty() {
                    0.
                } else {
                    mean_f32(
                        &keep
                            .iter()
                            .map(|&t| {
                                if rec.logits {
                                    let stats = peak(&row[t * classes..][..classes], &mut scratch);
                                    if let Some(peaks) = &mut peaks {
                                        peaks.push(stats);
                                    }
                                    1. / stats.1
                                } else {
                                    row[t]
                                }
                            })
                            .collect::<Vec<_>>(),
                    )
                };
                let (tokens, positions) = if let Some(lm) = &rec.lm
                    && (MIN_CONF..lm.gate).contains(&conf)
                {
                    if let Some((blank, topv, topi, k)) = legacy {
                        lm::beam_search(
                            &lm::Steps {
                                blank: &blank[start..start + len],
                                topv: &topv[start * k..(start + len) * k],
                                topi: &topi[start * k..(start + len) * k],
                                k,
                            },
                            &lm.model,
                            lm.weights,
                        )
                    } else {
                        let cached = keep.iter().copied().zip(peaks.unwrap_or_default());
                        let (blank, topv, topi) = rescore(
                            row,
                            classes,
                            lm.weights.cand_floor.ln(),
                            cached,
                            &mut scratch,
                        );
                        lm::beam_search(
                            &lm::Steps {
                                blank: &blank,
                                topv: &topv,
                                topi: &topi,
                                k: classes.min(8),
                            },
                            &lm.model,
                            lm.weights,
                        )
                    }
                } else {
                    (keep.iter().map(|&t| seq[t]).collect(), keep)
                };
                (tokens, positions, conf)
            })
            .collect();
        Ok((steps, reads))
    };
    extract().map_err(|e| OCRError::inference_error(rec.model.model_name(), "reading CTC", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_greedy_peaks_preserve_beam_inputs_bit_for_bit() {
        let classes = 13;
        let logits: Vec<_> = (0..classes * 9)
            .map(|i| ((i * 3) % 11) as f32 * 0.37)
            .collect();
        let mut scratch = Vec::new();
        let cached =
            [0, 3, 4, 7].map(|t| (t, peak(&logits[t * classes..][..classes], &mut scratch)));
        let steps = |(blank, values, ids): (Vec<f32>, Vec<f32>, Vec<i64>)| {
            (
                blank.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                values.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                ids,
            )
        };
        let expected = rescore(&logits, classes, -4., std::iter::empty(), &mut scratch);
        let got = rescore(&logits, classes, -4., cached.into_iter(), &mut scratch);
        assert_eq!(steps(got), steps(expected));
    }
}
