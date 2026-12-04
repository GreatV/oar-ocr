//! Greedy and weighted token selection and signed repetition penalties.
use std::collections::HashSet;

/// SplitMix64 state for sampling model outputs. An explicit seed reproduces the stream.
pub(crate) struct Sampler(u64);

impl Sampler {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn uniform_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    pub(crate) fn weighted_index(&mut self, weights: &[f32]) -> Option<usize> {
        let mut total = 0.0;
        for &weight in weights {
            if !weight.is_finite() || weight < 0.0 {
                return None;
            }
            total += f64::from(weight);
        }
        if total == 0.0 {
            return None;
        }
        let uniform = (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        let threshold = uniform * total;
        let mut cumulative = 0.0;
        weights
            .iter()
            .position(|&w| {
                cumulative += f64::from(w);
                cumulative > threshold
            })
            .or_else(|| weights.iter().rposition(|&w| w > 0.0))
    }
}

/// Each calling thread keeps an independently seeded stream for unseeded generation.
pub(crate) fn sample_from_probs(weights: &[f32]) -> Option<usize> {
    use std::{
        cell::RefCell,
        hash::{BuildHasher, RandomState},
    };
    thread_local! {
        static RNG: RefCell<Sampler> = RefCell::new(Sampler::new(RandomState::new().hash_one(0u8)));
    }
    RNG.with_borrow_mut(|rng| rng.weighted_index(weights))
}

pub(crate) fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

pub(crate) fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if penalty <= 1.0 {
        return;
    }
    let mut seen = HashSet::new();
    for &token in history {
        if !seen.insert(token) {
            continue;
        }
        let idx = token as usize;
        if idx >= logits.len() {
            continue;
        }
        let val = logits[idx];
        logits[idx] = if val < 0.0 {
            val * penalty
        } else {
            val / penalty
        };
    }
}

pub(crate) struct RepetitionHistory {
    present: Vec<bool>,
    pub(crate) unique: Vec<u32>,
}

impl RepetitionHistory {
    pub(crate) fn from_tokens(vocab_size: usize, tokens: &[u32]) -> Self {
        let mut history = Self {
            present: vec![false; vocab_size],
            unique: Vec::new(),
        };
        for &token in tokens {
            history.insert(token);
        }
        history
    }

    pub(crate) fn insert(&mut self, token: u32) {
        if let Some(present) = self.present.get_mut(token as usize)
            && !*present
        {
            *present = true;
            self.unique.push(token);
        }
    }
}

pub(crate) fn apply_unique_repetition_penalty(logits: &mut [f32], unique: &[u32], penalty: f32) {
    if penalty <= 1.0 {
        return;
    }
    for &token in unique {
        if let Some(value) = logits.get_mut(token as usize) {
            *value = if *value < 0.0 {
                *value * penalty
            } else {
                *value / penalty
            };
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn select_penalized_greedy_token_cuda(
    model: &str,
    logits: &candle_core::Tensor,
    unique_history: &[u32],
    penalty: f32,
) -> Result<u32, crate::Error> {
    use crate::runtime::{
        cuda::{ArgmaxFirstF32, dynamic_kv::RepetitionPenaltyF32},
        errors::candle_to_ocr_inference,
    };
    use candle_core::{DType, IndexOp, Tensor};
    let adjusted = logits
        .reshape((1, logits.elem_count()))
        .and_then(|logits| {
            // In-place processing must not modify an F32 decoder output or a
            // graph buffer. The BF16 cast already creates separate storage.
            if logits.dtype() == DType::F32 {
                logits.copy()
            } else {
                logits.to_dtype(DType::F32)
            }
        })
        .and_then(|logits| logits.contiguous())
        .map_err(|e| candle_to_ocr_inference(model, "copy F32 repetition logits", e))?;
    if !unique_history.is_empty() {
        let ids = Tensor::new(unique_history, logits.device())
            .and_then(|ids| ids.unsqueeze(0))
            .map_err(|e| candle_to_ocr_inference(model, "upload unique repetition ids", e))?;
        adjusted
            .inplace_op2(&ids, &RepetitionPenaltyF32 { penalty })
            .map_err(|e| candle_to_ocr_inference(model, "GPU repetition penalty", e))?;
    }
    // The CPU scan returns id 0 if every value is NaN or -inf. Replacing
    // NaNs with -inf preserves that case as well as ordinary lowest-id ties.
    let not_nan = adjusted
        .eq(&adjusted)
        .map_err(|e| candle_to_ocr_inference(model, "penalized NaN mask", e))?;
    let neg_inf = Tensor::new(f32::NEG_INFINITY, logits.device())
        .and_then(|value| value.broadcast_as(adjusted.dims()))
        .map_err(|e| candle_to_ocr_inference(model, "penalized NaN replacement", e))?;
    not_nan
        .where_cond(&adjusted, &neg_inf)
        .and_then(|logits| logits.apply_op1_no_bwd(&ArgmaxFirstF32))
        .and_then(|tokens| tokens.i(0))
        .and_then(|token| token.to_scalar::<u32>())
        .map_err(|e| candle_to_ocr_inference(model, "GPU penalized argmax", e))
}

#[cfg(test)]
mod tests {
    use super::Sampler;

    #[test]
    fn weighted_sampling_skips_zero_weights_and_rejects_invalid_distributions() {
        let mut sampler = Sampler::new(0);
        for invalid in [
            &[][..],
            &[0., 0.],
            &[-1., 2.],
            &[1., f32::NAN],
            &[f32::INFINITY],
        ] {
            assert_eq!(sampler.weighted_index(invalid), None);
        }
        let mut counts = [0; 4];
        for _ in 0..1024 {
            counts[sampler.weighted_index(&[0., 1., 0., 3.]).unwrap()] += 1;
        }
        assert_eq!((counts[0], counts[2]), (0, 0));
        assert!(counts[1] > 0 && counts[3] > counts[1]);
    }
}
