//! Greedy and weighted token selection, repetition penalties, and sampling filters.
use crate::error::Error;
use crate::runtime::errors::candle_to_ocr_inference;
#[cfg(feature = "cuda")]
use candle_core::IndexOp;
use candle_core::{D, DType, Device, Tensor};
use serde::Deserialize;
use std::cmp::Ordering;
use std::collections::HashSet;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum EosTokenId {
    Single(u32),
    Multi(Vec<u32>),
}

impl EosTokenId {
    pub(crate) fn extend_into(&self, dst: &mut Vec<u32>) {
        match self {
            Self::Single(id) => dst.push(*id),
            Self::Multi(ids) => dst.extend(ids.iter().copied()),
        }
    }

    pub(crate) fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Multi(ids) => ids,
        }
    }
}

/// Optional Hugging Face `generation_config.json` fields shared across VLM decoders.
#[derive(Debug, Deserialize)]
pub(crate) struct GenerationConfig {
    #[serde(default)]
    pub(crate) do_sample: Option<bool>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<u32>,
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) no_repeat_ngram_size: Option<usize>,
    #[serde(default)]
    pub(crate) eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub(crate) pad_token_id: Option<u32>,
}

/// Parameters controlling autoregressive next-token selection.
pub(crate) struct SamplingParams {
    pub(crate) repetition_penalty: f32,
    pub(crate) no_repeat_ngram_size: usize,
    pub(crate) do_sample: bool,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    #[cfg(feature = "cuda")]
    pub(crate) gpu_greedy_sampling: bool,
}

impl SamplingParams {
    pub(crate) fn is_greedy(&self) -> bool {
        !self.do_sample || self.top_k == 1
    }
}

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

fn has_repetition_penalty(penalty: f32) -> bool {
    penalty.is_finite() && penalty > 0.0 && penalty != 1.0
}

fn validate_repetition_penalty(model: &str, penalty: f32) -> Result<(), Error> {
    if !penalty.is_finite() || penalty <= 0.0 {
        return Err(Error::invalid_input(format!(
            "{model} repetition penalty must be finite and positive"
        )));
    }
    Ok(())
}

pub(crate) fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if !has_repetition_penalty(penalty) {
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
    pub(crate) fn new(vocab_size: usize) -> Self {
        Self {
            present: vec![false; vocab_size],
            unique: Vec::new(),
        }
    }

    pub(crate) fn from_tokens(vocab_size: usize, tokens: &[u32]) -> Self {
        let mut history = Self::new(vocab_size);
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

    pub(crate) fn contains(&self, token: u32) -> bool {
        self.present.get(token as usize).copied().unwrap_or(false)
    }

    pub(crate) fn ids(&self) -> &[u32] {
        &self.unique
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.unique.is_empty()
    }
}

pub(crate) fn apply_unique_repetition_penalty(logits: &mut [f32], unique: &[u32], penalty: f32) {
    if !has_repetition_penalty(penalty) {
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

/// Adjust unique flat offsets in privately owned F32 logits on Metal.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) fn penalize_metal_offsets(
    scores: &Tensor,
    offsets: &[u32],
    penalty: f32,
) -> candle_core::Result<()> {
    if !offsets.is_empty() {
        let ids = Tensor::new(offsets, scores.device())?;
        let values = scores.index_select(&ids, 0)?;
        let factor = Tensor::new(penalty, scores.device())?;
        let adjusted = values.lt(0.)?.where_cond(
            &values.broadcast_mul(&factor)?,
            &values.broadcast_div(&factor)?,
        )?;
        scores.scatter_set(&ids, &adjusted, 0)?;
    }
    Ok(())
}

pub(super) fn private_penalty_logits(logits: &Tensor) -> candle_core::Result<Tensor> {
    match logits.dtype() {
        // Candle's MetalStorage::try_clone shares its underlying MTLBuffer.
        DType::F32 if logits.device().is_metal() => logits.force_contiguous(),
        DType::F32 => logits.copy()?.contiguous(),
        _ => logits.to_dtype(DType::F32)?.contiguous(),
    }
}

/// Apply presence-based repetition penalty to a 1D logits tensor and return a
/// fresh penalized F32 tensor (or a cheap clone when `penalty == 1.0`).
pub(crate) fn penalize_logits_tensor(
    model: &str,
    logits: &Tensor,
    history: &[u32],
    penalty: f32,
) -> Result<Tensor, Error> {
    validate_repetition_penalty(model, penalty)?;
    if penalty == 1.0 {
        return Ok(logits.clone());
    }
    let mut unique = history.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let adjusted = private_penalty_logits(logits)
        .map_err(|e| candle_to_ocr_inference(model, "copy penalty logits", e))?;
    #[cfg(feature = "cuda")]
    if adjusted.device().is_cuda() {
        use crate::runtime::cuda::dynamic_kv::RepetitionPenaltyF32;
        let size = adjusted.elem_count();
        let adjusted = adjusted
            .reshape((1, size))
            .map_err(|e| candle_to_ocr_inference(model, "reshape penalty logits", e))?;
        if !unique.is_empty() {
            let count = unique.len();
            let ids = Tensor::from_vec(unique, (1, count), logits.device())
                .map_err(|e| candle_to_ocr_inference(model, "penalty history IDs", e))?;
            adjusted
                .inplace_op2(&ids, &RepetitionPenaltyF32 { penalty })
                .map_err(|e| candle_to_ocr_inference(model, "GPU repetition penalty", e))?;
        }
        return adjusted
            .flatten_all()
            .map_err(|e| candle_to_ocr_inference(model, "flatten penalty logits", e));
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if adjusted.device().is_metal() {
        unique.retain(|&id| (id as usize) < adjusted.elem_count());
        penalize_metal_offsets(&adjusted, &unique, penalty)?;
        return Ok(adjusted);
    }
    let mut values = adjusted
        .to_vec1::<f32>()
        .map_err(|e| candle_to_ocr_inference(model, "read penalty logits", e))?;
    apply_unique_repetition_penalty(&mut values, &unique, penalty);
    let size = values.len();
    Tensor::from_vec(values, size, logits.device())
        .map_err(|e| candle_to_ocr_inference(model, "penalized logits", e))
}

/// Apply a common unique history to every row plus a small unique per-row
/// suffix and return one greedy token per row.
pub(crate) fn batched_argmax_with_unique_repetition_parts(
    model: &str,
    logits: &Tensor,
    common: &[u32],
    row_extras: &[&[u32]],
    penalty: f32,
) -> Result<Vec<u32>, Error> {
    validate_repetition_penalty(model, penalty)?;
    let vocab_size = logits
        .dim(D::Minus1)
        .map_err(|e| candle_to_ocr_inference(model, "repetition penalty vocab", e))?;
    if vocab_size == 0 {
        return Err(Error::invalid_input(format!(
            "{model}: empty repetition penalty vocabulary"
        )));
    }
    let rows = logits.elem_count() / vocab_size;
    if row_extras.len() != rows {
        return Err(Error::Config {
            message: format!(
                "{model}: repetition penalty got {} suffix rows for {rows} logits rows",
                row_extras.len()
            ),
        });
    }
    let logits = logits
        .reshape((rows, vocab_size))
        .map_err(|e| candle_to_ocr_inference(model, "reshape penalty logits", e))?;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    if logits.device().is_metal()
        && (penalty == 1.0 || (common.is_empty() && row_extras.iter().all(|r| r.is_empty())))
    {
        return Ok(logits.argmax(D::Minus1)?.to_vec1()?);
    }

    let mut common = common.to_vec();
    common.retain(|&id| (id as usize) < vocab_size);
    common.sort_unstable();
    common.dedup();
    let row_extras: Vec<_> = row_extras
        .iter()
        .map(|extra| {
            let mut extra = extra.to_vec();
            extra.retain(|id| (*id as usize) < vocab_size && common.binary_search(id).is_err());
            extra.sort_unstable();
            extra.dedup();
            extra
        })
        .collect();

    #[cfg(all(feature = "metal", target_os = "macos"))]
    if logits.device().is_metal() {
        let mut offsets = Vec::new();
        for (row, extra) in row_extras.iter().enumerate() {
            for &id in common.iter().chain(extra) {
                offsets.push(u32::try_from(row * vocab_size + id as usize).map_err(|_| {
                    Error::invalid_input("Metal repetition penalty offset exceeds u32")
                })?);
            }
        }
        if offsets.is_empty() {
            return Ok(logits.argmax(D::Minus1)?.to_vec1()?);
        }
        let flat = logits.flatten_all()?;
        let scores = private_penalty_logits(&flat)?;
        penalize_metal_offsets(&scores, &offsets, penalty)?;
        return Ok(scores
            .reshape((rows, vocab_size))?
            .argmax(D::Minus1)?
            .to_vec1()?);
    }

    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        use crate::runtime::cuda::{ArgmaxFirstF32, dynamic_kv::RepetitionPenaltyF32};
        // `to_dtype(F32)` aliases when logits are already F32; copy before
        // applying the in-place penalty kernel so the caller's tensor stays intact.
        let adjusted = if logits.dtype() == DType::F32 {
            logits.copy()
        } else {
            logits.to_dtype(DType::F32)
        }
        .and_then(|t| t.contiguous())
        .map_err(|e| candle_to_ocr_inference(model, "cast repetition logits", e))?;
        if !common.is_empty() {
            let common_len = common.len();
            let token_ids = Tensor::from_vec(common, (1, common_len), logits.device())
                .map_err(|e| candle_to_ocr_inference(model, "upload common repetition ids", e))?;
            adjusted
                .inplace_op2(&token_ids, &RepetitionPenaltyF32 { penalty })
                .map_err(|e| candle_to_ocr_inference(model, "GPU common repetition penalty", e))?;
        }

        let token_stride = row_extras
            .iter()
            .map(|extra| extra.len())
            .max()
            .unwrap_or(0);
        if token_stride > 0 {
            let mut token_ids = vec![u32::MAX; rows * token_stride];
            for (row, extra) in row_extras.iter().enumerate() {
                let start = row * token_stride;
                token_ids[start..start + extra.len()].copy_from_slice(extra);
            }
            let token_ids = Tensor::from_vec(token_ids, (rows, token_stride), logits.device())
                .map_err(|e| candle_to_ocr_inference(model, "upload row repetition ids", e))?;
            adjusted
                .inplace_op2(&token_ids, &RepetitionPenaltyF32 { penalty })
                .map_err(|e| candle_to_ocr_inference(model, "GPU row repetition penalty", e))?;
        }
        return adjusted
            .apply_op1_no_bwd(&ArgmaxFirstF32)
            .and_then(|tokens| tokens.to_vec1::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "GPU penalized argmax", e));
    }

    let host_rows = logits
        .to_dtype(DType::F32)
        .and_then(|t| t.to_device(&Device::Cpu))
        .and_then(|t| t.to_vec2::<f32>())
        .map_err(|e| candle_to_ocr_inference(model, "rep penalty to_vec2", e))?;
    let mut tokens = Vec::with_capacity(rows);
    for (mut row_logits, extra) in host_rows.into_iter().zip(row_extras.iter()) {
        apply_unique_repetition_penalty(&mut row_logits, &common, penalty);
        apply_unique_repetition_penalty(&mut row_logits, extra, penalty);
        tokens.push(argmax_token(&row_logits));
    }
    Ok(tokens)
}

/// Apply presence-based repetition penalty to a single logits row using a
/// deduplicated token history and return its greedy argmax token.
pub(crate) fn argmax_with_unique_repetition_penalty(
    model: &str,
    logits: &Tensor,
    seen: &[u32],
    penalty: f32,
) -> Result<u32, Error> {
    batched_argmax_with_unique_repetition_parts(model, logits, seen, &[&[]], penalty)
        .map(|tokens| tokens[0])
}

/// Host-proposal fallback for speculative verification with presence-based
/// repetition penalty: row `r` sees the common history plus unique proposals `[0..r)`.
pub(crate) fn dflash_argmax_with_host_proposals(
    model: &str,
    logits: &Tensor,
    repetition_history: &RepetitionHistory,
    proposals: &[u32],
    penalty: f32,
) -> Result<Vec<u32>, Error> {
    let mut row_extras = Vec::with_capacity(proposals.len() + 1);
    let mut proposal_prefix = Vec::with_capacity(proposals.len());
    for prefix_len in 0..=proposals.len() {
        row_extras.push(proposal_prefix.clone());
        if let Some(&proposal) = proposals.get(prefix_len)
            && !repetition_history.contains(proposal)
            && !proposal_prefix.contains(&proposal)
        {
            proposal_prefix.push(proposal);
        }
    }
    let extra_refs: Vec<&[u32]> = row_extras.iter().map(Vec::as_slice).collect();
    batched_argmax_with_unique_repetition_parts(
        model,
        logits,
        repetition_history.ids(),
        &extra_refs,
        penalty,
    )
}

/// Device-resident U8 bitmap for fused BF16 repetition-penalty argmax on CUDA.
///
/// Supports both single-request decoding (`rows = 1`, including speculative
/// verification against draft proposals) and multi-slot batched decoding.
#[cfg(feature = "cuda")]
pub(crate) struct DeviceRepetitionHistory {
    seen: Tensor,
    penalty: f32,
    candle_ties: bool,
}

#[cfg(feature = "cuda")]
impl DeviceRepetitionHistory {
    pub(crate) fn new(
        model: &str,
        vocab_size: usize,
        device: &Device,
        penalty: f32,
        candle_ties: bool,
    ) -> Result<Self, Error> {
        Self::new_batched(model, 1, vocab_size, device, penalty, candle_ties)
    }

    pub(crate) fn new_batched(
        model: &str,
        rows: usize,
        vocab_size: usize,
        device: &Device,
        penalty: f32,
        candle_ties: bool,
    ) -> Result<Self, Error> {
        validate_repetition_penalty(model, penalty)?;
        let seen = Tensor::zeros((rows, vocab_size), DType::U8, device)
            .map_err(|e| candle_to_ocr_inference(model, "allocate repetition history", e))?;
        Ok(Self {
            seen,
            penalty,
            candle_ties,
        })
    }

    /// Construct and seed a single-row bitmap when CUDA BF16 fused argmax applies.
    pub(crate) fn for_bf16_cuda(
        model: &str,
        logits: &Tensor,
        prompt: &[u32],
        penalty: f32,
        candle_ties: bool,
    ) -> Result<Option<Self>, Error> {
        if penalty == 1.0 || !logits.device().is_cuda() || logits.dtype() != DType::BF16 {
            return Ok(None);
        }
        let history = Self::new(
            model,
            logits.elem_count(),
            logits.device(),
            penalty,
            candle_ties,
        )?;
        history.mark_slice(model, prompt)?;
        Ok(Some(history))
    }

    pub(crate) fn mark_slice(&self, model: &str, token_ids: &[u32]) -> Result<(), Error> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let ids = Tensor::new(token_ids, self.seen.device())
            .map_err(|e| candle_to_ocr_inference(model, "upload repetition history ids", e))?;
        self.mark_tensor(model, &ids)
    }

    pub(crate) fn mark_tensor(&self, model: &str, token_ids: &Tensor) -> Result<(), Error> {
        use crate::runtime::cuda::dynamic_kv::MarkRepetitionHistoryU8;
        self.seen
            .inplace_op2(token_ids, &MarkRepetitionHistoryU8)
            .map_err(|e| candle_to_ocr_inference(model, "mark repetition history", e))
    }

    pub(crate) fn reset_row(
        &self,
        model: &str,
        row: usize,
        zero_row: &Tensor,
        token_ids: &[u32],
    ) -> Result<(), Error> {
        let row_view = self
            .seen
            .narrow(0, row, 1)
            .map_err(|e| candle_to_ocr_inference(model, "slice repetition history row", e))?;
        row_view
            .slice_set(zero_row, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model, "clear repetition history row", e))?;
        self.mark_row_slice(model, row, token_ids)
    }

    pub(crate) fn mark_row_slice(
        &self,
        model: &str,
        row: usize,
        token_ids: &[u32],
    ) -> Result<(), Error> {
        use crate::runtime::cuda::dynamic_kv::MarkRepetitionHistoryU8;
        if token_ids.is_empty() {
            return Ok(());
        }
        let row_view = self
            .seen
            .narrow(0, row, 1)
            .map_err(|e| candle_to_ocr_inference(model, "slice repetition history row", e))?;
        let ids = Tensor::new(token_ids, self.seen.device())
            .map_err(|e| candle_to_ocr_inference(model, "upload repetition history ids", e))?;
        row_view
            .inplace_op2(&ids, &MarkRepetitionHistoryU8)
            .map_err(|e| candle_to_ocr_inference(model, "mark repetition history row", e))
    }

    pub(crate) fn select(&self, model: &str, logits: &Tensor) -> Result<u32, Error> {
        self.select_row(model, 0, logits)
    }

    pub(crate) fn select_row(
        &self,
        model: &str,
        row: usize,
        logits: &Tensor,
    ) -> Result<u32, Error> {
        use crate::runtime::cuda::dynamic_kv::RepetitionArgmaxBf16;
        let vocab_size = logits
            .dim(D::Minus1)
            .map_err(|e| candle_to_ocr_inference(model, "device penalty vocab", e))?;
        let row_seen = self
            .seen
            .narrow(0, row, 1)
            .map_err(|e| candle_to_ocr_inference(model, "slice repetition history row", e))?;
        logits
            .reshape((1, vocab_size))
            .and_then(|l| l.contiguous())
            .and_then(|l| {
                l.apply_op2_no_bwd(
                    &row_seen,
                    &RepetitionArgmaxBf16 {
                        penalty: self.penalty,
                        candle_ties: self.candle_ties,
                    },
                )
            })
            .and_then(|tokens| tokens.i(0))
            .and_then(|token| token.to_scalar::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "device penalized argmax", e))
    }

    pub(crate) fn select_rows(&self, model: &str, logits: &Tensor) -> Result<Vec<u32>, Error> {
        use crate::runtime::cuda::dynamic_kv::RepetitionArgmaxBf16;
        logits
            .contiguous()
            .and_then(|l| {
                l.apply_op2_no_bwd(
                    &self.seen,
                    &RepetitionArgmaxBf16 {
                        penalty: self.penalty,
                        candle_ties: self.candle_ties,
                    },
                )
            })
            .and_then(|tokens| tokens.to_vec1::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "batched device penalized argmax", e))
    }

    pub(crate) fn verify_proposals(
        &self,
        model: &str,
        logits: &Tensor,
        proposals: &Tensor,
    ) -> Result<Tensor, Error> {
        use crate::runtime::cuda::dynamic_kv::DFlashRepetitionArgmaxBf16;
        let vocab_size = logits
            .dim(D::Minus1)
            .map_err(|e| candle_to_ocr_inference(model, "penalty vocab", e))?;
        let rows = logits.elem_count() / vocab_size;
        let proposal_count = proposals
            .dims1()
            .map_err(|e| candle_to_ocr_inference(model, "proposal count", e))?;
        if rows != proposal_count + 1 {
            return Err(Error::Config {
                message: format!(
                    "{model}: {rows} target rows do not match {proposal_count} proposals"
                ),
            });
        }
        let history = self
            .seen
            .squeeze(0)
            .map_err(|e| candle_to_ocr_inference(model, "squeeze repetition history", e))?;
        logits
            .reshape((rows, vocab_size))
            .and_then(|l| {
                l.apply_op3_no_bwd(
                    &history,
                    proposals,
                    &DFlashRepetitionArgmaxBf16 {
                        penalty: self.penalty,
                        candle_ties: self.candle_ties,
                    },
                )
            })
            .map_err(|e| candle_to_ocr_inference(model, "penalized proposal verification", e))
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

/// Some decoders need the vocabulary scores for tracing or logit processors.
pub(crate) enum HeadOutput {
    Logits(Tensor),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Greedy(Tensor),
}

impl HeadOutput {
    pub(crate) fn project(
        head: &super::layers::LinearLayer,
        hidden: &Tensor,
        plain_greedy: bool,
    ) -> candle_core::Result<Self> {
        use candle_nn::Module;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if plain_greedy && let Some(ids) = head.try_metal_greedy_argmax(hidden, 1.)? {
            return Ok(Self::Greedy(ids));
        }
        let _ = plain_greedy;
        Ok(Self::Logits(head.forward(hidden)?))
    }
}

/// Select a single token, optionally retaining the unprocessed top three logits.
pub(crate) fn greedy_from_logits(
    logits: &Tensor,
    trace: Option<&mut Vec<[(u32, f32); 3]>>,
    model: &str,
) -> Result<u32, Error> {
    if let Some(trace) = trace {
        trace.push(super::trace::top3(logits)?);
    }
    select_greedy_token(logits, model)
}

pub(crate) fn greedy_from_hidden(
    head: &super::layers::LinearLayer,
    hidden: &Tensor,
    trace: Option<&mut Vec<[(u32, f32); 3]>>,
    model: &str,
) -> Result<u32, Error> {
    use candle_nn::Module;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if trace.is_none()
        && let Some(ids) = head.try_metal_greedy_argmax(hidden, 1.)?
    {
        return Ok(ids.reshape(())?.to_scalar()?);
    }
    greedy_from_logits(&head.forward(hidden)?.flatten_all()?, trace, model)
}

/// Lowest-index greedy token selection on a 1D/flat logit row, running on CUDA when available.
pub(crate) fn select_greedy_token(logits: &Tensor, model: &str) -> Result<u32, Error> {
    select_greedy_token_masked(logits, &[], model)
}

/// Lowest-index greedy token selection with an optional list of banned token IDs.
pub(crate) fn select_greedy_token_masked(
    logits: &Tensor,
    banned: &[u32],
    model: &str,
) -> Result<u32, Error> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() && matches!(logits.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        use crate::runtime::cuda::{ArgmaxFirstBf16, ArgmaxFirstF32, MaskTokenIds};
        let row = logits
            .reshape((1, logits.elem_count()))
            .and_then(|l| l.contiguous())
            .map_err(|e| candle_to_ocr_inference(model, "reshape GPU logits", e))?;
        let row = if row.dtype() == DType::F16 {
            row.to_dtype(DType::F32)
                .map_err(|e| candle_to_ocr_inference(model, "upcast f16 logits", e))?
        } else {
            row
        };
        let row = if !banned.is_empty() {
            let row = row
                .copy()
                .map_err(|e| candle_to_ocr_inference(model, "copy GPU logits before mask", e))?;
            let ids = Tensor::new(banned, logits.device())
                .map_err(|e| candle_to_ocr_inference(model, "upload banned token ids", e))?;
            row.inplace_op2(&ids, &MaskTokenIds)
                .map_err(|e| candle_to_ocr_inference(model, "apply GPU token ban mask", e))?;
            row
        } else {
            row
        };
        let tokens = match row.dtype() {
            DType::BF16 => row.apply_op1_no_bwd(&ArgmaxFirstBf16),
            DType::F32 => row.apply_op1_no_bwd(&ArgmaxFirstF32),
            _ => unreachable!("dtype checked above"),
        }
        .map_err(|e| candle_to_ocr_inference(model, "stable GPU argmax", e))?;
        return tokens
            .i(0)
            .and_then(|token| token.to_scalar::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "copy selected token", e));
    }

    if logits.device().is_metal()
        && banned.is_empty()
        && matches!(logits.dtype(), DType::F16 | DType::BF16 | DType::F32)
    {
        let flat = logits
            .flatten_all()
            .map_err(|e| candle_to_ocr_inference(model, "flatten greedy logits", e))?;
        let not_nan = flat
            .eq(&flat)
            .map_err(|e| candle_to_ocr_inference(model, "Metal NaN mask", e))?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, flat.device())
            .and_then(|value| value.to_dtype(flat.dtype()))
            .and_then(|value| value.broadcast_as(flat.dims()))
            .map_err(|e| candle_to_ocr_inference(model, "Metal NaN replacement", e))?;
        return not_nan
            .where_cond(&flat, &neg_inf)
            .and_then(|values| values.argmax(D::Minus1))
            .and_then(|token| token.to_scalar::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "Metal greedy argmax", e));
    }

    let mut scores = logits
        .flatten_all()
        .and_then(|x| x.to_dtype(DType::F32))
        .and_then(|x| x.to_device(&Device::Cpu))
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| candle_to_ocr_inference(model, "read greedy scores", e))?;
    for &token in banned {
        if let Some(slot) = scores.get_mut(token as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    Ok(argmax_token(&scores))
}

/// Stable device-resident row winners. Callers can feed them straight into embeddings.
pub(crate) fn device_greedy_rows(rows: &Tensor, model: &str) -> Result<Option<Tensor>, Error> {
    #[cfg(feature = "cuda")]
    if rows.device().is_cuda() && matches!(rows.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        use crate::runtime::cuda::{ArgmaxFirstBf16, ArgmaxFirstF32};
        let rows = rows
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(model, "contiguous greedy rows", e))?;
        let tokens = if rows.dtype() == DType::BF16 {
            rows.apply_op1_no_bwd(&ArgmaxFirstBf16)
        } else {
            let rows = if rows.dtype() == DType::F32 {
                rows
            } else {
                rows.to_dtype(DType::F32)
                    .map_err(|e| candle_to_ocr_inference(model, "upcast greedy rows", e))?
            };
            rows.apply_op1_no_bwd(&ArgmaxFirstF32)
        }
        .map_err(|e| candle_to_ocr_inference(model, "GPU row argmax", e))?;
        return Ok(Some(tokens));
    }
    if rows.device().is_metal() && matches!(rows.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        let neg_inf = Tensor::new(f32::NEG_INFINITY, rows.device())?.to_dtype(rows.dtype())?;
        let scores = rows
            .eq(rows)?
            .where_cond(rows, &neg_inf.broadcast_as(rows.shape())?)?;
        return Ok(Some(scores.argmax(D::Minus1)?));
    }
    let _ = model;
    Ok(None)
}

/// Lowest-index greedy token for every row of `(..., vocab)` logits.
pub(crate) fn select_greedy_rows(logits: &Tensor, model: &str) -> Result<Vec<u32>, Error> {
    let vocab = logits
        .dim(D::Minus1)
        .map_err(|e| candle_to_ocr_inference(model, "greedy logits shape", e))?;
    let rows = logits
        .reshape(((), vocab))
        .map_err(|e| candle_to_ocr_inference(model, "reshape greedy rows", e))?;
    if let Some(ids) = device_greedy_rows(&rows, model)? {
        return Ok(ids.to_vec1()?);
    }
    let host_rows = rows
        .to_dtype(DType::F32)
        .and_then(|l| l.to_device(&Device::Cpu))
        .and_then(|l| l.to_vec2::<f32>())
        .map_err(|e| candle_to_ocr_inference(model, "host greedy rows", e))?;
    Ok(host_rows.iter().map(|row| argmax_token(row)).collect())
}

#[cfg(feature = "cuda")]
pub(crate) fn mask_repeated_ngrams(
    model: &str,
    logits: &Tensor,
    history: &[u32],
    no_repeat_ngram_size: usize,
) -> Result<(), Error> {
    let banned = no_repeat_ngram_banned_tokens(history, no_repeat_ngram_size);
    if !banned.is_empty() {
        let ids = Tensor::new(banned, logits.device())
            .map_err(|e| candle_to_ocr_inference(model, "upload banned token ids", e))?;
        logits
            .inplace_op2(&ids, &crate::runtime::cuda::MaskTokenIds)
            .map_err(|e| candle_to_ocr_inference(model, "apply GPU no-repeat-ngram mask", e))?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn select_greedy_token_cuda(
    model: &str,
    logits: &Tensor,
    history: &[u32],
    no_repeat_ngram_size: usize,
) -> Result<u32, Error> {
    let banned = no_repeat_ngram_banned_tokens(history, no_repeat_ngram_size);
    select_greedy_token_masked(logits, &banned, model)
}

/// Full next-token selection supporting GPU greedy fast paths (with optional
/// repetition penalty or no-repeat-ngram masking), Metal greedy argmax, and
/// host-side temperature / top-k / top-p sampling.
pub(crate) fn select_next_token(
    model: &str,
    logits: &Tensor,
    history: &[u32],
    unique_history: Option<&[u32]>,
    params: &SamplingParams,
) -> Result<u32, Error> {
    #[cfg(feature = "cuda")]
    if params.gpu_greedy_sampling
        && logits.device().is_cuda()
        && params.is_greedy()
        && has_repetition_penalty(params.repetition_penalty)
        && params.no_repeat_ngram_size == 0
        && matches!(logits.dtype(), DType::BF16 | DType::F32)
        && let Some(unique) = unique_history
    {
        return select_penalized_greedy_token_cuda(
            model,
            logits,
            unique,
            params.repetition_penalty,
        );
    }

    #[cfg(feature = "cuda")]
    if params.gpu_greedy_sampling
        && logits.device().is_cuda()
        && params.is_greedy()
        && !has_repetition_penalty(params.repetition_penalty)
        && matches!(logits.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return select_greedy_token_cuda(model, logits, history, params.no_repeat_ngram_size);
    }

    if logits.device().is_metal()
        && params.is_greedy()
        && !has_repetition_penalty(params.repetition_penalty)
        && matches!(logits.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && no_repeat_ngram_banned_tokens(history, params.no_repeat_ngram_size).is_empty()
    {
        let not_nan = logits
            .eq(logits)
            .map_err(|e| candle_to_ocr_inference(model, "Metal NaN mask", e))?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, logits.device())
            .and_then(|value| value.to_dtype(logits.dtype()))
            .and_then(|value| value.broadcast_as(logits.dims()))
            .map_err(|e| candle_to_ocr_inference(model, "Metal NaN replacement", e))?;
        return not_nan
            .where_cond(logits, &neg_inf)
            .and_then(|logits| logits.argmax(D::Minus1))
            .and_then(|token| token.to_scalar::<u32>())
            .map_err(|e| candle_to_ocr_inference(model, "Metal greedy argmax", e));
    }

    let mut logits_vec = logits
        .to_dtype(DType::F32)
        .and_then(|l| l.to_device(&Device::Cpu))
        .and_then(|l| l.to_vec1::<f32>())
        .map_err(|e| candle_to_ocr_inference(model, "read logits to cpu", e))?;

    if params.is_greedy() {
        if let Some(unique) = unique_history {
            apply_unique_repetition_penalty(&mut logits_vec, unique, params.repetition_penalty);
        } else {
            apply_repetition_penalty(&mut logits_vec, history, params.repetition_penalty);
        }
        apply_no_repeat_ngram(&mut logits_vec, history, params.no_repeat_ngram_size);
        return Ok(argmax_token(&logits_vec));
    }

    apply_sampling_processors(&mut logits_vec, history, params);
    let probs = softmax(&logits_vec);
    Ok(sample_from_probs(&probs)
        .map(|idx| idx as u32)
        .unwrap_or_else(|| argmax_token(&logits_vec)))
}

pub(crate) fn apply_sampling_processors(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
) {
    apply_repetition_penalty(logits, history, params.repetition_penalty);
    apply_no_repeat_ngram(logits, history, params.no_repeat_ngram_size);

    if params.is_greedy() {
        return;
    }

    let temp = if params.temperature <= 0.0 {
        1.0
    } else {
        params.temperature
    };
    if (temp - 1.0).abs() > f32::EPSILON {
        for val in logits.iter_mut() {
            *val /= temp;
        }
    }

    apply_top_k(logits, params.top_k);
    apply_top_p(logits, params.top_p);
}

/// Descending total order over logits that places `NaN` values last so finite
/// scores always rank ahead of `NaN` and sort comparators satisfy strict weak
/// ordering.
fn cmp_logit_desc(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

pub(crate) fn apply_top_k(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.select_nth_unstable_by(top_k, |&a, &b| cmp_logit_desc(logits[a], logits[b]));
    for &idx in order.iter().skip(top_k) {
        logits[idx] = f32::NEG_INFINITY;
    }
}

pub(crate) fn apply_top_p(logits: &mut [f32], top_p: f32) {
    if logits.is_empty() || !(0.0..1.0).contains(&top_p) {
        return;
    }
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_by(|&a, &b| cmp_logit_desc(logits[a], logits[b]));

    let max = logits[indices[0]];
    if !max.is_finite() {
        return;
    }
    let mut exp_vals = Vec::with_capacity(indices.len());
    let mut exp_sum = 0.0f32;
    for &idx in &indices {
        let val = logits[idx];
        let exp = if val.is_finite() {
            (val - max).exp()
        } else {
            0.0
        };
        exp_vals.push(exp);
        exp_sum += exp;
    }
    if exp_sum == 0.0 {
        return;
    }

    let mut cumulative = 0.0f32;
    for (rank, _) in indices.iter().enumerate() {
        cumulative += exp_vals[rank] / exp_sum;
        if cumulative >= top_p {
            // Keep the boundary token that reaches `top_p` (nucleus sampling).
            for &drop in indices.iter().skip(rank + 1) {
                logits[drop] = f32::NEG_INFINITY;
            }
            break;
        }
    }
}

pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut max = f32::NEG_INFINITY;
    for &val in logits {
        if val.is_finite() && val > max {
            max = val;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &val in logits {
        let exp = if val.is_finite() {
            (val - max).exp()
        } else {
            0.0
        };
        exps.push(exp);
        sum += exp;
    }
    if sum == 0.0 {
        return vec![0.0; logits.len()];
    }
    exps.into_iter().map(|v| v / sum).collect()
}

pub(crate) fn apply_no_repeat_ngram(logits: &mut [f32], history: &[u32], ngram_size: usize) {
    for token in no_repeat_ngram_banned_tokens(history, ngram_size) {
        if let Some(slot) = logits.get_mut(token as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
}

pub(crate) fn no_repeat_ngram_banned_tokens(history: &[u32], ngram_size: usize) -> Vec<u32> {
    if ngram_size <= 1 || history.len() < ngram_size {
        return Vec::new();
    }
    let prefix_len = ngram_size - 1;
    let prefix = &history[history.len() - prefix_len..];
    let mut banned = HashSet::new();
    for i in 0..=history.len() - ngram_size {
        if history[i..i + prefix_len] == *prefix {
            banned.insert(history[i + prefix_len]);
        }
    }
    let mut banned: Vec<u32> = banned.into_iter().collect();
    banned.sort_unstable();
    banned
}

/// Top-3 `(token_id, logit)` pairs of a score row, ties broken toward the lower id.
pub(crate) fn top3(scores: &[f32]) -> [(u32, f32); 3] {
    let mut best = [(0u32, f32::NEG_INFINITY); 3];
    for (id, &value) in scores.iter().enumerate() {
        if let Some(rank) = best.iter().position(|&(_, v)| value > v) {
            for index in (rank + 1..3).rev() {
                best[index] = best[index - 1];
            }
            best[rank] = (id as u32, value);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn sparse_metal_repetition_matches_cpu_for_every_proposal_prefix() -> Result<(), Error> {
        let device = Device::new_metal(0)?;
        let common = [0, 0, 4, 42];
        let proposals = [1, 1, 0, u32::MAX];
        let extras: [&[u32]; 5] = [&[], &[1], &[1, 1], &[1, 1, 0], &[1, 0, u32::MAX]];
        let history = RepetitionHistory::from_tokens(6, &common);
        let scores = [
            [8., 7., -3., -4., 6., -9.],
            [-2., -2.1, -2.25, -5., -6., -3.],
            [6., 8., 7., -9., -6., -2.],
            [6., 6., 7., -9., -6., -2.],
            [-3., -2., -2.3, -5., -6., -3.],
        ];
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let cpu = Tensor::new(&scores, &Device::Cpu)?.to_dtype(dtype)?;
            let logits = cpu.to_device(&device)?;
            for penalty in [0.75, 1., 1.1, 1.25] {
                let mut expected = Vec::new();
                for (i, extra) in extras.iter().enumerate() {
                    let mut ids = common.to_vec();
                    ids.extend_from_slice(extra);
                    let mut row = cpu.get(i)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                    apply_repetition_penalty(&mut row, &ids, penalty);
                    expected.push(argmax_token(&row));
                    let adjusted = penalize_logits_tensor("test", &logits.get(i)?, &ids, penalty)?;
                    let actual = adjusted.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                    assert!(
                        actual.iter().zip(&row).all(|(a, b)| (a - b).abs() <= 1e-6),
                        "{dtype:?} row={i} penalty={penalty} actual={actual:?} expected={row:?}"
                    );
                }
                for tensor in [&cpu, &logits] {
                    assert_eq!(
                        batched_argmax_with_unique_repetition_parts(
                            "test", tensor, &common, &extras, penalty
                        )?,
                        expected
                    );
                    assert_eq!(
                        dflash_argmax_with_host_proposals(
                            "test", tensor, &history, &proposals, penalty
                        )?,
                        expected
                    );
                }
                assert_eq!(
                    batched_argmax_with_unique_repetition_parts(
                        "test",
                        &logits,
                        &[],
                        &[&[][..]; 5],
                        penalty
                    )?,
                    cpu.argmax(D::Minus1)?.to_vec1::<u32>()?
                );
                assert_eq!(
                    logits.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                    cpu.to_dtype(DType::F32)?.to_vec2::<f32>()?
                );
            }
            assert!(
                batched_argmax_with_unique_repetition_parts(
                    "test",
                    &logits,
                    &[],
                    &[&[][..]; 5],
                    f32::NAN
                )
                .is_err()
            );
        }
        Ok(())
    }

    fn assert_greedy_matches_processors(device: &Device) -> Result<(), Error> {
        let mut tied = vec![0.0; 1030];
        tied[1] = 10.0;
        tied[1024] = 10.0;
        let cases = [
            vec![10.0f32, 9.0, 8.0, -1.0],
            vec![-1.0, -1.05, -1.1, -1.3],
            vec![1.0, 0.953125, 0.94921875, 0.9],
            vec![f32::NAN, -0.0, 0.0, f32::NEG_INFINITY],
            vec![f32::NAN, f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY],
            vec![f32::NAN; 4],
            vec![f32::INFINITY, f32::INFINITY, -1.0, f32::NEG_INFINITY],
            tied,
        ];
        for values in cases {
            for dtype in [DType::F32, DType::BF16] {
                let cpu = Tensor::new(values.as_slice(), &Device::Cpu)?.to_dtype(dtype)?;
                let original = cpu.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                let logits = cpu.to_device(device)?;
                for repetition_penalty in [1.05, 0.75] {
                    for no_repeat_ngram_size in [0, 2] {
                        let params = SamplingParams {
                            repetition_penalty,
                            no_repeat_ngram_size,
                            do_sample: true,
                            temperature: 0.7,
                            top_p: 0.8,
                            top_k: 1,
                            #[cfg(feature = "cuda")]
                            gpu_greedy_sampling: true,
                        };
                        let mut ordered = vec![0, 0, 2, 2, 99];
                        let mut history = RepetitionHistory::from_tokens(values.len(), &ordered);
                        for token in [1, 1, 3, 0] {
                            let mut expected = original.clone();
                            apply_sampling_processors(&mut expected, &ordered, &params);
                            assert_eq!(
                                select_next_token(
                                    "test",
                                    &logits,
                                    &ordered,
                                    Some(&history.unique),
                                    &params
                                )?,
                                argmax_token(&expected),
                                "dtype={dtype:?}, penalty={repetition_penalty}, ngram={no_repeat_ngram_size}, history={ordered:?}"
                            );
                            let unchanged = logits
                                .to_device(&Device::Cpu)?
                                .to_dtype(DType::F32)?
                                .to_vec1::<f32>()?;
                            assert_eq!(
                                unchanged.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                original.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                            ordered.push(token);
                            history.insert(token);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn incremental_greedy_history_matches_existing_processors() -> Result<(), Error> {
        assert_greedy_matches_processors(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_greedy_matches_existing_processors() -> Result<(), Error> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        assert_greedy_matches_processors(&device)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn batched_device_repetition_history_resets_and_matches_rowwise() -> Result<(), Error> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let vocab = 1030;
        let mut scores = vec![-2.0f32; 2 * vocab];
        // Row 0: token 1 leads at 10.0, token 2 follows at 9.75; penalizing 1 drops it below 2.
        scores[1] = 10.0;
        scores[2] = 9.75;
        scores[1024] = 9.75; // tied with 2; candle_ties=false must pick lowest id 2.
        // Row 1: token 3 leads at 8.0, token 4 follows at 7.75; penalizing 3 (8.0/1.05 ≈ 7.62) drops it below 4.
        scores[vocab + 3] = 8.0;
        scores[vocab + 4] = 7.75;

        let logits = Tensor::from_vec(scores, (2, vocab), &device)?.to_dtype(DType::BF16)?;
        let history = DeviceRepetitionHistory::new_batched("test", 2, vocab, &device, 1.05, false)?;
        let zero_row = Tensor::zeros((1, vocab), DType::U8, &device)?;

        history.reset_row("test", 0, &zero_row, &[1, 1, 5])?;
        history.reset_row("test", 1, &zero_row, &[4])?;
        assert_eq!(history.select_row("test", 0, &logits.i(0)?)?, 2);
        assert_eq!(history.select_row("test", 1, &logits.i(1)?)?, 3);
        assert_eq!(history.select_rows("test", &logits)?, vec![2, 3]);

        // Mark token 2 in row 0 (now 1 and 2 are both penalized, 1024 wins) and
        // reset row 1 to penalize token 3 (clearing token 4 so 4 wins).
        history.mark_row_slice("test", 0, &[2])?;
        history.reset_row("test", 1, &zero_row, &[3])?;
        assert_eq!(history.select_rows("test", &logits)?, vec![1024, 4]);
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_greedy_matches_cpu_and_preserves_first_tie() -> candle_core::Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let mut values = vec![0.0f32; 151_936];
        values[0] = f32::NAN;
        values[1] = 10.0;
        values[1024] = 10.0;
        let metal_logits = Tensor::from_vec(values, 151_936, &device)?.to_dtype(DType::F16)?;
        let cpu_logits = metal_logits.to_device(&Device::Cpu)?;
        let params = SamplingParams {
            repetition_penalty: 1.0,
            no_repeat_ngram_size: 3,
            do_sample: true,
            temperature: 0.01,
            top_p: 0.001,
            top_k: 1,
            #[cfg(feature = "cuda")]
            gpu_greedy_sampling: false,
        };
        assert_eq!(
            select_next_token("test", &metal_logits, &[], None, &params).unwrap(),
            1
        );
        assert_eq!(
            select_next_token("test", &cpu_logits, &[], None, &params).unwrap(),
            1
        );
        assert_eq!(
            select_next_token("test", &metal_logits, &[4, 5, 1, 8, 4, 5], None, &params).unwrap(),
            1024
        );
        Ok(())
    }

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

    #[test]
    fn top_k_and_top_p_handle_nans_empty_and_boundary_token() {
        apply_top_p(&mut [], 0.9);
        apply_top_k(&mut [], 2);

        // Probabilities [0.55, 0.40, 0.05] with top_p=0.9 must keep both 0.55
        // and the boundary token 0.40 that crosses 0.9, masking only 0.05.
        let mut nucleus = [0.55f32.ln(), 0.40f32.ln(), 0.05f32.ln()];
        apply_top_p(&mut nucleus, 0.9);
        assert!(nucleus[0].is_finite() && nucleus[1].is_finite());
        assert_eq!(nucleus[2], f32::NEG_INFINITY);

        // Multiple NaNs must not violate sort strict weak ordering or displace finite logits.
        let mut with_nans = [f32::NAN, 1.0, f32::NAN, 3.0, 2.0];
        apply_top_k(&mut with_nans, 2);
        assert_eq!(with_nans[3], 3.0);
        assert_eq!(with_nans[4], 2.0);
        assert_eq!(with_nans[0], f32::NEG_INFINITY);
        assert_eq!(with_nans[1], f32::NEG_INFINITY);
        assert_eq!(with_nans[2], f32::NEG_INFINITY);

        let mut p_nans = [f32::NAN, 0.0, f32::NAN, 10.0];
        apply_top_p(&mut p_nans, 0.9);
        assert_eq!(p_nans[3], 10.0);
        assert_eq!(p_nans[0], f32::NEG_INFINITY);
        assert_eq!(p_nans[1], f32::NEG_INFINITY);
        assert_eq!(p_nans[2], f32::NEG_INFINITY);
    }
}
