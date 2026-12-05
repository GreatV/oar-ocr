//! Continuous-batching greedy region scheduler for Qwen2-VL-family VLMs.
//!
//! Sampling history follows each request through slot refills; stale rows
//! outside each slot's live KV end are invisible. Supports both plain greedy
//! decoding with optional no-repeat-ngram masking (MinerU2.5) and BF16 fused
//! repetition-penalty argmax via [`DeviceRepetitionHistory`] (TeleOCR).

use super::vlm::{Qwen2VlVisionEncoder, Qwen2VlVlm};
use crate::error::Error;
use crate::runtime::cuda::ArgmaxFirstBf16;
use crate::runtime::decoder_graph::slots::SlotGraph;
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::sampling::{
    DeviceRepetitionHistory, RepetitionHistory, mask_repeated_ngrams, select_greedy_token_cuda,
    select_next_token,
};
use candle_core::{DType, Tensor};

pub(super) struct RegionPrompt {
    pub(super) embeds: Tensor,
    pub(super) positions: Tensor,
    pub(super) next_position: i64,
    pub(super) history: Vec<u32>,
}

impl<V: Qwen2VlVisionEncoder> Qwen2VlVlm<V> {
    pub(super) fn generate_regions(
        &self,
        graph: &SlotGraph,
        mut prompts: Vec<RegionPrompt>,
        budget: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let slots = graph.slots();
        let rep_history = if self.has_active_repetition_penalty() {
            let history = DeviceRepetitionHistory::new_batched(
                self.model_name,
                slots,
                self.vocab_size,
                &self.device,
                self.repetition_penalty,
                false,
            )?;
            let zero_row =
                Tensor::zeros((1, self.vocab_size), DType::U8, &self.device).map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "allocate repetition zero row", e)
                })?;
            Some((history, zero_row))
        } else {
            None
        };

        let mut results = vec![Vec::new(); prompts.len()];
        let mut requests = 0..prompts.len();
        let mut owners = vec![None; slots];
        let mut next = vec![0u32; slots];
        let mut meta = vec![0u32; 4 * slots];
        loop {
            let mut active = false;
            for (slot, owner) in owners.iter_mut().enumerate() {
                loop {
                    let request = match *owner {
                        Some(i) => i,
                        None => {
                            let Some(i) = requests.next() else {
                                meta[2 * slots + slot] = graph.cache_len as u32;
                                meta[3 * slots + slot] = 0;
                                break;
                            };
                            let p = &prompts[i];
                            let logits =
                                graph.prefill(&self.text, slot, &p.embeds, &p.positions)?;
                            next[slot] = if let Some((history, zero_row)) = &rep_history {
                                history.reset_row(self.model_name, slot, zero_row, &p.history)?;
                                history.select_row(self.model_name, slot, &logits)?
                            } else {
                                select_greedy_token_cuda(
                                    self.model_name,
                                    &logits,
                                    &p.history,
                                    self.no_repeat_ngram_size,
                                )?
                            };
                            *owner = Some(i);
                            i
                        }
                    };
                    let token = next[slot];
                    let p = &mut prompts[request];
                    let generated = &mut results[request];
                    if self.eos_token_ids.contains(&token) {
                        *owner = None;
                        continue;
                    }
                    generated.push(token);
                    p.history.push(token);
                    if let Some((history, _)) = &rep_history {
                        history.mark_row_slice(self.model_name, slot, &[token])?;
                    }
                    if generated.len() == budget {
                        *owner = None;
                        continue;
                    }
                    let start = p.history.len() - 1;
                    if start == graph.cache_len {
                        self.text.resume_slot_eager(graph, slot)?;
                        self.finish_region(p, generated, budget)?;
                        *owner = None;
                        continue;
                    }
                    active = true;
                    meta[slot] = token;
                    meta[slots + slot] = p.next_position as u32;
                    meta[2 * slots + slot] = start as u32;
                    meta[3 * slots + slot] = (start + 1) as u32;
                    p.next_position += 1;
                    break;
                }
            }
            if !active {
                break;
            }
            let logits = graph.decode(&meta)?;
            next = if let Some((history, _)) = &rep_history {
                history.select_rows(self.model_name, &logits)?
            } else {
                for (slot, owner) in owners.iter().enumerate() {
                    if let Some(request) = owner {
                        mask_repeated_ngrams(
                            self.model_name,
                            &logits.narrow(0, slot, 1)?,
                            &prompts[*request].history,
                            self.no_repeat_ngram_size,
                        )?;
                    }
                }
                logits.apply_op1_no_bwd(&ArgmaxFirstBf16)?.to_vec1()?
            };
        }
        Ok(results)
    }

    fn finish_region(
        &self,
        p: &mut RegionPrompt,
        generated: &mut Vec<u32>,
        budget: usize,
    ) -> Result<(), Error> {
        let sampling_params = self.sampling_params();
        let mut rep_history = self
            .has_active_repetition_penalty()
            .then(|| RepetitionHistory::from_tokens(self.vocab_size, &p.history));
        while generated.len() < budget {
            let token = *generated.last().expect("live region");
            let embedded = self.text.embed(&Tensor::new(&[[token]], &self.device)?)?;
            let position = Tensor::full(p.next_position, (3, 1, 1), &self.device)?;
            let logits =
                self.text
                    .forward_decode_logits(&embedded, &position, None, &self.lm_head)?;
            let token = select_next_token(
                self.model_name,
                &logits,
                &p.history,
                rep_history.as_ref().map(RepetitionHistory::ids),
                &sampling_params,
            )?;
            if self.eos_token_ids.contains(&token) {
                break;
            }
            p.history.push(token);
            if let Some(history) = &mut rep_history {
                history.insert(token);
            }
            generated.push(token);
            p.next_position += 1;
        }
        Ok(())
    }
}
