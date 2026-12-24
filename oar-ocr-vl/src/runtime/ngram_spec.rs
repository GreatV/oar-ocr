//! History-only proposals borrowed from the caller's generated IDs. Suffix
//! lookup scans at most WINDOW tokens and never indexes the prompt.

use crate::error::Error;
use crate::runtime::layers::LinearLayer;
use crate::runtime::sampling::HeadOutput;
use candle_core::{D, DType, Device, Tensor};
#[cfg(all(feature = "metal", target_os = "macos"))]
use objc2_metal::{MTLDevice, MTLGPUFamily};
use std::ops::ControlFlow;

const WINDOW: usize = 4096;
const MAX_DRAFT: usize = 4;

pub(crate) fn supported(device: &Device, dtype: DType, quant: crate::Quantization) -> bool {
    if !matches!(dtype, DType::F16 | DType::BF16) {
        return false;
    }
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        const {
            assert!(MAX_DRAFT < super::decoder_graph::QUANTIZED_GRAPH_MAX_BATCH);
        }
        return true;
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        // On M1, even two-row Q4 verification is slower than ordinary AR.
        // Dense and Q8 compact projections amortize their weight reads.
        let family = match quant {
            crate::Quantization::Q4 => MTLGPUFamily::Apple8,
            _ => MTLGPUFamily::Apple7,
        };
        matches!(device, Device::Metal(dev) if dev.metal_device().as_ref().supportsFamily(family))
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (device, quant);
        false
    }
}

/// A repeated five-token suffix signals that short matches are worth verifying.
/// Until then the caller stays in its ordinary single-token decode loop.
pub(crate) fn ready(ids: &[u32]) -> bool {
    let history = &ids[ids.len().saturating_sub(WINDOW)..];
    history.len() > 5
        && history[..history.len() - 1]
            .windows(5)
            .any(|w| w == &history[history.len() - 5..])
}

#[derive(Default)]
pub(crate) struct NgramSpeculator {
    misses: u8,
    cooldown: u8,
}

impl NgramSpeculator {
    fn propose<'a>(&self, ids: &'a [u32], budget: usize) -> &'a [u32] {
        if self.cooldown > 0 || ids.len() < 3 || budget == 0 {
            return &[];
        }
        let history = &ids[ids.len().saturating_sub(WINDOW)..];
        let end = history.len();
        for n in (2..=6.min(end - 1)).rev() {
            let suffix = &history[end - n..];
            if let Some(i) = history[..end - 1].windows(n).rposition(|w| w == suffix) {
                let start = i + n;
                return &history[start..end.min(start + budget.min(MAX_DRAFT))];
            }
        }
        &[]
    }

    fn observe(&mut self, drafted: usize, accepted: usize) {
        if accepted > 0 {
            *self = Self::default();
        } else if drafted == 0 {
            self.cooldown = self.cooldown.saturating_sub(1);
        } else {
            self.misses = (self.misses + 1).min(5);
            if self.misses >= 2 {
                self.cooldown = 4 << (self.misses - 2);
            }
        }
    }
}

/// Verify the pending token plus its proposal. Only target IDs are emitted.
/// The newest emitted token is pending, immediately after the committed KV.
pub(crate) fn resume(
    mut generated: Vec<u32>,
    budget: usize,
    prompt_len: usize,
    mut forward: impl FnMut(&[u32], usize) -> Result<Vec<u32>, Error>,
    mut trim: impl FnMut(usize) -> Result<(), Error>,
    mut emit: impl FnMut(&mut Vec<u32>, u32) -> ControlFlow<bool>,
) -> Result<(Vec<u32>, bool), Error> {
    debug_assert!(!generated.is_empty());
    let mut spec = NgramSpeculator::default();
    while generated.len() < budget {
        let offset = generated.len() - 1;
        let draft = spec.propose(&generated, budget - generated.len() - 1);
        let mut block = [0; 1 + MAX_DRAFT];
        block[0] = generated[offset];
        block[1..1 + draft.len()].copy_from_slice(draft);
        let answers = forward(&block[..1 + draft.len()], offset)?;
        if answers.len() != 1 + draft.len() {
            return Err(Error::config(
                "ngram verification must return one token per row",
            ));
        }
        let accepted = draft
            .iter()
            .zip(&answers)
            .take_while(|(a, b)| a == b)
            .count();
        spec.observe(draft.len(), accepted);
        if accepted < draft.len() {
            trim(prompt_len + offset + 1 + accepted)?;
        }
        for (i, &token) in answers[..=accepted].iter().enumerate() {
            if let ControlFlow::Break(eos) = emit(&mut generated, token) {
                if i < accepted {
                    trim(prompt_len + offset + i + 1)?;
                }
                return Ok((generated, eos));
            }
        }
    }
    Ok((generated, false))
}

pub(crate) fn greedy_rows(head: &LinearLayer, hidden: &Tensor) -> Result<Vec<u32>, Error> {
    let ids = match HeadOutput::project(head, hidden, true)? {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        HeadOutput::Greedy(ids) => ids,
        #[cfg(feature = "cuda")]
        HeadOutput::Logits(logits) if logits.device().is_cuda() => {
            return super::sampling::select_greedy_rows(&logits, "ngram verification");
        }
        HeadOutput::Logits(logits) => logits.argmax(D::Minus1)?,
    };
    Ok(ids.flatten_all()?.to_vec1()?)
}

pub(crate) fn emit_until_stop(ids: &mut Vec<u32>, token: u32, stops: &[u32]) -> ControlFlow<bool> {
    if stops.contains(&token) {
        return ControlFlow::Break(true);
    }
    ids.push(token);
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_then_latest_with_overlap_and_budget() {
        let spec = NgramSpeculator::default();
        let history = [1, 2, 3, 8, 1, 2, 3, 9, 2, 3, 7, 1, 2, 3];
        assert_eq!(spec.propose(&history, 2), &[9, 2]);
        assert_eq!(spec.propose(&[4, 5, 4, 5, 4, 5], 7), &[4, 5]);
        assert!(spec.propose(&history, 0).is_empty());
        assert!(spec.propose(&[1, 2, 3], 2).is_empty());
    }

    #[test]
    fn startup_requires_a_repeated_five_token_suffix() {
        assert!(!ready(&[1, 2, 3, 4, 5, 9, 1, 2, 3, 4]));
        assert!(ready(&[1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5]));
        assert!(ready(&[1; 6]));
    }

    #[test]
    fn cooldown_counts_ar_steps_and_resets_on_accept() {
        let mut spec = NgramSpeculator::default();
        let ids = [1, 2, 1, 2];
        spec.observe(2, 0);
        for wait in [4, 8, 16, 32, 32] {
            spec.observe(1, 0);
            for _ in 0..wait {
                assert!(spec.propose(&ids, 1).is_empty());
                spec.observe(0, 0);
            }
            assert_eq!(spec.propose(&ids, 1), &[1]);
        }
        spec.observe(1, 1);
        spec.observe(1, 0);
        assert_eq!(spec.propose(&ids, 1), &[1]);
    }

    #[test]
    fn early_stop_trims_accepted_draft_at_prompt_offset() -> Result<(), Error> {
        let mut trims = Vec::new();
        let initial = vec![1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5];
        let (ids, stopped) = resume(
            initial.clone(),
            25,
            100,
            |block, offset| {
                assert_eq!(offset, 12);
                assert_eq!(block, [5, 6, 7, 8, 1]);
                Ok(vec![6, 7, 8, 9, 10])
            },
            |len| {
                trims.push(len);
                Ok(())
            },
            |ids, t| emit_until_stop(ids, t, &[7]),
        )?;
        assert!(stopped);
        assert_eq!(ids, [initial, vec![6]].concat());
        // Reject the last proposal, then discard rows beyond the stop.
        assert_eq!(trims, [116, 114]);
        Ok(())
    }

    #[test]
    fn first_tie_and_rejection_on_unexpected_row_count() -> Result<(), Error> {
        let cpu = &Device::Cpu;
        assert!(!supported(cpu, DType::BF16, crate::Quantization::Q8));
        let head = LinearLayer::Dense(candle_nn::Linear::new(
            Tensor::new(&[[1f32, 0.], [1., 0.], [0., 1.]], cpu)?,
            None,
        ));
        let hidden = Tensor::new(&[[2f32, 1.], [1., 2.]], cpu)?;
        assert_eq!(greedy_rows(&head, &hidden)?, [0, 2]);
        assert!(
            resume(
                vec![1],
                2,
                0,
                |_, _| Ok(vec![]),
                |_| Ok(()),
                |ids, t| emit_until_stop(ids, t, &[])
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn speculative_loop_matches_single_row_argmax() -> Result<(), Error> {
        check_loop(Device::Cpu, DType::F32)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn speculative_loop_matches_single_row_metal_argmax() -> Result<(), Error> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        check_loop(dev, DType::F16)
    }

    fn check_loop(dev: Device, dtype: DType) -> Result<(), Error> {
        use std::cell::RefCell;
        // Repeats, then changes phase to exercise rejection and KV rollback.
        let next = |token: u32, pos: usize| if pos % 13 == 7 { 3 } else { (token + 1) % 3 };
        let scores = |tokens: &[u32], start: usize| -> Result<Vec<u32>, Error> {
            let data = tokens
                .iter()
                .enumerate()
                .flat_map(|(i, &t)| (0..4).map(move |v| u32::from(v == next(t, start + i))))
                .collect();
            Ok(Tensor::from_vec(data, (tokens.len(), 4), &dev)?
                .to_dtype(dtype)?
                .argmax(D::Minus1)?
                .to_vec1()?)
        };
        let mut ar = vec![0];
        while ar.len() < 40 {
            ar.push(scores(&ar[ar.len() - 1..], ar.len() - 1)?[0]);
        }
        let cache = RefCell::new(Vec::new());
        let (ids, _) = resume(
            vec![0],
            40,
            0,
            |block, offset| {
                assert_eq!(cache.borrow().len(), offset);
                cache.borrow_mut().extend_from_slice(block);
                scores(block, offset)
            },
            |len| {
                cache.borrow_mut().truncate(len);
                Ok(())
            },
            |ids, t| emit_until_stop(ids, t, &[]),
        )?;
        assert_eq!(ids, ar);
        Ok(())
    }
}
