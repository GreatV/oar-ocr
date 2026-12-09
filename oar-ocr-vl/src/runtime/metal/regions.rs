//! Continuous greedy decoding with private KV storage per invocation. Physical
//! slots survive compaction; only token IDs and RoPE positions change batch order.
use super::slot_kv::{MAX_SLOTS, SlotKv, SlotRows};
use crate::error::Error;
use crate::runtime::attention::scaled_dot_product_attention_gqa;
use crate::runtime::cache::TrimmableKvCache;
use crate::runtime::layers::LinearLayer;
use crate::runtime::sampling::{
    RepetitionHistory, no_repeat_ngram_banned_tokens, penalize_metal_offsets,
    private_penalty_logits,
};
use candle_core::{D, DType, IndexOp, Tensor};
use candle_nn::{Embedding, Module};

pub(crate) const DEFAULT_SLOTS: usize = MAX_SLOTS;
// The largest supported decoder (TeleOCR) uses 112 MiB per 1024-token half
// precision slot. Longer requests continue alone with geometrically growing KV.
const CACHE_LIMIT: usize = 1024;

pub(crate) trait RegionDecoder {
    fn embedding(&self) -> &Embedding;
    /// Layer count, KV heads and head width.
    fn kv_shape(&self) -> (usize, usize, usize);
    fn forward_regions(
        &self,
        embeds: &Tensor,
        positions: &Tensor,
        pass: &mut RegionAttention<'_>,
    ) -> Result<Tensor, Error>;

    fn supports_regions(&self) -> bool {
        let w = self.embedding().embeddings();
        super::supports_apple7(w.device())
            && matches!(w.dtype(), DType::BF16 | DType::F16 | DType::F32)
            && matches!(self.kv_shape().2, 64 | 80 | 96 | 128 | 256)
    }
}

pub(crate) enum RegionAttention<'a> {
    Prefill(&'a mut [SlotKv], usize),
    Decode(&'a mut [SlotKv], SlotRows, SlotRows),
    Eager(&'a mut [TrimmableKvCache]),
}

impl RegionAttention<'_> {
    pub(crate) fn packed_decode(
        &mut self,
        layer: usize,
        x: &Tensor,
        projection: &crate::runtime::layers::ParallelLinear<3>,
        rope: &super::packed_qkv::PackedRotary<'_>,
        scale: f64,
    ) -> Result<Option<Tensor>, Error> {
        match self {
            Self::Decode(caches, starts, lengths) => {
                Ok(caches[layer].packed_decode(projection, x, rope, starts, lengths, scale)?)
            }
            Self::Prefill(..) | Self::Eager(..) => Ok(None),
        }
    }

    pub(crate) fn attend(
        &mut self,
        layer: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
    ) -> Result<Tensor, Error> {
        Ok(match self {
            Self::Prefill(caches, slot) => {
                caches[layer].write_span(*slot, k, v)?;
                // Read the same live slot view used during decode. This gives
                // fused prefill stable head strides, including on slot reuse.
                let len = k.dim(2)?;
                if len == 1 {
                    let mut row = SlotRows::default();
                    row.set(0, *slot, 1)?;
                    return Ok(caches[layer].decode(q, &row, scale)?);
                }
                let (keys, values) = caches[layer].row(*slot)?;
                candle_nn::ops::sdpa(
                    q,
                    &keys.narrow(2, 0, len)?,
                    &values.narrow(2, 0, len)?,
                    None,
                    true,
                    scale as f32,
                    1.,
                )?
            }
            Self::Decode(caches, starts, lengths) => {
                caches[layer].append_active(k, v, starts)?;
                caches[layer].decode(q, lengths, scale)?
            }
            Self::Eager(caches) => {
                let (keys, values) = caches[layer].append(&k.contiguous()?, &v.contiguous()?)?;
                scaled_dot_product_attention_gqa(
                    q,
                    &keys,
                    &values,
                    None,
                    scale,
                    true,
                    q.dim(1)? / k.dim(1)?,
                )?
            }
        })
    }
}

pub(crate) struct RegionPrompt {
    pub is_table: bool,
    pub embeddings: Tensor,
    pub positions: Tensor,
    pub next_position: i64,
    pub history: Vec<u32>,
}

struct Request {
    prompt: RegionPrompt,
    seen: Option<RepetitionHistory>,
    tokens: Vec<u32>,
}

pub(crate) struct GreedyRegions<'a> {
    pub eos: &'a [u32],
    pub penalty: f32,
    pub ngram: usize,
}

impl GreedyRegions<'_> {
    fn accept(&self, request: &mut Request, token: u32, budget: usize) -> bool {
        if self.eos.contains(&token) {
            return false;
        }
        request.tokens.push(token);
        if self.ngram > 1 {
            request.prompt.history.push(token);
        }
        if let Some(seen) = &mut request.seen {
            seen.insert(token);
        }
        request.tokens.len() < budget
    }

    // Transfer sparse history indices to Metal. Only the winning IDs return
    // to the host, once per step, including on the repetition-penalty path.
    fn select(
        &self,
        logits: &Tensor,
        requests: &[Request],
        active: &[usize],
    ) -> Result<Vec<u32>, Error> {
        let (_, vocab) = logits.dims2()?;
        let mut repeated = Vec::new();
        let mut banned = Vec::new();
        for (row, &owner) in active.iter().enumerate() {
            let r = &requests[owner];
            let offset = (row * vocab) as u32;
            if let Some(history) = &r.seen {
                repeated.extend(history.ids().iter().map(|&id| offset + id));
            }
            banned.extend(
                no_repeat_ngram_banned_tokens(&r.prompt.history, self.ngram)
                    .into_iter()
                    .filter(|&id| (id as usize) < vocab)
                    .map(|id| offset + id),
            );
        }
        if repeated.is_empty() && banned.is_empty() {
            return Ok(logits.argmax(D::Minus1)?.to_vec1()?);
        }
        let flat = logits.flatten_all()?;
        let scores = private_penalty_logits(&flat)?;
        penalize_metal_offsets(&scores, &repeated, self.penalty)?;
        if !banned.is_empty() {
            let ids = Tensor::new(banned.as_slice(), scores.device())?;
            let mask = Tensor::full(f32::NEG_INFINITY, ids.shape(), ids.device())?;
            scores.scatter_set(&ids, &mask, 0)?;
        }
        Ok(scores
            .reshape(logits.shape())?
            .argmax(D::Minus1)?
            .to_vec1()?)
    }
}

struct Decoder<'a, M> {
    model: &'a M,
    lm_head: &'a LinearLayer,
    sampling: GreedyRegions<'a>,
    budget: usize,
    max_slots: usize,
}

impl<M: RegionDecoder> Decoder<'_, M> {
    fn predict(
        &self,
        embeds: &Tensor,
        positions: &Tensor,
        pass: &mut RegionAttention<'_>,
        requests: &[Request],
        active: &[usize],
    ) -> Result<Vec<u32>, Error> {
        let hidden = self.model.forward_regions(embeds, positions, pass)?;
        let last = if hidden.dim(1)? == 1 {
            hidden
        } else {
            hidden.i((.., hidden.dim(1)? - 1, ..))?.contiguous()?
        };
        if active.iter().all(|&i| {
            let request = &requests[i];
            request.seen.as_ref().is_none_or(|h| h.ids().is_empty())
                && no_repeat_ngram_banned_tokens(&request.prompt.history, self.sampling.ngram)
                    .is_empty()
        }) && let Some(ids) = self.lm_head.try_metal_greedy_argmax(&last, 1.)?
        {
            return Ok(super::lm_head::region_winner_ids(ids)?);
        }
        let logits = self.lm_head.forward(&last)?;
        let logits = logits.reshape((active.len(), logits.dim(D::Minus1)?))?;
        self.sampling.select(&logits, requests, active)
    }

    fn step(
        &self,
        requests: &[Request],
        active: &[usize],
        pass: &mut RegionAttention<'_>,
    ) -> Result<Vec<u32>, Error> {
        let device = self.model.embedding().embeddings().device();
        let ids: Vec<_> = active
            .iter()
            .map(|&i| {
                *requests[i]
                    .tokens
                    .last()
                    .expect("active region has a pending token")
            })
            .collect();
        let positions: Vec<_> = active
            .iter()
            .map(|&i| requests[i].prompt.next_position + requests[i].tokens.len() as i64 - 1)
            .collect();
        let embeds =
            self.model
                .embedding()
                .forward(&Tensor::from_vec(ids, (active.len(), 1), device)?)?;
        let pos = Tensor::from_vec(positions, (1, active.len(), 1), device)?.broadcast_as((
            3,
            active.len(),
            1,
        ))?;
        self.predict(&embeds, &pos, pass, requests, active)
    }

    // When the prompt itself exceeds the ceiling, prefill it once directly
    // into eager storage. Otherwise import the complete live slot prefix.
    fn finish_region(
        &self,
        request: &mut Request,
        live_slot: Option<(&[SlotKv], usize)>,
    ) -> Result<(), Error> {
        let mut eager = (0..self.model.kv_shape().0)
            .map(|_| TrimmableKvCache::new(2, CACHE_LIMIT))
            .collect::<Vec<_>>();
        if let Some((caches, slot)) = live_slot {
            for (kv, cache) in eager.iter_mut().zip(caches) {
                let (k, v) = cache.row(slot)?;
                kv.append(&k, &v)?;
            }
        }
        let mut pass = RegionAttention::Eager(&mut eager);
        if live_slot.is_none() {
            let p = &request.prompt;
            let token = self.predict(
                &p.embeddings,
                &p.positions,
                &mut pass,
                std::slice::from_ref(request),
                &[0],
            )?[0];
            if !self.sampling.accept(request, token, self.budget) {
                return Ok(());
            }
        }
        loop {
            let token = self.step(std::slice::from_ref(request), &[0], &mut pass)?[0];
            if !self.sampling.accept(request, token, self.budget) {
                return Ok(());
            }
        }
    }

    fn run(&self, prompts: Vec<RegionPrompt>, ceiling: usize) -> Result<Vec<Vec<u32>>, Error> {
        if self.budget == 0 || prompts.is_empty() {
            return Ok(vec![Vec::new(); prompts.len()]);
        }
        if !self.sampling.penalty.is_finite() || self.sampling.penalty <= 0. {
            return Err(Error::invalid_input(
                "repetition penalty must be finite and positive",
            ));
        }
        let slots = prompts.len().min(self.max_slots.clamp(1, MAX_SLOTS));
        let max_prompt = prompts
            .iter()
            .map(|p| p.embeddings.dims()[1])
            .max()
            .unwrap_or(0);
        let capacity = max_prompt.saturating_add(self.budget).min(ceiling);
        let weights = self.model.embedding().embeddings();
        let (layers, heads, dim) = self.model.kv_shape();
        let mut caches = (0..layers)
            .map(|_| {
                SlotKv::new(
                    (slots, heads, capacity, dim),
                    weights.dtype(),
                    weights.device(),
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let vocab = weights.dim(0)?;
        let mut requests: Vec<_> = prompts
            .into_iter()
            .map(|prompt| Request {
                seen: (self.sampling.penalty != 1.)
                    .then(|| RepetitionHistory::from_tokens(vocab, &prompt.history)),
                prompt,
                tokens: Vec::new(),
            })
            .collect();
        let mut pending: Vec<_> = (0..requests.len()).collect();
        pending.sort_by_key(|&i| {
            let p = &requests[i].prompt;
            std::cmp::Reverse((p.is_table, p.embeddings.dims()[1]))
        });
        let mut pending = pending.into_iter();
        let mut owners = vec![None::<usize>; slots];
        loop {
            let mut active = Vec::with_capacity(slots);
            let mut active_slots = Vec::with_capacity(slots);
            let mut starts = SlotRows::default();
            let mut lengths = SlotRows::default();
            for (slot, owner) in owners.iter_mut().enumerate() {
                loop {
                    let i = if let Some(i) = *owner {
                        i
                    } else {
                        let Some(i) = pending.next() else {
                            break;
                        };
                        let p = &requests[i].prompt;
                        if p.embeddings.dim(1)? > capacity {
                            self.finish_region(&mut requests[i], None)?;
                            continue;
                        }
                        let token = self.predict(
                            &p.embeddings,
                            &p.positions,
                            &mut RegionAttention::Prefill(&mut caches, slot),
                            &requests,
                            &[i],
                        )?[0];
                        if !self.sampling.accept(&mut requests[i], token, self.budget) {
                            continue;
                        }
                        *owner = Some(i);
                        i
                    };
                    let r = &requests[i];
                    let start = r.prompt.embeddings.dim(1)? + r.tokens.len() - 1;
                    if start == capacity {
                        self.finish_region(&mut requests[i], Some((&caches, slot)))?;
                        *owner = None;
                        continue;
                    }
                    starts.set(active.len(), slot, start)?;
                    lengths.set(active.len(), slot, start + 1)?;
                    active.push(i);
                    active_slots.push(slot);
                    break;
                }
            }
            if active.is_empty() {
                break;
            }
            let tokens = self.step(
                &requests,
                &active,
                &mut RegionAttention::Decode(&mut caches, starts, lengths),
            )?;
            for ((i, slot), token) in active.into_iter().zip(active_slots).zip(tokens) {
                if !self.sampling.accept(&mut requests[i], token, self.budget) {
                    owners[slot] = None;
                }
            }
        }
        Ok(requests.into_iter().map(|r| r.tokens).collect())
    }
}

pub(crate) fn generate<M: RegionDecoder>(
    model: &M,
    lm_head: &LinearLayer,
    prompts: Vec<RegionPrompt>,
    options: crate::GenerationOptions,
    sampling: GreedyRegions<'_>,
) -> Result<Vec<Vec<u32>>, Error> {
    Decoder {
        model,
        lm_head,
        budget: options.max_new_tokens,
        max_slots: options.region_batch_size.unwrap_or(MAX_SLOTS),
        sampling,
    }
    .run(prompts, CACHE_LIMIT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::Linear;

    struct TestDecoder(Embedding);
    impl RegionDecoder for TestDecoder {
        fn embedding(&self) -> &Embedding {
            &self.0
        }
        fn kv_shape(&self) -> (usize, usize, usize) {
            (1, 1, 64)
        }
        fn forward_regions(
            &self,
            x: &Tensor,
            _: &Tensor,
            pass: &mut RegionAttention<'_>,
        ) -> Result<Tensor, Error> {
            let x = x.unsqueeze(1)?;
            Ok(pass.attend(0, &x, &x, &x, 0.125)?.squeeze(1)?)
        }
    }

    #[test]
    fn causal_prefill_reads_only_the_refilled_slot_prefix() -> Result<(), Error> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !super::super::supports_apple7(&device) {
            return Ok(());
        }
        // A partial attention tile with stale NaNs immediately after its live end.
        let (seq, capacity, dim) = (167, 257, 64);
        for dt in [DType::BF16, DType::F16, DType::F32] {
            let mut cache = SlotKv::new((3, 2, capacity, dim), dt, &device)?;
            let poison = Tensor::full(f32::NAN, (1, 2, capacity, dim), &device)?.to_dtype(dt)?;
            cache.write_span(2, &poison, &poison)?;
            let packed = super::super::offset_fixture((1, seq, 12, dim), dt, |i| {
                ((i * 107 % 509) as f32 - 254.) / 157.
            })?;
            let heads = |p: &Tensor, start, count| p.narrow(2, start, count)?.transpose(1, 2);
            let cpu = packed.to_dtype(DType::F32)?;
            let scale = (dim as f64).sqrt().recip();
            let expected = scaled_dot_product_attention_gqa(
                &heads(&cpu, 0, 8)?,
                &heads(&cpu, 8, 2)?,
                &heads(&cpu, 10, 2)?,
                None,
                scale,
                true,
                4,
            )?;
            let packed = packed.to_device(&device)?;
            // RoPE produces compact Q and K; packed V retains its row stride.
            let copy = |start, count| -> candle_core::Result<Tensor> {
                heads(&cpu, start, count)?
                    .contiguous()?
                    .to_dtype(dt)?
                    .to_device(&device)
            };
            let actual = RegionAttention::Prefill(std::slice::from_mut(&mut cache), 2).attend(
                0,
                &copy(0, 8)?,
                &copy(8, 2)?,
                &heads(&packed, 10, 2)?,
                scale,
            )?;
            let values = actual
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            for (a, b) in values
                .into_iter()
                .zip(expected.flatten_all()?.to_vec1::<f32>()?)
            {
                assert!((a - b).abs() < 0.02, "prefill {dt:?}: {a} vs {b}");
            }
        }
        Ok(())
    }

    #[test]
    fn refill_and_overflow_match_independent_eager_generation() -> Result<(), Error> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        if !super::super::supports_apple7(&device) {
            return Ok(());
        }
        let w = Tensor::from_vec(
            (0..32 * 64)
                .map(|i| (((i * 719 + 19) % 311) as f32 - 155.) / 71.)
                .collect(),
            (32, 64),
            &device,
        )?;
        let model = TestDecoder(Embedding::new(w.clone(), 64));
        let head = LinearLayer::Dense(Linear::new(w.roll(3, 0)?, None));
        let decoder = Decoder {
            model: &model,
            lm_head: &head,
            budget: 9,
            max_slots: 4,
            sampling: GreedyRegions {
                eos: &[7],
                penalty: 1.2,
                ngram: 2,
            },
        };
        let prompts = || -> Result<Vec<RegionPrompt>, Error> {
            (0..13)
                .map(|i| {
                    let len = 1 + i % 6;
                    let ids: Vec<_> = (0..len).map(|j| ((i + j * 3) % 32) as u32).collect();
                    let embeddings =
                        model
                            .embedding()
                            .forward(&Tensor::from_slice(&ids, (1, len), &device)?)?;
                    Ok(RegionPrompt {
                        is_table: i % 3 == 0,
                        embeddings,
                        positions: Tensor::zeros((3, 1, len), DType::I64, &device)?,
                        next_position: len as i64,
                        history: ids,
                    })
                })
                .collect()
        };
        // Capacity one sends all but the shortest prompt directly to eager.
        // At four, requests also fill a live slot after several compact steps.
        let eager = prompts()?
            .into_iter()
            .map(|prompt| {
                let mut request = Request {
                    seen: Some(RepetitionHistory::from_tokens(32, &prompt.history)),
                    prompt,
                    tokens: Vec::new(),
                };
                decoder.finish_region(&mut request, None)?;
                Ok(request.tokens)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        assert_eq!(decoder.run(prompts()?, 1)?, eager);
        assert!(eager.iter().any(|r| r.len() == 9));
        assert!(eager.iter().any(|r| r.len() < 9));
        assert_eq!(decoder.run(prompts()?, 4)?, eager);
        assert_eq!(decoder.run(prompts()?, 32)?, eager);
        Ok(())
    }
}
