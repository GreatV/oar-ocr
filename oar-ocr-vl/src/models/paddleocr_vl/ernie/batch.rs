//! Padding-free prefill and graph replay. Each graph owns its per-layer KV
//! storage, independently of other slot counts and the eager decoder cache.
use super::super::model::{PreparedPrompt, greedy_ids};
use super::{Ernie4_5Model, PADDLE_DECODE_CACHE_LEN};
use crate::attention::{dynamic_batch_decode_attention, flash_attention, select_rope_sections};
use crate::error::Error;
use crate::runtime::cuda::dynamic_kv::DynamicBatchKvAppend;
use crate::runtime::decoder_graph::{
    DecoderGraphInputs, cuda_graph_error, drop_and_drain, try_capture_decoder_graph,
};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::Module;

pub(super) struct BatchInputs {
    // [token ID, text position, append offset, live KV length] per slot.
    metadata: Tensor,
    caches: Vec<(Tensor, Tensor)>,
    lm_head: super::LinearLayer,
}

impl DecoderGraphInputs for BatchInputs {
    fn dispose(self, device: &Device) {
        for (k, v) in self.caches {
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
        drop_and_drain(self.metadata, device);
        drop_and_drain(self.lm_head, device);
    }
}

impl Ernie4_5Model {
    pub(in super::super) fn supports_batch_graph(&self) -> bool {
        let w = self.embed_tokens.embeddings();
        self.cuda_graphs
            && crate::runtime::decoder_graph::supports_graph_rows(
                self.quantization,
                super::MAX_CONTINUOUS_SLOTS,
            )
            && w.device().is_cuda()
            && matches!(w.dtype(), DType::BF16 | DType::F16)
            && self
                .layers
                .first()
                .is_some_and(|l| matches!(l.self_attn.head_dim, 64 | 128 | 256))
    }

    pub(in super::super) fn batch_capacity(&self, prompt: usize, budget: usize) -> Option<usize> {
        self.supports_batch_graph()
            .then(|| super::decoder_cache_capacity(prompt, budget, PADDLE_DECODE_CACHE_LEN))
            .flatten()
    }

    fn prepare_batch_graph(
        &self,
        slots: usize,
        capacity: usize,
        lm_head: &super::LinearLayer,
    ) -> Result<(), Error> {
        if self
            .batch_graphs
            .borrow()
            .get(&slots)
            .is_some_and(|g| g.cache_len >= capacity)
        {
            return Ok(());
        }
        self.batch_graphs.remove(&slots);
        let weights = self.embed_tokens.embeddings();
        let device = weights.device();
        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let attn = &layer.self_attn;
            let shape = (slots, attn.num_kv_heads, capacity, attn.head_dim);
            caches.push((
                Tensor::zeros(shape, weights.dtype(), device)?,
                Tensor::zeros(shape, weights.dtype(), device)?,
            ));
        }
        let inputs = BatchInputs {
            metadata: Tensor::zeros((4, slots), DType::U32, device)?,
            caches,
            lm_head: lm_head.clone(),
        };
        let Some(graph) = try_capture_decoder_graph(
            device,
            "PaddleOCR-VL",
            self,
            inputs,
            Self::batch_graph_body,
            capacity,
        ) else {
            return Ok(());
        };
        self.batch_graphs.insert(slots, graph);
        Ok(())
    }

    fn batch_graph_body(&self, inputs: &BatchInputs) -> Result<Vec<Tensor>, Error> {
        let slots = inputs.metadata.dim(1)?;
        let ids = inputs.metadata.get(0)?.reshape((slots, 1))?;
        let positions = inputs.metadata.get(1)?.reshape((slots, 1))?;
        let starts = inputs.metadata.get(2)?;
        let ends = inputs.metadata.get(3)?;
        let mut hidden = self.embed(&ids)?;
        let (cos, sin) = self.text_angles(&positions, hidden.dtype())?;
        for (layer, (keys, values)) in self.layers.iter().zip(&inputs.caches) {
            let norm = layer.input_layernorm.forward(&hidden)?;
            let attn = &layer.self_attn;
            let (q, k, v) = attn.project_qkv(&norm, &cos, &sin)?;
            let append = DynamicBatchKvAppend {
                batch: slots,
                query_len: 1,
                cache_len: keys.dim(2)?,
            };
            keys.inplace_op3(&k, &starts, &append)?;
            values.inplace_op3(&v, &starts, &append)?;
            let output = dynamic_batch_decode_attention(&q, keys, values, &ends, attn.scaling)?;
            let delta = attn.project_attention_output(&output, slots, 1)?;
            hidden = layer.finish(&hidden, &delta)?;
        }
        let hidden = self.norm.forward(&hidden)?.squeeze(1)?;
        let tokens = greedy_ids(&inputs.lm_head.forward(&hidden)?)?;
        Ok(vec![tokens])
    }

    fn prefill_into_slot(
        &self,
        inputs: &BatchInputs,
        slot: usize,
        embeds: &Tensor,
        positions: &Tensor,
    ) -> Result<u32, Error> {
        let (cos, sin) = self.rotary.forward_multi_axis(positions, embeds.dtype())?;
        let cos = select_rope_sections(&cos, &self.mrope_section, 3)?;
        let sin = select_rope_sections(&sin, &self.mrope_section, 3)?;
        let seq = embeds.dim(1)?;
        let mut hidden = embeds.clone();
        for (layer, (keys, values)) in self.layers.iter().zip(&inputs.caches) {
            let attn = &layer.self_attn;
            let norm = layer.input_layernorm.forward(&hidden)?;
            let (q, k, v) = attn.project_qkv(&norm, &cos, &sin)?;
            keys.narrow(0, slot, 1)?.slice_set(&k, 2, 0)?;
            values.narrow(0, slot, 1)?.slice_set(&v, 2, 0)?;
            // Attention reads only this prompt. Old slot contents beyond its
            // live end need neither clearing nor a padding mask.
            let output = flash_attention(&q, &k, &v, attn.scaling, true)?
                .ok_or_else(|| Error::invalid_input("unsupported PaddleOCR-VL graph prefill"))?;
            let delta = attn.project_attention_output(&output, 1, seq)?;
            hidden = layer.finish(&hidden, &delta)?;
        }
        let last = self
            .norm
            .forward(&hidden.i((.., seq - 1, ..))?.contiguous()?)?;
        Ok(greedy_ids(&inputs.lm_head.forward(&last)?)?
            .get(0)?
            .to_scalar()?)
    }

    /// Hand a live row to the growable eager cache only if it actually
    /// fills the largest graph bucket. The saved prefix is never recomputed.
    fn finish_overflow(
        &self,
        inputs: &BatchInputs,
        slot: usize,
        tokens: &mut Vec<u32>,
        mut position: i64,
        budget: usize,
        is_stop: &impl Fn(u32) -> bool,
    ) -> Result<(), Error> {
        self.invalidate_cuda_graph();
        self.clear_kv_cache();
        for (layer, (keys, values)) in self.layers.iter().zip(&inputs.caches) {
            layer
                .self_attn
                .kv_cache
                .borrow_mut()
                .append(&keys.narrow(0, slot, 1)?, &values.narrow(0, slot, 1)?)?;
        }
        let device = inputs.metadata.device();
        while tokens.len() < budget {
            let token = *tokens.last().expect("overflow follows a live decode step");
            let embedded = self.embed(&Tensor::new(&[[token]], device)?)?;
            let (cos, sin) =
                self.text_angles(&Tensor::new(&[[position]], device)?, embedded.dtype())?;
            let hidden = self.forward_prepared(&embedded, &cos, &sin, None)?;
            let token = greedy_ids(
                &self
                    .project_logits(&hidden, &inputs.lm_head)?
                    .unsqueeze(0)?,
            )?
            .get(0)?
            .to_scalar()?;
            if is_stop(token) {
                break;
            }
            tokens.push(token);
            position += 1;
        }
        Ok(())
    }

    pub(in super::super) fn generate_continuous(
        &self,
        prompts: &[PreparedPrompt],
        budget: usize,
        capacity: usize,
        lm_head: &super::LinearLayer,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<Option<Vec<Vec<u32>>>, Error> {
        let slots = prompts
            .len()
            .min(super::MAX_CONTINUOUS_SLOTS)
            .next_power_of_two();
        self.prepare_batch_graph(slots, capacity, lm_head)?;
        let graphs = self.batch_graphs.borrow();
        let Some(graph) = graphs.get(&slots) else {
            return Ok(None);
        };
        let mut generated = vec![Vec::new(); prompts.len()];
        let mut requests = 0..prompts.len();
        let mut owners = vec![None; slots];
        let mut next = vec![0u32; slots];
        let mut metadata = vec![0u32; 4 * slots];
        loop {
            let mut active = false;
            for (slot, owner) in owners.iter_mut().enumerate() {
                loop {
                    let request = match *owner {
                        Some(i) => i,
                        None => {
                            let Some(i) = requests.next() else {
                                // An offset at capacity suppresses the append for this row.
                                metadata[2 * slots + slot] = graph.cache_len as u32;
                                metadata[3 * slots + slot] = 0;
                                break;
                            };
                            next[slot] = self.prefill_into_slot(
                                &graph.inputs,
                                slot,
                                &prompts[i].embeddings,
                                &prompts[i].positions,
                            )?;
                            *owner = Some(i);
                            i
                        }
                    };
                    let token = next[slot];
                    let tokens = &mut generated[request];
                    let stopped = is_stop(token);
                    if !stopped {
                        tokens.push(token);
                    }
                    if stopped || tokens.len() == budget {
                        *owner = None;
                        continue;
                    }
                    let prompt = &prompts[request];
                    let decoded = tokens.len() - 1;
                    let start = prompt.embeddings.dim(1)? + decoded;
                    let position = prompt.next_position + decoded as i64;
                    if start == graph.cache_len {
                        self.finish_overflow(
                            &graph.inputs,
                            slot,
                            tokens,
                            position,
                            budget,
                            &is_stop,
                        )?;
                        *owner = None;
                        continue;
                    }
                    active = true;
                    metadata[slot] = token;
                    metadata[slots + slot] = position as u32;
                    metadata[2 * slots + slot] = start as u32;
                    metadata[3 * slots + slot] = (start + 1) as u32;
                    break;
                }
            }
            if !active {
                break;
            }
            let update = Tensor::from_slice(&metadata, (4, slots), graph.inputs.metadata.device())?;
            graph.inputs.metadata.slice_set(&update, 0, 0)?;
            graph
                .graph
                .launch()
                .map_err(|e| cuda_graph_error("PaddleOCR-VL", "batched graph replay", e))?;
            next = graph.outputs[0].to_vec1()?;
        }
        Ok(Some(generated))
    }
}
