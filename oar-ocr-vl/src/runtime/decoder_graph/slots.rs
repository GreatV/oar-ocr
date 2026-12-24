//! Graph-owned KV for independent causal requests. Each prompt attends only to
//! its own unpadded prefix. Replay writes one token per live slot.
use super::{
    CudaGraphPerRowU32, DecoderCudaGraph, DecoderGraphInputs, cuda_graph_error, drop_and_drain,
    try_capture_decoder_graph,
};
use crate::attention::{dynamic_batch_decode_attention, dynamic_decode_attention, flash_attention};
use crate::error::Error;
use crate::runtime::cuda::dynamic_kv::{DynamicBatchKvAppend, DynamicKvAppend};
use crate::runtime::layers::{LinearLayer, residual_rms_norm};
use crate::runtime::tensor::RotaryTables;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module, RmsNorm};

pub(crate) trait SlotLayer {
    fn kv_shape(&self) -> (usize, usize);
    fn scale(&self) -> f64;
    fn input_norm(&self) -> &RmsNorm;
    fn project_normed(
        &self,
        normed: &Tensor,
        rope: &RotaryTables,
    ) -> Result<(Tensor, Tensor, Tensor), Error>;
    fn feed_forward(&self, residual: &Tensor, output: &Tensor) -> Result<(Tensor, Tensor), Error>;
}

pub(crate) trait SlotDecoder {
    type Layer: SlotLayer;
    const POSITION_AXES: usize;
    fn name(&self) -> &'static str;
    fn embedding(&self) -> &Embedding;
    fn layers(&self) -> &[Self::Layer];
    fn final_norm(&self) -> &RmsNorm;
    fn angles(&self, positions: &Tensor) -> Result<RotaryTables, Error>;

    fn supports_slots(&self) -> bool {
        let w = self.embedding().embeddings();
        w.device().is_cuda()
            && w.dtype() == DType::BF16
            && self
                .layers()
                .first()
                .is_some_and(|l| matches!(l.kv_shape().1, 64 | 128 | 256))
    }
}

pub(crate) struct SlotInputs {
    // IDs, scalar RoPE positions, append offsets, and live ends, each [slots].
    metadata: CudaGraphPerRowU32,
    pub(crate) caches: Vec<(Tensor, Tensor)>,
    lm_head: LinearLayer,
    single_query_lengths: Tensor,
}
impl DecoderGraphInputs for SlotInputs {
    fn dispose(self, device: &Device) {
        for (k, v) in self.caches {
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
        drop_and_drain(self.metadata, device);
        drop_and_drain(self.single_query_lengths, device);
        drop_and_drain(self.lm_head, device);
    }
}

pub(crate) type SlotGraph = DecoderCudaGraph<SlotInputs>;

/// Externally synchronized holder for a [`SlotGraph`] that can move across
/// threads behind a [`std::sync::Mutex`] and disposes its graph on drop.
#[derive(Default)]
pub(crate) struct SyncSlotGraph(pub(crate) Option<SlotGraph>);

// SAFETY: CUDA graph handles may move across threads when externally
// serialized. Callers hold a mutex across capture, all slot writes, and all
// replays of a request; cudarc launches on the owning stream and binds its
// device context.
unsafe impl Send for SyncSlotGraph {}

impl Drop for SyncSlotGraph {
    fn drop(&mut self) {
        if let Some(graph) = self.0.take() {
            graph.dispose();
        }
    }
}

impl SlotGraph {
    pub(crate) fn capture<M: SlotDecoder>(
        model: &M,
        slots: usize,
        capacity: usize,
        lm_head: &LinearLayer,
    ) -> Result<Option<Self>, Error> {
        if !lm_head.supports_cuda_graph(slots) {
            return Ok(None);
        }
        let w = model.embedding().embeddings();
        let device = w.device();
        let mut caches = Vec::with_capacity(model.layers().len());
        for layer in model.layers() {
            let (heads, dim) = layer.kv_shape();
            let shape = (slots, heads, capacity, dim);
            caches.push((
                Tensor::zeros(shape, w.dtype(), device)?,
                Tensor::zeros(shape, w.dtype(), device)?,
            ));
        }
        let inputs = SlotInputs {
            metadata: CudaGraphPerRowU32::new(&[4, slots], device)?,
            caches,
            lm_head: lm_head.clone(),
            single_query_lengths: Tensor::new(&[0u32, 1], device)?,
        };
        if slots == 1 {
            inputs.metadata.update(&[0, 0, 0, 1])?;
        }
        Ok(try_capture_decoder_graph(
            device,
            model.name(),
            model,
            inputs,
            Self::decode_body,
            capacity,
        ))
    }

    fn decode_body<M: SlotDecoder>(model: &M, inputs: &SlotInputs) -> Result<Vec<Tensor>, Error> {
        let meta = inputs.metadata.tensor();
        let slots = meta.dim(1)?;
        let ids = meta.get(0)?.reshape((slots, 1))?;
        let positions =
            meta.get(1)?
                .reshape((1, slots, 1))?
                .broadcast_as((M::POSITION_AXES, slots, 1))?;
        let starts = meta.get(2)?;
        let ends = meta.get(3)?;
        // Single-slot metadata uses a zero third row, so [0, end] is the
        // cumulative length vector expected by DynamicKvAppend.
        let lengths = meta.narrow(0, 2, 2)?.flatten_all()?;
        let mut residual = model.embedding().forward(&ids)?;
        let rope = model.angles(&positions)?;
        let layers = model.layers();
        let norm_at = |i: usize| {
            layers
                .get(i)
                .map_or(model.final_norm(), SlotLayer::input_norm)
        };
        let mut normed = norm_at(0).forward(&residual)?;
        for (idx, (layer, (keys, values))) in layers.iter().zip(&inputs.caches).enumerate() {
            let (q, k, v) = layer.project_normed(&normed, &rope)?;
            let cache_len = keys.dim(2)?;
            let attn = if slots == 1 {
                let append = DynamicKvAppend {
                    query_len: 1,
                    cache_len,
                };
                keys.inplace_op3(&k, &lengths, &append)?;
                values.inplace_op3(&v, &lengths, &append)?;
                dynamic_decode_attention(
                    &q,
                    keys,
                    values,
                    &inputs.single_query_lengths,
                    &lengths,
                    None,
                    layer.scale(),
                )?
            } else {
                let append = DynamicBatchKvAppend {
                    batch: slots,
                    query_len: 1,
                    cache_len,
                };
                keys.inplace_op3(&k, &starts, &append)?;
                values.inplace_op3(&v, &starts, &append)?;
                dynamic_batch_decode_attention(&q, keys, values, &ends, layer.scale())?
            };
            let (sum, mlp) = layer.feed_forward(&residual, &attn)?;
            (residual, normed) = residual_rms_norm(&sum, &mlp, norm_at(idx + 1))?;
        }
        let normed = normed.squeeze(1)?;
        Ok(vec![inputs.lm_head.forward(&normed)?])
    }

    pub(crate) fn prefill<M: SlotDecoder>(
        &self,
        model: &M,
        slot: usize,
        embeds: &Tensor,
        positions: &Tensor,
    ) -> Result<Tensor, Error> {
        let seq = embeds.dim(1)?;
        let rope = model.angles(positions)?;
        let layers = model.layers();
        let norm_at = |i: usize| {
            layers
                .get(i)
                .map_or(model.final_norm(), SlotLayer::input_norm)
        };
        let mut residual = embeds.clone();
        let mut normed = norm_at(0).forward(&residual)?;
        for (idx, (layer, (keys, values))) in layers.iter().zip(&self.inputs.caches).enumerate() {
            let (q, k, v) = layer.project_normed(&normed, &rope)?;
            keys.narrow(0, slot, 1)?.slice_set(&k.contiguous()?, 2, 0)?;
            values
                .narrow(0, slot, 1)?
                .slice_set(&v.contiguous()?, 2, 0)?;
            let attn = flash_attention(&q, &k, &v, layer.scale(), true)?
                .ok_or_else(|| Error::config("unsupported graph prefill attention"))?;
            let (sum, mlp) = layer.feed_forward(&residual, &attn)?;
            (residual, normed) = residual_rms_norm(&sum, &mlp, norm_at(idx + 1))?;
        }
        let last = normed.i((.., seq - 1, ..))?.contiguous()?;
        Ok(self.inputs.lm_head.forward(&last)?.get(0)?)
    }

    pub(crate) fn slots(&self) -> usize {
        self.inputs.metadata.tensor().dims()[1]
    }

    pub(crate) fn decode(&self, metadata: &[u32]) -> Result<Tensor, Error> {
        self.inputs.metadata.update(metadata)?;
        self.graph
            .launch()
            .map_err(|e| cuda_graph_error("causal decoder", "launch slot graph", e))?;
        Ok(self.outputs[0].clone())
    }
}
