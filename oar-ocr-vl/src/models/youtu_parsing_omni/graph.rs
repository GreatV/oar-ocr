//! Request-local single-token MLA decode graph for `Youtu-Parsing-Omni`.
//!
//! Captures the full transformer stack over fixed-capacity F32 `(k_rot, latent)`
//! KV buckets, growing buckets dynamically and falling back to eager decoding
//! with preserved history on capture failure or beyond the bucket ceiling.

use super::text::TextModel;
use crate::{
    Error,
    runtime::decoder_graph::{
        CudaGraphKvLengths, DecoderCudaGraph, DecoderGraphInputs, capture_decoder_graph,
        cuda_graph_error, drop_and_drain,
    },
};
use candle_core::{Device, Tensor};

const MODEL_NAME: &str = "Youtu-Parsing-Omni";
const MAX_GRAPH_CACHE_LEN: usize = 16_384;
const BUCKET_STEP: usize = 2_048;

fn graph_bucket(end: usize, capacity: usize) -> usize {
    let bucket = if end <= BUCKET_STEP {
        end.next_power_of_two()
    } else {
        end.next_multiple_of(BUCKET_STEP)
    };
    bucket.min(capacity)
}

struct Inputs {
    emb: Tensor,
    cos: Tensor,
    sin: Tensor,
    lengths: CudaGraphKvLengths,
    kv: Vec<(Tensor, Tensor)>,
}

impl DecoderGraphInputs for Inputs {
    fn dispose(self, device: &Device) {
        drop_and_drain(self.emb, device);
        drop_and_drain(self.cos, device);
        drop_and_drain(self.sin, device);
        drop_and_drain(self.lengths, device);
        for (k, v) in self.kv {
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
    }
}

fn body(text: &TextModel, i: &Inputs) -> Result<Vec<Tensor>, Error> {
    Ok(vec![text.graph_forward(
        &i.emb,
        &i.cos,
        &i.sin,
        &i.kv,
        i.lengths.tensor(),
    )?])
}

#[derive(Default)]
pub(super) struct Graph {
    graph: Option<DecoderCudaGraph<Inputs>>,
    disabled: bool,
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Some(g) = self.graph.take() {
            g.dispose();
        }
    }
}

impl Graph {
    #[cfg(test)]
    pub(super) fn captured_cache_len(&self) -> Option<usize> {
        self.graph.as_ref().map(|g| g.cache_len)
    }

    /// Preserve verified KV history in fresh storage before eager appends can
    /// replace a captured bucket.
    fn switch_to_eager(&mut self, text: &TextModel, device: &Device) -> Result<(), Error> {
        self.disabled = true;
        if let Some(graph) = self.graph.take() {
            graph.dispose();
        }
        for idx in 0..text.layer_count() {
            let mut cache = text.layer_cache(idx);
            if let Some((k, v)) = cache.shrink_fixed_storage_preserving_history()? {
                drop_and_drain(k, device);
                drop_and_drain(v, device);
            }
        }
        Ok(())
    }

    /// Run one single-token decode step inside a captured CUDA graph when eligible.
    ///
    /// The returned tensor aliases the graph's output buffer and is overwritten by
    /// the next replay; callers must consume or copy it before calling `forward`
    /// again.
    pub(super) fn forward(
        &mut self,
        text: &TextModel,
        emb: &Tensor,
        offset: usize,
        capacity: usize,
    ) -> Result<Option<Tensor>, Error> {
        let device = emb.device();
        let (batch, len, _) = emb.dims3()?;
        let layers = text.layer_count();
        if !device.is_cuda()
            || self.disabled
            || text.is_quantized()
            || layers == 0
            || batch != 1
            || len != 1
        {
            if self.graph.is_some() {
                self.switch_to_eager(text, device)?;
            }
            return Ok(None);
        }
        let start = text.layer_cache(0).current_seq_len();
        let end = start + len;
        if start == 0
            || start != offset
            || end > capacity
            || end > MAX_GRAPH_CACHE_LEN
            || self.graph.as_ref().is_some_and(|g| {
                g.inputs.emb.dims() != emb.dims() || g.inputs.emb.dtype() != emb.dtype()
            })
        {
            if self.graph.is_some() {
                self.switch_to_eager(text, device)?;
            }
            return Ok(None);
        }
        let (cos, sin) = text.rope_at(start, len, emb.dtype(), device)?;
        if self.graph.as_ref().is_some_and(|g| g.cache_len < end)
            && let Some(g) = self.graph.take()
        {
            g.dispose();
        }
        if let Some(g) = &self.graph {
            let emb = if emb.is_contiguous() {
                emb.clone()
            } else {
                emb.contiguous()?
            };
            g.inputs.emb.slice_set(&emb, 0, 0)?;
            g.inputs.cos.slice_set(&cos, 0, 0)?;
            g.inputs.sin.slice_set(&sin, 0, 0)?;
            g.inputs.lengths.update(end)?;
            g.graph
                .launch()
                .map_err(|e| cuda_graph_error(MODEL_NAME, "replay decoder graph", e))?;
        } else {
            let bucket = graph_bucket(end, capacity);
            let mut storage = Vec::with_capacity(layers);
            for idx in 0..layers {
                let mut cache = text.layer_cache(idx);
                let Some(template) = cache.k().cloned() else {
                    drop(cache);
                    drop(storage);
                    self.switch_to_eager(text, device)?;
                    return Ok(None);
                };
                let old = match cache.grow_fixed_storage(&template, bucket) {
                    Ok(old) => old,
                    Err(err) => {
                        drop(template);
                        drop(cache);
                        drop(storage);
                        tracing::warn!(
                            "{MODEL_NAME} graph KV bucket growth failed, continuing eagerly: {err}"
                        );
                        self.switch_to_eager(text, device)?;
                        return Ok(None);
                    }
                };
                drop(template);
                if let Some((k, v)) = old {
                    drop_and_drain(k, device);
                    drop_and_drain(v, device);
                }
                let Some(pair) = cache.storage() else {
                    drop(cache);
                    drop(storage);
                    self.switch_to_eager(text, device)?;
                    return Ok(None);
                };
                storage.push(pair);
            }
            // Dedicated buffers so replay updates never overwrite the RoPE table or caller buffers.
            let buffer = |source: &Tensor| -> candle_core::Result<Tensor> {
                let source = if source.is_contiguous() {
                    source.clone()
                } else {
                    source.contiguous()?
                };
                let dest = source.zeros_like()?;
                dest.slice_set(&source, 0, 0)?;
                Ok(dest)
            };
            let inputs = Inputs {
                emb: buffer(emb)?,
                cos: buffer(&cos)?,
                sin: buffer(&sin)?,
                lengths: CudaGraphKvLengths::new(end, device)?,
                kv: storage,
            };
            match capture_decoder_graph(device, MODEL_NAME, text, inputs, body, bucket) {
                Ok(g) => self.graph = Some(g),
                Err(err) => {
                    tracing::warn!("{MODEL_NAME} graph capture failed, continuing eagerly: {err}");
                    self.switch_to_eager(text, device)?;
                    return Ok(None);
                }
            }
        }
        for idx in 0..layers {
            text.layer_cache(idx).set_current_len(end)?;
        }
        Ok(Some(self.graph.as_ref().unwrap().outputs[0].clone()))
    }
}
