//! Request-local target decode graph. The eager cache and graph share storage and a logical cursor, including after a rejected draft.
use super::text::{Rope, Text};
use crate::{
    Error,
    runtime::{
        cache::TrimmableKvCache,
        decoder_graph::{
            CudaGraphKvLengths, DecoderCudaGraph, DecoderGraphInputs, capture_decoder_graph,
            cuda_graph_error, drop_and_drain,
        },
    },
};
use candle_core::{DType, Device, Tensor};
use candle_nn::Module;

struct Inputs {
    emb: Tensor,
    cs: (Tensor, Tensor),
    lengths: CudaGraphKvLengths,
    query_lengths: Tensor,
    kv: Vec<(Tensor, Tensor)>,
}
impl DecoderGraphInputs for Inputs {
    fn dispose(self, device: &Device) {
        drop_and_drain(self.emb, device);
        drop_and_drain(self.cs.0, device);
        drop_and_drain(self.cs.1, device);
        drop_and_drain(self.lengths, device);
        drop_and_drain(self.query_lengths, device);
        for (k, v) in self.kv {
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
    }
}
fn body(text: &Text, i: &Inputs) -> Result<Vec<Tensor>, Error> {
    let mut x = (&i.emb * text.multiplier)?;
    for (layer, kv) in text.blocks.iter().zip(&i.kv) {
        x = layer.graph_forward(&x, &i.cs, kv, i.lengths.tensor(), &i.query_lengths)?;
    }
    Ok(vec![text.norm.forward(&x)?])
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
    /// Keep the verified history in fresh storage before eager appends can replace a captured bucket.
    fn switch_to_eager(
        &mut self,
        kv: &mut [TrimmableKvCache],
        device: &Device,
    ) -> Result<(), Error> {
        self.disabled = true;
        if let Some(graph) = self.graph.take() {
            graph.dispose();
        }
        for layer in kv {
            if let Some((k, v)) = layer.shrink_fixed_storage_preserving_history()? {
                drop_and_drain(k, device);
                drop_and_drain(v, device);
            }
        }
        Ok(())
    }

    pub fn forward(
        &mut self,
        text: &Text,
        emb: &Tensor,
        rope: &Rope,
        kv: &mut [TrimmableKvCache],
        capacity: usize,
    ) -> Result<Option<Tensor>, Error> {
        let device = emb.device();
        let start = kv[0].current_seq_len();
        let len = emb.dim(1)?;
        let end = start + len;
        if !device.is_cuda()
            || !matches!(emb.dtype(), DType::F16 | DType::BF16)
            || !text.head.supports_cuda_graph(len)
            || self.disabled
            || end > 8192
            || self
                .graph
                .as_ref()
                .is_some_and(|g| g.inputs.emb.dims() != emb.dims())
        {
            if self.graph.is_some() {
                self.switch_to_eager(kv, device)?;
            }
            return Ok(None);
        }
        let cs = rope.at(start, len)?;
        if self.graph.as_ref().is_some_and(|g| g.cache_len < end)
            && let Some(g) = self.graph.take()
        {
            g.dispose();
        }
        if let Some(g) = &self.graph {
            g.inputs.emb.slice_set(emb, 0, 0)?;
            g.inputs.cs.0.slice_set(&cs.0, 0, 0)?;
            g.inputs.cs.1.slice_set(&cs.1, 0, 0)?;
            g.inputs.lengths.update(end)?;
            g.graph
                .launch()
                .map_err(|e| cuda_graph_error("Granite Docling", "replay decoder graph", e))?;
        } else {
            let bucket = end.next_power_of_two().min(capacity);
            let mut storage = Vec::with_capacity(kv.len());
            for layer in &mut *kv {
                let template = layer
                    .k()
                    .ok_or_else(|| Error::config("missing Granite prefill KV"))?
                    .clone();
                let old = layer.grow_fixed_storage(&template, bucket)?;
                drop(template);
                if let Some((k, v)) = old {
                    drop_and_drain(k, device);
                    drop_and_drain(v, device);
                }
                storage.push(
                    layer
                        .storage()
                        .ok_or_else(|| Error::config("missing Granite graph storage"))?,
                );
            }
            // Dedicated buffers: updating the rotary inputs must never overwrite the RoPE table.
            let buffer = |source: &Tensor| -> candle_core::Result<Tensor> {
                let dest = source.zeros_like()?;
                dest.slice_set(source, 0, 0)?;
                Ok(dest)
            };
            let inputs = Inputs {
                emb: buffer(emb)?,
                cs: (buffer(&cs.0)?, buffer(&cs.1)?),
                lengths: CudaGraphKvLengths::new(end, device)?,
                query_lengths: Tensor::new(&[0u32, len as u32], device)?,
                kv: storage,
            };
            match capture_decoder_graph(device, "Granite Docling", text, inputs, body, bucket) {
                Ok(g) => self.graph = Some(g),
                Err(err) => {
                    tracing::warn!(
                        "Granite Docling graph capture failed, continuing eagerly: {err}"
                    );
                    self.switch_to_eager(kv, device)?;
                    return Ok(None);
                }
            }
        }
        for layer in kv {
            layer.set_current_len(end)?;
        }
        Ok(Some(self.graph.as_ref().unwrap().outputs[0].clone()))
    }
}
