//! Shared Multi-Token Prediction (MTP) speculative draft head.
//!
//! GLM-OCR and Jina-OCR share the same EAGLE/MTP fusion projection
//! (`embed_tokens` + `enorm` + `hnorm` + `eh_proj`), shared head/norm, and
//! single-token CUDA-graph draft lifecycle. Model-specific code only supplies
//! the single decoder block, RoPE layout, and feedback-norm convention via
//! [`MtpBlock`].

use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, DecoderCudaGraph, GraphSlot, MtpGraphInputs, capture_decoder_graph,
};
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::LinearLayer;
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::{D, Device, Tensor};
use candle_nn::{Embedding, Linear, Module, RmsNorm, VarBuilder, linear_no_bias, rms_norm};

/// Model-specific decoder block plugged into [`MtpDraftHead`].
pub(crate) trait MtpBlock: std::fmt::Debug {
    const MODEL_NAME: &'static str;
    /// Whether `shared_norm` is applied before returning hidden states to feed
    /// the next recurrent step (`true` for JinaOCR/FastMTP, `false` for GLM-OCR).
    const POST_NORM_FEEDBACK: bool;
    #[cfg(feature = "cuda")]
    const POSITION_AXES: usize;
    #[cfg(feature = "cuda")]
    const POSITION_DTYPE: DType;

    fn forward(&self, hidden_states: &Tensor, position_ids: &Tensor) -> Result<Tensor, Error>;

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error>;

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error>;

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error>;

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize;

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error>;

    fn clear_kv_cache(&self);
}

/// Load the shared MTP input-fusion weights (`enorm`, `hnorm`, `eh_proj`).
pub(crate) fn load_mtp_fusion_weights(
    model_name: &str,
    hidden_size: usize,
    rms_norm_eps: f64,
    vb: &VarBuilder,
) -> Result<(RmsNorm, RmsNorm, Linear), Error> {
    let enorm = rms_norm(hidden_size, rms_norm_eps, vb.pp("enorm"))
        .map_err(|e| candle_to_ocr_inference(model_name, "load MTP embedding norm", e))?;
    let hnorm = rms_norm(hidden_size, rms_norm_eps, vb.pp("hnorm"))
        .map_err(|e| candle_to_ocr_inference(model_name, "load MTP hidden norm", e))?;
    let eh_proj = linear_no_bias(hidden_size * 2, hidden_size, vb.pp("eh_proj"))
        .map_err(|e| candle_to_ocr_inference(model_name, "load MTP fusion projection", e))?;
    Ok((enorm, hnorm, eh_proj))
}

/// Generic single-layer MTP draft head with optional CUDA-graph replay.
#[derive(Debug)]
pub(crate) struct MtpDraftHead<B: MtpBlock> {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    graph: GraphSlot<DecoderCudaGraph<MtpGraphInputs>>,
    embed_tokens: Embedding,
    enorm: RmsNorm,
    hnorm: RmsNorm,
    eh_proj: LinearLayer,
    pub(crate) block: B,
    shared_norm: RmsNorm,
    shared_head: LinearLayer,
    // Must stay the last field: drops after `block` and `shared_head` so any
    // CUDA error stashed while freeing graph-referenced buffers is drained.
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

impl<B: MtpBlock> MtpDraftHead<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        embed_tokens: Embedding,
        enorm: RmsNorm,
        hnorm: RmsNorm,
        eh_proj: Linear,
        block: B,
        shared_norm: RmsNorm,
        shared_head: LinearLayer,
        device: &Device,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let eh_proj = LinearLayer::from_linear(eh_proj, quant)?;
        #[cfg(not(feature = "cuda"))]
        let _ = device;
        Ok(Self {
            #[cfg(feature = "cuda")]
            cuda_graphs: quant == crate::Quantization::None,
            #[cfg(feature = "cuda")]
            quantization: quant,
            #[cfg(feature = "cuda")]
            graph: GraphSlot::default(),
            embed_tokens,
            enorm,
            hnorm,
            eh_proj,
            block,
            shared_norm,
            shared_head,
            #[cfg(feature = "cuda")]
            _drain_guard: CudaGraphDrainGuard::new(device),
        })
    }

    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
            self.cuda_graphs = enabled && self.quantization == crate::Quantization::None;
            if !enabled {
                self.invalidate_cuda_graph();
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    fn fuse_inputs(
        &self,
        input_ids: &Tensor,
        previous_hidden_states: &Tensor,
        mask_first_position: bool,
    ) -> Result<Tensor, Error> {
        let mut inputs_embeds = self
            .embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP embedding", e))?;
        if mask_first_position {
            let seq_len = inputs_embeds
                .dim(1)
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP sequence length", e))?;
            let hidden_size = inputs_embeds
                .dim(2)
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP hidden size", e))?;
            let zero = Tensor::zeros(
                (1, 1, hidden_size),
                inputs_embeds.dtype(),
                inputs_embeds.device(),
            )
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP zero first embedding", e))?;
            inputs_embeds = if seq_len == 1 {
                zero
            } else {
                let tail = inputs_embeds
                    .narrow(1, 1, seq_len - 1)
                    .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP embedding tail", e))?;
                Tensor::cat(&[&zero, &tail], 1).map_err(|e| {
                    candle_to_ocr_inference(B::MODEL_NAME, "MTP masked embeddings", e)
                })?
            };
        }

        let inputs_embeds = self
            .enorm
            .forward(&inputs_embeds)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP embedding norm", e))?;
        let previous_hidden_states = self
            .hnorm
            .forward(previous_hidden_states)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP hidden norm", e))?;
        let fused = Tensor::cat(&[&inputs_embeds, &previous_hidden_states], D::Minus1)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP concatenate inputs", e))?;
        self.eh_proj
            .forward(&fused)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP fusion projection", e))
    }

    fn finish_hidden(&self, hidden_states: Tensor) -> Result<Tensor, Error> {
        if B::POST_NORM_FEEDBACK {
            self.shared_norm
                .forward(&hidden_states)
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP shared norm", e))
        } else {
            Ok(hidden_states)
        }
    }

    fn tokens_from_hidden(&self, hidden_states: &Tensor) -> Result<Tensor, Error> {
        let normed = if B::POST_NORM_FEEDBACK {
            hidden_states.clone()
        } else {
            self.shared_norm
                .forward(hidden_states)
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP shared norm", e))?
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ids) = self.shared_head.try_metal_greedy_argmax(&normed, 1.)? {
            return Ok(ids);
        }
        self.shared_head
            .forward(&normed)
            .and_then(|logits| logits.squeeze(0))
            .and_then(|logits| logits.argmax(D::Minus1))
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP shared head argmax", e))
    }

    fn forward_tokens(
        &self,
        input_ids: &Tensor,
        previous_hidden_states: &Tensor,
        position_ids: &Tensor,
        mask_first_position: bool,
    ) -> Result<(Tensor, Tensor), Error> {
        let hidden_states =
            self.fuse_inputs(input_ids, previous_hidden_states, mask_first_position)?;
        let hidden_states = self.block.forward(&hidden_states, position_ids)?;
        let hidden_states = self.finish_hidden(hidden_states)?;
        let seq_len = hidden_states
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP hidden length", e))?;
        let last_hidden = if seq_len > 1 {
            hidden_states
                .narrow(1, seq_len - 1, 1)
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP last hidden", e))?
        } else {
            hidden_states.clone()
        };
        let tokens = self.tokens_from_hidden(&last_hidden)?;
        Ok((hidden_states, tokens))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        input_ids: &Tensor,
        previous_hidden_states: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<(Tensor, Tensor), Error> {
        let hidden_states = self.fuse_inputs(input_ids, previous_hidden_states, false)?;
        let hidden_states =
            self.block
                .forward_dynamic(&hidden_states, position_ids, query_lengths, kv_lengths)?;
        let hidden_states = self.finish_hidden(hidden_states)?;
        let tokens = self.tokens_from_hidden(&hidden_states)?;
        Ok((hidden_states, tokens))
    }

    /// Synchronize MTP with a target-model span and return the span's hidden
    /// states plus the greedy proposal for its last position.
    pub(crate) fn sync_target_span(
        &self,
        shifted_input_ids: &Tensor,
        target_hidden_states: &Tensor,
        position_ids: &Tensor,
        mask_first_position: bool,
    ) -> Result<(Tensor, Tensor), Error> {
        self.forward_tokens(
            shifted_input_ids,
            target_hidden_states,
            position_ids,
            mask_first_position,
        )
    }

    /// Recurrently propose one more token from the preceding MTP hidden state.
    pub(crate) fn predict_single(
        &self,
        input_id: &Tensor,
        previous_hidden_state: &Tensor,
        position_ids: &Tensor,
    ) -> Result<(Tensor, Tensor), Error> {
        #[cfg(feature = "cuda")]
        {
            let kv_len = self.block.kv_cache_len().saturating_add(1);
            if let Some(output) =
                self.replay_cuda_graph(input_id, previous_hidden_state, position_ids, kv_len)?
            {
                return Ok(output);
            }
        }
        self.forward_tokens(input_id, previous_hidden_state, position_ids, false)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_cuda_graph(&self, cache_len: usize) -> Result<(), Error> {
        if !self.cuda_graphs {
            self.invalidate_cuda_graph();
            return Ok(());
        }
        if !self.embed_tokens.embeddings().device().is_cuda()
            || !matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            self.invalidate_cuda_graph();
            return Ok(());
        }
        let reusable = self
            .graph
            .borrow()
            .as_ref()
            .is_some_and(|graph| graph.cache_len == cache_len);
        if reusable {
            return Ok(());
        }
        self.invalidate_cuda_graph();
        self.capture_cuda_graph(cache_len)
    }

    /// The captured draft step: next hidden state plus its greedy token, as a
    /// bare `fn` over the registered inputs.
    #[cfg(feature = "cuda")]
    fn graph_body(this: &Self, inputs: &MtpGraphInputs) -> Result<Vec<Tensor>, Error> {
        let (hidden, token) = this.forward_dynamic(
            &inputs.token,
            &inputs.previous_hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
        )?;
        Ok(vec![hidden, token])
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_graph(&self, cache_len: usize) -> Result<(), Error> {
        let device = self.embed_tokens.embeddings().device();
        if !device.is_cuda() {
            return Ok(());
        }
        self.block.prepare_dynamic_cache(1, cache_len)?;
        let hidden_size = self
            .embed_tokens
            .embeddings()
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "MTP graph hidden size", e))?;
        let inputs = MtpGraphInputs::new(
            B::MODEL_NAME,
            hidden_size,
            self.embed_tokens.embeddings().dtype(),
            B::POSITION_AXES,
            B::POSITION_DTYPE,
            device,
        )?;
        let graph = capture_decoder_graph(
            device,
            B::MODEL_NAME,
            self,
            inputs,
            Self::graph_body,
            cache_len,
        )?;
        self.clear_kv_cache();
        self.graph.replace(graph);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn replay_cuda_graph(
        &self,
        input_id: &Tensor,
        previous_hidden_state: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<(Tensor, Tensor)>, Error> {
        let captured_ref = self.graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if kv_len > captured.cache_len {
            drop(captured_ref);
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        if !captured.replay_mtp(
            B::MODEL_NAME,
            input_id,
            previous_hidden_state,
            position_ids,
            kv_len,
        )? {
            return Ok(None);
        }
        self.block.set_kv_cache_len(kv_len)?;
        // Owned copies: the next replay overwrites the captured output
        // buffers, and the caller feeds this hidden state into that replay.
        Ok(Some((
            captured.outputs[0]
                .copy()
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "copy MTP hidden", e))?,
            captured.outputs[1]
                .copy()
                .map_err(|e| candle_to_ocr_inference(B::MODEL_NAME, "copy MTP token", e))?,
        )))
    }

    #[cfg(feature = "cuda")]
    fn invalidate_cuda_graph(&self) {
        self.graph.clear();
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn disable_cuda_graph(&self) {
        self.invalidate_cuda_graph();
    }

    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.block.trim_kv_cache(len)
    }

    pub(crate) fn clear_kv_cache(&self) {
        self.block.clear_kv_cache();
    }
}
