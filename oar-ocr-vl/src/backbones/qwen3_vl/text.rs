//! Qwen3 text decoder shared by `qwen3_vl` checkpoints.
//!
//! Ported from `modeling_qwen3_vl.py` (transformers 4.57): per-head q/k
//! RMSNorm, untied GQA projections without bias, SwiGLU MLP, and **interleaved
//! MRoPE** — rotary frequencies cycle temporal/height/width in steps of three
//! (`THTHW...TT`) instead of the contiguous sections used by Qwen2.5-VL.
//!
//! DeepStack injection mirrors `Qwen3VLTextModel.forward`: the visual features
//! tapped from the tower are added to the image-token hidden states of the
//! first `deepstack.len()` decoder layers, prefill only.

use crate::error::Error;
use crate::runtime::attention::{
    RotaryEmbedding, create_causal_mask, flash_attention, scaled_dot_product_attention_gqa,
};
#[cfg(feature = "cuda")]
use crate::runtime::attention::{
    dynamic_decode_attention, dynamic_decode_mask, dynamic_mask_positions, masked_score,
};
use crate::runtime::cache::TrimmableKvCache;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::{DynamicBatchKvAppend, DynamicKvAppend};
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    BatchDecodeRows, CudaGraphDrainGuard, CudaGraphInputs, CudaGraphPerRowU32, DecoderCudaGraph,
    DecoderGraphInputs, DisposableGraph, GraphSlot, capture_decoder_graph, cuda_graph_error,
    decoder_cache_capacity, drain_cuda_context_errors, drop_and_drain, next_decode_bucket,
    prompt_decode_bucket,
};
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::{LinearLayer, ParallelLinear, SwiGluMlp, residual_rms_norm};
use crate::runtime::tensor::rope_partial;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module, RmsNorm, VarBuilder, embedding, rms_norm};
use std::cell::RefCell;

const MODEL_NAME: &str = "Qwen3-VL";

/// Upper bound for graph-backed decode KV buckets. Captured buckets start
/// just past the prompt and double as the generation grows; this ceiling
/// bounds its KV allocation. Longer generations continue eagerly.
#[cfg(feature = "cuda")]
pub(crate) const WEVISDOC_DECODE_CACHE_LEN: usize = 8_192;

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_rope_theta() -> f64 {
    5_000_000.0
}

fn default_rope_type() -> String {
    "default".to_string()
}

/// Nested `rope_scaling` block of a Qwen3-VL text config.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen3VlRopeScaling {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

impl Default for Qwen3VlRopeScaling {
    fn default() -> Self {
        Self {
            rope_type: default_rope_type(),
            mrope_interleaved: false,
            mrope_section: Vec::new(),
            rope_theta: default_rope_theta(),
        }
    }
}

/// Text-decoder configuration shared by Qwen3-VL checkpoints.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen3VlTextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_scaling: Qwen3VlRopeScaling,
    pub eos_token_id: u32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Qwen3VlTextConfig {
    pub fn mrope_section(&self) -> &[usize] {
        &self.rope_scaling.mrope_section
    }

    pub fn mrope_interleaved(&self) -> bool {
        self.rope_scaling.mrope_interleaved
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_scaling.rope_theta
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.model_type != "qwen3_vl_text" {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} expected text model_type 'qwen3_vl_text', got '{}'",
                    self.model_type
                ),
            });
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.vocab_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.max_position_embeddings == 0
        {
            return Err(Error::Config {
                message: format!("{MODEL_NAME} text dimensions must be non-zero"),
            });
        }
        if self.attention_bias {
            return Err(Error::Config {
                message: format!("{MODEL_NAME} attention_bias=true is not supported"),
            });
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self.rope_scaling.rope_type != "default" {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} unsupported rope_type '{}'",
                    self.rope_scaling.rope_type
                ),
            });
        }
        if !self.mrope_interleaved() {
            return Err(Error::Config {
                message: format!("{MODEL_NAME} requires interleaved MRoPE"),
            });
        }
        let section = self.mrope_section();
        if section.len() != 3 || section.contains(&0) {
            return Err(Error::Config {
                message: format!("{MODEL_NAME} mrope_section must contain three non-zero entries"),
            });
        }
        let half = self.head_dim / 2;
        if !self.head_dim.is_multiple_of(2) || section.iter().sum::<usize>() != half {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} mrope_section {section:?} must sum to head_dim/2 ({half})"
                ),
            });
        }
        if !self.rope_theta().is_finite() || self.rope_theta() <= 0.0 {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} rope_theta must be finite and positive, got {}",
                    self.rope_theta()
                ),
            });
        }
        if self.eos_token_id as usize >= self.vocab_size {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} eos_token_id {} is outside vocab_size {}",
                    self.eos_token_id, self.vocab_size
                ),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Qwen3Attention {
    qkv_proj: ParallelLinear<3>,
    o_proj: LinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    kv_cache: RefCell<TrimmableKvCache>,
}

impl Qwen3Attention {
    fn load(
        cfg: &Qwen3VlTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_proj = ParallelLinear::load_quantized(
            cfg.hidden_size,
            [
                ("q_proj", cfg.num_attention_heads * cfg.head_dim),
                ("k_proj", kv_dim),
                ("v_proj", kv_dim),
            ],
            quant,
            vb.clone(),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load QKV projection", e))?;
        let o_proj = LinearLayer::load_no_bias(
            cfg.num_attention_heads * cfg.head_dim,
            cfg.hidden_size,
            quant,
            vb.pp("o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load o_proj", e))?;
        let q_norm = rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load q_norm", e))?;
        let k_norm = rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load k_norm", e))?;
        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scaling: 1.0 / (cfg.head_dim as f64).sqrt(),
            kv_cache: RefCell::new(TrimmableKvCache::new(2, cfg.max_position_embeddings)),
        })
    }

    fn apply_rope(&self, tensor: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, Error> {
        let cos = cos
            .unsqueeze(1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "cos layout", e))?;
        let sin = sin
            .unsqueeze(1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "sin layout", e))?;
        rope_partial(tensor, &cos, &sin, MODEL_NAME)
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        row_spans: Option<&[(usize, usize)]>,
    ) -> Result<Tensor, Error> {
        let (batch, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention input", e))?;
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let (q, k, v) = if attention_mask.is_none()
            && row_spans.is_none()
            && self.kv_cache.borrow().uses_q8(hidden_states, self.head_dim)
        {
            let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
            if let Some(out) = self
                .kv_cache
                .borrow_mut()
                .append_q8(&q, &k, &v, self.scaling)?
            {
                return self.project_output(&out, batch, seq_len);
            }
            (q, k, v)
        } else {
            self.project_and_append(hidden_states, cos, sin)?
        };
        #[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
        let (q, k, v) = self.project_and_append(hidden_states, cos, sin)?;
        let output = self.attend(&q, &k, &v, attention_mask, row_spans)?;
        self.project_output(&output, batch, seq_len)
    }

    fn project_and_append(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(hidden_states)
            && let Some(qkv) = self
                .packed_rotary(&cos.unsqueeze(1)?, &sin.unsqueeze(1)?)
                .eager(
                    &mut self.kv_cache.borrow_mut(),
                    &self.qkv_proj,
                    hidden_states,
                )?
        {
            return Ok(qkv);
        }
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
        let (k, v) = self
            .kv_cache
            .borrow_mut()
            .append(&k, &v)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "KV cache", e))?;
        Ok((q, k, v))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn packed_rotary<'a>(
        &'a self,
        cos: &'a Tensor,
        sin: &'a Tensor,
    ) -> crate::runtime::metal::packed_qkv::PackedRotary<'a> {
        crate::runtime::metal::packed_qkv::PackedRotary {
            heads: self.num_heads,
            kv_heads: self.num_kv_heads,
            dim: self.head_dim,
            cos,
            sin,
            norms: Some((&self.q_norm, &self.k_norm)),
            interleaved: false,
        }
    }

    fn project_qkv(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        let (batch, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention input", e))?;
        let [q, k, v] = self.qkv_proj.forward(hidden_states)?;
        let q = q
            .reshape((batch, seq_len, self.num_heads, self.head_dim))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "query projection", e))?;
        let q = self
            .q_norm
            .forward(&q.contiguous()?)?
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "query layout", e))?;
        let k = k
            .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "key projection", e))?;
        let k = self
            .k_norm
            .forward(&k.contiguous()?)?
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "key layout", e))?;
        let v = v
            .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))
            .and_then(|x| x.transpose(1, 2))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "value projection", e))?;
        let q = self
            .apply_rope(&q, cos, sin)?
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "query contiguous", e))?;
        let k = self
            .apply_rope(&k, cos, sin)?
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "key contiguous", e))?;
        let v = v
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "value contiguous", e))?;
        Ok((q, k, v))
    }

    fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attention_mask: Option<&Tensor>,
        row_spans: Option<&[(usize, usize)]>,
    ) -> Result<Tensor, Error> {
        if let Some(spans) = row_spans
            && let Some(output) = self.attend_rows(q, k, v, spans)?
        {
            return Ok(output);
        }
        self.attend_masked(q, k, v, attention_mask)
    }

    fn attend_masked(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (batch, seq_len) = q
            .dims4()
            .map(|(batch, _, seq_len, _)| (batch, seq_len))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention shape", e))?;
        // A single row has no padding; FA2 can attend directly to its live keys.
        let flash = if batch == 1 {
            flash_attention(q, k, v, self.scaling, seq_len > 1)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "flash attention", e))?
        } else {
            None
        };
        match flash {
            Some(output) => Ok(output),
            None => {
                // Masked batch attention materializes (B, heads, q, kv)
                // scores eagerly; page-scale prefills chunk the query axis
                // so the transient stays bounded. Mask-less single-row
                // causal prefill chunks the same way — a 16K-token page
                // would otherwise materialize the full score matrix at
                // once — building each chunk's causal mask at the chunk's
                // query offset.
                const MASKED_ATTN_CHUNK: usize = 1024;
                let chunked = attention_mask.is_some() && seq_len > MASKED_ATTN_CHUNK
                    || (attention_mask.is_none() && batch == 1 && seq_len > MASKED_ATTN_CHUNK);
                if chunked {
                    return attention_masked_chunked(
                        q,
                        k,
                        v,
                        attention_mask,
                        self.scaling,
                        self.num_kv_groups,
                    );
                }
                attention_masked_single(q, k, v, attention_mask, self.scaling, self.num_kv_groups)
            }
        }
    }

    /// Left-padded batch prefill: every row attends only within its own
    /// `[start, start + len)` span, so run the same flash kernel the
    /// single-row prefill uses per row instead of materializing
    /// `(batch, heads, seq, seq)` scores under an additive mask. Pad
    /// positions receive zero attention output; nothing downstream reads
    /// them (their KV columns stay masked during decode).
    fn attend_rows(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spans: &[(usize, usize)],
    ) -> Result<Option<Tensor>, Error> {
        let (batch, seq_len) = q
            .dims4()
            .map(|(batch, _, seq_len, _)| (batch, seq_len))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention shape", e))?;
        if spans.len() != batch {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} row spans ({}) do not cover the batch ({batch})",
                    spans.len()
                ),
            });
        }
        let mut rows = Vec::with_capacity(batch);
        for (row, &(start, len)) in spans.iter().enumerate() {
            if len == 0 || start + len > seq_len {
                return Err(Error::Config {
                    message: format!(
                        "{MODEL_NAME} row span ({start}, {len}) outside the padded length {seq_len}"
                    ),
                });
            }
            let narrow_row = |t: &Tensor| -> Result<Tensor, Error> {
                t.narrow(0, row, 1)
                    .and_then(|t| t.narrow(2, start, len))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "row attention slice", e))
            };
            let (q_row, k_row, v_row) = (narrow_row(q)?, narrow_row(k)?, narrow_row(v)?);
            // Flash unavailable (CPU or unsupported dtype): the caller's
            // padding mask takes over on the eager path.
            let Some(output) = flash_attention(&q_row, &k_row, &v_row, self.scaling, len > 1)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "row flash attention", e))?
            else {
                return Ok(None);
            };
            let padded = output
                .pad_with_zeros(2, start, seq_len - len - start)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "row attention padding", e))?;
            rows.push(padded);
        }
        let refs: Vec<&Tensor> = rows.iter().collect();
        let output = Tensor::cat(&refs, 0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "row attention output", e))?;
        Ok(Some(output))
    }

    fn project_output(
        &self,
        output: &Tensor,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor, Error> {
        let output = output
            .transpose(1, 2)
            .and_then(|x| x.reshape((batch, seq_len, self.num_heads * self.head_dim)))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention output layout", e))?;
        self.o_proj
            .forward(&output)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "output projection", e))
    }

    /// Number of KV heads, for sizing the batched storage template.
    #[cfg(feature = "cuda")]
    fn attention_num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Head width, for sizing the batched storage template.
    #[cfg(feature = "cuda")]
    fn attention_head_dim(&self) -> usize {
        self.head_dim
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        self.prepare_dynamic_cache_batch(1, query_len, self.num_kv_heads, self.head_dim, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache_batch(
        &self,
        batch: usize,
        query_len: usize,
        kv_heads: usize,
        head_dim: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        let (dtype, device) = self.qkv_proj.graph_context()?;
        let template = Tensor::zeros((batch, kv_heads, query_len, head_dim), dtype, &device)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic KV template", e))?;
        self.kv_cache
            .borrow_mut()
            .initialize_storage_with_capacity(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "initialize dynamic KV", e))
    }

    /// Layout of this layer's fixed KV storage: `(batch, capacity)`, or
    /// `None` while the cache is on the organically grown eager form.
    #[cfg(feature = "cuda")]
    fn fixed_storage_layout(&self) -> Option<(usize, usize)> {
        self.kv_cache.borrow().fixed_storage_layout()
    }

    /// Shrink the fixed-capacity KV storage back to the organically grown
    /// eager form, preserving the live history. Used when a graph capture
    /// fails (nothing live yet) and at the ladder ceiling (the eager tail
    /// keeps decoding on the retained prefix).
    #[cfg(feature = "cuda")]
    fn release_dynamic_cache_batch(&self) -> Result<(), Error> {
        let (_, device) = self.qkv_proj.graph_context()?;
        // Shrink, not take: at the ladder ceiling the live history must
        // survive. A failed shrink (OOM) is a hard error: keeping the
        // graph-referenced bucket would let a later organic append
        // plain-drop it, so the page fails instead.
        match self
            .kv_cache
            .borrow_mut()
            .shrink_fixed_storage_preserving_history()
        {
            Ok(Some((k, v))) => {
                drop_and_drain(k, &device);
                drop_and_drain(v, &device);
            }
            Ok(None) => {}
            Err(error) => {
                return Err(candle_to_ocr_inference(
                    MODEL_NAME,
                    "shrink KV bucket",
                    error,
                ));
            }
        }
        Ok(())
    }

    /// Grow the fixed storage, preserving appended history. The template
    /// matches `prepare_dynamic_cache_batch`'s, so a capture at the new
    /// capacity afterwards sees the storage as already reusable instead of
    /// re-initializing it and discarding that history.
    #[cfg(feature = "cuda")]
    fn grow_dynamic_cache_batch(
        &self,
        batch: usize,
        query_len: usize,
        kv_heads: usize,
        head_dim: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        let (dtype, device) = self.qkv_proj.graph_context()?;
        let template = Tensor::zeros((batch, kv_heads, query_len, head_dim), dtype, &device)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic KV template", e))?;
        let released = self
            .kv_cache
            .borrow_mut()
            .grow_fixed_storage(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "grow dynamic KV", e))?;
        // The replaced bucket was referenced by the graph disposed before
        // this growth: release it through the drain path, not a plain drop.
        if let Some((k, v)) = released {
            let device = template.device();
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
        Ok(())
    }

    /// Batched CUDA-graph decode step: every row appends at its own
    /// device-side offset and attends over `[pad_row, start_row + query_len)`
    /// inside the shared fixed-capacity storage. The model builds the
    /// attention mask once per step from the current row bounds.
    #[cfg(feature = "cuda")]
    fn forward_dynamic_batch(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        row_starts: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<Tensor, Error> {
        let (batch, query_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batched dynamic input", e))?;
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: format!("{MODEL_NAME} batched dynamic KV storage is not initialized"),
        })?;
        drop(cache);
        let append = DynamicBatchKvAppend {
            query_len,
            batch,
            cache_len,
        };
        cache_k
            .inplace_op3(&k, row_starts, &append)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batched key cache append", e))?;
        cache_v
            .inplace_op3(&v, row_starts, &append)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batched value cache append", e))?;

        let attn = scaled_dot_product_attention_gqa(
            &q,
            &cache_k,
            &cache_v,
            Some(attention_mask),
            self.scaling,
            false,
            self.num_kv_groups,
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batched dynamic attention", e))?;
        self.project_output(&attn, batch, query_len)
    }

    /// Append to fixed KV storage and attend to the device-side live prefix.
    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (batch, query_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic attention input", e))?;
        if batch != 1 {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} CUDA-graph attention requires batch size 1, got {batch}"
                ),
            });
        }
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: format!("{MODEL_NAME} dynamic KV storage is not initialized"),
        })?;
        drop(cache);
        let append = DynamicKvAppend {
            query_len,
            cache_len,
        };
        cache_k
            .inplace_op3(&k, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic key cache append", e))?;
        cache_v
            .inplace_op3(&v, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic value cache append", e))?;

        let attn = dynamic_decode_attention(
            &q,
            &cache_k,
            &cache_v,
            query_lengths,
            kv_lengths,
            attention_mask,
            self.scaling,
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic attention", e))?;
        self.project_output(&attn, batch, query_len)
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.kv_cache.borrow().current_seq_len()
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.kv_cache
            .borrow_mut()
            .set_current_len(len)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "set dynamic KV length", e))
    }

    fn clear_cache(&self) {
        self.kv_cache.borrow_mut().reset();
    }
}

/// Intermediate-byte ceiling for chunked CPU MLP execution (CUDA stays single-pass).
const TEXT_MLP_BUDGET: usize = 256 * 1024 * 1024;

/// Masked attention in one pass; `is_causal` follows the mask's absence so
/// mask-less callers get the kernel's causal flag.
fn attention_masked_single(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: Option<&Tensor>,
    scaling: f64,
    num_kv_groups: usize,
) -> Result<Tensor, Error> {
    crate::runtime::attention::speculative_decode_attention(
        q,
        k,
        v,
        attention_mask,
        scaling,
        attention_mask.is_none(),
        num_kv_groups,
    )
    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "grouped-query attention", e))
}

/// Query-chunked masked attention. The caller's mask is narrowed along the
/// query axis per chunk; a mask-less single-row causal prefill builds each
fn attention_masked_chunked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: Option<&Tensor>,
    scaling: f64,
    num_kv_groups: usize,
) -> Result<Tensor, Error> {
    const MASKED_ATTN_CHUNK: usize = 1024;
    // Layout is (batch, heads, seq, head_dim): the head count is dim 1.
    let (batch, num_heads, seq_len) = q
        .dims4()
        .map(|(batch, heads, seq_len, _)| (batch, heads, seq_len))
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention shape", e))?;
    if attention_mask.is_none() && batch != 1 {
        return Err(Error::Config {
            message: format!(
                "{MODEL_NAME} causal chunked attention requires batch size 1, got {batch}"
            ),
        });
    }
    // The chunk shrinks by scratch budget on page-scale sequences: a
    // 1024-row chunk of a 16K-token page would materialize a ~1 GiB F32
    // score matrix per chunk. Sequences short enough for the full 1024
    // keep it, so behavior below that scale is unchanged.
    let chunk_size = crate::runtime::attention::attention_query_chunk(
        num_heads,
        seq_len,
        crate::runtime::attention::ATTENTION_CHUNK_SCRATCH_BUDGET,
    )
    .min(MASKED_ATTN_CHUNK);
    attention_masked_chunked_with_chunk(q, k, v, attention_mask, scaling, num_kv_groups, chunk_size)
}

/// Explicit-chunk form of `attention_masked_chunked`: production always
/// goes through the wrapper above (which sizes the chunk from the shared
/// scratch budget); tests pass a tiny chunk so the loop is reachable at
/// millisecond scale.
fn attention_masked_chunked_with_chunk(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: Option<&Tensor>,
    scaling: f64,
    num_kv_groups: usize,
    chunk_size: usize,
) -> Result<Tensor, Error> {
    let seq_len = q.dim(2)?;
    let mut chunks = Vec::with_capacity(seq_len.div_ceil(chunk_size));
    let mut start = 0usize;
    while start < seq_len {
        let len = (seq_len - start).min(chunk_size);
        let q_chunk = q.narrow(2, start, len)?;
        let mask_chunk = match attention_mask {
            Some(mask) => Some(mask.narrow(2, start, len)?),
            None => {
                // Causal single-row prefill: the query chunk may only see
                // its prefix, so narrow K/V to `start + len` — the dropped
                // columns sit behind the causal mask (-inf) and contribute
                // exactly zero, keeping the result bit-identical.
                let visible = start + len;
                Some(create_causal_mask(len, visible, q.dtype(), q.device())?)
            }
        };
        // The caller's mask already hides columns; keep the full K/V.
        // The causal path narrows K/V to the visible prefix — the dropped
        // columns sit behind the causal mask (-inf) and contribute exactly
        // zero, so the result stays bit-identical.
        let (k_chunk, v_chunk) = if attention_mask.is_some() {
            (k, v)
        } else {
            (&k.narrow(2, 0, start + len)?, &v.narrow(2, 0, start + len)?)
        };
        chunks.push(scaled_dot_product_attention_gqa(
            &q_chunk,
            k_chunk,
            v_chunk,
            mask_chunk.as_ref(),
            scaling,
            false,
            num_kv_groups,
        )?);
        start += len;
    }
    let refs: Vec<&Tensor> = chunks.iter().collect();
    Tensor::cat(&refs, 2).map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention chunks", e))
}

#[derive(Debug)]
struct DecoderLayer {
    attention: Qwen3Attention,
    mlp: SwiGluMlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl DecoderLayer {
    fn load(
        cfg: &Qwen3VlTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        Ok(Self {
            attention: Qwen3Attention::load(cfg, vb.pp("self_attn"), quant)?,
            mlp: SwiGluMlp::load_quantized(
                cfg.hidden_size,
                cfg.intermediate_size,
                quant,
                vb.pp("mlp"),
            )
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load MLP", e))?,
            input_layernorm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load input_layernorm", e))?,
            post_attention_layernorm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load post_attention_layernorm", e))?,
        })
    }

    fn finish(&self, residual: &Tensor, mixed: &Tensor) -> Result<Tensor, Error> {
        let (residual, normalized) =
            residual_rms_norm(residual, mixed, &self.post_attention_layernorm)?;
        let mlp = self.mlp.forward_with_budget(&normalized, TEXT_MLP_BUDGET)?;
        (&residual + &mlp).map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MLP residual", e))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        row_spans: Option<&[(usize, usize)]>,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let normalized = self.input_layernorm.forward(hidden_states)?;
        let mixed = self
            .attention
            .forward(&normalized, cos, sin, attention_mask, row_spans)?;
        self.finish(&residual, &mixed)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let normalized = self.input_layernorm.forward(hidden_states)?;
        let mixed = self.attention.forward_dynamic(
            &normalized,
            cos,
            sin,
            query_lengths,
            kv_lengths,
            attention_mask,
        )?;
        self.finish(&residual, &mixed)
    }

    /// Number of KV heads, for sizing the batched storage template.
    #[cfg(feature = "cuda")]
    fn attention_num_kv_heads(&self) -> usize {
        self.attention.attention_num_kv_heads()
    }

    /// Head width, for sizing the batched storage template.
    #[cfg(feature = "cuda")]
    fn attention_head_dim(&self) -> usize {
        self.attention.attention_head_dim()
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache_batch(
        &self,
        batch: usize,
        query_len: usize,
        kv_heads: usize,
        head_dim: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        self.attention
            .prepare_dynamic_cache_batch(batch, query_len, kv_heads, head_dim, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn grow_dynamic_cache_batch(
        &self,
        batch: usize,
        query_len: usize,
        kv_heads: usize,
        head_dim: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        self.attention
            .grow_dynamic_cache_batch(batch, query_len, kv_heads, head_dim, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn release_dynamic_cache_batch(&self) -> Result<(), Error> {
        self.attention.release_dynamic_cache_batch()
    }

    #[cfg(feature = "cuda")]
    fn fixed_storage_layout(&self) -> Option<(usize, usize)> {
        self.attention.fixed_storage_layout()
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic_batch(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        row_starts: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let normalized = self.input_layernorm.forward(hidden_states)?;
        let mixed = self.attention.forward_dynamic_batch(
            &normalized,
            cos,
            sin,
            row_starts,
            attention_mask,
        )?;
        self.finish(&residual, &mixed)
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        self.attention.prepare_dynamic_cache(query_len, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.attention.set_kv_cache_len(len)
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.attention.kv_cache_len()
    }

    fn clear_cache(&self) {
        self.attention.clear_cache();
    }
}

/// Interleaved-MRoPE axis per rotary dimension: frequencies cycle T/H/W in
/// steps of three, keeping the tail (past `h_limit`/`w_limit`) on the
/// temporal axis. Mirrors `Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope`.
pub(crate) fn interleaved_axis_ids(rotary_dim: usize, mrope_section: &[usize]) -> Vec<u32> {
    let half = rotary_dim / 2;
    let h_limit = mrope_section[1] * 3;
    let w_limit = mrope_section[2] * 3;
    (0..rotary_dim)
        .map(|dimension| {
            let freq_idx = dimension % half;
            if freq_idx % 3 == 1 && freq_idx < h_limit {
                1
            } else if freq_idx % 3 == 2 && freq_idx < w_limit {
                2
            } else {
                0
            }
        })
        .collect()
}

/// Visual features tapped from the vision tower, to be added to the
/// image-token hidden states of the first `embeds.len()` decoder layers.
/// `image_spans` carries one contiguous image-token `(start, len)` span per
/// batch row; `embeds[layer]` concatenates the rows' feature maps in row
/// order, so rows may have different span lengths (different image grids).
#[derive(Debug, Clone)]
pub(crate) struct DeepstackVisualEmbeds {
    pub image_spans: Vec<(usize, usize)>,
    pub embeds: Vec<Tensor>,
}

/// Interleaved M-RoPE tables (`Qwen3VLTextRotaryEmbedding`, also used by
/// Qwen3.5 over its partial rotary width): multi-axis cos/sin reduced to
/// `(batch, seq, rotary_dim)` by taking each channel from its
/// [`interleaved_axis_ids`] axis.
#[derive(Debug, Clone)]
pub(crate) struct InterleavedMropeEmbedding {
    rotary: RotaryEmbedding,
    axis_ids: Tensor,
    model_name: &'static str,
}

impl InterleavedMropeEmbedding {
    pub(crate) fn new(
        rotary_dim: usize,
        rope_theta: f64,
        mrope_section: &[usize],
        model_name: &'static str,
        device: &Device,
    ) -> Result<Self, Error> {
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(Error::Config {
                message: format!("{model_name}: invalid rotary dimension {rotary_dim}"),
            });
        }
        let half = rotary_dim / 2;
        if mrope_section.len() != 3 || mrope_section.iter().sum::<usize>() != half {
            return Err(Error::Config {
                message: format!(
                    "{model_name}: mrope_section {mrope_section:?} must be three sections summing to rotary_dim/2 ({half})"
                ),
            });
        }
        let rotary = RotaryEmbedding::new_multi_axis(rotary_dim, rope_theta, 3, device)?;
        let axis_ids = Tensor::from_vec(
            interleaved_axis_ids(rotary_dim, mrope_section),
            (1, 1, rotary_dim, 1),
            device,
        )
        .map_err(|e| candle_to_ocr_inference(model_name, "create mRoPE axis map", e))?;
        Ok(Self {
            rotary,
            axis_ids,
            model_name,
        })
    }

    pub(crate) fn forward(
        &self,
        position_ids: &Tensor,
        dtype: DType,
    ) -> Result<(Tensor, Tensor), Error> {
        if position_ids.dims().first() == Some(&3) && position_ids.stride()[0] == 0 {
            return self.scalar_angles(&position_ids.narrow(0, 0, 1)?, dtype);
        }
        let (cos, sin) = self.rotary.forward_multi_axis(position_ids, dtype)?;
        Ok((self.select_axes(&cos)?, self.select_axes(&sin)?))
    }

    /// Generation supplies a broadcast view, so equality of the three axes
    /// is known from the layout. Dense callers can also replay when all axes
    /// agree. A genuinely multimodal position needs the eager three-axis path.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn copy_decode_position(dst: &Tensor, ids: &Tensor) -> candle_core::Result<bool> {
        if ids.dims() != [3, dst.dim(1)?, 1] {
            return Ok(false);
        }
        if ids.stride()[0] != 0 {
            let planes = ids.squeeze(2)?.to_vec2::<i64>()?;
            if planes[0] != planes[1] || planes[0] != planes[2] {
                return Ok(false);
            }
        }
        dst.slice_set(&ids.narrow(0, 0, 1)?.contiguous()?, 0, 0)?;
        Ok(true)
    }

    /// Text generation uses the same position on all three axes for each row.
    pub(crate) fn scalar_angles(
        &self,
        positions: &Tensor,
        dtype: DType,
    ) -> Result<(Tensor, Tensor), Error> {
        let RotaryEmbedding::Dynamic { inv_freq, .. } = &self.rotary;
        let freqs = positions
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .unsqueeze(2)?
            .broadcast_mul(inv_freq)?;
        let emb = Tensor::cat(&[&freqs, &freqs], 2)?;
        Ok((emb.cos()?.to_dtype(dtype)?, emb.sin()?.to_dtype(dtype)?))
    }

    /// Reduce `(3, batch, seq, rotary_dim)` to `(batch, seq, rotary_dim)` by
    /// gathering each dimension's angle from its interleaved axis.
    fn select_axes(&self, values: &Tensor) -> Result<Tensor, Error> {
        let model_name = self.model_name;
        let (_, batch, seq_len, rotary_dim) = values
            .dims4()
            .map_err(|e| candle_to_ocr_inference(model_name, "mRoPE tensor shape", e))?;
        let values = values
            .permute((1, 2, 3, 0))
            .and_then(|values| values.contiguous())
            .map_err(|e| candle_to_ocr_inference(model_name, "mRoPE axis layout", e))?;
        let axis_ids = self
            .axis_ids
            .expand((batch, seq_len, rotary_dim, 1))
            .and_then(|axis_ids| axis_ids.contiguous())
            .map_err(|e| candle_to_ocr_inference(model_name, "expand mRoPE axis map", e))?;
        values
            .gather(&axis_ids, 3)
            .and_then(|values| values.squeeze(3))
            .map_err(|e| candle_to_ocr_inference(model_name, "select mRoPE axes", e))
    }
}

/// Inputs the batched decode graph captures. `row_starts` and `pad_bounds`
/// are pinned-backed device buffers rewritten before every replay, so a
/// reused graph never masks with the previous batch's offsets or pads.
#[cfg(feature = "cuda")]
struct BatchDecodeGraphInputs {
    hidden: Tensor,
    positions: Tensor,
    row_starts: CudaGraphPerRowU32,
    /// Static [0, cache_len) slot positions; a capture-time constant the
    /// append kernel indexes with, retained here for the graph's lifetime.
    kv_positions: Tensor,
    pad_bounds: CudaGraphPerRowU32,
    /// The LM head read inside the captured region.
    lm_head: LinearLayer,
}

#[cfg(feature = "cuda")]
impl DecoderGraphInputs for BatchDecodeGraphInputs {
    fn dispose(self, device: &Device) {
        let Self {
            hidden,
            positions,
            row_starts,
            kv_positions,
            pad_bounds,
            lm_head,
        } = self;
        drop_and_drain(row_starts, device);
        drop_and_drain(pad_bounds, device);
        drop_and_drain(positions, device);
        drop_and_drain(hidden, device);
        drop_and_drain(kv_positions, device);
        drop_and_drain(lm_head, device);
    }
}

/// The captured single-row graph plus its ladder ceiling: the framework
/// records the bucket (`cache_len`), and `ceiling` bounds the ladder's
/// growth when a generation outgrows the bucket.
#[cfg(feature = "cuda")]
struct SingleRowDecodeGraph {
    graph: DecoderCudaGraph<CudaGraphInputs>,
    ceiling: usize,
}

#[cfg(feature = "cuda")]
impl DisposableGraph for SingleRowDecodeGraph {
    fn dispose(self) {
        self.graph.dispose();
    }
}

/// The captured batch graph plus its batch width and ladder ceiling.
#[cfg(feature = "cuda")]
struct BatchedDecodeGraph {
    graph: DecoderCudaGraph<BatchDecodeGraphInputs>,
    batch: usize,
    ceiling: usize,
}

#[cfg(feature = "cuda")]
impl DisposableGraph for BatchedDecodeGraph {
    fn dispose(self) {
        self.graph.dispose();
    }
}

pub(crate) struct Qwen3VlTextModel {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    decode_graph: GraphSlot<SingleRowDecodeGraph>,
    #[cfg(feature = "cuda")]
    batch_decode_graph: GraphSlot<BatchedDecodeGraph>,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    rotary_emb: InterleavedMropeEmbedding,
    // Must stay the last field: it drops last and drains CUDA errors the
    // other fields' frees may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

impl Qwen3VlTextModel {
    pub(crate) fn configure_kv_quantization(&mut self, mode: crate::KvCacheQuantization) {
        #[cfg(feature = "cuda")]
        if mode == crate::KvCacheQuantization::Q8 {
            self.set_cuda_graphs(false);
        }
        for layer in &mut self.layers {
            layer
                .attention
                .kv_cache
                .get_mut()
                .configure_quantization(mode);
        }
    }

    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
            // A later builder call must not restore graphs backed by dense KV.
            let enabled = enabled
                && self
                    .layers
                    .first()
                    .is_none_or(|layer| layer.attention.kv_cache.borrow().allows_dense_graphs());
            self.cuda_graphs = enabled;
            if !enabled {
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    /// Double the single-row decode bucket, preserving appended history.
    #[cfg(feature = "cuda")]
    fn grow_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        self.grow_dynamic_cache_batch(1, query_len, cache_len)
    }

    /// Free graphs and fixed-capacity KV storage that cannot serve the
    /// incoming request: a single-row request cannot reuse a batch graph
    /// (and vice versa), and a batch request of a different width cannot
    /// reuse the captured batch graph. Their preallocated buckets would
    /// otherwise sit in memory through image preprocessing and vision
    /// encoding — the next prepare only replaces them after both — and
    /// competing allocations can OOM there. Compatible storage stays.
    #[cfg(feature = "cuda")]
    pub(crate) fn release_incompatible_fixed_storage(
        &self,
        request_batch: Option<usize>,
        expected_cache_len: Option<usize>,
    ) -> Result<(), Error> {
        // The storage layout is authoritative: graphs can disappear while
        // their fixed KV survives (the bucket-ceiling eager fallback), so
        // storage without a matching graph is released unconditionally.
        let Some((storage_batch, storage_cap)) = self
            .layers
            .first()
            .and_then(|layer| layer.fixed_storage_layout())
        else {
            return Ok(());
        };
        let compatible = match (request_batch, expected_cache_len) {
            // Unknown bucket: be conservative, release.
            (_, None) => false,
            // Single-page request: only single-row storage backed by a
            // live single-row graph of this bucket is reusable.
            (None, Some(expected)) => {
                storage_batch == 1
                    && storage_cap == expected
                    && self
                        .decode_graph
                        .borrow()
                        .as_ref()
                        .is_some_and(|graph| graph.graph.cache_len == expected)
            }
            // Batch request: only same-width storage backed by a live
            // batch graph of the same width and bucket is reusable.
            (Some(width), Some(expected)) => {
                self.batch_decode_graph
                    .borrow()
                    .as_ref()
                    .is_some_and(|graph| graph.batch == width && graph.graph.cache_len == expected)
                    && storage_batch == width
                    && storage_cap == expected
            }
        };
        if !compatible {
            self.recover_failed_capture()?;
        }
        Ok(())
    }

    /// Tear down everything a failed capture left behind — both graphs
    /// (never installed, but cheap to drop) and every layer's
    /// preallocated fixed-capacity KV storage — so the eager fallback runs
    /// with the memory it needs.
    #[cfg(feature = "cuda")]
    pub(crate) fn recover_failed_capture(&self) -> Result<(), Error> {
        self.invalidate_cuda_graph();
        self.invalidate_batch_cuda_graph();
        self.release_dynamic_caches()
    }

    /// Free every layer's fixed-capacity KV storage after a failed graph
    /// capture, before the eager fallback runs: the fallback exists for
    /// low-memory situations, and the preallocated buckets would only
    /// starve it.
    #[cfg(feature = "cuda")]
    fn release_dynamic_caches(&self) -> Result<(), Error> {
        for layer in &self.layers {
            layer.release_dynamic_cache_batch()?;
        }
        drain_cuda_context_errors(self.embed_tokens.embeddings().device());
        Ok(())
    }

    /// Double the batched decode bucket, preserving appended history.
    #[cfg(feature = "cuda")]
    fn grow_dynamic_cache_batch(
        &self,
        batch: usize,
        query_len: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        let kv_heads = self
            .layers
            .first()
            .map(|layer| layer.attention_num_kv_heads())
            .unwrap_or(1);
        let head_dim = self
            .layers
            .first()
            .map(|layer| layer.attention_head_dim())
            .unwrap_or(1);
        for layer in &self.layers {
            layer.grow_dynamic_cache_batch(batch, query_len, kv_heads, head_dim, cache_len)?;
        }
        Ok(())
    }

    pub(crate) fn load(
        cfg: &Qwen3VlTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load token embeddings", e))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for index in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(
                cfg,
                vb.pp(format!("layers.{index}")),
                quant,
            )?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load final norm", e))?;
        let rotary_emb = InterleavedMropeEmbedding::new(
            cfg.head_dim,
            cfg.rope_theta(),
            cfg.mrope_section(),
            MODEL_NAME,
            vb.device(),
        )?;

        #[cfg(feature = "cuda")]
        let _drain_guard = CudaGraphDrainGuard::new(vb.device());
        Ok(Self {
            #[cfg(feature = "cuda")]
            cuda_graphs: true,
            #[cfg(feature = "cuda")]
            quantization: quant,
            #[cfg(feature = "cuda")]
            decode_graph: GraphSlot::default(),
            #[cfg(feature = "cuda")]
            batch_decode_graph: GraphSlot::default(),
            embed_tokens,
            layers,
            norm,
            rotary_emb,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    pub(crate) fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "token embedding", e))
    }

    /// The token embedding matrix, used as the tied output projection.
    pub(crate) fn token_embedding_weight(&self) -> Tensor {
        self.embed_tokens.embeddings().clone()
    }

    pub(crate) fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        deepstack: Option<&DeepstackVisualEmbeds>,
        attention_mask: Option<&Tensor>,
        row_spans: Option<&[(usize, usize)]>,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self
            .rotary_emb
            .forward(position_ids, inputs_embeds.dtype())?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if deepstack.is_none()
            && attention_mask.is_none()
            && row_spans.is_none()
            && crate::runtime::metal::compact_half_rows(inputs_embeds)
        {
            return crate::runtime::metal::norm_add::swiglu_layers(
                inputs_embeds,
                &self.layers,
                &self.norm,
                crate::runtime::metal::norm_add::NextNorm::Standalone,
                |layer| {
                    (
                        &layer.input_layernorm,
                        &layer.post_attention_layernorm,
                        &layer.mlp,
                    )
                },
                |_, layer, x| layer.attention.forward(x, &cos, &sin, None, None),
            );
        }
        let mut hidden_states = inputs_embeds.clone();
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden_states = layer.forward(&hidden_states, &cos, &sin, attention_mask, row_spans)?;
            if let Some(deepstack) = deepstack
                && layer_index < deepstack.embeds.len()
            {
                hidden_states = add_deepstack(hidden_states, deepstack, layer_index)?;
            }
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "final norm", e))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
        kv_positions: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self
            .rotary_emb
            .scalar_angles(position_ids, inputs_embeds.dtype())?;
        let mask = dynamic_decode_mask(kv_positions, kv_lengths, inputs_embeds.dtype())?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states = layer.forward_dynamic(
                &hidden_states,
                &cos,
                &sin,
                query_lengths,
                kv_lengths,
                mask.as_ref(),
            )?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "final norm", e))
    }

    /// Batched graph decode step: rotary comes from `position_ids` in-graph,
    /// per-row offsets from `row_starts`.
    #[cfg(feature = "cuda")]
    fn forward_dynamic_batch(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        row_starts: &Tensor,
        kv_positions: &Tensor,
        pad_bounds: &Tensor,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self
            .rotary_emb
            .scalar_angles(position_ids, inputs_embeds.dtype())?;
        let (batch, query_len, _) = inputs_embeds
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batched dynamic input", e))?;
        // Live span per row: [pad_row, start_row + query_len). Both bounds
        // are device tensors, so nothing uploads during replay.
        let ends = row_starts
            .reshape((batch, 1, 1))?
            .affine(1.0, query_len as f64)?
            .unsqueeze(2)?;
        let after_pad = kv_positions.broadcast_ge(pad_bounds)?;
        let before_end = kv_positions.broadcast_lt(&ends)?;
        let live = after_pad.broadcast_mul(&before_end)?;
        // masked_score stays finite in F16: 1e9 saturates to -inf there,
        // and 0 * inf - inf is exactly the all-NaN row this mask exists to
        // prevent.
        let fill = masked_score(inputs_embeds.dtype());
        let mask = live.to_dtype(inputs_embeds.dtype())?.affine(-fill, fill)?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states =
                layer.forward_dynamic_batch(&hidden_states, &cos, &sin, row_starts, &mask)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "final norm", e))
    }

    /// Capture the batched decode graph for one batch width. The layout
    /// change replaces the per-layer KV storage, so any single-row graph is
    /// invalidated first. Region decoding (`ladder`) starts the bucket just
    /// past the prompt and grows it on demand; page decoding pins the
    /// legacy declared-maximum bucket, reproducing the reference numerics.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_batch_ar_cuda_graph(
        &self,
        batch: usize,
        prompt_len: usize,
        max_new_tokens: usize,
        pad_lens: &[usize],
        lm_head: &LinearLayer,
        ladder: bool,
    ) -> Result<(), Error> {
        // Single-token budgets run eager, like the single-row entry: the
        // generation takes no decode step, so the capture and its fixed
        // buckets would go unused.
        if max_new_tokens <= 1 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs
            || !crate::runtime::decoder_graph::supports_graph_rows(self.quantization, batch)
            || !lm_head.supports_cuda_graph(batch)
        {
            self.invalidate_cuda_graph();
            self.invalidate_batch_cuda_graph();
            return Ok(());
        }
        if self.embed_tokens.embeddings().device().is_cuda()
            && matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            let ceiling = WEVISDOC_DECODE_CACHE_LEN;
            let Some(cache_len) = (if ladder {
                prompt_decode_bucket(prompt_len, ceiling)
            } else {
                decoder_cache_capacity(prompt_len, max_new_tokens, ceiling)
            }) else {
                // The following batch prefill reinitializes the shared KV
                // storage, so the single-row graph must go with the batch
                // graph — same reasoning as the single-row fallback below.
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                return Ok(());
            };
            // Reuse is sound only because every batch-dependent graph input
            // is rewritten before replay: hidden states, positions, row
            // starts, and the pad bounds behind the attention mask. What
            // stays baked in is a function of (batch, cache_len) alone.
            // The bucket must match exactly: a wider graph would scan past
            // the padding mask for the whole generation, which is the cost
            // the ladder exists to avoid.
            let reusable = self
                .batch_decode_graph
                .borrow()
                .as_ref()
                .is_some_and(|graph| graph.batch == batch && graph.graph.cache_len == cache_len);
            if reusable {
                return Ok(());
            }
            self.invalidate_cuda_graph();
            self.invalidate_batch_cuda_graph();
            if let Err(error) =
                self.capture_batch_cuda_graph(batch, cache_len, ceiling, pad_lens, lm_head, 0)
            {
                tracing::warn!(
                    "{MODEL_NAME} batch graph capture failed: {error}; continuing eager"
                );
                self.recover_failed_capture()?;
            }
        }
        let _ = (prompt_len, max_new_tokens, pad_lens, lm_head, ladder);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_batch_cuda_graph(
        &self,
        batch: usize,
        cache_len: usize,
        ceiling: usize,
        pad_lens: &[usize],
        lm_head: &LinearLayer,
        append_slot: usize,
    ) -> Result<(), Error> {
        if self.batch_decode_graph.is_some() {
            return Ok(());
        }
        if pad_lens.len() != batch {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} batch graph needs {batch} padding lengths, got {}",
                    pad_lens.len()
                ),
            });
        }
        let Device::Cuda(_) = self.embed_tokens.embeddings().device() else {
            return Ok(());
        };
        if append_slot >= cache_len {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} batch graph append slot {append_slot} outside bucket {cache_len}"
                ),
            });
        }
        let query_len = 1;
        let kv_heads = self
            .layers
            .first()
            .map(|layer| layer.attention_num_kv_heads())
            .unwrap_or(1);
        let head_dim = self
            .layers
            .first()
            .map(|layer| layer.attention_head_dim())
            .unwrap_or(1);
        for layer in &self.layers {
            layer.prepare_dynamic_cache_batch(batch, query_len, kv_heads, head_dim, cache_len)?;
        }
        let hidden_size = self
            .embed_tokens
            .embeddings()
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batch graph hidden size", e))?;
        let device = self.embed_tokens.embeddings().device().clone();
        let hidden_input = Tensor::zeros(
            (batch, query_len, hidden_size),
            self.embed_tokens.embeddings().dtype(),
            &device,
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batch graph hidden input", e))?;
        let position_input = Tensor::zeros((1, batch, query_len), DType::I64, &device)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batch graph position input", e))?;
        let row_starts = CudaGraphPerRowU32::new(&[batch], &device)
            .map_err(|e| cuda_graph_error(MODEL_NAME, "batch graph row starts", e))?;
        // Warm and captured runs append at `append_slot`: 0 for a fresh
        // capture, the live history length when a grown bucket is
        // re-captured mid-generation, so the warmup never overwrites
        // preserved KV entries.
        row_starts
            .update(&vec![append_slot as u32; batch])
            .map_err(|e| cuda_graph_error(MODEL_NAME, "seed batch graph row starts", e))?;
        let kv_positions =
            Tensor::arange(0u32, cache_len as u32, &device)?.reshape((1, 1, 1, cache_len))?;
        // Padded-span bounds live in a pinned-backed device buffer so every
        // batch rewrites them before replay; a capture-time constant here is
        // what let a reused graph mask with the previous batch's pads.
        let pad_bounds = CudaGraphPerRowU32::new(&[batch, 1, 1, 1], &device)
            .map_err(|e| cuda_graph_error(MODEL_NAME, "batch graph pad bounds", e))?;
        let pads: Vec<u32> = pad_lens
            .iter()
            .map(|&pad| {
                u32::try_from(pad).map_err(|_| Error::Config {
                    message: format!("{MODEL_NAME} batch graph pad {pad} exceeds u32"),
                })
            })
            .collect::<Result<Vec<u32>, Error>>()?;
        pad_bounds
            .update(&pads)
            .map_err(|e| cuda_graph_error(MODEL_NAME, "seed batch graph pad bounds", e))?;
        let inputs = BatchDecodeGraphInputs {
            hidden: hidden_input,
            positions: position_input,
            row_starts,
            kv_positions,
            pad_bounds,
            lm_head: lm_head.clone(),
        };
        let graph = capture_decoder_graph(
            &device,
            MODEL_NAME,
            self,
            inputs,
            Self::batch_decode_graph_body,
            cache_len,
        )?;
        self.clear_cache();
        self.batch_decode_graph.replace(BatchedDecodeGraph {
            graph,
            batch,
            ceiling,
        });
        Ok(())
    }

    /// Captured region of the batched decode graph: one padded batch decode
    /// step plus the LM head. The row offsets and pad bounds are bundle
    /// buffers, so replays rewrite them in place.
    #[cfg(feature = "cuda")]
    fn batch_decode_graph_body(
        this: &Self,
        inputs: &BatchDecodeGraphInputs,
    ) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic_batch(
            &inputs.hidden,
            &inputs.positions,
            inputs.row_starts.tensor(),
            &inputs.kv_positions,
            inputs.pad_bounds.tensor(),
        )?;
        let logits = this.project_logits_batch(&hidden, &inputs.lm_head)?;
        Ok(vec![logits])
    }

    #[cfg(feature = "cuda")]
    fn replay_batch_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        rows: BatchDecodeRows<'_>,
        max_kv_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<Option<Tensor>, Error> {
        if self.batch_decode_graph.is_none() {
            return Ok(None);
        }
        let overflow = {
            let captured_ref = self.batch_decode_graph.borrow();
            captured_ref
                .as_ref()
                .is_some_and(|captured| max_kv_len > captured.graph.cache_len)
        };
        if overflow {
            let (batch, cache_len, ceiling) = {
                let captured_ref = self.batch_decode_graph.borrow();
                let captured = captured_ref.as_ref().expect("overflow implies Some");
                (captured.batch, captured.graph.cache_len, captured.ceiling)
            };
            let Some(next) = next_decode_bucket(cache_len, ceiling) else {
                // Ladder ceiling: the rest of this generation decodes eager,
                // whose append path grows the storage organically. The
                // retiring graphs referenced the fixed buckets: shrink them
                // back to organic storage now, so that later growth never
                // plain-drops graph-referenced memory.
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                self.release_dynamic_caches()?;
                return Ok(None);
            };
            // Grow the fixed bucket and re-capture. Appended history is
            // preserved, and the re-captured graph warms up appending at
            // the live end of the sequence (`max_kv_len - 1`), so the
            // warmup cannot overwrite real KV entries. Graphs are disposed
            // before the storage move: both hold pointers into it.
            self.invalidate_cuda_graph();
            self.invalidate_batch_cuda_graph();
            let pads: Vec<usize> = rows.pad_lens.iter().map(|&pad| pad as usize).collect();
            if let Err(error) = self.grow_dynamic_cache_batch(batch, 1, next) {
                // Growing the fixed buckets failed — possibly midway, with
                // some layers on the new bucket and the rest on the old
                // one. Both hold the live KV up to kv_len - 1, and the
                // eager append path grows each layer organically from
                // wherever it sits. Only the graphs are dropped.
                tracing::warn!(
                    "{MODEL_NAME} batch KV growth to bucket {next} failed: {error}; continuing eager"
                );
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                return Ok(None);
            }
            if let Err(error) =
                self.capture_batch_cuda_graph(batch, next, ceiling, &pads, lm_head, max_kv_len - 1)
            {
                tracing::warn!(
                    "{MODEL_NAME} batch graph re-capture at bucket {next} failed: {error}; continuing eager"
                );
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                return Ok(None);
            }
        }
        let captured_ref = self.batch_decode_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if inputs_embeds.shape() != captured.graph.inputs.hidden.shape()
            || !InterleavedMropeEmbedding::copy_decode_position(
                &captured.graph.inputs.positions,
                position_ids,
            )?
        {
            return Ok(None);
        }
        captured
            .graph
            .inputs
            .hidden
            .slice_set(inputs_embeds, 0, 0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "copy batch graph hidden", e))?;
        captured
            .graph
            .inputs
            .row_starts
            .update(rows.row_starts)
            .map_err(|e| cuda_graph_error(MODEL_NAME, "update batch graph row starts", e))?;
        captured
            .graph
            .inputs
            .pad_bounds
            .update(rows.pad_lens)
            .map_err(|e| cuda_graph_error(MODEL_NAME, "update batch graph pad bounds", e))?;
        captured
            .graph
            .graph
            .launch()
            .map_err(|e| cuda_graph_error(MODEL_NAME, "launch batch decoder graph", e))?;
        for layer in &self.layers {
            layer.set_kv_cache_len(max_kv_len)?;
        }
        // Owned copy: a later replay overwrites the captured output
        // buffer, and callers may hold the logits past it.
        Ok(Some(captured.graph.outputs[0].copy().map_err(|e| {
            candle_to_ocr_inference(MODEL_NAME, "copy batch graph logits", e)
        })?))
    }

    /// One batched decode step at `position_ids`; returns `(batch, vocab)`
    /// logits. `rows` carries the batch's per-row write offsets and
    /// left-padding lengths — the graph mask is refreshed from them before
    /// replay. Falls back to the eager masked path when no graph fits.
    #[cfg(feature = "cuda")]
    pub(crate) fn forward_decode_logits_batch(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        rows: BatchDecodeRows<'_>,
        max_kv_len: usize,
        attention_mask: Option<&Tensor>,
        lm_head: &LinearLayer,
    ) -> Result<Tensor, Error> {
        // The captured graph masks padding internally, so replay takes
        // priority; the caller's mask only serves the eager fallback.
        if let Some(logits) =
            self.replay_batch_cuda_graph(inputs_embeds, position_ids, rows, max_kv_len, lm_head)?
        {
            return Ok(logits);
        }
        let hidden = self.forward(inputs_embeds, position_ids, None, attention_mask, None)?;
        self.project_logits_batch(&hidden, lm_head)
    }

    #[cfg(feature = "cuda")]
    fn project_logits_batch(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.squeeze(1))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batch decode LM head", e))
    }

    #[cfg(feature = "cuda")]
    fn invalidate_batch_cuda_graph(&self) {
        self.batch_decode_graph.clear();
    }

    fn project_logits(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.i((0, 0, ..)))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "decode LM head", e))
    }

    /// One decode step at `position_ids`; batch rows beyond the first
    /// require `attention_mask`.
    pub(crate) fn forward_decode_logits(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        lm_head: &LinearLayer,
    ) -> Result<Tensor, Error> {
        #[cfg(feature = "cuda")]
        if attention_mask.is_none() {
            let kv_len = self.kv_cache_len().saturating_add(1);
            if let Some(logits) =
                self.replay_cuda_graph(inputs_embeds, position_ids, kv_len, lm_head)?
            {
                return Ok(logits);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, None, attention_mask, None)?;
        self.project_logits(&hidden, lm_head)
    }

    /// Capture the batch-1 single-token decode graph when eligible.
    /// Region decoding (`ladder`) starts the bucket just past the prompt
    /// and grows it on demand; page decoding pins the legacy
    /// declared-maximum bucket, reproducing the reference numerics.
    pub(crate) fn prepare_ar_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
        lm_head: &LinearLayer,
        ladder: bool,
    ) -> Result<(), Error> {
        // A single-token generation takes no decode step at all (the one
        // token comes from the prefill's own logits), so a captured graph
        // — and above all its fixed-bucket preallocation — would sit
        // unused: run it eager. A live graph this request can still reuse
        // stays put and replays in the decode call.
        if max_new_tokens <= 1 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs {
            // The gate removes every graph, not just this path's: a live
            // batch graph would keep replaying against KV storage the
            // single-row layout no longer matches.
            #[cfg(feature = "cuda")]
            {
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
            }
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if self.embed_tokens.embeddings().device().is_cuda()
            && matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            let ceiling = WEVISDOC_DECODE_CACHE_LEN;
            let Some(cache_len) = (if ladder {
                prompt_decode_bucket(prompt_len, ceiling)
            } else {
                decoder_cache_capacity(prompt_len, max_new_tokens, ceiling)
            }) else {
                // Eager fallback: the prompt alone does not fit the largest
                // bucket, so no graph may stay alive over it.
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                return Ok(());
            };
            // Reuse within one doubling: region sweeps visit nearby prompt
            // sizes, and re-capturing per region costs more than the wider
            // scan. Anything further out re-captures, keeping the scan
            // proportional to the prompt.
            let reusable = self.decode_graph.borrow().as_ref().is_some_and(|graph| {
                graph.graph.cache_len >= cache_len && graph.graph.cache_len < cache_len * 2
            });
            if reusable {
                return Ok(());
            }
            self.invalidate_cuda_graph();
            self.invalidate_batch_cuda_graph();
            if let Err(error) = self.capture_cuda_graph(cache_len, ceiling, lm_head, 0) {
                // The graph is only an optimization: a failed capture (a KV
                // preallocation that outgrew free memory, say) continues
                // eager right here, so no caller can forget the fallback.
                tracing::warn!(
                    "{MODEL_NAME} decoder graph capture failed: {error}; continuing eager"
                );
                self.recover_failed_capture()?;
            }
        }
        let _ = (prompt_len, max_new_tokens, lm_head, ladder);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_graph(
        &self,
        cache_len: usize,
        ceiling: usize,
        lm_head: &LinearLayer,
        append_slot: usize,
    ) -> Result<(), Error> {
        if self.decode_graph.is_some() {
            return Ok(());
        }
        let Device::Cuda(_) = self.embed_tokens.embeddings().device() else {
            return Ok(());
        };
        if append_slot >= cache_len {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} decoder graph append slot {append_slot} outside bucket {cache_len}"
                ),
            });
        }
        let query_len = 1;
        for layer in &self.layers {
            layer.prepare_dynamic_cache(query_len, cache_len)?;
        }
        let embeddings = self.embed_tokens.embeddings();
        let hidden_size = embeddings
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "graph hidden size", e))?;
        let device = embeddings.device().clone();
        let kv_positions = dynamic_mask_positions(
            self.layers[0].attention_head_dim(),
            embeddings.dtype(),
            cache_len,
            &device,
        )?;
        let inputs = CudaGraphInputs::new(
            MODEL_NAME,
            hidden_size,
            query_len,
            1,
            DType::I64,
            embeddings.dtype(),
            append_slot + query_len,
            kv_positions,
            lm_head.clone(),
            &device,
        )?;
        let graph = capture_decoder_graph(
            &device,
            MODEL_NAME,
            self,
            inputs,
            Self::decode_graph_body,
            cache_len,
        )?;
        self.clear_cache();
        self.decode_graph
            .replace(SingleRowDecodeGraph { graph, ceiling });
        Ok(())
    }

    /// Captured region of the single-row decode graph: one decode step plus
    /// the LM head, reading only the registered bundle and model weights.
    #[cfg(feature = "cuda")]
    fn decode_graph_body(this: &Self, inputs: &CudaGraphInputs) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic(
            &inputs.hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
            inputs.kv_positions.as_ref(),
        )?;
        let logits = this.project_logits(&hidden, &inputs.lm_head)?;
        Ok(vec![logits])
    }

    #[cfg(feature = "cuda")]
    fn replay_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<Option<Tensor>, Error> {
        if self.decode_graph.is_none() {
            return Ok(None);
        }
        let overflow = {
            let captured_ref = self.decode_graph.borrow();
            captured_ref
                .as_ref()
                .is_some_and(|captured| kv_len > captured.graph.cache_len)
        };
        if overflow {
            let (cache_len, ceiling) = {
                let captured_ref = self.decode_graph.borrow();
                captured_ref
                    .as_ref()
                    .map(|captured| (captured.graph.cache_len, captured.ceiling))
                    .expect("overflow implies Some")
            };
            let Some(next) = next_decode_bucket(cache_len, ceiling) else {
                // Ladder ceiling: the rest of this generation decodes eager,
                // whose append path grows the storage organically. The
                // retiring graphs referenced the fixed buckets: shrink them
                // back to organic storage now, so that later growth never
                // plain-drops graph-referenced memory.
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                self.release_dynamic_caches()?;
                return Ok(None);
            };
            // Grow the fixed bucket and re-capture; appended history is
            // preserved and the warmup appends at the live end of the
            // sequence. Graphs are disposed before the storage move.
            self.invalidate_cuda_graph();
            self.invalidate_batch_cuda_graph();
            if let Err(error) = self.grow_dynamic_cache(1, next) {
                // Same as the batch path: a mid-way failure leaves some
                // layers on the new bucket and the rest on the old one,
                // all holding the live KV; the eager append path grows
                // each layer organically from wherever it sits.
                tracing::warn!(
                    "{MODEL_NAME} decoder KV growth to bucket {next} failed: {error}; continuing eager"
                );
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                return Ok(None);
            }
            if let Err(error) = self.capture_cuda_graph(next, ceiling, lm_head, kv_len - 1) {
                tracing::warn!(
                    "{MODEL_NAME} decoder graph re-capture at bucket {next} failed: {error}; continuing eager"
                );
                self.invalidate_cuda_graph();
                self.invalidate_batch_cuda_graph();
                return Ok(None);
            }
        }
        let captured_ref = self.decode_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if inputs_embeds.shape() != captured.graph.inputs.hidden.shape()
            || !InterleavedMropeEmbedding::copy_decode_position(
                &captured.graph.inputs.positions,
                position_ids,
            )?
        {
            return Ok(None);
        }
        captured
            .graph
            .launch_hidden(MODEL_NAME, inputs_embeds, kv_len)?;
        for layer in &self.layers {
            layer.set_kv_cache_len(kv_len)?;
        }
        // Owned copy: a later replay overwrites the captured output
        // buffer, and callers may hold the logits past it.
        Ok(Some(captured.graph.outputs[0].copy().map_err(|e| {
            candle_to_ocr_inference(MODEL_NAME, "copy graph logits", e)
        })?))
    }

    // Eager verification may outgrow the graph's fixed KV storage.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_speculative_append(&self, end: usize) -> Result<(), Error> {
        if self
            .decode_graph
            .borrow()
            .as_ref()
            .is_some_and(|g| end > g.graph.cache_len)
        {
            self.invalidate_cuda_graph();
            self.invalidate_batch_cuda_graph();
            self.release_dynamic_caches()?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn invalidate_cuda_graph(&self) {
        self.decode_graph.clear();
    }

    /// Whether the decode graph is currently captured — lets the GPU
    /// self-check assert the capture really ran (it is bf16/f16-gated).
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn decode_graph_captured(&self) -> bool {
        self.decode_graph.is_some()
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        let len = self.layers.first().map_or(0, |layer| layer.kv_cache_len());
        debug_assert!(self.layers.iter().all(|layer| layer.kv_cache_len() == len));
        len
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        for layer in &self.layers {
            layer.attention.kv_cache.borrow_mut().trim_to(len)?;
        }
        Ok(())
    }

    pub(crate) fn clear_cache(&self) {
        for layer in &self.layers {
            layer.clear_cache();
        }
    }
}

/// Add one DeepStack feature map to each row's image-token span of
/// `hidden_states` (`(batch, seq, hidden)` layout). Rows share the span
/// lengths may differ across rows (different image grids); starts shift with
/// left padding.
fn add_deepstack(
    hidden_states: Tensor,
    deepstack: &DeepstackVisualEmbeds,
    layer_index: usize,
) -> Result<Tensor, Error> {
    let (batch, seq_len, hidden_size) = hidden_states
        .dims3()
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack input", e))?;
    if batch != deepstack.image_spans.len() {
        return Err(Error::InvalidInput {
            message: format!(
                "{MODEL_NAME} deepstack spans cover {} rows, hidden states have {batch}",
                deepstack.image_spans.len()
            ),
        });
    }
    let total_features: usize = deepstack.image_spans.iter().map(|&(_, len)| len).sum();
    let embeds = deepstack.embeds[layer_index]
        .to_dtype(hidden_states.dtype())
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack feature layout", e))?;
    let embeds_len = embeds
        .dim(0)
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack feature length", e))?;
    if embeds_len != total_features {
        return Err(Error::InvalidInput {
            message: format!(
                "{MODEL_NAME} deepstack feature length {embeds_len} != total span {total_features}"
            ),
        });
    }
    let mut rows = Vec::with_capacity(batch);
    let mut feature_offset = 0usize;
    for (row, &(start, len)) in deepstack.image_spans.iter().enumerate() {
        if len == 0 || start + len > seq_len {
            return Err(Error::InvalidInput {
                message: format!(
                    "{MODEL_NAME} deepstack span {start}..{} outside row {row} (len {seq_len})",
                    start + len
                ),
            });
        }
        let row_features = embeds
            .narrow(0, feature_offset, len)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack row features", e))?;
        feature_offset += len;
        let row_hidden = hidden_states.i(row)?;
        let prefix = if start == 0 {
            Tensor::zeros(
                (0, hidden_size),
                hidden_states.dtype(),
                hidden_states.device(),
            )
        } else {
            row_hidden.narrow(0, 0, start)
        }
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack prefix", e))?;
        let image_hidden = row_hidden
            .narrow(0, start, len)
            .and_then(|image| image + row_features)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack add", e))?;
        let suffix = if start + len == seq_len {
            Tensor::zeros(
                (0, hidden_size),
                hidden_states.dtype(),
                hidden_states.device(),
            )
        } else {
            row_hidden.narrow(0, start + len, seq_len - start - len)
        }
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack suffix", e))?;
        rows.push(
            Tensor::cat(&[&prefix, &image_hidden, &suffix], 0)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack splice", e))?,
        );
    }
    let refs: Vec<&Tensor> = rows.iter().collect();
    Tensor::stack(&refs, 0)
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "deepstack batch stack", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_mrope_axes_follow_t_h_w_cycle_with_temporal_tail() {
        // head_dim 64, sections [11, 11, 10]: dims cycle T,H,W for the first
        // 3*10=30... following the reference: H occupies idx 1,4,..,<11*3 and
        // W occupies 2,5,..,<10*3; everything else stays T.
        let ids = interleaved_axis_ids(64, &[11, 11, 10]);
        assert_eq!(ids.len(), 64);
        assert_eq!(ids[0], 0);
        assert_eq!(ids[1], 1);
        assert_eq!(ids[2], 2);
        assert_eq!(ids[3], 0);
        // h_limit = 33, w_limit = 30: idx 31 (1 mod 3, < 33) is still H; idx
        // 32 (2 mod 3, >= 30) falls back to T.
        assert_eq!(ids[29], 2);
        assert_eq!(ids[31], 1);
        assert_eq!(ids[32], 0);
        // Second half mirrors the first via `freq_idx = d % half`.
        assert_eq!(ids[32 + 1], 1);
        assert_eq!(ids[32 + 29], 2);
        // Last frequency (31 < h_limit) is still height.
        assert_eq!(ids[63], 1);
    }

    #[test]
    fn wevisdoc_mrope_sections_select_expected_axes() {
        // [24, 20, 20]: frequencies 0..59 cycle T,H,W (20 each); 60..63 stay
        // temporal, and the second head half mirrors the first.
        let ids = interleaved_axis_ids(128, &[24, 20, 20]);
        assert_eq!(&ids[..4], &[0, 1, 2, 0]);
        assert_eq!(ids[59], 2);
        assert_eq!(&ids[60..64], &[0; 4]);
        assert_eq!(&ids[124..128], &[0; 4]);
        assert_eq!(ids[64], 0);
        assert_eq!(ids[65], 1);
        assert_eq!(ids[123], 2);
    }

    #[test]
    fn config_rejects_section_sum_mismatch() {
        let mut cfg = valid_tiny_config();
        cfg.rope_scaling.mrope_section = vec![8, 8, 8];
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_rejects_non_interleaved_rope() {
        let mut cfg = valid_tiny_config();
        cfg.rope_scaling.mrope_interleaved = false;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_rejects_unknown_rope_type() {
        let mut cfg = valid_tiny_config();
        cfg.rope_scaling.rope_type = "linear".to_string();
        assert!(cfg.validate().is_err());
    }

    /// Random-weight equivalence of the padded batch forward against
    /// per-sequence forwards: two rows with different lengths, left-padded,
    /// per-row MRoPE positions, batch DeepStack spans, and the combined
    /// causal+padding mask must produce identical last-token logits to
    /// running each row alone.
    #[test]
    fn batched_forward_matches_single_sequences_with_deepstack() -> Result<(), Error> {
        use crate::runtime::attention::{
            combine_masks, create_causal_mask, create_left_padding_mask,
        };
        let device = Device::Cpu;
        let cfg = valid_tiny_config();
        let vb = random_varbuilder(&cfg, &device);
        let model = Qwen3VlTextModel::load(&cfg, vb.pp("model"), crate::Quantization::None)?;
        let lm_head = LinearLayer::Dense(candle_nn::Linear::new(
            vb.get((cfg.vocab_size, cfg.hidden_size), "lm_head.weight")?,
            None,
        ));

        // Two sequences with image spans at different offsets.
        let hidden_size = cfg.hidden_size;
        let seq_a = 12usize;
        let seq_b = 9usize;
        let span = 4usize;
        let build_row = |seq_len: usize, image_start: usize| -> Result<(Tensor, Tensor), Error> {
            let embeds = Tensor::from_vec(
                (0..seq_len * hidden_size)
                    .map(|i| (i % 17) as f32 / 17.0)
                    .collect(),
                (1, seq_len, hidden_size),
                &device,
            )?;
            let mut axes = [Vec::new(), Vec::new(), Vec::new()];
            for position in 0..seq_len as i64 {
                for axis in &mut axes {
                    axis.push(position);
                }
            }
            let data: Vec<i64> = axes.into_iter().flatten().collect();
            let position_ids = Tensor::from_vec(data, (3, 1, seq_len), &device)?;
            let _ = image_start;
            Ok((embeds, position_ids))
        };
        let (embeds_a, pos_a) = build_row(seq_a, 4)?;
        let (embeds_b, pos_b) = build_row(seq_b, 3)?;
        let lens = [seq_a, seq_b];
        let max_len = *lens.iter().max().unwrap();

        let feature = |tokens: usize| -> Tensor {
            Tensor::from_vec(
                (0..tokens * hidden_size)
                    .map(|i| ((i * 7) % 23) as f32 / 23.0)
                    .collect(),
                (tokens, hidden_size),
                &device,
            )
            .unwrap()
        };
        let single_deepstack = |image_start: usize, pad_len: usize| DeepstackVisualEmbeds {
            image_spans: vec![(image_start + pad_len, span)],
            embeds: vec![feature(span)],
        };

        // Batched: left-pad both rows, shift spans, combined mask.
        let mut embeds_rows = Vec::new();
        let mut position_rows = Vec::new();
        let mut spans = Vec::new();
        for (embeds, positions, image_start) in
            [(&embeds_a, &pos_a, 4usize), (&embeds_b, &pos_b, 3usize)]
        {
            let pad_len = max_len - positions.dim(2)?;
            let pad = Tensor::zeros((1, pad_len, hidden_size), DType::F32, &device)?;
            embeds_rows.push(Tensor::cat(&[&pad, embeds], 1)?);
            let pad_pos = Tensor::zeros((3, 1, pad_len), pos_a.dtype(), &device)?;
            position_rows.push(Tensor::cat(&[&pad_pos, positions], 2)?);
            spans.push((image_start + pad_len, span));
        }
        let batch_embeds = Tensor::cat(&embeds_rows.iter().collect::<Vec<_>>(), 0)?;
        let batch_positions = Tensor::cat(&position_rows.iter().collect::<Vec<_>>(), 1)?;
        let deepstack = DeepstackVisualEmbeds {
            image_spans: spans,
            embeds: vec![feature(2 * span)],
        };
        let causal = create_causal_mask(max_len, max_len, DType::F32, &device)?;
        let padding = create_left_padding_mask(&lens, max_len, DType::F32, &device)?;
        let mask = combine_masks(&causal, &padding)?;

        model.clear_cache();
        let row_spans = [(max_len - seq_a, seq_a), (max_len - seq_b, seq_b)];
        let batched = model.forward(
            &batch_embeds,
            &batch_positions,
            Some(&deepstack),
            Some(&mask),
            Some(&row_spans),
        )?;
        let batched_logits = lm_head.forward(&batched.i((.., max_len - 1, ..))?.contiguous()?)?;

        for (row, (embeds, positions, image_start)) in
            [(&embeds_a, &pos_a, 4usize), (&embeds_b, &pos_b, 3usize)]
                .into_iter()
                .enumerate()
        {
            let single_deepstack = single_deepstack(image_start, 0);
            model.clear_cache();
            let single = model.forward(embeds, positions, Some(&single_deepstack), None, None)?;
            let seq_len = positions.dim(2)?;
            let last = single.i((0, seq_len - 1, ..))?.contiguous()?.unsqueeze(0)?;
            let single_logits = lm_head.forward(&last)?;
            let a = batched_logits.i(row)?;
            let b = single_logits.i(0)?;
            let diff = (&a - &b)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "row {row}: batched vs single delta {diff}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_decode_graph_captures_and_matches_eager() {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return;
        };
        let cfg = valid_tiny_config();
        let tensors = random_var_map(&cfg, &device, DType::BF16);
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &device);
        let model =
            Qwen3VlTextModel::load(&cfg, vb.pp("model"), crate::Quantization::None).unwrap();
        let lm_head = LinearLayer::Dense(candle_nn::Linear::new(
            vb.get((cfg.vocab_size, cfg.hidden_size), "lm_head.weight")
                .unwrap(),
            None,
        ));
        let short: Vec<u32> = (0..12).map(|i| 10 + i % 60).collect();
        assert_eq!(
            greedy_decode(&model, &lm_head, &short, 6, false),
            greedy_decode(&model, &lm_head, &short, 6, true),
        );
        assert!(model.decode_graph_captured());
        // Cross the initial 16-slot bucket mid-decode (12 + 12 = 24 -> grows 16 -> 32).
        assert_eq!(
            greedy_decode(&model, &lm_head, &short, 12, false),
            greedy_decode(&model, &lm_head, &short, 12, true),
        );
    }

    /// The chunk follows the scratch budget: full 1024 while that fits,
    /// shrinking only when a page outgrows it. The helper itself is the
    /// budget formula, asserted here for the text shape.
    #[test]
    fn causal_chunk_size_tracks_the_scratch_budget() {
        use crate::runtime::attention::{ATTENTION_CHUNK_SCRATCH_BUDGET, attention_query_chunk};
        let heads = 16usize;
        // Pages up to ~1.7K tokens keep the full 1024-row chunk.
        assert_eq!(
            attention_query_chunk(heads, 1760, ATTENTION_CHUNK_SCRATCH_BUDGET).min(1024),
            1024
        );
        // Page-scale sequences shrink to the budget's fit.
        assert_eq!(
            attention_query_chunk(heads, 4096, ATTENTION_CHUNK_SCRATCH_BUDGET).min(1024),
            440
        );
        assert_eq!(
            attention_query_chunk(heads, 16384, ATTENTION_CHUNK_SCRATCH_BUDGET).min(1024),
            110
        );
        // Never below one row.
        assert!(attention_query_chunk(heads, usize::MAX, ATTENTION_CHUNK_SCRATCH_BUDGET) >= 1);
    }

    /// Chunked causal attention must agree with the one-pass form:
    /// only the softmax reduction grouping changes. A tiny explicit
    /// chunk keeps this at millisecond scale (the production wrapper
    /// drives the same loop with the budget-sized chunk).
    #[test]
    fn causal_chunked_attention_matches_single_pass() {
        let device = Device::Cpu;
        let (heads, seq, head_dim, kv_heads) = (4usize, 32usize, 32usize, 2usize);
        let q = Tensor::randn(0f32, 1f32, (1, heads, seq, head_dim), &device).unwrap();
        let k = Tensor::randn(0f32, 1f32, (1, kv_heads, seq, head_dim), &device).unwrap();
        let v = Tensor::randn(0f32, 1f32, (1, kv_heads, seq, head_dim), &device).unwrap();
        let scaling = 1.0 / (head_dim as f64).sqrt();

        // Causal single-row prefill: K/V narrow to the visible prefix.
        let single = attention_masked_single(&q, &k, &v, None, scaling, 2).unwrap();
        let chunked = attention_masked_chunked_with_chunk(&q, &k, &v, None, scaling, 2, 8).unwrap();
        let a = single.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let worst = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-3,
            "chunked causal attention diverged: max|delta| = {worst}"
        );

        // Masked multi-row form: the caller's mask hides the columns and
        // the full K/V stays.
        // (seq, seq) query-major mask: the chunk loop narrows the query
        // axis; mask content is irrelevant to the comparison because both
        // sides see the same one.
        let mask =
            crate::runtime::attention::create_causal_mask(seq, seq, q.dtype(), &device).unwrap();
        let masked_single = attention_masked_single(&q, &k, &v, Some(&mask), scaling, 2).unwrap();
        let masked_chunked =
            attention_masked_chunked_with_chunk(&q, &k, &v, Some(&mask), scaling, 2, 8).unwrap();
        let a = masked_single
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = masked_chunked
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let worst = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-3,
            "chunked masked attention diverged: max|delta| = {worst}"
        );
    }

    #[cfg(feature = "cuda")]
    fn greedy_decode(
        model: &Qwen3VlTextModel,
        lm_head: &LinearLayer,
        ids: &[u32],
        steps: usize,
        graphed: bool,
    ) -> Vec<u32> {
        let device = model.embed_tokens.embeddings().device();
        let seq_len = ids.len();
        let embeds = model
            .embed(&Tensor::from_vec(ids.to_vec(), (1, seq_len), device).unwrap())
            .unwrap();
        let positions =
            crate::backbones::qwen_vl_processing::text_position_ids(0, seq_len, "test", device)
                .unwrap();
        model.clear_cache();
        if graphed {
            model
                .prepare_ar_cuda_graph(seq_len, steps, lm_head, true)
                .unwrap();
        }
        let hidden = model
            .forward(&embeds, &positions, None, None, None)
            .unwrap();
        let mut logits = lm_head
            .forward(
                &hidden
                    .i((0, seq_len - 1, ..))
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap(),
            )
            .unwrap()
            .squeeze(0)
            .unwrap();
        let mut out = Vec::with_capacity(steps);
        for step in 0..steps {
            let best = crate::runtime::sampling::select_greedy_token(&logits, "test").unwrap();
            out.push(best);
            let embed = model
                .embed(&Tensor::from_vec(vec![best], (1, 1), device).unwrap())
                .unwrap();
            let pos = crate::backbones::qwen_vl_processing::text_position_ids(
                (seq_len + step) as i64,
                1,
                "test",
                device,
            )
            .unwrap();
            logits = if graphed {
                model
                    .forward_decode_logits(&embed, &pos, None, lm_head)
                    .unwrap()
            } else {
                let next = model.forward(&embed, &pos, None, None, None).unwrap();
                lm_head
                    .forward(&next.i((0, 0, ..)).unwrap().unsqueeze(0).unwrap())
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
            };
        }
        out
    }

    fn random_varbuilder(cfg: &Qwen3VlTextConfig, device: &Device) -> VarBuilder<'static> {
        random_varbuilder_typed(cfg, device, DType::F32)
    }

    fn random_varbuilder_typed(
        cfg: &Qwen3VlTextConfig,
        device: &Device,
        dtype: DType,
    ) -> VarBuilder<'static> {
        let tensors = random_var_map(cfg, device, dtype);
        VarBuilder::from_tensors(tensors, dtype, device)
    }

    fn random_var_map(
        cfg: &Qwen3VlTextConfig,
        device: &Device,
        dtype: DType,
    ) -> std::collections::HashMap<String, Tensor> {
        let mut tensors = std::collections::HashMap::new();
        let h = cfg.hidden_size;
        let put = |tensors: &mut std::collections::HashMap<String, Tensor>,
                   name: String,
                   shape: Vec<usize>| {
            let len: usize = shape.iter().product();
            let data: Vec<f32> = (0..len)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761) % 10_001;
                    (x as f32 / 10_000.0 - 0.5) * 0.1
                })
                .collect();
            let tensor = Tensor::from_vec(data, shape, device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            tensors.insert(name, tensor);
        };
        put(
            &mut tensors,
            "model.embed_tokens.weight".into(),
            vec![cfg.vocab_size, h],
        );
        put(&mut tensors, "model.norm.weight".into(), vec![h]);
        put(
            &mut tensors,
            "lm_head.weight".into(),
            vec![cfg.vocab_size, h],
        );
        for layer in 0..cfg.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                let out = if proj == "q_proj" {
                    cfg.num_attention_heads * cfg.head_dim
                } else if proj == "o_proj" {
                    cfg.hidden_size
                } else {
                    cfg.num_key_value_heads * cfg.head_dim
                };
                put(
                    &mut tensors,
                    format!("{prefix}.self_attn.{proj}.weight"),
                    vec![out, h],
                );
            }
            put(
                &mut tensors,
                format!("{prefix}.self_attn.q_norm.weight"),
                vec![cfg.head_dim],
            );
            put(
                &mut tensors,
                format!("{prefix}.self_attn.k_norm.weight"),
                vec![cfg.head_dim],
            );
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                put(&mut tensors, format!("{prefix}.{norm}.weight"), vec![h]);
            }
            for proj in ["gate_proj", "up_proj"] {
                put(
                    &mut tensors,
                    format!("{prefix}.mlp.{proj}.weight"),
                    vec![cfg.intermediate_size, h],
                );
            }
            put(
                &mut tensors,
                format!("{prefix}.mlp.down_proj.weight"),
                vec![h, cfg.intermediate_size],
            );
        }
        tensors
    }

    fn valid_tiny_config() -> Qwen3VlTextConfig {
        Qwen3VlTextConfig {
            model_type: "qwen3_vl_text".to_string(),
            vocab_size: 100,
            hidden_size: 64,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            max_position_embeddings: 1024,
            rms_norm_eps: 1e-6,
            rope_scaling: super::Qwen3VlRopeScaling {
                rope_type: "default".to_string(),
                mrope_interleaved: true,
                mrope_section: vec![6, 5, 5],
                rope_theta: 1_000_000.0,
            },
            eos_token_id: 1,
            attention_bias: false,
            tie_word_embeddings: true,
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn compact_decode_matches_unfused_layers_with_history() -> Result<(), Error> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let mut cfg = valid_tiny_config();
        cfg.num_hidden_layers = 3;
        cfg.hidden_size = 512;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 4;
        cfg.intermediate_size = 640;
        let vb = random_varbuilder_typed(&cfg, &dev, DType::F16);
        let load = || Qwen3VlTextModel::load(&cfg, vb.pp("model"), crate::Quantization::None);
        let (fused, reference) = (load()?, load()?);
        for step in 0..3 {
            let x = fused.embed(&Tensor::new(&[[step as u32 + 1]], &dev)?)?;
            let positions = Tensor::full(step as i64, (3, 1, 1), &dev)?;
            let actual = fused.forward(&x, &positions, None, None, None)?;
            let (cos, sin) = reference.rotary_emb.forward(&positions, x.dtype())?;
            let mut expected = x;
            for layer in &reference.layers {
                expected = layer.forward(&expected, &cos, &sin, None, None)?;
            }
            let expected = reference.norm.forward(&expected)?;
            assert_eq!(
                crate::runtime::metal::float_bits(&expected)?,
                crate::runtime::metal::float_bits(&actual)?
            );
        }
        let mut start = 3;
        for len in 2..=8 {
            let tokens = Tensor::arange(1u32, 1 + len as u32, &dev)?.unsqueeze(0)?;
            let embeds = fused.embed(&tokens)?;
            let positions =
                crate::backbones::qwen_vl_processing::text_position_ids(start, len, "test", &dev)?;
            let actual = fused.forward(&embeds, &positions, None, None, None)?;
            let mut rows = Vec::with_capacity(len);
            for i in 0..len {
                rows.push(reference.forward(
                    &embeds.narrow(1, i, 1)?,
                    &positions.narrow(2, i, 1)?,
                    None,
                    None,
                    None,
                )?);
            }
            assert_eq!(
                crate::runtime::metal::float_bits(&actual)?,
                crate::runtime::metal::float_bits(&Tensor::cat(&rows, 1)?)?,
                "{len} verification rows"
            );
            start += len as i64;
        }
        Ok(())
    }

    #[test]
    fn scalar_rope_matches_dense_three_axis_tables() -> Result<(), Error> {
        let dev = &Device::Cpu;
        let rope = InterleavedMropeEmbedding::new(12, 10000., &[2, 2, 2], "test", dev)?;
        let scalar = Tensor::new(&[17i64, 2034], dev)?.reshape((1, 2, 1))?;
        let shared = scalar.broadcast_as((3, 2, 1))?;
        let dst = scalar.zeros_like()?;
        assert!(InterleavedMropeEmbedding::copy_decode_position(
            &dst, &shared
        )?);
        assert!(InterleavedMropeEmbedding::copy_decode_position(
            &dst,
            &shared.contiguous()?
        )?);
        let different = Tensor::from_vec(vec![1i64, 2, 1, 3, 1, 2], (3, 2, 1), dev)?;
        assert!(!InterleavedMropeEmbedding::copy_decode_position(
            &dst, &different
        )?);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (cos, sin) = rope.forward(&shared, dtype)?;
            let (dense_cos, dense_sin) = rope.forward(&shared.contiguous()?, dtype)?;
            for (a, b) in [(cos, dense_cos), (sin, dense_sin)] {
                assert_eq!(a.dims(), &[2, 1, 12]);
                assert_eq!(
                    a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                    b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
                );
            }
        }
        Ok(())
    }

    #[test]
    fn deepstack_add_splices_only_the_image_span() -> Result<(), Error> {
        let device = Device::Cpu;
        let hidden = Tensor::from_vec(
            (0..24).map(|v| v as f32).collect::<Vec<_>>(),
            (1, 6, 4),
            &device,
        )?;
        let embeds = Tensor::from_vec(vec![100f32; 8], (2, 4), &device)?;
        let deepstack = DeepstackVisualEmbeds {
            image_spans: vec![(2, 2)],
            embeds: vec![embeds],
        };
        let out = add_deepstack(hidden, &deepstack, 0)?;
        let values = out.flatten_all()?.to_vec1::<f32>()?;
        // Positions 2 and 3 (dims 8..16) gain 100.
        assert_eq!(
            &values[8..16],
            &[108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0, 115.0]
        );
        assert_eq!(&values[..8], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(
            &values[16..],
            &[16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
        );
        Ok(())
    }

    #[test]
    fn deepstack_add_rejects_span_outside_sequence() -> Result<(), Error> {
        let device = Device::Cpu;
        let hidden = Tensor::zeros((1, 4, 4), DType::F32, &device)?;
        let embeds = Tensor::zeros((2, 4), DType::F32, &device)?;
        let deepstack = DeepstackVisualEmbeds {
            image_spans: vec![(3, 2)],
            embeds: vec![embeds],
        };
        assert!(add_deepstack(hidden, &deepstack, 0).is_err());
        Ok(())
    }
}
