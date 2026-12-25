//! SDAR block-diffusion text decoder.
//!
//! Architecturally a Qwen2-style decoder (RMSNorm, SwiGLU MLP, GQA, RoPE) with
//! two departures that matter for block diffusion:
//!
//! * **QK-norm** — per-head RMSNorm is applied to queries and keys before RoPE.
//! * **Non-causal attention** — there is no built-in causal mask. Causality is
//!   imposed at *block* granularity by the caller: the prompt is prefilled with
//!   an explicit block-causal mask and each generation block attends fully to
//!   the committed KV cache plus itself (no mask needed).
//!
//! The [`SdarKvCache`] supports the diffusion access pattern: denoising passes
//! read the committed cache and transiently append the in-flight block's KV
//! without storing it (`store_kv = false`); once a block is fully decoded it is
//! committed once (`store_kv = true`).

use crate::attention::{
    RotaryEmbedding, flash_attention, segmented_scaled_dot_product_attention_gqa,
};
use crate::error::Error;
use crate::runtime::attention::CausalMaskCache;
use crate::runtime::cache::TrimmableKvCache;
use crate::runtime::errors::{candle_to_ocr_inference, candle_to_ocr_processing};
use crate::runtime::layers::{LinearLayer, ParallelLinear, SwiGluMlp, residual_rms_norm};
use crate::runtime::tensor::{RotaryTables, rope_native};
use candle_core::{DType, Device, Tensor};
use candle_nn::{
    Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm,
};
use serde::Deserialize;

fn default_hidden_act() -> String {
    "silu".to_string()
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_rope_theta() -> f64 {
    1_000_000.0
}

/// Configuration shared by all SDAR text-backbone consumers.
#[derive(Debug, Clone, Deserialize)]
pub struct SdarConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

impl SdarConfig {
    /// Resolve the per-head dimension, honoring an explicit checkpoint value.
    pub fn head_dim(&self) -> Result<usize, Error> {
        if let Some(head_dim) = self.head_dim {
            return Ok(head_dim);
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::config(format!(
                "SDAR: hidden_size {} not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        Ok(self.hidden_size / self.num_attention_heads)
    }
}

fn proc_err(msg: &'static str, e: candle_core::Error) -> Error {
    candle_to_ocr_processing(crate::error::ProcessingStage::TensorOperation, msg, e)
}

/// Per-layer committed KV (rope already applied to keys).
/// Shape `(batch=1, num_kv_heads, len, head_dim)`.
#[derive(Debug)]
struct LayerKvCache {
    /// Immutable prefix inherited from another request. Tensor views are
    /// reference counted by Candle, so fork is O(layers) metadata and does not
    /// copy K/V data. This branch never writes to the shared prefix.
    shared_prefix: Option<(Tensor, Tensor)>,
    committed: TrimmableKvCache,
    /// Exact-sized local prefix + current block, reused between denoising
    /// passes. Unlike committed storage, these views are overwritten on the
    /// next transient pass and must be consumed before then.
    transient: Option<(Tensor, Tensor)>,
}

impl Clone for LayerKvCache {
    fn clone(&self) -> Self {
        Self {
            shared_prefix: self.shared_prefix.clone(),
            committed: self.committed.clone(),
            // Preserve the committed cache's shallow Clone contract, but never
            // let independent denoising passes overwrite each other's scratch.
            transient: None,
        }
    }
}

#[allow(dead_code)]
impl LayerKvCache {
    fn new() -> Self {
        Self::with_capacity(0)
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            shared_prefix: None,
            committed: TrimmableKvCache::new(2, capacity),
            transient: None,
        }
    }

    #[cfg(test)]
    fn full_kv(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        store_kv: bool,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let segments = self.kv_segments(k, v, store_kv)?;
        if segments.len() == 1 {
            return Ok(segments[0].clone());
        }
        Ok((
            Tensor::cat(&segments.iter().map(|(k, _)| k).collect::<Vec<_>>(), 2)?,
            Tensor::cat(&segments.iter().map(|(_, v)| v).collect::<Vec<_>>(), 2)?,
        ))
    }

    fn kv_segments(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        store_kv: bool,
    ) -> candle_core::Result<Vec<(Tensor, Tensor)>> {
        let (local_k, local_v) = if store_kv {
            self.transient = None;
            if self.committed.storage_capacity() == 0 && self.committed.max_seq_len() > 0 {
                self.committed.initialize_storage(k)?;
            }
            self.committed.append(k, v)?
        } else {
            match (self.committed.k(), self.committed.v()) {
                (Some(committed_k), Some(committed_v)) => {
                    let prefix_len = self.committed.current_seq_len();
                    let fits = |full: &Tensor, block: &Tensor| {
                        full.dtype() == block.dtype()
                            && full.device().same_device(block.device())
                            && full.rank() == block.rank()
                            && full.dims().iter().zip(block.dims()).enumerate().all(
                                |(dim, (&stored, &new))| {
                                    stored == new + if dim == 2 { prefix_len } else { 0 }
                                },
                            )
                    };
                    match &self.transient {
                        Some((full_k, full_v)) if fits(full_k, k) && fits(full_v, v) => {
                            full_k.slice_set(&k.contiguous()?, 2, prefix_len)?;
                            full_v.slice_set(&v.contiguous()?, 2, prefix_len)?;
                        }
                        _ => {
                            // Exact cat layout, not spare capacity: attention sees
                            // the same strides and segment count on every pass.
                            self.transient = Some((
                                Tensor::cat(&[committed_k, k], 2)?,
                                Tensor::cat(&[committed_v, v], 2)?,
                            ));
                        }
                    }
                    self.transient
                        .as_ref()
                        .expect("scratch initialized")
                        .clone()
                }
                _ => (k.clone(), v.clone()),
            }
        };
        let mut segments = Vec::with_capacity(2);
        if let Some((prefix_k, prefix_v)) = &self.shared_prefix {
            segments.push((prefix_k.clone(), prefix_v.clone()));
        }
        segments.push((local_k, local_v));
        Ok(segments)
    }

    fn seq_len(&self) -> usize {
        self.shared_prefix_len() + self.committed.current_seq_len()
    }

    fn shared_prefix_len(&self) -> usize {
        self.shared_prefix.as_ref().map_or(0, |(k, _)| {
            k.dim(2)
                .expect("LayerKvCache shared-prefix K must remain rank-4")
        })
    }

    fn fork_at(&self, len: usize) -> candle_core::Result<Self> {
        if len > self.seq_len() {
            candle_core::bail!(
                "cannot fork KV at {len}, cache length is {}",
                self.seq_len()
            )
        }
        let prefix_len = self.shared_prefix_len();
        let shared_prefix = if len == 0 {
            None
        } else if len <= prefix_len {
            let (k, v) = self.shared_prefix.as_ref().expect("non-empty prefix");
            Some((k.narrow(2, 0, len)?, v.narrow(2, 0, len)?))
        } else {
            let local_len = len - prefix_len;
            let local_k = self.committed.k().ok_or_else(|| {
                candle_core::Error::Msg("missing local K while forking cache".into())
            })?;
            let local_v = self.committed.v().ok_or_else(|| {
                candle_core::Error::Msg("missing local V while forking cache".into())
            })?;
            let local_k = local_k.narrow(2, 0, local_len)?;
            let local_v = local_v.narrow(2, 0, local_len)?;
            match &self.shared_prefix {
                Some((prefix_k, prefix_v)) => Some((
                    Tensor::cat(&[prefix_k, &local_k], 2)?,
                    Tensor::cat(&[prefix_v, &local_v], 2)?,
                )),
                None => Some((local_k, local_v)),
            }
        };
        Ok(Self {
            shared_prefix,
            committed: TrimmableKvCache::new(2, 0),
            transient: None,
        })
    }

    fn trim_to(&mut self, len: usize) -> candle_core::Result<()> {
        if len >= self.seq_len() {
            return Ok(());
        }
        self.transient = None;
        let prefix_len = self.shared_prefix_len();
        if len < prefix_len {
            let (k, v) = self.shared_prefix.as_ref().expect("non-empty prefix");
            self.shared_prefix = if len == 0 {
                None
            } else {
                Some((k.narrow(2, 0, len)?, v.narrow(2, 0, len)?))
            };
            self.committed.reset();
        } else {
            self.committed.trim_to(len - prefix_len)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct AttentionMode {
    store_kv: bool,
    is_causal: bool,
}

/// Committed KV cache across all decoder layers.
#[derive(Debug, Clone)]
pub struct SdarKvCache {
    layers: Vec<LayerKvCache>,
}

#[allow(dead_code)]
impl SdarKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerKvCache::new()).collect(),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn from_slot(
        graph: &crate::runtime::decoder_graph::slots::SlotGraph,
        len: usize,
    ) -> Result<Self, Error> {
        let mut cache = Self::new(graph.inputs.caches.len());
        for (layer, (k, v)) in cache.layers.iter_mut().zip(&graph.inputs.caches) {
            layer.committed = TrimmableKvCache::from_slot(k, v, len)?;
        }
        Ok(cache)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn advance_slot(&mut self, len: usize) -> Result<(), Error> {
        for layer in &mut self.layers {
            layer.committed.set_current_len(len)?;
        }
        Ok(())
    }

    /// Create a cache with stable per-layer backing storage. HPD uses this for
    /// the parent request so every child fork can keep a view of the same
    /// allocation even while the parent continues decoding.
    pub(crate) fn with_capacity(num_layers: usize, capacity: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| LayerKvCache::with_capacity(capacity))
                .collect(),
        }
    }

    /// Return the committed sequence length. All decoder layers are kept in
    /// lockstep, so reading the first layer is sufficient.
    pub(crate) fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::seq_len)
    }

    /// Fork a request at an exact token boundary. Boundaries within one backing
    /// segment produce immutable Tensor views and an empty private tail, so
    /// appending to either branch cannot corrupt the other. Recursively forking
    /// past an inherited prefix materializes that prefix plus the selected
    /// private tail because this cache currently stores only one shared segment.
    pub(crate) fn fork_at(&self, len: usize) -> Result<Self, Error> {
        let layers = self
            .layers
            .iter()
            .map(|layer| layer.fork_at(len))
            .collect::<candle_core::Result<Vec<_>>>()
            .map_err(|e| candle_to_ocr_inference("Qwen3", "fork causal KV cache", e))?;
        Ok(Self { layers })
    }

    pub(crate) fn shared_prefix_len(&self) -> usize {
        self.layers
            .first()
            .map_or(0, LayerKvCache::shared_prefix_len)
    }

    /// Roll every layer back to a shared prefix. This is used by models with
    /// speculative or forked decoding to discard unaccepted/tail tokens while
    /// retaining the already-computed prefix KV.
    pub(crate) fn trim_to(&mut self, len: usize) -> Result<(), Error> {
        for layer in &mut self.layers {
            layer
                .trim_to(len)
                .map_err(|e| candle_to_ocr_inference("Qwen3", "trim causal KV cache", e))?;
        }
        Ok(())
    }
}

#[derive(Debug)]
struct SdarAttention {
    qkv: ParallelLinear<3>,
    o_proj: LinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl SdarAttention {
    fn load(cfg: &SdarConfig, vb: VarBuilder, quant: crate::Quantization) -> Result<Self, Error> {
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "SDAR: num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }
        let head_dim = cfg.head_dim()?;
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let qkv = ParallelLinear::load_with_bias_quantized(
            cfg.hidden_size,
            [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)],
            cfg.attention_bias,
            quant,
            vb.clone(),
        )?;
        let o_proj = LinearLayer::load_b(
            q_dim,
            cfg.hidden_size,
            cfg.attention_bias,
            quant,
            vb.pp("o_proj"),
        )?;
        let q_norm = rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))
            .map_err(|e| candle_to_ocr_inference("SDAR", "load q_norm", e))?;
        let k_norm = rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))
            .map_err(|e| candle_to_ocr_inference("SDAR", "load k_norm", e))?;
        Ok(Self {
            qkv,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn project_qkv(
        &self,
        hidden: &Tensor,
        rope: &RotaryTables,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        let (b, s, _) = hidden.dims3()?;
        #[cfg(feature = "cuda")]
        if b == 1
            && self.head_dim == 128
            && let Some(table) = &rope.packed
        {
            use crate::runtime::cuda::dynamic_kv::FusedRmsNormRopeBf16;
            let packed = self.qkv.forward_packed(hidden)?;
            let q_width = self.num_heads * self.head_dim;
            let apply = |norm: &RmsNorm, num_heads, projection_offset, include_v| {
                packed.apply_op3_no_bwd(
                    table,
                    norm.weight(),
                    &FusedRmsNormRopeBf16 {
                        projection_width: q_width + 2 * self.num_kv_heads * self.head_dim,
                        projection_offset,
                        num_heads,
                        query_len: s,
                        head_dim: self.head_dim,
                        eps: norm.eps() as f32,
                        include_v,
                    },
                )
            };
            let q = apply(&self.q_norm, self.num_heads, 0, false)?;
            let kv = apply(&self.k_norm, self.num_kv_heads, q_width, true)?;
            return Ok((q, kv.get(0)?, kv.get(1)?));
        }
        let [q, k, v] = self.qkv.forward(hidden)?;
        let heads = |x: Tensor, n, norm: Option<&RmsNorm>| -> candle_core::Result<Tensor> {
            let x = x.reshape((b, s, n, self.head_dim))?;
            let x = match norm {
                Some(norm) => norm.forward(&x.contiguous()?)?,
                None => x,
            };
            x.transpose(1, 2)?.contiguous()
        };
        let q = heads(q, self.num_heads, Some(&self.q_norm))?;
        let k = heads(k, self.num_kv_heads, Some(&self.k_norm))?;
        Ok((
            rope_native(&q, &rope.cos, &rope.sin, "SDAR")?,
            rope_native(&k, &rope.cos, &rope.sin, "SDAR")?,
            heads(v, self.num_kv_heads, None)?,
        ))
    }

    fn forward(
        &self,
        hidden: &Tensor,
        rope: &RotaryTables,
        mask: Option<&Tensor>,
        cache: &mut LayerKvCache,
        mode: AttentionMode,
    ) -> Result<Tensor, Error> {
        let (b, s, _) = hidden
            .dims3()
            .map_err(|e| candle_to_ocr_inference("SDAR", "attn dims", e))?;

        #[cfg(all(feature = "metal", target_os = "macos"))]
        if mode.store_kv && cache.shared_prefix.is_none() && hidden.device().is_metal() {
            let rotary = crate::runtime::metal::packed_qkv::PackedRotary {
                heads: self.num_heads,
                kv_heads: self.num_kv_heads,
                dim: self.head_dim,
                cos: &rope.cos,
                sin: &rope.sin,
                norms: Some((&self.q_norm, &self.k_norm)),
                interleaved: false,
            };
            if let Some((q, k, v)) = rotary.eager(&mut cache.committed, &self.qkv, hidden)? {
                cache.transient = None;
                let attn = crate::runtime::attention::speculative_decode_attention(
                    &q,
                    &k,
                    &v,
                    mask,
                    self.scale,
                    mode.is_causal,
                    self.num_heads / self.num_kv_heads,
                )?;
                return self.project_attention_output(&attn, b, s);
            }
        }
        let (q, k, v) = self.project_qkv(hidden, rope)?;

        // Committed causal/decode KV uses appendable backing storage. SDAR's
        // in-flight block overwrites private contiguous scratch; the committed
        // prefix and the attention segment count stay unchanged.
        let segments = cache
            .kv_segments(&k, &v, mode.store_kv)
            .map_err(|e| proc_err("SDAR kv cache update", e))?;

        let n_rep = self.num_heads / self.num_kv_heads;
        let flash = if mask.is_none() && segments.len() == 1 {
            flash_attention(
                &q,
                &segments[0].0,
                &segments[0].1,
                self.scale,
                mode.is_causal,
            )
            .map_err(|e| candle_to_ocr_inference("SDAR", "flash attention", e))?
        } else {
            None
        };
        let attn = match flash {
            Some(attn) => attn,
            None if segments.len() == 1 => crate::runtime::attention::speculative_decode_attention(
                &q,
                &segments[0].0,
                &segments[0].1,
                mask,
                self.scale,
                mode.is_causal,
                n_rep,
            )
            .map_err(|e| candle_to_ocr_inference("SDAR", "grouped-query attention", e))?,
            None => {
                let refs = segments.iter().map(|(k, v)| (k, v)).collect::<Vec<_>>();
                segmented_scaled_dot_product_attention_gqa(
                    &q,
                    &refs,
                    mask,
                    self.scale,
                    mode.is_causal,
                    n_rep,
                )
                .map_err(|e| candle_to_ocr_inference("SDAR", "segmented GQA", e))?
            }
        };
        self.project_attention_output(&attn, b, s)
    }

    fn project_attention_output(&self, attn: &Tensor, b: usize, s: usize) -> Result<Tensor, Error> {
        let attn = attn
            .transpose(1, 2)
            .map_err(|e| proc_err("SDAR attn out transpose", e))?
            .reshape((b, s, self.num_heads * self.head_dim))
            .map_err(|e| proc_err("SDAR attn out reshape", e))?;
        self.o_proj
            .forward(&attn)
            .map_err(|e| candle_to_ocr_inference("SDAR", "o_proj", e))
    }

    fn forward_batch(
        &self,
        hidden: &Tensor,
        rope: &RotaryTables,
        caches: &mut [&mut LayerKvCache],
        mode: AttentionMode,
        masks: &mut CausalMaskCache,
    ) -> Result<Tensor, Error> {
        let (b, s, _) = hidden
            .dims3()
            .map_err(|e| candle_to_ocr_inference("Qwen3", "batched attn dims", e))?;
        if b != caches.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "Qwen3 batched attention has {b} rows but {} caches",
                    caches.len()
                ),
            });
        }
        let (q, k, v) = self.project_qkv(hidden, rope)?;
        let n_rep = self.num_heads / self.num_kv_heads;
        let mut rows = Vec::with_capacity(b);
        // Projection and MLP work stay batched, but variable-length forked KV
        // currently requires one segmented-attention launch sequence per row.
        // A future ragged/paged kernel can remove this remaining launch loop.
        for (row, cache) in caches.iter_mut().enumerate() {
            let q_row = q
                .narrow(0, row, 1)
                .map_err(|e| proc_err("batch Q row", e))?;
            let k_row = k
                .narrow(0, row, 1)
                .map_err(|e| proc_err("batch K row", e))?;
            let v_row = v
                .narrow(0, row, 1)
                .map_err(|e| proc_err("batch V row", e))?;
            let segments = cache
                .kv_segments(&k_row, &v_row, mode.store_kv)
                .map_err(|e| proc_err("batched Qwen3 KV update", e))?;
            let refs = segments.iter().map(|(k, v)| (k, v)).collect::<Vec<_>>();
            // This path never attempts flash attention. Preserve Metal's
            // unmasked dispatch; CPU/CUDA reach the same eager arithmetic
            // with the same mask, shared across layers and equal-length rows.
            let mask = if mode.is_causal && !q_row.device().is_metal() {
                let kv_len = segments.iter().map(|(k, _)| k.dims()[2]).sum();
                Some(
                    masks
                        .get(s, kv_len, q_row.dtype(), q_row.device())
                        .map_err(|e| proc_err("batched Qwen3 causal mask", e))?,
                )
            } else {
                None
            };
            if q_row.device().is_metal() && mode.is_causal && (2..=8).contains(&s) {
                rows.push(attend_verified_prefixes(
                    &q_row, &segments, self.scale, n_rep,
                )?);
                continue;
            }
            rows.push(
                segmented_scaled_dot_product_attention_gqa(
                    &q_row,
                    &refs,
                    mask.as_ref(),
                    self.scale,
                    mode.is_causal,
                    n_rep,
                )
                .map_err(|e| candle_to_ocr_inference("Qwen3", "batched segmented GQA", e))?,
            );
        }
        let attn = Tensor::cat(&rows, 0)?;
        self.project_attention_output(&attn, b, s)
    }
}

/// Use the same softmax width and value reduction as each ordinary AR step,
/// including the private KV tail of a fork with an immutable shared prefix.
fn attend_verified_prefixes(
    q: &Tensor,
    segments: &[(Tensor, Tensor)],
    scale: f64,
    groups: usize,
) -> candle_core::Result<Tensor> {
    if let [(k, v)] = segments {
        return crate::runtime::attention::speculative_decode_attention(
            q, k, v, None, scale, true, groups,
        );
    }
    let [(shared_k, shared_v), (local_k, local_v)] = segments else {
        candle_core::bail!("SDAR verification requires one or two KV segments")
    };
    let (_, heads, seq, dim) = q.dims4()?;
    let kv_heads = shared_k.dim(1)?;
    let shared = shared_k.dim(2)?;
    let past = local_k.dim(2)? - seq;
    let queries = q.reshape((kv_heads, groups * seq, dim))?;
    // The inherited prefix is identical for every row. Share its two large
    // matrix products while retaining the AR width for each private tail.
    let keys = shared_k.reshape((kv_heads, shared, dim))?.transpose(1, 2)?;
    let prefix_scores = (queries.matmul(&keys)? * scale)?
        .reshape((heads, seq, shared))?
        .to_dtype(DType::F32)?;
    let mut prefix_weights = Vec::with_capacity(seq);
    let mut tail_context = Vec::with_capacity(seq);
    for i in 0..seq {
        let end = past + i + 1;
        let row = q.narrow(2, i, 1)?.reshape((kv_heads, groups, dim))?;
        let keys = local_k
            .narrow(2, 0, end)?
            .reshape((kv_heads, end, dim))?
            .transpose(1, 2)?;
        let tail_scores = (row.matmul(&keys)? * scale)?
            .reshape((heads, 1, end))?
            .to_dtype(DType::F32)?;
        let scores = Tensor::cat(&[&prefix_scores.narrow(1, i, 1)?, &tail_scores], 2)?;
        // Slice the F32 probabilities before casting. A private half row may
        // start at an odd element, which Metal cannot bind to a strided copy.
        let weights = candle_nn::ops::softmax_last_dim(&scores.contiguous()?)?;
        prefix_weights.push(weights.narrow(2, 0, shared)?.to_dtype(q.dtype())?);
        let tail = weights
            .narrow(2, shared, end)?
            .to_dtype(q.dtype())?
            .reshape((kv_heads, groups, end))?;
        let values = local_v.narrow(2, 0, end)?.reshape((kv_heads, end, dim))?;
        tail_context.push(tail.matmul(&values)?.reshape((1, heads, 1, dim))?);
    }
    let prefix = Tensor::cat(&prefix_weights, 1)?
        .reshape((kv_heads, groups * seq, shared))?
        .matmul(&shared_v.reshape((kv_heads, shared, dim))?)?
        .reshape((1, heads, seq, dim))?;
    prefix + Tensor::cat(&tail_context, 2)?
}

#[derive(Debug)]
pub(crate) struct SdarLayer {
    input_layernorm: RmsNorm,
    self_attn: SdarAttention,
    post_attention_layernorm: RmsNorm,
    mlp: SwiGluMlp,
}

impl SdarLayer {
    fn load(cfg: &SdarConfig, vb: VarBuilder, quant: crate::Quantization) -> Result<Self, Error> {
        let input_layernorm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))
            .map_err(|e| candle_to_ocr_inference("SDAR", "load input_layernorm", e))?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference("SDAR", "load post_attn_ln", e))?;
        let self_attn = SdarAttention::load(cfg, vb.pp("self_attn"), quant)?;
        let mlp =
            SwiGluMlp::load_quantized(cfg.hidden_size, cfg.intermediate_size, quant, vb.pp("mlp"))
                .map_err(|e| candle_to_ocr_inference("SDAR", "load mlp", e))?;
        Ok(Self {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    fn feed_forward(
        &self,
        residual: &Tensor,
        attention: &Tensor,
    ) -> Result<(Tensor, Tensor), Error> {
        let (sum, normed) = residual_rms_norm(residual, attention, &self.post_attention_layernorm)?;
        Ok((sum, self.mlp.forward(&normed)?))
    }
}

/// SDAR decoder stack + tied/untied LM head.
pub struct SdarModel {
    embed_tokens: Embedding,
    layers: Vec<SdarLayer>,
    norm: RmsNorm,
    lm_head: LinearLayer,
    rotary: RotaryEmbedding,
    dtype: DType,
    device: Device,
}

#[allow(dead_code)]
impl SdarModel {
    /// `vb` should point at `language_model` (so `vb.pp("model")` is the
    /// decoder and `vb.pp("lm_head")` the output projection).
    pub fn load(
        cfg: &SdarConfig,
        vb: VarBuilder,
        dtype: DType,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let model_vb = vb.pp("model");
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, model_vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference("SDAR", "load embed_tokens", e))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(SdarLayer::load(
                cfg,
                model_vb.pp(format!("layers.{i}")),
                quant,
            )?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, model_vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference("SDAR", "load norm", e))?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(embed_tokens.embeddings().clone(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))
                .map_err(|e| candle_to_ocr_inference("SDAR", "load lm_head", e))?
        };
        let head_dim = cfg.head_dim()?;
        let rotary = RotaryEmbedding::new_dynamic(head_dim, cfg.rope_theta, vb.device())?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head: LinearLayer::for_lm_head(lm_head, quant)?,
            rotary,
            dtype,
            device: vb.device().clone(),
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_ar_cuda_graph(
        &self,
        graph: &mut Option<crate::runtime::decoder_graph::slots::SlotGraph>,
        prompt: usize,
        budget: usize,
    ) -> Result<bool, Error> {
        use crate::runtime::decoder_graph::{
            decoder_cache_capacity,
            slots::{SlotDecoder, SlotGraph},
        };
        const LIMIT: usize = 16384;
        if !self.lm_head.supports_cuda_graph(1)
            || !self.supports_slots()
            || prompt.saturating_add(budget) > LIMIT
        {
            return Ok(false);
        }
        let Some(cap) = decoder_cache_capacity(prompt, budget, LIMIT) else {
            return Ok(false);
        };
        if graph.as_ref().is_none_or(|g| g.cache_len < cap) {
            if let Some(old) = graph.take() {
                old.dispose();
            }
            *graph = SlotGraph::capture(self, 1, cap, &self.lm_head)?;
        }
        Ok(graph.is_some())
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Embed token ids `(1, S)` into `(1, S, hidden)`.
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference("SDAR", "embed", e))
    }

    fn rope_for(&self, positions: &[i64]) -> Result<(Tensor, Tensor), Error> {
        let s = positions.len();
        let pos = Tensor::from_vec(positions.to_vec(), (1, 1, s), &self.device)
            .map_err(|e| proc_err("SDAR position_ids tensor", e))?;
        self.rotary.forward_multi_axis(&pos, self.dtype)
    }

    fn rope_for_batch(&self, positions: &[Vec<i64>]) -> Result<(Tensor, Tensor), Error> {
        let batch = positions.len();
        let seq = positions.first().map_or(0, Vec::len);
        if batch == 0 || seq == 0 || positions.iter().any(|row| row.len() != seq) {
            return Err(Error::InvalidInput {
                message: "Qwen3 batched positions must be a non-empty rectangle".to_string(),
            });
        }
        let flat = positions.iter().flatten().copied().collect::<Vec<_>>();
        let pos = Tensor::from_vec(flat, (1, batch, seq), &self.device)
            .map_err(|e| proc_err("Qwen3 batched position tensor", e))?;
        self.rotary.forward_multi_axis(&pos, self.dtype)
    }

    /// Run the decoder over `inputs_embeds` `(1, S, hidden)` at the given
    /// absolute `positions`, returning the post-norm hidden states `(1, S, hidden)`.
    /// `mask` is an additive attention bias `(1, 1, S, kv_len)` or `None` for
    /// full attention. `kv_len` is the complete logical cache length, including
    /// any inherited shared prefix and the branch-private tail. When `store_kv`
    /// is set, each layer commits its KV.
    pub fn forward(
        &self,
        inputs_embeds: &Tensor,
        positions: &[i64],
        mask: Option<&Tensor>,
        cache: &mut SdarKvCache,
        store_kv: bool,
    ) -> Result<Tensor, Error> {
        self.forward_inner(inputs_embeds, positions, mask, cache, store_kv, false)
    }

    /// Run the same Qwen3 decoder in ordinary autoregressive causal mode.
    ///
    /// SDAR itself uses block-level masks and therefore calls [`Self::forward`]
    /// with non-causal attention. Multimodal models that share its Qwen3 +
    /// QK-norm backbone can use this path for flash-attention prefill and
    /// token-by-token decoding without duplicating the decoder stack.
    pub(crate) fn forward_causal(
        &self,
        inputs_embeds: &Tensor,
        positions: &[i64],
        cache: &mut SdarKvCache,
        store_kv: bool,
    ) -> Result<Tensor, Error> {
        self.forward_inner(inputs_embeds, positions, None, cache, store_kv, true)
    }

    /// Continuous-batching decode for independent requests with distinct,
    /// forkable KV caches. Rows must have the same query length (ordinary
    /// decode uses 1; P-MTP verification uses `k + 1`), while their cached
    /// prefix lengths may differ.
    pub(crate) fn forward_causal_batch(
        &self,
        inputs_embeds: &Tensor,
        positions: &[Vec<i64>],
        caches: &mut [&mut SdarKvCache],
        masks: &mut CausalMaskCache,
    ) -> Result<Tensor, Error> {
        let (batch, seq, _) = inputs_embeds
            .dims3()
            .map_err(|e| candle_to_ocr_inference("Qwen3", "batched input shape", e))?;
        if batch != positions.len()
            || batch != caches.len()
            || positions.iter().any(|p| p.len() != seq)
        {
            return Err(Error::InvalidInput {
                message: format!(
                    "Qwen3 batch mismatch: embeddings={batch}x{seq}, positions={}, caches={}",
                    positions.len(),
                    caches.len()
                ),
            });
        }
        // Compact batch GEMV and single-sequence GEMV have different reduction
        // orders on Metal. Keep each branch's verification rows on the batch
        // axis for projections, and restore sequence order for its private KV.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if inputs_embeds.device().is_metal() && batch > 1 && (2..=8).contains(&seq) {
            let mut verified = Vec::with_capacity(batch);
            for (row, cache) in caches.iter_mut().enumerate() {
                let (cos, sin) = self.rope_for(&positions[row])?;
                let as_batch = |t: Tensor| t.reshape((seq, 1, 1, t.dim(candle_core::D::Minus1)?));
                let rope = RotaryTables::new(as_batch(cos)?, as_batch(sin)?)?;
                let embeds = inputs_embeds.get(row)?.unsqueeze(1)?;
                let hidden = self.forward_layers(&embeds, |i, attn, x| {
                    let (q, k, v) = attn.project_qkv(x, &rope)?;
                    let sequence = |t: Tensor| t.transpose(0, 2)?.contiguous();
                    let segments =
                        cache.layers[i].kv_segments(&sequence(k)?, &sequence(v)?, true)?;
                    let q = sequence(q)?;
                    let groups = attn.num_heads / attn.num_kv_heads;
                    let ctx = attend_verified_prefixes(&q, &segments, attn.scale, groups)?;
                    attn.project_attention_output(&ctx, seq, 1)
                })?;
                verified.push(hidden.transpose(0, 1)?);
            }
            return Ok(Tensor::cat(&verified, 0)?);
        }
        let (cos, sin) = self.rope_for_batch(positions)?;
        let rope = RotaryTables::new(cos.squeeze(0)?.unsqueeze(1)?, sin.squeeze(0)?.unsqueeze(1)?)?;
        let mode = AttentionMode {
            store_kv: true,
            is_causal: true,
        };
        self.forward_layers(inputs_embeds, |index, attn, normed| {
            let mut rows = caches
                .iter_mut()
                .map(|cache| &mut cache.layers[index])
                .collect::<Vec<_>>();
            attn.forward_batch(normed, &rope, &mut rows, mode, masks)
        })
    }

    fn forward_inner(
        &self,
        inputs_embeds: &Tensor,
        positions: &[i64],
        mask: Option<&Tensor>,
        cache: &mut SdarKvCache,
        store_kv: bool,
        is_causal: bool,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self.rope_for(positions)?;
        let rope = RotaryTables::new(cos, sin)?;
        let mode = AttentionMode {
            store_kv,
            is_causal,
        };
        self.forward_layers(inputs_embeds, |index, attn, normed| {
            let layer_cache = cache
                .layers
                .get_mut(index)
                .ok_or_else(|| Error::invalid_input("SDAR KV cache is missing a decoder layer"))?;
            attn.forward(normed, &rope, mask, layer_cache, mode)
        })
    }

    fn forward_layers(
        &self,
        embeds: &Tensor,
        mut attention: impl FnMut(usize, &SdarAttention, &Tensor) -> Result<Tensor, Error>,
    ) -> Result<Tensor, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(embeds) {
            use crate::runtime::metal::norm_add::{NextNorm, swiglu_layers};
            return swiglu_layers(
                embeds,
                &self.layers,
                &self.norm,
                NextNorm::FusedResidual,
                |l| (&l.input_layernorm, &l.post_attention_layernorm, &l.mlp),
                |i, layer, x| attention(i, &layer.self_attn, x),
            );
        }
        let input_norm = |i| {
            self.layers
                .get(i)
                .map_or(&self.norm, |l: &SdarLayer| &l.input_layernorm)
        };
        let mut residual = embeds.clone();
        let mut normed = input_norm(0).forward(embeds)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let delta = attention(index, &layer.self_attn, &normed)?;
            let (sum, mlp) = layer.feed_forward(&residual, &delta)?;
            (residual, normed) = residual_rms_norm(&sum, &mlp, input_norm(index + 1))?;
        }
        Ok(normed)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn greedy_ids(&self, hidden: &Tensor) -> Result<Option<Tensor>, Error> {
        Ok(self.lm_head.try_metal_greedy_argmax(hidden, 1.)?)
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn greedy_rows(&self, hidden: &Tensor) -> Result<Vec<u32>, Error> {
        crate::runtime::ngram_spec::greedy_rows(&self.lm_head, hidden)
    }

    /// Project hidden states `(1, S, hidden)` to logits `(1, S, vocab)`.
    pub fn lm_logits(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        self.lm_head
            .forward(hidden)
            .map_err(|e| candle_to_ocr_inference("SDAR", "lm_head", e))
    }
}

#[cfg(feature = "cuda")]
impl crate::runtime::decoder_graph::slots::SlotLayer for SdarLayer {
    fn kv_shape(&self) -> (usize, usize) {
        (self.self_attn.num_kv_heads, self.self_attn.head_dim)
    }
    fn scale(&self) -> f64 {
        self.self_attn.scale
    }
    fn input_norm(&self) -> &RmsNorm {
        &self.input_layernorm
    }
    fn project_normed(
        &self,
        normed: &Tensor,
        rope: &RotaryTables,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        self.self_attn.project_qkv(normed, rope)
    }
    fn feed_forward(&self, residual: &Tensor, output: &Tensor) -> Result<(Tensor, Tensor), Error> {
        let (b, s, _) = residual.dims3()?;
        let delta = self.self_attn.project_attention_output(output, b, s)?;
        self.feed_forward(residual, &delta)
    }
}
#[cfg(feature = "cuda")]
impl crate::runtime::decoder_graph::slots::SlotDecoder for SdarModel {
    type Layer = SdarLayer;
    const POSITION_AXES: usize = 1;
    fn name(&self) -> &'static str {
        "SDAR"
    }
    fn embedding(&self) -> &Embedding {
        &self.embed_tokens
    }
    fn layers(&self) -> &[Self::Layer] {
        &self.layers
    }
    fn final_norm(&self) -> &candle_nn::RmsNorm {
        &self.norm
    }
    fn angles(&self, positions: &Tensor) -> Result<RotaryTables, Error> {
        let (cos, sin) = self.rotary.forward_multi_axis(positions, self.dtype)?;
        Ok(RotaryTables::new(cos, sin)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    fn causal_graph_matches_eager_tokens_after_slot_reuse() -> Result<(), Error> {
        use crate::runtime::cuda::ArgmaxFirstBf16;
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let cfg: SdarConfig = serde_json::from_value(serde_json::json!({
            "vocab_size":97,"hidden_size":256,"intermediate_size":384,"num_hidden_layers":2,
            "num_attention_heads":2,"num_key_value_heads":1,"max_position_embeddings":512
        }))
        .unwrap();
        // Use repeatable weights without loading a checkpoint.
        device.set_seed(42)?;
        let vars = candle_nn::VarMap::new();
        // F32 initialization also works on devices without BF16 random kernels.
        let _init = SdarModel::load(
            &cfg,
            VarBuilder::from_varmap(&vars, DType::F32, &device),
            DType::F32,
            crate::Quantization::None,
        )?;
        let weights = vars
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(key, var)| Ok((key.clone(), var.as_tensor().detach().to_dtype(DType::BF16)?)))
            .collect::<candle_core::Result<_>>()?;
        let model = SdarModel::load(
            &cfg,
            VarBuilder::from_tensors(weights, DType::BF16, &device),
            DType::BF16,
            crate::Quantization::None,
        )?;
        let token = |logits: &Tensor| -> candle_core::Result<u32> {
            logits
                .reshape((1, cfg.vocab_size))?
                .apply_op1_no_bwd(&ArgmaxFirstBf16)?
                .get(0)?
                .to_scalar()
        };
        let mut graph = None;
        for len in [17usize, 3] {
            assert!(model.prepare_ar_cuda_graph(&mut graph, len, 5)?);
            let graph = graph.as_ref().unwrap();
            let ids = Tensor::arange(0u32, len as u32, &device)?.reshape((1, len))?;
            let embeds = model.embed(&ids)?;
            let pos = (0..len as i64).collect::<Vec<_>>();
            let mut cache = SdarKvCache::new(model.num_layers());
            let mut hidden = model
                .forward_causal(&embeds, &pos, &mut cache, true)?
                .narrow(1, len - 1, 1)?;
            let mut logits = graph.prefill(
                &model,
                0,
                &embeds,
                &Tensor::from_slice(&pos, (1, 1, len), &device)?,
            )?;
            for step in 0..5 {
                let expected_logits = model.lm_logits(&hidden)?.reshape((cfg.vocab_size,))?;
                let actual_logits = logits.reshape((cfg.vocab_size,))?;
                let max_diff = (actual_logits.to_dtype(DType::F32)?
                    - expected_logits.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
                assert!(
                    max_diff <= 0.05,
                    "prompt {len}, token {step}: max logit diff {max_diff} exceeds 0.05"
                );
                let expected = token(&expected_logits)?;
                let actual = token(&actual_logits)?;
                let mut sorted = expected_logits.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                sorted.sort_by(f32::total_cmp);
                let margin = sorted[sorted.len() - 1] - sorted[sorted.len() - 2];
                if margin > 0.05 {
                    assert_eq!(
                        actual, expected,
                        "prompt {len}, token {step}: diff={max_diff}, margin={margin}"
                    );
                }
                let position = (len + step) as u32;
                logits = graph.decode(&[expected, position, 0, position + 1])?;
                let embeds = model.embed(&Tensor::new(&[[expected]], &device)?)?;
                hidden = model.forward_causal(&embeds, &[position as i64], &mut cache, true)?;
            }
        }
        graph.unwrap().dispose();
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn forked_metal_verification_matches_ar_batch_widths() -> Result<(), Error> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let cfg: SdarConfig = serde_json::from_value(serde_json::json!({
            "vocab_size":97, "hidden_size":256, "intermediate_size":384,
            "num_hidden_layers":2, "num_attention_heads":2, "num_key_value_heads":1,
            "max_position_embeddings":256
        }))
        .unwrap();
        let vars = candle_nn::VarMap::new();
        let _ = SdarModel::load(
            &cfg,
            VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu),
            DType::F32,
            crate::Quantization::None,
        )?;
        let weights = vars
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(key, var)| {
                Ok((
                    key.clone(),
                    var.as_tensor().to_dtype(DType::F16)?.to_device(&device)?,
                ))
            })
            .collect::<candle_core::Result<_>>()?;
        let vb = VarBuilder::from_tensors(weights, DType::F16, &device);
        for quant in [
            crate::Quantization::None,
            crate::Quantization::Q8,
            crate::Quantization::Q4,
        ] {
            let model = SdarModel::load(&cfg, vb.clone(), DType::F16, quant)?;
            let mut parent = SdarKvCache::new(model.num_layers());
            let prompt = Tensor::arange(0u32, 20, &device)?.unsqueeze(0)?;
            model.forward_causal(
                &model.embed(&prompt)?,
                &(0..20).collect::<Vec<_>>(),
                &mut parent,
                true,
            )?;
            for batch in [1usize, 2, 5, 8] {
                let width = if batch == 1 { 7 } else { batch };
                let fork = || {
                    (0..batch)
                        .map(|row| parent.fork_at(12 + row))
                        .collect::<Result<Vec<_>, _>>()
                };
                let mut speculative = fork()?;
                let mut ar = fork()?;
                let inputs = Tensor::arange(0u32, (batch * width) as u32, &device)?
                    .reshape((batch, width))?;
                let embeds = model.embed(&inputs)?;
                let pos = (0..batch)
                    .map(|row| (0..width).map(|i| (12 + row + i) as i64).collect())
                    .collect::<Vec<Vec<_>>>();
                let mut masks = CausalMaskCache::default();
                let actual = model.forward_causal_batch(
                    &embeds,
                    &pos,
                    &mut speculative.iter_mut().collect::<Vec<_>>(),
                    &mut masks,
                )?;
                let mut steps = Vec::new();
                for i in 0..width {
                    let one = pos.iter().map(|row| vec![row[i]]).collect::<Vec<_>>();
                    steps.push(model.forward_causal_batch(
                        &embeds.narrow(1, i, 1)?.contiguous()?,
                        &one,
                        &mut ar.iter_mut().collect::<Vec<_>>(),
                        &mut masks,
                    )?);
                }
                let expected = crate::runtime::metal::float_bits(&Tensor::cat(&steps, 1)?)?;
                let actual = crate::runtime::metal::float_bits(&actual)?;
                assert_eq!(
                    expected.iter().zip(actual).position(|(a, b)| *a != b),
                    None,
                    "{quant} batch {batch} width {width}"
                );
            }
        }
        Ok(())
    }

    // The old transient path concatenated local committed KV on every call.
    fn check_transient(
        cache: &mut LayerKvCache,
        k: &Tensor,
        v: &Tensor,
    ) -> candle_core::Result<()> {
        let local = match (cache.committed.k(), cache.committed.v()) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[pk, k], 2)?, Tensor::cat(&[pv, v], 2)?),
            _ => (k.clone(), v.clone()),
        };
        let mut expected = cache.shared_prefix.iter().cloned().collect::<Vec<_>>();
        expected.push(local);
        let actual = cache.kv_segments(k, v, false)?;
        assert_eq!(actual.len(), expected.len());
        for ((ak, av), (ek, ev)) in actual.iter().zip(&expected) {
            for (a, e) in [(ak, ek), (av, ev)] {
                assert_eq!(a.dims(), e.dims());
                assert_eq!(a.stride(), e.stride());
                let bits = |t: &Tensor| -> candle_core::Result<Vec<u32>> {
                    Ok(t.flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect())
                };
                assert_eq!(bits(a)?, bits(e)?);
            }
        }
        Ok(())
    }

    #[test]
    fn committed_cache_appends_in_place_between_growths() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let mut cache = LayerKvCache::new();
        let prompt = Tensor::zeros((1, 2, 3, 4), DType::F32, &device)?;
        let token = Tensor::ones((1, 2, 1, 4), DType::F32, &device)?;

        let (prompt_k, _) = cache.full_kv(&prompt, &prompt, true)?;
        assert_eq!(prompt_k.dims(), &[1, 2, 3, 4]);
        assert_eq!(cache.committed.storage_capacity(), 3);

        let (first_decode_k, _) = cache.full_kv(&token, &token, true)?;
        assert_eq!(first_decode_k.dims(), &[1, 2, 4, 4]);
        assert_eq!(cache.committed.storage_capacity(), 6);

        let (second_decode_k, _) = cache.full_kv(&token, &token, true)?;
        assert_eq!(second_decode_k.dims(), &[1, 2, 5, 4]);
        assert_eq!(cache.committed.storage_capacity(), 6);

        let transient = Tensor::zeros((1, 2, 2, 4), DType::F32, &device)?;
        let (transient_k, _) = cache.full_kv(&transient, &transient, false)?;
        assert_eq!(transient_k.dims(), &[1, 2, 7, 4]);
        assert_eq!(cache.committed.current_seq_len(), 5);

        let scratch_id = transient_k.id();
        let values = [f32::from_bits(0x7fc0_0001), -0.0, f32::INFINITY, -3.0].repeat(4);
        let changed = Tensor::from_vec(values, (1, 2, 2, 4), &device)?;
        check_transient(&mut cache, &changed, &transient)?;
        assert_eq!(cache.transient.as_ref().unwrap().0.id(), scratch_id);
        assert_eq!(cache.committed.current_seq_len(), 5);
        // Change block size in both directions, including a strided source.
        check_transient(&mut cache, &token, &token)?;
        check_transient(&mut cache, &changed.narrow(2, 0, 1)?, &token)?;
        check_transient(&mut cache, &changed, &transient)?;
        assert!(cache.clone().transient.is_none());
        cache.full_kv(&token, &token, true)?;
        assert!(cache.transient.is_none());
        check_transient(&mut cache, &changed, &transient)?;
        cache.trim_to(4)?;
        assert!(cache.transient.is_none());
        check_transient(&mut cache, &changed, &transient)?;
        // Recommit different values at the same length: no stale prefix reuse.
        cache.full_kv(&transient, &transient, true)?;
        check_transient(&mut cache, &changed, &transient)?;
        cache.trim_to(0)?;
        check_transient(&mut cache, &changed, &transient)?;
        Ok(())
    }

    #[test]
    fn forked_cache_shares_prefix_and_owns_its_tail() -> Result<(), Error> {
        let device = Device::Cpu;
        let mut parent = SdarKvCache::with_capacity(2, 8);
        for layer in &mut parent.layers {
            let prefix = Tensor::zeros((1, 2, 4, 4), DType::F32, &device).unwrap();
            layer.full_kv(&prefix, &prefix, true).unwrap();
        }
        let mut child = parent.fork_at(3)?;
        assert_eq!(parent.seq_len(), 4);
        assert_eq!(child.seq_len(), 3);
        assert_eq!(child.shared_prefix_len(), 3);

        for layer in &mut parent.layers {
            let tail = Tensor::ones((1, 2, 2, 4), DType::F32, &device).unwrap();
            layer.full_kv(&tail, &tail, true).unwrap();
        }
        for layer in &mut child.layers {
            let tail = Tensor::ones((1, 2, 1, 4), DType::F32, &device).unwrap();
            layer.full_kv(&tail, &tail, true).unwrap();
        }
        assert_eq!(parent.seq_len(), 6);
        assert!(
            parent
                .layers
                .iter()
                .all(|layer| layer.committed.storage_capacity() == 8)
        );
        assert_eq!(child.seq_len(), 4);
        assert_eq!(child.shared_prefix_len(), 3);
        let block = Tensor::ones((1, 2, 2, 4), DType::F32, &device).unwrap();
        for layer in &mut parent.layers {
            check_transient(layer, &block, &block).unwrap(); // one segment
        }
        for layer in &mut child.layers {
            check_transient(layer, &block, &block).unwrap(); // two segments
            let scratch_id = layer.transient.as_ref().unwrap().0.id();
            let zeros = block.zeros_like().unwrap();
            check_transient(layer, &zeros, &block).unwrap();
            assert_eq!(layer.transient.as_ref().unwrap().0.id(), scratch_id);
        }
        let mut grandchild = child.fork_at(4)?;
        assert!(
            grandchild
                .layers
                .iter()
                .all(|layer| layer.transient.is_none())
        );
        for layer in &mut grandchild.layers {
            check_transient(layer, &block, &block).unwrap();
        }
        child.trim_to(2)?; // shorten the inherited prefix and discard local KV
        for layer in &mut child.layers {
            check_transient(layer, &block, &block).unwrap();
        }
        assert_eq!(parent.seq_len(), 6);
        assert_eq!(grandchild.seq_len(), 4);
        Ok(())
    }
}
