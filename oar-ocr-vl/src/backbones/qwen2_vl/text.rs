//! Qwen2-family text decoder shared by the MinerU2.5 and TeleOCR towers.
//!
//! Both checkpoints carry the same Qwen2/Qwen2.5 decoder stack (mrope
//! attention over a TrimmableKvCache); they differ only in knobs expressed
//! by [`Qwen2VlTextConfig`]: whether the attention projections carry a bias
//! and whether each head is normalised by `q_norm`/`k_norm` (RMSNorm over
//! `head_dim`, applied after the projection and before RoPE). The CUDA
//! decode-graph lifecycle (single-bucket capture, capacity-based reuse,
//! eager fallback) is written once here for both.

use crate::attention::{
    RotaryEmbedding, flash_attention, select_rope_sections, speculative_decode_attention,
};
use crate::error::Error;
use crate::runtime::cache::TrimmableKvCache;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::DynamicKvAppend;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, CudaGraphInputs, DecoderCudaGraph, GraphMap, GraphSlot,
    try_capture_decoder_graph,
};
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{decoder_cache_capacity, slots::SlotGraph};
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::{LinearLayer, ParallelLinear, SwiGluMlp, residual_rms_norm};
use crate::runtime::tensor::{RotaryTables, rope_native};
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::{IndexOp, Tensor};
use candle_nn::{Embedding, Module, VarBuilder, embedding, rms_norm};
use std::cell::RefCell;
use std::sync::Arc;

/// Text-decoder configuration for the shared Qwen2-family tower. Each model
/// converts its checkpoint config into this struct; the knob fields carry
/// the per-model differences so the decoder code itself stays shared.
#[derive(Debug, Clone)]
pub struct Qwen2VlTextConfig {
    /// Model name prefixing every error message (byte-identical to the
    /// per-model towers this replaces).
    pub model_name: &'static str,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    /// Effective attention head dim, computed by the caller (MinerU2.5
    /// derives it from `hidden_size / num_attention_heads`; TeleOCR
    /// prefers its explicit config field).
    pub head_dim: usize,
    pub mrope_section: Vec<usize>,
    /// Whether the q/k/v projections load a bias term.
    pub attention_bias: bool,
    /// Whether each head is normalised by `self_attn.q_norm`/`k_norm`
    /// (RMSNorm over `head_dim`) before RoPE.
    pub qk_head_norm: bool,
    /// Upper bound on the decode-graph KV bucket.
    pub decode_cache_len: usize,
}

#[derive(Debug)]
struct Qwen2VlAttention {
    qkv: ParallelLinear<3>,
    o_proj: LinearLayer,
    /// Per-head RMSNorm applied to Q after projection, before RoPE.
    q_norm: Option<candle_nn::RmsNorm>,
    /// Per-head RMSNorm applied to K after projection, before RoPE.
    k_norm: Option<candle_nn::RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    model_name: &'static str,
    kv_cache: RefCell<TrimmableKvCache>,
}

impl Qwen2VlAttention {
    fn load(
        cfg: &Qwen2VlTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{}: num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.model_name, cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }
        let head_dim = cfg.head_dim;
        // TeleOCR (and Qwen2.5 generally) drops the projection biases;
        // MinerU2.5 keeps them on q/k/v. `o_proj` never carries one.
        let q_width = cfg.num_attention_heads * cfg.head_dim;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let qkv = ParallelLinear::load_with_bias_quantized(
            cfg.hidden_size,
            [
                ("q_proj", q_width),
                ("k_proj", kv_width),
                ("v_proj", kv_width),
            ],
            cfg.attention_bias,
            quant,
            vb.pp("self_attn"),
        )?;
        let o_proj = LinearLayer::load_no_bias(
            cfg.num_attention_heads * head_dim,
            cfg.hidden_size,
            quant,
            vb.pp("self_attn.o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load o_proj", e))?;
        let q_norm = if cfg.qk_head_norm {
            Some(
                rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("self_attn.q_norm"))
                    .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load q_norm", e))?,
            )
        } else {
            None
        };
        let k_norm = if cfg.qk_head_norm {
            Some(
                rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("self_attn.k_norm"))
                    .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load k_norm", e))?,
            )
        } else {
            None
        };

        // Trim/gather-capable KV cache.
        let kv_cache = TrimmableKvCache::new(2, cfg.max_position_embeddings.max(8192));

        Ok(Self {
            qkv,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            head_dim,
            scaling: (head_dim as f64).powf(-0.5),
            model_name: cfg.model_name,
            kv_cache: RefCell::new(kv_cache),
        })
    }

    fn project_and_append(
        &self,
        hidden_states: &Tensor,
        rope: &RotaryTables,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(hidden_states)
            && self.q_norm.is_some()
            && let Some(qkv) = self.packed_rotary(&rope.cos, &rope.sin).eager(
                &mut self.kv_cache.borrow_mut(),
                &self.qkv,
                hidden_states,
            )?
        {
            return Ok(qkv);
        }
        let (q, k, v) = self.project_qkv(hidden_states, rope)?;

        let (k, v) = self
            .kv_cache
            .borrow_mut()
            .append(&k, &v)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attn kv_cache append", e))?;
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
            norms: self.q_norm.as_ref().zip(self.k_norm.as_ref()),
            interleaved: false,
        }
    }

    fn project_qkv(
        &self,
        hidden_states: &Tensor,
        rope: &RotaryTables,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        let (b, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attn hidden_states dims3", e))?;

        let [q, k, v] = self.qkv.forward(hidden_states)?;
        let heads =
            |x: Tensor, n, norm: Option<&candle_nn::RmsNorm>| -> candle_core::Result<Tensor> {
                let x = x.reshape((b, seq_len, n, self.head_dim))?;
                let x = match norm {
                    Some(norm) => norm.forward(&x.contiguous()?)?,
                    None => x,
                };
                x.transpose(1, 2)?.contiguous()
            };
        let q = heads(q, self.num_heads, self.q_norm.as_ref())?;
        let k = heads(k, self.num_kv_heads, self.k_norm.as_ref())?;
        let v = heads(v, self.num_kv_heads, None)?;
        #[cfg(feature = "cuda")]
        if b == 1
            && let Some(table) = &rope.packed
            && self.head_dim.is_multiple_of(2)
        {
            let rotate = |x: &Tensor| -> candle_core::Result<Tensor> {
                let output = x.zeros_like()?;
                output.inplace_op3(x, table, &crate::runtime::cuda::dynamic_kv::FusedRopeBf16)?;
                Ok(output)
            };
            return Ok((rotate(&q)?, rotate(&k)?, v));
        }
        let q = rope_native(&q, &rope.cos, &rope.sin, self.model_name)?;
        let k = rope_native(&k, &rope.cos, &rope.sin, self.model_name)?;
        Ok((q, k, v))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        rope: &RotaryTables,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (b, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attn hidden_states dims3", e))?;
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let (q, k, v) = if attention_mask.is_none()
            && self.kv_cache.borrow().uses_q8(hidden_states, self.head_dim)
        {
            let (q, k, v) = self.project_qkv(hidden_states, rope)?;
            if let Some(out) = self
                .kv_cache
                .borrow_mut()
                .append_q8(&q, &k, &v, self.scaling)?
            {
                return self.project_attention_output(&out, b, seq_len);
            }
            (q, k, v)
        } else {
            self.project_and_append(hidden_states, rope)?
        };
        #[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
        let (q, k, v) = self.project_and_append(hidden_states, rope)?;
        let is_causal = attention_mask.is_none();
        let flash = if b == 1 {
            flash_attention(&q, &k, &v, self.scaling, seq_len > 1)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "flash attention", e))?
        } else {
            None
        };
        let attn_output = match flash {
            Some(attn) => attn,
            None => speculative_decode_attention(
                &q,
                &k,
                &v,
                attention_mask,
                self.scaling,
                is_causal,
                self.num_kv_groups,
            )
            .map_err(|e| candle_to_ocr_inference(self.model_name, "grouped-query attention", e))?,
        };
        self.project_attention_output(&attn_output, b, seq_len)
    }

    fn project_attention_output(
        &self,
        attn_output: &Tensor,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor, Error> {
        let attn_output = attn_output
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attn output transpose", e))?
            .reshape((batch, seq_len, self.num_heads * self.head_dim))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attn output reshape", e))?;

        self.o_proj
            .forward(&attn_output)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attn o_proj", e))
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        let (dtype, device) = self.qkv.graph_context()?;
        let template = Tensor::zeros(
            (1, self.num_kv_heads, query_len, self.head_dim),
            dtype,
            &device,
        )
        .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic KV template", e))?;
        self.kv_cache
            .borrow_mut()
            .initialize_storage_with_capacity(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "initialize dynamic KV", e))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        rope: &RotaryTables,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (batch, query_len, _) = hidden_states.dims3().map_err(|e| {
            candle_to_ocr_inference(self.model_name, "dynamic attention hidden shape", e)
        })?;
        if batch != 1 {
            return Err(Error::Config {
                message: format!(
                    "{} CUDA-graph attention requires batch size 1",
                    self.model_name
                ),
            });
        }
        let (q, k, v) = self.project_qkv(hidden_states, rope)?;
        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: format!("{} dynamic KV storage is not initialized", self.model_name),
        })?;
        drop(cache);
        let append = DynamicKvAppend {
            query_len,
            cache_len,
        };
        cache_k
            .inplace_op3(&k, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic key cache append", e))?;
        cache_v.inplace_op3(&v, kv_lengths, &append).map_err(|e| {
            candle_to_ocr_inference(self.model_name, "dynamic value cache append", e)
        })?;

        let attn = crate::runtime::attention::dynamic_decode_attention(
            &q,
            &cache_k,
            &cache_v,
            query_lengths,
            kv_lengths,
            None,
            self.scaling,
        )
        .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic attention", e))?;
        self.project_attention_output(&attn, batch, query_len)
    }

    fn clear_kv_cache(&self) {
        self.kv_cache.borrow_mut().reset();
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.kv_cache
            .borrow_mut()
            .trim_to(len)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "trim KV cache", e))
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
            .map_err(|e| candle_to_ocr_inference(self.model_name, "set dynamic KV length", e))
    }
}

pub struct Qwen2VlDecoderLayer {
    self_attn: Qwen2VlAttention,
    mlp: SwiGluMlp,
    input_layernorm: candle_nn::RmsNorm,
    post_attention_layernorm: candle_nn::RmsNorm,
    model_name: &'static str,
}

impl Qwen2VlDecoderLayer {
    fn load(
        cfg: &Qwen2VlTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let self_attn = Qwen2VlAttention::load(cfg, vb.clone(), quant)?;
        let mlp =
            SwiGluMlp::load_quantized(cfg.hidden_size, cfg.intermediate_size, quant, vb.pp("mlp"))
                .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load mlp", e))?;
        let input_layernorm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load input_layernorm", e))?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load post_attention_layernorm", e))?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            model_name: cfg.model_name,
        })
    }

    fn finish(&self, residual: &Tensor, attention: &Tensor) -> Result<Tensor, Error> {
        let (sum, normed) = residual_rms_norm(residual, attention, &self.post_attention_layernorm)?;
        Ok((sum + self.mlp.forward(&normed)?)?)
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        rope: &RotaryTables,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden_states = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "input_layernorm", e))?;
        let hidden_states = self
            .self_attn
            .forward(&hidden_states, rope, attention_mask)?;
        self.finish(&residual, &hidden_states)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        rope: &RotaryTables,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden_states = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "input_layernorm", e))?;
        let hidden_states =
            self.self_attn
                .forward_dynamic(&hidden_states, rope, query_lengths, kv_lengths)?;
        self.finish(&residual, &hidden_states)
    }

    fn clear_kv_cache(&self) {
        self.self_attn.clear_kv_cache();
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.self_attn.kv_cache_len()
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.self_attn.set_kv_cache_len(len)
    }
}

pub struct Qwen2VlTextModel {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    decode_graph: GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
    #[cfg(feature = "cuda")]
    batch_graphs: GraphMap<usize, SlotGraph>,
    embed_tokens: Embedding,
    layers: Vec<Qwen2VlDecoderLayer>,
    norm: candle_nn::RmsNorm,
    rotary_emb: Arc<RotaryEmbedding>,
    mrope_section: Vec<usize>,
    model_name: &'static str,
    #[cfg(feature = "cuda")]
    decode_cache_len: usize,
    // Must stay the last field: it drops last and drains CUDA errors the
    // other fields' frees may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl crate::runtime::metal::regions::RegionDecoder for Qwen2VlTextModel {
    fn embedding(&self) -> &candle_nn::Embedding {
        &self.embed_tokens
    }
    fn kv_shape(&self) -> (usize, usize, usize) {
        self.layers.first().map_or((0, 0, 0), |layer| {
            (
                self.layers.len(),
                layer.self_attn.num_kv_heads,
                layer.self_attn.head_dim,
            )
        })
    }
    fn forward_regions(
        &self,
        embeds: &Tensor,
        positions: &Tensor,
        pass: &mut crate::runtime::metal::regions::RegionAttention<'_>,
    ) -> Result<Tensor, Error> {
        let (batch, seq, _) = embeds.dims3()?;
        let rope = self.rotary_tables(positions, embeds.dtype())?;
        crate::runtime::metal::norm_add::swiglu_layers(
            embeds,
            &self.layers,
            &self.norm,
            crate::runtime::metal::norm_add::NextNorm::Standalone,
            |l| (&l.input_layernorm, &l.post_attention_layernorm, &l.mlp),
            |i, layer, normed| {
                let attn = &layer.self_attn;
                let output = if let Some(output) = pass.packed_decode(
                    i,
                    normed,
                    &attn.qkv,
                    &attn.packed_rotary(&rope.cos, &rope.sin),
                    attn.scaling,
                )? {
                    output
                } else {
                    let [q, k, v] = attn.qkv.forward_metal_heads(normed, attn.head_dim)?;
                    let rotate = |x: Tensor, norm: &Option<candle_nn::RmsNorm>| {
                        let x = match norm {
                            Some(n) => n.forward(&x.contiguous()?)?,
                            None => x,
                        };
                        rope_native(&x, &rope.cos, &rope.sin, self.model_name)
                    };
                    let q = rotate(q, &attn.q_norm)?;
                    let k = rotate(k, &attn.k_norm)?;
                    pass.attend(i, &q, &k, &v, attn.scaling)?
                };
                attn.project_attention_output(&output, batch, seq)
            },
        )
    }
}

impl Qwen2VlTextModel {
    pub(crate) fn configure_kv_quantization(&mut self, mode: crate::KvCacheQuantization) {
        #[cfg(feature = "cuda")]
        if mode == crate::KvCacheQuantization::Q8 {
            self.set_cuda_graphs(false);
        }
        for layer in &mut self.layers {
            layer
                .self_attn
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
                    .is_none_or(|layer| layer.self_attn.kv_cache.borrow().allows_dense_graphs());
            self.cuda_graphs = enabled;
            if !enabled {
                self.invalidate_cuda_graph();
                self.clear_batch_graphs();
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    pub fn load(
        cfg: &Qwen2VlTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load embed_tokens", e))?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let layer_vb = vb.pp(format!("layers.{i}"));
            layers.push(Qwen2VlDecoderLayer::load(cfg, layer_vb, quant)?);
        }

        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load norm", e))?;
        let rotary_emb = Arc::new(RotaryEmbedding::new_multi_axis(
            cfg.head_dim,
            cfg.rope_theta,
            3,
            vb.device(),
        )?);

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
            batch_graphs: GraphMap::default(),
            embed_tokens,
            layers,
            norm,
            rotary_emb,
            mrope_section: cfg.mrope_section.clone(),
            model_name: cfg.model_name,
            #[cfg(feature = "cuda")]
            decode_cache_len: cfg.decode_cache_len,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "embed forward", e))
    }

    fn rotary_tables(
        &self,
        positions: &Tensor,
        dtype: candle_core::DType,
    ) -> Result<RotaryTables, Error> {
        let (cos, sin) = self.rotary_emb.forward_multi_axis(positions, dtype)?;
        Ok(RotaryTables::new(
            select_rope_sections(&cos, &self.mrope_section, 3)?,
            select_rope_sections(&sin, &self.mrope_section, 3)?,
        )?)
    }

    pub fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let rope = self.rotary_tables(position_ids, inputs_embeds.dtype())?;

        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, &rope, attention_mask)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "norm forward", e))
    }

    /// [`forward`](Self::forward) that also returns the residual stream after the first `n` layers for each `n`
    /// in `capture` (0 is the input embeddings), the auxiliary hidden states vLLM hands EAGLE-3 and DFlash drafters.
    pub(crate) fn forward_capturing(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        capture: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), Error> {
        if let Some(&layer) = capture.iter().find(|&&layer| layer > self.layers.len()) {
            return Err(Error::Config {
                message: format!(
                    "{}: cannot capture the hidden state after layer {layer} of {}",
                    self.model_name,
                    self.layers.len()
                ),
            });
        }
        let rope = self.rotary_tables(position_ids, inputs_embeds.dtype())?;
        let mut captured = vec![None; capture.len()];
        let mut hidden_states = inputs_embeds.clone();
        for index in 0..=self.layers.len() {
            for (slot, _) in captured
                .iter_mut()
                .zip(capture)
                .filter(|(_, layer)| **layer == index)
            {
                *slot = Some(hidden_states.clone());
            }
            if let Some(layer) = self.layers.get(index) {
                hidden_states = layer.forward(&hidden_states, &rope, attention_mask)?;
            }
        }
        let hidden = self
            .norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "norm forward", e))?;
        Ok((hidden, captured.into_iter().flatten().collect()))
    }

    /// Roll every layer's KV cache back to its first `len` positions.
    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        for layer in &self.layers {
            layer.self_attn.trim_kv_cache(len)?;
        }
        Ok(())
    }

    fn project_logits(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.i((0, 0, ..)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "decode LM head", e))
    }

    pub(crate) fn forward_decode_logits(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        lm_head: &LinearLayer,
    ) -> Result<Tensor, Error> {
        #[cfg(feature = "cuda")]
        {
            let kv_len = self.kv_cache_len().saturating_add(1);
            if let Some(logits) = self.replay_cuda_graph(inputs_embeds, position_ids, kv_len)? {
                return Ok(logits);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, attention_mask)?;
        self.project_logits(&hidden, lm_head)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let rope = self.rotary_tables(position_ids, inputs_embeds.dtype())?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states =
                layer.forward_dynamic(&hidden_states, &rope, query_lengths, kv_lengths)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic norm", e))
    }

    #[cfg(feature = "cuda")]
    fn clear_batch_graphs(&self) {
        self.batch_graphs.clear();
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn supports_batch_graph(&self) -> bool {
        use crate::runtime::decoder_graph::slots::SlotDecoder;
        self.cuda_graphs && self.supports_slots()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn batch_graph(
        &self,
        slots: usize,
        prompt: usize,
        budget: usize,
        head: &LinearLayer,
    ) -> Result<Option<std::cell::Ref<'_, SlotGraph>>, Error> {
        if slots == 0
            || !self.supports_batch_graph()
            || !crate::runtime::decoder_graph::supports_graph_rows(self.quantization, slots)
            || !head.supports_cuda_graph(slots)
        {
            return Ok(None);
        }
        // Bound total graph KV while allowing a long prompt to fit at any slot count.
        let limit = (self.decode_cache_len / slots)
            .max(
                prompt
                    .min(self.decode_cache_len)
                    .saturating_add(1)
                    .next_power_of_two(),
            )
            .min(self.decode_cache_len);
        let Some(capacity) = decoder_cache_capacity(prompt, budget, limit) else {
            return Ok(None);
        };
        if self
            .batch_graphs
            .borrow()
            .get(&slots)
            .is_none_or(|g| g.cache_len < capacity)
        {
            self.batch_graphs.remove(&slots);
            let Some(captured) = SlotGraph::capture(self, slots, capacity, head)? else {
                return Ok(None);
            };
            self.batch_graphs.insert(slots, captured);
        }
        Ok(self.batch_graphs.get_ref(&slots))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn resume_slot_eager(&self, graph: &SlotGraph, slot: usize) -> Result<(), Error> {
        self.invalidate_cuda_graph();
        self.clear_kv_cache();
        for (layer, (k, v)) in self.layers.iter().zip(&graph.inputs.caches) {
            layer
                .self_attn
                .kv_cache
                .borrow_mut()
                .append(&k.narrow(0, slot, 1)?, &v.narrow(0, slot, 1)?)?;
        }
        Ok(())
    }

    pub(crate) fn prepare_ar_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
        lm_head: &LinearLayer,
    ) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs {
            self.invalidate_cuda_graph();
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if self.embed_tokens.embeddings().device().is_cuda()
            && matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            let Some(cache_len) =
                decoder_cache_capacity(prompt_len, max_new_tokens, self.decode_cache_len)
            else {
                self.invalidate_cuda_graph();
                return Ok(());
            };
            let required = prompt_len
                .saturating_add(max_new_tokens)
                .min(self.decode_cache_len);
            let reusable = self
                .decode_graph
                .borrow()
                .as_ref()
                .is_some_and(|graph| graph.cache_len >= required);
            if reusable {
                return Ok(());
            }
            self.invalidate_cuda_graph();
            self.capture_cuda_graph(cache_len, lm_head)?;
        }
        let _ = prompt_len;
        let _ = max_new_tokens;
        let _ = lm_head;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_graph(&self, cache_len: usize, lm_head: &LinearLayer) -> Result<(), Error> {
        if self.decode_graph.is_some() {
            return Ok(());
        }
        let device = self.embed_tokens.embeddings().device();
        if !device.is_cuda() {
            return Ok(());
        }
        let query_len = 1;
        for layer in &self.layers {
            layer
                .self_attn
                .prepare_dynamic_cache(query_len, cache_len)?;
        }
        let embeddings = self.embed_tokens.embeddings();
        let hidden_size = embeddings
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "graph hidden size", e))?;
        let inputs = CudaGraphInputs::new(
            self.model_name,
            hidden_size,
            query_len,
            3,
            DType::I64,
            embeddings.dtype(),
            query_len,
            None,
            lm_head.clone(),
            device,
        )?;
        let graph = try_capture_decoder_graph(
            device,
            self.model_name,
            self,
            inputs,
            Self::decode_graph_body,
            cache_len,
        );
        self.clear_kv_cache();
        if let Some(graph) = graph {
            self.decode_graph.replace(graph);
        }
        Ok(())
    }

    /// The captured decode step: a bare `fn` so the captured region can
    /// only read model-owned weights and the registered inputs.
    #[cfg(feature = "cuda")]
    fn decode_graph_body(this: &Self, inputs: &CudaGraphInputs) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic(
            &inputs.hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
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
    ) -> Result<Option<Tensor>, Error> {
        let captured_ref = self.decode_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if kv_len > captured.cache_len {
            drop(captured_ref);
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        if !captured.replay(self.model_name, inputs_embeds, position_ids, kv_len)? {
            return Ok(None);
        }
        for layer in &self.layers {
            layer.set_kv_cache_len(kv_len)?;
        }
        // A borrowed alias is safe because both callers (the MinerU2.5 and
        // TeleOCR decode loops) consume the logits with
        // `select_next_token` and drop them before the next replay
        // overwrites this buffer.
        Ok(Some(captured.outputs[0].clone()))
    }

    // Eager verification may outgrow the graph's fixed KV storage.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_speculative_append(&self, end: usize) -> Result<(), Error> {
        if self
            .decode_graph
            .borrow()
            .as_ref()
            .is_some_and(|g| end > g.cache_len)
        {
            self.invalidate_cuda_graph();
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn invalidate_cuda_graph(&self) {
        self.decode_graph.clear();
    }

    pub(crate) fn invalidate_ar_cuda_graph(&self) {
        #[cfg(feature = "cuda")]
        self.invalidate_cuda_graph();
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        let len = self.layers.first().map_or(0, |layer| layer.kv_cache_len());
        debug_assert!(self.layers.iter().all(|layer| layer.kv_cache_len() == len));
        len
    }

    pub fn token_embedding_weight(&self) -> Tensor {
        self.embed_tokens.embeddings().clone()
    }

    pub fn clear_kv_cache(&self) {
        for layer in &self.layers {
            layer.clear_kv_cache();
        }
    }

    /// Whether the decode graph is currently captured — asserted by the GPU
    /// self-checks.
    #[cfg(all(test, feature = "cuda"))]
    fn decode_graph_captured(&self) -> bool {
        self.decode_graph.is_some()
    }
}

#[cfg(feature = "cuda")]
impl crate::runtime::decoder_graph::slots::SlotLayer for Qwen2VlDecoderLayer {
    fn kv_shape(&self) -> (usize, usize) {
        (self.self_attn.num_kv_heads, self.self_attn.head_dim)
    }
    fn scale(&self) -> f64 {
        self.self_attn.scaling
    }
    fn input_norm(&self) -> &candle_nn::RmsNorm {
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
        let (sum, normed) = residual_rms_norm(residual, &delta, &self.post_attention_layernorm)?;
        Ok((sum, self.mlp.forward(&normed)?))
    }
}
#[cfg(feature = "cuda")]
impl crate::runtime::decoder_graph::slots::SlotDecoder for Qwen2VlTextModel {
    type Layer = Qwen2VlDecoderLayer;
    const POSITION_AXES: usize = 3;
    fn name(&self) -> &'static str {
        self.model_name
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
        self.rotary_tables(positions, self.embed_tokens.embeddings().dtype())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    use super::LinearLayer;
    use super::{Qwen2VlTextConfig, Qwen2VlTextModel};
    #[cfg(feature = "cuda")]
    use candle_core::IndexOp;
    use candle_core::{DType, Device, Tensor};
    #[cfg(feature = "cuda")]
    use candle_nn::Module;
    use candle_nn::VarBuilder;

    /// One knob combination: the MinerU2.5 tuning (bias, no head norm) and
    /// the TeleOCR tuning (no bias, q_norm/k_norm).
    #[derive(Clone, Copy)]
    struct Tuning {
        name: &'static str,
        attention_bias: bool,
        qk_head_norm: bool,
    }

    const MINERU_TUNING: Tuning = Tuning {
        name: "MinerU2.5",
        attention_bias: true,
        qk_head_norm: false,
    };

    const TELEOCR_TUNING: Tuning = Tuning {
        name: "TeleOCR",
        attention_bias: false,
        qk_head_norm: true,
    };

    /// CPU-runnable config small enough for a fast unit test: two layers,
    /// four heads of width eight.
    fn unit_config(tuning: Tuning) -> Qwen2VlTextConfig {
        Qwen2VlTextConfig {
            model_name: tuning.name,
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 512,
            head_dim: 8,
            mrope_section: vec![2, 1, 1],
            attention_bias: tuning.attention_bias,
            qk_head_norm: tuning.qk_head_norm,
            decode_cache_len: 512,
        }
    }

    fn test_var_map(
        cfg: &Qwen2VlTextConfig,
        include_bias: bool,
        include_qk_norm: bool,
        dtype: DType,
        device: &Device,
    ) -> std::collections::HashMap<String, Tensor> {
        let mut tensors = std::collections::HashMap::new();
        let h = cfg.hidden_size;
        let mut put = |name: String, shape: Vec<usize>| {
            let len: usize = shape.iter().product();
            let data: Vec<f32> = (0..len)
                .map(|i| {
                    (((i as u32).wrapping_mul(2_654_435_761) % 10_001) as f32 / 10_000. - 0.5) * 0.1
                })
                .collect();
            let t = Tensor::from_vec(data, shape, device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            tensors.insert(name, t);
        };
        put("embed_tokens.weight".into(), vec![cfg.vocab_size, h]);
        put("norm.weight".into(), vec![h]);
        put("lm_head.weight".into(), vec![cfg.vocab_size, h]);
        for layer in 0..cfg.num_hidden_layers {
            let p = format!("layers.{layer}");
            for (proj, heads) in [
                ("q_proj", cfg.num_attention_heads),
                ("k_proj", cfg.num_key_value_heads),
                ("v_proj", cfg.num_key_value_heads),
            ] {
                let rows = heads * cfg.head_dim;
                put(format!("{p}.self_attn.{proj}.weight"), vec![rows, h]);
                if include_bias {
                    put(format!("{p}.self_attn.{proj}.bias"), vec![rows]);
                }
            }
            put(
                format!("{p}.self_attn.o_proj.weight"),
                vec![h, cfg.num_attention_heads * cfg.head_dim],
            );
            if include_qk_norm {
                for norm in ["q_norm", "k_norm"] {
                    put(format!("{p}.self_attn.{norm}.weight"), vec![cfg.head_dim]);
                }
            }
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                put(format!("{p}.{norm}.weight"), vec![h]);
            }
            for proj in ["gate_proj", "up_proj"] {
                put(
                    format!("{p}.mlp.{proj}.weight"),
                    vec![cfg.intermediate_size, h],
                );
            }
            put(
                format!("{p}.mlp.down_proj.weight"),
                vec![h, cfg.intermediate_size],
            );
        }
        tensors
    }

    #[test]
    fn knobs_gate_loaded_weight_names_and_forward_runs() {
        let device = Device::Cpu;
        for tuning in [MINERU_TUNING, TELEOCR_TUNING] {
            let cfg = unit_config(tuning);
            let tensors = test_var_map(
                &cfg,
                tuning.attention_bias,
                tuning.qk_head_norm,
                DType::F32,
                &device,
            );
            let model = Qwen2VlTextModel::load(
                &cfg,
                VarBuilder::from_tensors(tensors, DType::F32, &device),
                crate::Quantization::None,
            )
            .unwrap();
            let embeds = model
                .embed(&Tensor::zeros((1, 4), DType::U32, &device).unwrap())
                .unwrap();
            let pos =
                crate::backbones::qwen_vl_processing::text_position_ids(0, 4, "test", &device)
                    .unwrap();
            assert_eq!(
                model.forward(&embeds, &pos, None).unwrap().dims(),
                &[1, 4, cfg.hidden_size]
            );
        }
        for (tuning, missing) in [
            (MINERU_TUNING, "q_proj.bias"),
            (TELEOCR_TUNING, "q_norm.weight"),
        ] {
            let cfg = unit_config(tuning);
            let tensors = test_var_map(&cfg, false, false, DType::F32, &device);
            let Err(err) = Qwen2VlTextModel::load(
                &cfg,
                VarBuilder::from_tensors(tensors, DType::F32, &device),
                crate::Quantization::None,
            ) else {
                panic!("missing gated weight {missing} must fail");
            };
            let mut chain = err.to_string();
            let mut src = std::error::Error::source(&err);
            while let Some(e) = src {
                chain.push_str(": ");
                chain.push_str(&e.to_string());
                src = e.source();
            }
            assert!(chain.contains(missing), "expected {missing} in: {chain}");
        }
    }

    #[cfg(feature = "cuda")]
    fn greedy_decode(
        model: &Qwen2VlTextModel,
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
        model.clear_kv_cache();
        if graphed {
            model
                .prepare_ar_cuda_graph(seq_len, steps, lm_head)
                .unwrap();
            assert!(model.decode_graph_captured());
        }
        let hidden = model.forward(&embeds, &positions, None).unwrap();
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
                let h = model.forward(&embed, &pos, None).unwrap();
                lm_head
                    .forward(&h.i((0, 0, ..)).unwrap().unsqueeze(0).unwrap())
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
            };
        }
        out
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_decode_graph_recaptures_and_matches_eager_for_both_tunings() {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return;
        };
        for tuning in [MINERU_TUNING, TELEOCR_TUNING] {
            let cfg = Qwen2VlTextConfig {
                hidden_size: 256,
                intermediate_size: 384,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 128,
                mrope_section: vec![16, 24, 24],
                ..unit_config(tuning)
            };
            let tensors = test_var_map(
                &cfg,
                cfg.attention_bias,
                cfg.qk_head_norm,
                DType::BF16,
                &device,
            );
            let lm_head = LinearLayer::Dense(candle_nn::Linear::new(
                tensors["lm_head.weight"].clone(),
                None,
            ));
            let model = Qwen2VlTextModel::load(
                &cfg,
                VarBuilder::from_tensors(tensors, DType::BF16, &device),
                crate::Quantization::None,
            )
            .unwrap();
            let short: Vec<u32> = (0..12).map(|i| 1 + i % 60).collect();
            let long: Vec<u32> = (0..40).map(|i| 1 + i % 60).collect();
            assert_eq!(
                greedy_decode(&model, &lm_head, &short, 6, false),
                greedy_decode(&model, &lm_head, &short, 6, true)
            );
            assert_eq!(
                greedy_decode(&model, &lm_head, &long, 6, false),
                greedy_decode(&model, &lm_head, &long, 6, true)
            );
            assert_eq!(
                greedy_decode(&model, &lm_head, &short, 6, false),
                greedy_decode(&model, &lm_head, &short, 6, true)
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn quantized_cuda_decode_matches_eager_after_reenable() -> Result<(), crate::Error> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let cfg = Qwen2VlTextConfig {
            hidden_size: 256,
            intermediate_size: 384,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 128,
            mrope_section: vec![16, 24, 24],
            ..unit_config(MINERU_TUNING)
        };
        for quant in [crate::Quantization::Q8, crate::Quantization::Q4] {
            let weights = test_var_map(&cfg, true, false, DType::BF16, &device);
            let head = LinearLayer::for_lm_head(
                candle_nn::Linear::new(weights["lm_head.weight"].clone(), None),
                quant,
            )?;
            let vb = VarBuilder::from_tensors(weights, DType::BF16, &device);
            let mut model = Qwen2VlTextModel::load(&cfg, vb, quant)?;
            model.set_cuda_graphs(false);
            let eager = greedy_decode(&model, &head, &[1, 2, 3, 4], 2, false);
            model.set_cuda_graphs(true);
            assert_eq!(greedy_decode(&model, &head, &[1, 2, 3, 4], 2, true), eager);
            // The six committed rows fit the eight-row bucket. Verify two
            // more, reject the last, then replay into the rolled-back slot.
            model.prepare_speculative_append(8)?;
            let token = Tensor::new(&[[2u32, 3]], &device)?;
            let pos =
                crate::backbones::qwen_vl_processing::text_position_ids(6, 2, "test", &device)?;
            model.forward(&model.embed(&token)?, &pos, None)?;
            model.trim_kv_cache(7)?;
            let pos =
                crate::backbones::qwen_vl_processing::text_position_ids(7, 1, "test", &device)?;
            model.forward_decode_logits(
                &model.embed(&token.narrow(1, 1, 1)?)?,
                &pos,
                None,
                &head,
            )?;
            assert!(model.decode_graph_captured());
            assert_eq!(model.kv_cache_len(), 8);
            model.prepare_speculative_append(10)?;
            assert!(!model.decode_graph_captured());
            let pos =
                crate::backbones::qwen_vl_processing::text_position_ids(8, 2, "test", &device)?;
            model.forward(&model.embed(&token)?, &pos, None)?;
            assert_eq!(model.kv_cache_len(), 10);
            assert!(model.supports_batch_graph());
            assert!(model.batch_graph(2, 4, 2, &head)?.is_some());
            assert!(model.batch_graph(9, 4, 2, &head)?.is_none());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn q8_kv_disables_single_and_slot_graphs_after_reenable() -> Result<(), crate::Error> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let cfg = Qwen2VlTextConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            mrope_section: vec![8, 12, 12],
            ..unit_config(MINERU_TUNING)
        };
        let weights = test_var_map(&cfg, true, false, DType::BF16, &device);
        let head = LinearLayer::Dense(candle_nn::Linear::new(
            weights["lm_head.weight"].clone(),
            None,
        ));
        let vb = VarBuilder::from_tensors(weights, DType::BF16, &device);
        let mut model = Qwen2VlTextModel::load(&cfg, vb, crate::Quantization::None)?;
        model.configure_kv_quantization(crate::KvCacheQuantization::Q8);
        model.set_cuda_graphs(true);
        model.prepare_ar_cuda_graph(4, 2, &head)?;
        assert!(!model.decode_graph_captured());
        assert!(!model.supports_batch_graph());
        assert!(model.batch_graph(2, 4, 2, &head)?.is_none());
        greedy_decode(&model, &head, &[1, 2, 3, 4], 2, false);
        for layer in &model.layers {
            let cache = layer.self_attn.kv_cache.borrow();
            assert_eq!(cache.current_seq_len(), 6);
            assert!(cache.storage().is_none());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn ragged_graph_matches_independent_eager_rows() -> Result<(), crate::error::Error> {
        use crate::runtime::cuda::ArgmaxFirstBf16;
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let cfg = Qwen2VlTextConfig {
            vocab_size: 97,
            hidden_size: 256,
            intermediate_size: 384,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 128,
            mrope_section: vec![16, 24, 24],
            ..unit_config(MINERU_TUNING)
        };
        let weights = test_var_map(
            &cfg,
            cfg.attention_bias,
            cfg.qk_head_norm,
            DType::BF16,
            &device,
        );
        let head = LinearLayer::Dense(candle_nn::Linear::new(
            weights["lm_head.weight"].clone(),
            None,
        ));
        let model = Qwen2VlTextModel::load(
            &cfg,
            VarBuilder::from_tensors(weights, DType::BF16, &device),
            crate::Quantization::None,
        )?;
        let graph = model.batch_graph(2, 17, 5, &head)?.unwrap();
        for lens in [[3usize, 17], [11, 2]] {
            let mut next = [0; 2];
            let mut expected = Vec::new();
            for (slot, len) in lens.into_iter().enumerate() {
                let ids: Vec<u32> = (0..len as u32)
                    .map(|i| (3 * i + slot as u32 + 1) % 97)
                    .collect();
                expected.push(greedy_decode(&model, &head, &ids, 5, false));
                let embedded = model.embed(&Tensor::from_slice(&ids, (1, len), &device)?)?;
                let pos = crate::backbones::qwen_vl_processing::text_position_ids(
                    0, len, "test", &device,
                )?;
                let logits = graph.prefill(&model, slot, &embedded, &pos)?;
                next[slot] = crate::runtime::sampling::select_greedy_token(&logits, "test")?;
            }
            for (step, (&a, &b)) in expected[0].iter().zip(&expected[1]).enumerate() {
                assert_eq!(next, [a, b], "ragged decode token {step}");
                let [a, b] = lens.map(|len| (len + step) as u32);
                let logits = graph.decode(&[next[0], next[1], a, b, a, b, a + 1, b + 1])?;
                next.copy_from_slice(
                    &logits
                        .apply_op1_no_bwd(&ArgmaxFirstBf16)?
                        .to_vec1::<u32>()?,
                );
            }
        }
        Ok(())
    }
}
