use super::config::PaddleOcrVlConfig;
use crate::attention::{
    RotaryEmbedding, flash_attention, select_rope_sections, speculative_decode_attention,
};
use crate::error::Error;
use crate::runtime::cache::TrimmableKvCache;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::DynamicKvAppend;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::decoder_cache_capacity;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, CudaGraphInputs, DecoderCudaGraph, GraphMap, GraphSlot,
    try_capture_decoder_graph,
};
use crate::runtime::layers::{LinearLayer, ParallelLinear, SwiGluMlp, residual_rms_norm};
use crate::runtime::tensor::rope_native;
use crate::utils::candle_to_ocr_inference;
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::{IndexOp, Tensor};
use candle_nn::Module;
use std::cell::RefCell;

#[cfg(feature = "cuda")]
mod batch;
#[cfg(feature = "cuda")]
pub(super) const MAX_CONTINUOUS_SLOTS: usize = 8;
#[cfg(feature = "cuda")]
const PADDLE_DECODE_CACHE_LEN: usize = 16_384;

#[derive(Debug)]
struct Ernie4_5Attention {
    qkv_proj: ParallelLinear<3>,
    o_proj: LinearLayer,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    kv_cache: RefCell<TrimmableKvCache>,
}

impl Ernie4_5Attention {
    fn load(
        cfg: &PaddleOcrVlConfig,
        vb: candle_nn::VarBuilder,
        quant: crate::Quantization,
        qkv_quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_proj = ParallelLinear::load_with_bias_quantized(
            cfg.hidden_size,
            [
                ("q_proj", cfg.num_attention_heads * cfg.head_dim),
                ("k_proj", kv_width),
                ("v_proj", kv_width),
            ],
            cfg.use_bias,
            qkv_quant,
            vb.clone(),
        )?;
        let o_proj = LinearLayer::load_b(
            cfg.num_attention_heads * cfg.head_dim,
            cfg.hidden_size,
            cfg.use_bias,
            quant,
            vb.pp("o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load o_proj", e))?;

        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "PaddleOCR-VL: num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }

        // Trim/gather-capable KV cache, dim=2 for the seq_len axis.
        // Pre-allocate 16384 (vision + generation tokens) to avoid
        // reallocation during generation.
        let kv_cache = TrimmableKvCache::new(2, 16384);

        Ok(Self {
            qkv_proj,
            o_proj,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scaling: (cfg.head_dim as f64).powf(-0.5),
            kv_cache: RefCell::new(kv_cache),
        })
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
            norms: None,
            interleaved: false,
        }
    }

    fn project_qkv(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        let (b, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn hidden_states dims3", e))?;

        let [q, k, v] = self.qkv_proj.forward(hidden_states)?;
        let as_heads = |x: Tensor, heads| {
            x.reshape((b, seq_len, heads, self.head_dim))?
                .transpose(1, 2)
        };
        let q = as_heads(q, self.num_heads)?;
        let k = as_heads(k, self.num_kv_heads)?;
        let v = as_heads(v, self.num_kv_heads)?;
        let q = rope_native(&q, cos, sin, "PaddleOCR-VL")?;
        let k = rope_native(&k, cos, sin, "PaddleOCR-VL")?;

        let q = q
            .contiguous()
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn q contiguous", e))?;
        let k = k
            .contiguous()
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn k contiguous", e))?;
        let v = v
            .contiguous()
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn v contiguous", e))?;

        Ok((q, k, v))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (b, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn hidden_states dims3", e))?;
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;

        let (k_all, v_all) = self
            .kv_cache
            .borrow_mut()
            .append(&k, &v)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "append kv_cache", e))?;

        let flash = if b == 1 {
            flash_attention(&q, &k_all, &v_all, self.scaling, seq_len > 1)
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "flash attention", e))?
        } else {
            None
        };
        let is_causal = causal_mask.is_none();
        let attn_output = match flash {
            Some(attn) => attn,
            None => speculative_decode_attention(
                &q,
                &k_all,
                &v_all,
                causal_mask,
                self.scaling,
                is_causal,
                self.num_kv_groups,
            )
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "grouped-query attention", e))?,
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
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn out transpose", e))?
            .reshape((batch, seq_len, self.num_heads * self.head_dim))
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn out reshape", e))?;

        self.o_proj
            .forward(&attn_output)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "attn o_proj", e))
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        let (dtype, device) = self.qkv_proj.graph_context()?;
        let template = Tensor::zeros(
            (1, self.num_kv_heads, query_len, self.head_dim),
            dtype,
            &device,
        )
        .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "dynamic KV template", e))?;
        self.kv_cache
            .borrow_mut()
            .initialize_storage_with_capacity(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "initialize dynamic KV", e))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (batch, query_len, _) = hidden_states.dims3().map_err(|e| {
            candle_to_ocr_inference("PaddleOCR-VL", "dynamic attention hidden shape", e)
        })?;
        if batch != 1 {
            return Err(Error::Config {
                message: "PaddleOCR-VL CUDA-graph attention requires batch size 1".to_string(),
            });
        }
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: "PaddleOCR-VL dynamic KV storage is not initialized".to_string(),
        })?;
        drop(cache);
        let append = DynamicKvAppend {
            query_len,
            cache_len,
        };
        cache_k
            .inplace_op3(&k, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "dynamic key cache append", e))?;
        cache_v.inplace_op3(&v, kv_lengths, &append).map_err(|e| {
            candle_to_ocr_inference("PaddleOCR-VL", "dynamic value cache append", e)
        })?;

        let attn = crate::attention::dynamic_decode_attention(
            &q,
            &cache_k,
            &cache_v,
            query_lengths,
            kv_lengths,
            None,
            self.scaling,
        )?;
        self.project_attention_output(&attn, batch, query_len)
    }

    fn clear_kv_cache(&self) {
        self.kv_cache.borrow_mut().reset();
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
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "set dynamic KV length", e))
    }
}

#[derive(Debug)]
struct Ernie4_5DecoderLayer {
    self_attn: Ernie4_5Attention,
    mlp: SwiGluMlp,
    input_layernorm: candle_nn::RmsNorm,
    post_attention_layernorm: candle_nn::RmsNorm,
}

impl Ernie4_5DecoderLayer {
    fn load(
        cfg: &PaddleOcrVlConfig,
        vb: candle_nn::VarBuilder,
        quant: crate::Quantization,
        qkv_quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let self_attn = Ernie4_5Attention::load(cfg, vb.pp("self_attn"), quant, qkv_quant)?;
        let mlp = SwiGluMlp::load_with_bias_quantized(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.use_bias,
            quant,
            vb.pp("mlp"),
        )
        .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load mlp", e))?;
        let input_layernorm =
            candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load input_layernorm", e))?;
        let post_attention_layernorm = candle_nn::rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load post_attention_layernorm", e))?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden_states = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "llm input_layernorm", e))?;
        let attn_out = self
            .self_attn
            .forward(&hidden_states, cos, sin, causal_mask)?;
        self.finish(&residual, &attn_out)
    }

    fn finish(&self, residual: &Tensor, attn: &Tensor) -> Result<Tensor, Error> {
        let (sum, normalized) = residual_rms_norm(residual, attn, &self.post_attention_layernorm)?;
        Ok((sum + self.mlp.forward(&normalized)?)?)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden_states = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "llm input_layernorm", e))?;
        let attn_out =
            self.self_attn
                .forward_dynamic(&hidden_states, cos, sin, query_lengths, kv_lengths)?;
        self.finish(&residual, &attn_out)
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

#[derive(Debug)]
pub struct Ernie4_5Model {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    decode_graph: GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
    #[cfg(feature = "cuda")]
    batch_graphs: GraphMap<usize, DecoderCudaGraph<batch::BatchInputs>>,
    embed_tokens: candle_nn::Embedding,
    layers: Vec<Ernie4_5DecoderLayer>,
    norm: candle_nn::RmsNorm,
    rotary: RotaryEmbedding,
    mrope_section: Vec<usize>,
    // Must stay the last field: it drops last and drains CUDA errors the
    // other fields' frees may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl crate::runtime::metal::regions::RegionDecoder for Ernie4_5Model {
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
        let (cos, sin) = if seq == 1 {
            self.text_angles(&positions.get(0)?, embeds.dtype())?
        } else {
            let (cos, sin) = self.rotary.forward_multi_axis(positions, embeds.dtype())?;
            (
                select_rope_sections(&cos, &self.mrope_section, 3)?,
                select_rope_sections(&sin, &self.mrope_section, 3)?,
            )
        };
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
                    &attn.qkv_proj,
                    &attn.packed_rotary(&cos, &sin),
                    attn.scaling,
                )? {
                    output
                } else {
                    let [q, k, v] = attn.qkv_proj.forward_metal_heads(normed, attn.head_dim)?;
                    let q = rope_native(&q, &cos, &sin, "PaddleOCR-VL")?;
                    let k = rope_native(&k, &cos, &sin, "PaddleOCR-VL")?;
                    pass.attend(i, &q, &k, &v, attn.scaling)?
                };
                attn.project_attention_output(&output, batch, seq)
            },
        )
    }
}

impl Ernie4_5Model {
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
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
        cfg: &PaddleOcrVlConfig,
        vb: candle_nn::VarBuilder,
        quant: crate::Quantization,
        qkv_quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load embed_tokens", e))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Ernie4_5DecoderLayer::load(
                cfg,
                vb.pp(format!("layers.{i}")),
                quant,
                qkv_quant,
            )?);
        }
        let norm = candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load final norm", e))?;
        let rotary = RotaryEmbedding::new_multi_axis(cfg.head_dim, cfg.rope_theta, 3, vb.device())?;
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
            rotary,
            mrope_section: cfg.rope_scaling.mrope_section.clone(),
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "embed tokens", e))
    }

    pub fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        // A one-token step after prefill is text: all three MRoPE axes agree.
        if inputs_embeds.dim(1)? == 1 {
            let (cos, sin) = self.text_angles(&position_ids.get(0)?, inputs_embeds.dtype())?;
            return self.forward_prepared(inputs_embeds, &cos, &sin, causal_mask);
        }
        let (cos, sin) = self
            .rotary
            .forward_multi_axis(position_ids, inputs_embeds.dtype())?;

        let cos = select_rope_sections(&cos, &self.mrope_section, 3)?;
        let sin = select_rope_sections(&sin, &self.mrope_section, 3)?;

        self.forward_prepared(inputs_embeds, &cos, &sin, causal_mask)
    }

    fn text_angles(
        &self,
        positions: &Tensor,
        dtype: candle_core::DType,
    ) -> Result<(Tensor, Tensor), Error> {
        let RotaryEmbedding::Dynamic { inv_freq, .. } = &self.rotary;
        let freqs = positions
            .to_dtype(candle_core::DType::F32)?
            .unsqueeze(2)?
            .broadcast_mul(inv_freq)?;
        let angles = Tensor::cat(&[&freqs, &freqs], 2)?.unsqueeze(1)?;
        Ok((
            angles.cos()?.to_dtype(dtype)?,
            angles.sin()?.to_dtype(dtype)?,
        ))
    }

    fn forward_prepared(
        &self,
        inputs_embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(inputs_embeds) {
            return crate::runtime::metal::norm_add::swiglu_layers(
                inputs_embeds,
                &self.layers,
                &self.norm,
                crate::runtime::metal::norm_add::NextNorm::Standalone,
                |l| (&l.input_layernorm, &l.post_attention_layernorm, &l.mlp),
                |_, layer, normed| layer.self_attn.forward(normed, cos, sin, causal_mask),
            );
        }
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, cos, sin, causal_mask)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "llm final norm", e))
    }

    fn project_logits(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.i((0, 0, ..)))
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "decode LM head", e))
    }

    pub(crate) fn forward_decode_logits(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        causal_mask: Option<&Tensor>,
        lm_head: &LinearLayer,
    ) -> Result<Tensor, Error> {
        #[cfg(feature = "cuda")]
        {
            let kv_len = self.kv_cache_len().saturating_add(1);
            if let Some(logits) = self.replay_cuda_graph(inputs_embeds, position_ids, kv_len)? {
                return Ok(logits);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, causal_mask)?;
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
        let (cos, sin) = self.text_angles(&position_ids.get(0)?, inputs_embeds.dtype())?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states =
                layer.forward_dynamic(&hidden_states, &cos, &sin, query_lengths, kv_lengths)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "dynamic final norm", e))
    }

    pub(crate) fn prepare_ar_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
        lm_head: &LinearLayer,
    ) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs {
            #[cfg(feature = "cuda")]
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
                decoder_cache_capacity(prompt_len, max_new_tokens, PADDLE_DECODE_CACHE_LEN)
            else {
                self.invalidate_cuda_graph();
                return Ok(());
            };
            let required = prompt_len
                .saturating_add(max_new_tokens)
                .min(PADDLE_DECODE_CACHE_LEN);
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
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "graph hidden size", e))?;
        let inputs = CudaGraphInputs::new(
            "PaddleOCR-VL",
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
            "PaddleOCR-VL",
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
        if !captured.replay("PaddleOCR-VL", inputs_embeds, position_ids, kv_len)? {
            return Ok(None);
        }
        for layer in &self.layers {
            layer.set_kv_cache_len(kv_len)?;
        }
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

    #[cfg(feature = "cuda")]
    fn clear_batch_graphs(&self) {
        self.batch_graphs.clear();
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

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        for layer in &self.layers {
            layer.self_attn.kv_cache.borrow_mut().trim_to(len)?;
        }
        Ok(())
    }

    pub fn clear_kv_cache(&self) {
        for layer in &self.layers {
            layer.clear_kv_cache();
        }
    }
}
