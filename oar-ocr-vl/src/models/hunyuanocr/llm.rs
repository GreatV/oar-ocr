use super::config::HunyuanOcrConfig;
use crate::attention::{
    RotaryEmbedding, flash_attention, select_rope_sections, speculative_decode_attention,
};
use crate::error::Error;
use crate::runtime::cache::TrimmableKvCache;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::{DynamicKvAppend, FusedXdRope, FusedXdRopeRmsNormF16};
#[cfg(any(feature = "cuda", test))]
use crate::runtime::decoder_graph::decoder_cache_capacity;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, CudaGraphKvLengths, DecoderCudaGraph, DecoderGraphInputs, GraphSlot,
    cuda_graph_error, drop_and_drain, try_capture_decoder_graph,
};
use crate::runtime::layers::{LinearLayer, SwiGluMlp, residual_rms_norm};
use crate::runtime::tensor::apply_rotary_f32;
use crate::utils::candle_to_ocr_inference;
#[cfg(feature = "cuda")]
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::Module;
use std::cell::RefCell;

const DECODE_ROPE_CACHE_LEN: usize = 16_384;

#[cfg(any(feature = "cuda", test))]
fn target_cuda_graph_dtype_supported(dtype: candle_core::DType) -> bool {
    matches!(dtype, candle_core::DType::F16 | candle_core::DType::BF16)
}

#[cfg(any(feature = "cuda", test))]
fn ar_cuda_graph_capacity(prompt_len: usize, max_new_tokens: usize) -> Option<usize> {
    decoder_cache_capacity(prompt_len, max_new_tokens, DECODE_ROPE_CACHE_LEN)
}

#[derive(Debug)]
struct HunyuanAttention {
    qkv_proj: LinearLayer,
    o_proj: LinearLayer,
    query_layernorm: Option<candle_nn::RmsNorm>,
    key_layernorm: Option<candle_nn::RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    kv_cache: RefCell<TrimmableKvCache>,
}

impl HunyuanAttention {
    fn load(
        cfg: &HunyuanOcrConfig,
        vb: candle_nn::VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "HunyuanOCR: num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }

        let q_proj = candle_nn::linear_no_bias(
            cfg.hidden_size,
            cfg.num_attention_heads * cfg.head_dim,
            vb.pp("q_proj"),
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load q_proj", e))?;
        let k_proj = candle_nn::linear_no_bias(
            cfg.hidden_size,
            cfg.num_key_value_heads * cfg.head_dim,
            vb.pp("k_proj"),
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load k_proj", e))?;
        let v_proj = candle_nn::linear_no_bias(
            cfg.hidden_size,
            cfg.num_key_value_heads * cfg.head_dim,
            vb.pp("v_proj"),
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load v_proj", e))?;
        let qkv_weight = Tensor::cat(&[q_proj.weight(), k_proj.weight(), v_proj.weight()], 0)
            .and_then(|x| x.contiguous())
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "fuse qkv weights", e))?;
        let qkv_proj = LinearLayer::from_linear(candle_nn::Linear::new(qkv_weight, None), quant)?;
        let o_proj = LinearLayer::load_no_bias(
            cfg.num_attention_heads * cfg.head_dim,
            cfg.hidden_size,
            quant,
            vb.pp("o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load o_proj", e))?;

        let (query_layernorm, key_layernorm) = if cfg.use_qk_norm {
            let q_ln =
                candle_nn::rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("query_layernorm"))
                    .map_err(|e| {
                        candle_to_ocr_inference("HunyuanOCR", "load query_layernorm", e)
                    })?;
            let k_ln = candle_nn::rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("key_layernorm"))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load key_layernorm", e))?;
            (Some(q_ln), Some(k_ln))
        } else {
            (None, None)
        };

        // Cat-along-seq KV cache. Capacity 16384 covers ~1000-2000 vision tokens
        // plus the longest realistic generation. Same growth strategy as
        // candle_nn::kv_cache::KvCache (Tensor::cat per append).
        // Trim/gather support allows selective KV retention after generation steps.
        let kv_cache = TrimmableKvCache::new(2, DECODE_ROPE_CACHE_LEN);

        Ok(Self {
            qkv_proj,
            o_proj,
            query_layernorm,
            key_layernorm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scaling: (cfg.head_dim as f64).powf(-0.5),
            kv_cache: RefCell::new(kv_cache),
        })
    }

    fn project_qkv(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cos_sin: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        #[cfg(not(feature = "cuda"))]
        let _ = cos_sin;
        let (b, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn hidden_states dims3", e))?;

        let qkv = self
            .qkv_proj
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn qkv_proj", e))?;
        let q_width = self.num_heads * self.head_dim;
        let kv_width = self.num_kv_heads * self.head_dim;
        #[cfg(feature = "cuda")]
        let fused_qkv =
            if b == 1
                && self.head_dim == 128
                && qkv.device().is_cuda()
                && qkv.dtype() == candle_core::DType::BF16
                && cos.dtype() == candle_core::DType::F32
                && sin.dtype() == candle_core::DType::F32
                && let Some(cos_sin) = cos_sin
            {
                match (&self.query_layernorm, &self.key_layernorm) {
                    (Some(query_norm), Some(key_norm)) => {
                        let q = qkv
                            .apply_op3_no_bwd(
                                cos_sin,
                                query_norm.weight(),
                                &FusedXdRopeRmsNormF16 {
                                    projection_width: q_width + 2 * kv_width,
                                    projection_offset: 0,
                                    num_heads: self.num_heads,
                                    query_len: seq_len,
                                    head_dim: self.head_dim,
                                    eps: query_norm.eps() as f32,
                                    include_v: false,
                                },
                            )
                            .map_err(|e| {
                                candle_to_ocr_inference("HunyuanOCR", "fused Q XDRoPE RMSNorm", e)
                            })?;
                        let kv = qkv
                            .apply_op3_no_bwd(
                                cos_sin,
                                key_norm.weight(),
                                &FusedXdRopeRmsNormF16 {
                                    projection_width: q_width + 2 * kv_width,
                                    projection_offset: q_width,
                                    num_heads: self.num_kv_heads,
                                    query_len: seq_len,
                                    head_dim: self.head_dim,
                                    eps: key_norm.eps() as f32,
                                    include_v: true,
                                },
                            )
                            .map_err(|e| {
                                candle_to_ocr_inference("HunyuanOCR", "fused KV XDRoPE RMSNorm", e)
                            })?;
                        let k = kv.narrow(0, 0, 1).and_then(|x| x.squeeze(0)).map_err(|e| {
                            candle_to_ocr_inference("HunyuanOCR", "fused K view", e)
                        })?;
                        let v = kv.narrow(0, 1, 1).and_then(|x| x.squeeze(0)).map_err(|e| {
                            candle_to_ocr_inference("HunyuanOCR", "fused V view", e)
                        })?;
                        Some((q, k, v))
                    }
                    _ => None,
                }
            } else {
                None
            };
        #[cfg(not(feature = "cuda"))]
        let fused_qkv: Option<(Tensor, Tensor, Tensor)> = None;
        if let Some(qkv) = fused_qkv {
            return Ok(qkv);
        }
        #[cfg(feature = "cuda")]
        let fused_qk = if b == 1
            && self.head_dim.is_multiple_of(2)
            && qkv.device().is_cuda()
            && qkv.dtype() == candle_core::DType::BF16
            && cos.dtype() == candle_core::DType::F32
            && sin.dtype() == candle_core::DType::F32
            && let Some(cos_sin) = cos_sin
        {
            let projection_width = q_width + 2 * kv_width;
            let q = Tensor::zeros(
                (b, self.num_heads, seq_len, self.head_dim),
                qkv.dtype(),
                qkv.device(),
            )
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "allocate fused XDRoPE Q", e))?;
            q.inplace_op3(
                &qkv,
                cos_sin,
                &FusedXdRope {
                    projection_width,
                    projection_offset: 0,
                    num_heads: self.num_heads,
                    query_len: seq_len,
                    head_dim: self.head_dim,
                },
            )
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "fused XDRoPE Q", e))?;
            let k = Tensor::zeros(
                (b, self.num_kv_heads, seq_len, self.head_dim),
                qkv.dtype(),
                qkv.device(),
            )
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "allocate fused XDRoPE K", e))?;
            k.inplace_op3(
                &qkv,
                cos_sin,
                &FusedXdRope {
                    projection_width,
                    projection_offset: q_width,
                    num_heads: self.num_kv_heads,
                    query_len: seq_len,
                    head_dim: self.head_dim,
                },
            )
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "fused XDRoPE K", e))?;
            Some((q, k))
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let fused_qk: Option<(Tensor, Tensor)> = None;

        let (q, k) = match fused_qk {
            Some(qk) => qk,
            None => {
                let q = qkv
                    .narrow(2, 0, q_width)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn q slice", e))?
                    .reshape((b, seq_len, self.num_heads, self.head_dim))
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn q reshape", e))?
                    .transpose(1, 2)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn q transpose", e))?;
                let k = qkv
                    .narrow(2, q_width, kv_width)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn k slice", e))?
                    .reshape((b, seq_len, self.num_kv_heads, self.head_dim))
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn k reshape", e))?
                    .transpose(1, 2)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn k transpose", e))?;
                // Upstream `apply_rotary_pos_emb_xdrope` rotates in F32.
                apply_rotary_f32(&q, &k, cos, sin, "HunyuanOCR")?
            }
        };

        let v = qkv
            .narrow(2, q_width + kv_width, kv_width)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn v slice", e))?
            .reshape((b, seq_len, self.num_kv_heads, self.head_dim))
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn v reshape", e))?
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn v transpose", e))?;

        // Match upstream HunyuanVL: apply XDRoPE first, then Q/K RMSNorm.
        // The learned RMSNorm weight is per head dimension, so it does not
        // commute with the rotary half-dimension mixing.
        let q = match &self.query_layernorm {
            Some(ln) => ln
                .forward(&q)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn query_layernorm", e))?,
            None => q,
        };
        let k = match &self.key_layernorm {
            Some(ln) => ln
                .forward(&k)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn key_layernorm", e))?,
            None => k,
        };

        let q = q
            .contiguous()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn q contiguous", e))?;
        let k = k
            .contiguous()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn k contiguous", e))?;
        let v = v
            .contiguous()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn v contiguous", e))?;
        // Keep the model in BF16 but use FP16 inside CUDA attention. The
        // FlashAttention BF16 verification path can amplify tiny per-round
        // differences into a different greedy branch on long documents. Only
        // BF16 uses FP16 attention; an explicit F32 runtime keeps F32 attention.
        let attention_dtype = if q.device().is_cuda() && q.dtype() == candle_core::DType::BF16 {
            candle_core::DType::F16
        } else {
            q.dtype()
        };
        let q = q
            .to_dtype(attention_dtype)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn q attention dtype", e))?;
        let k = k
            .to_dtype(attention_dtype)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn k attention dtype", e))?;
        let v = v
            .to_dtype(attention_dtype)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn v attention dtype", e))?;

        Ok((q, k, v))
    }

    fn attend_projected(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        model_dtype: candle_core::DType,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (b, _, seq_len, _) = q
            .dims4()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "projected Q dims", e))?;

        let (k_all, v_all) = self
            .kv_cache
            .borrow_mut()
            .append(k, v)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "append kv_cache", e))?;

        // Single-document inference has no padding, so FlashAttention can
        // replace the explicit causal mask and consume GQA K/V directly.
        // Batched/padded and non-CUDA paths retain the portable eager kernel.
        let flash_output = if b == 1 {
            flash_attention(q, &k_all, &v_all, self.scaling, seq_len > 1)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "flash attention", e))?
        } else {
            None
        };
        let attn_output = match flash_output {
            Some(output) => output,
            None => speculative_decode_attention(
                q,
                &k_all,
                &v_all,
                causal_mask,
                self.scaling,
                seq_len > 1,
                self.num_kv_groups,
            )
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "grouped-query attention", e))?,
        };
        self.project_attention_output(&attn_output, model_dtype, b, seq_len)
    }

    fn project_attention_output(
        &self,
        attn_output: &Tensor,
        model_dtype: candle_core::DType,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor, Error> {
        let attn_output = attn_output
            .to_dtype(model_dtype)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn output model dtype", e))?
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn out transpose", e))?
            .reshape((batch, seq_len, self.num_heads * self.head_dim))
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn out reshape", e))?;

        self.o_proj
            .forward(&attn_output)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "attn o_proj", e))
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        let (_, device) = self.qkv_proj.graph_context()?;
        let template = Tensor::zeros(
            (1, self.num_kv_heads, query_len, self.head_dim),
            candle_core::DType::F16,
            &device,
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "dynamic KV template", e))?;
        self.kv_cache
            .borrow_mut()
            .initialize_storage_with_capacity(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "initialize dynamic KV", e))
    }

    #[cfg(feature = "cuda")]
    fn attend_projected_dynamic(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
        model_dtype: candle_core::DType,
    ) -> Result<Tensor, Error> {
        let (batch, _, query_len, _) = q
            .dims4()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "dynamic Q dims", e))?;
        if batch != 1 {
            return Err(Error::Config {
                message: "HunyuanOCR dynamic CUDA-graph attention requires batch size 1"
                    .to_string(),
            });
        }
        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: "HunyuanOCR dynamic KV storage is not initialized".to_string(),
        })?;
        drop(cache);
        let append = DynamicKvAppend {
            query_len,
            cache_len,
        };
        cache_k
            .inplace_op3(k, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "dynamic key cache append", e))?;
        cache_v
            .inplace_op3(v, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "dynamic value cache append", e))?;

        let output = crate::runtime::attention::dynamic_decode_attention(
            q,
            &cache_k,
            &cache_v,
            query_lengths,
            kv_lengths,
            None,
            self.scaling,
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "dynamic decode attention", e))?;
        self.project_attention_output(&output, model_dtype, batch, query_len)
    }

    fn clear_kv_cache(&self) {
        self.kv_cache.borrow_mut().reset();
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.kv_cache
            .borrow_mut()
            .trim_to(len)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "trim kv_cache", e))
    }

    fn kv_cache_len(&self) -> usize {
        self.kv_cache.borrow().current_seq_len()
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.kv_cache
            .borrow_mut()
            .set_current_len(len)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "set dynamic KV length", e))
    }
}

/// Inputs of the hunyuan target-decoder graph: hidden, precomputed cos/sin
/// taps, the length tensors, and the auxiliary layer selection.
#[cfg(feature = "cuda")]
struct TargetGraphInputs {
    hidden: Tensor,
    cos: Tensor,
    sin: Tensor,
    query_lengths: Tensor,
    kv_lengths: CudaGraphKvLengths,
    aux_layer_ids: Vec<usize>,
}

#[cfg(feature = "cuda")]
impl DecoderGraphInputs for TargetGraphInputs {
    fn dispose(self, device: &Device) {
        let Self {
            hidden,
            cos,
            sin,
            query_lengths,
            kv_lengths,
            aux_layer_ids,
        } = self;
        drop_and_drain(kv_lengths, device);
        drop_and_drain(query_lengths, device);
        drop_and_drain(sin, device);
        drop_and_drain(cos, device);
        drop_and_drain(hidden, device);
        // Plain host-side indices: no CUDA resource to drain after.
        drop(aux_layer_ids);
    }
}

#[derive(Debug)]
struct HunyuanDecoderLayer {
    self_attn: HunyuanAttention,
    mlp: SwiGluMlp,
    input_layernorm: candle_nn::RmsNorm,
    post_attention_layernorm: candle_nn::RmsNorm,
}

impl HunyuanDecoderLayer {
    fn load(
        cfg: &HunyuanOcrConfig,
        vb: candle_nn::VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let self_attn = HunyuanAttention::load(cfg, vb.pp("self_attn"), quant)?;
        let mlp =
            SwiGluMlp::load_quantized(cfg.hidden_size, cfg.intermediate_size, quant, vb.pp("mlp"))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load mlp", e))?;
        let input_layernorm =
            candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load input_layernorm", e))?;
        let post_attention_layernorm = candle_nn::rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load post_attention_layernorm", e))?;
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
        cos_sin: Option<&Tensor>,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let normalized = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "llm input_layernorm", e))?;
        let (q, k, v) = self.self_attn.project_qkv(&normalized, cos, sin, cos_sin)?;
        let attention =
            self.self_attn
                .attend_projected(&q, &k, &v, hidden_states.dtype(), causal_mask)?;
        self.post_attention_eager(hidden_states, &attention)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cos_sin: Option<&Tensor>,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let normalized = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "llm input_layernorm", e))?;
        let (q, k, v) = self.self_attn.project_qkv(&normalized, cos, sin, cos_sin)?;
        let attention = self.self_attn.attend_projected_dynamic(
            &q,
            &k,
            &v,
            query_lengths,
            kv_lengths,
            hidden_states.dtype(),
        )?;
        self.post_attention_eager(hidden_states, &attention)
    }

    fn post_attention_eager(
        &self,
        hidden_states: &Tensor,
        attention: &Tensor,
    ) -> Result<Tensor, Error> {
        let (residual, normalized) =
            residual_rms_norm(hidden_states, attention, &self.post_attention_layernorm)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "post-attention norm", e))?;
        let mlp_out = self
            .mlp
            .forward(&normalized)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "llm mlp", e))?;
        (&residual + &mlp_out)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "llm mlp residual add", e))
    }

    fn clear_kv_cache(&self) {
        self.self_attn.clear_kv_cache();
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.self_attn.trim_kv_cache(len)
    }

    fn kv_cache_len(&self) -> usize {
        self.self_attn.kv_cache_len()
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.self_attn.set_kv_cache_len(len)
    }
}

/// Target-model outputs needed by DFlash. `hidden_states` is the regular
/// post-norm decoder output. `aux_hidden_states` concatenates the requested
/// intermediate layer outputs along the hidden dimension, matching vLLM's
/// DFlash target interface.
pub(crate) struct HunyuanLlmOutput {
    pub hidden_states: Tensor,
    /// LM-head output is populated when decode runs through a CUDA graph.
    /// Prefill/eager paths leave it absent to avoid projecting every prompt
    /// position into the full vocabulary.
    pub logits: Option<Tensor>,
    pub aux_hidden_states: Option<Tensor>,
}

#[derive(Debug)]
pub struct HunyuanLlm {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    decode_graph: GraphSlot<DecoderCudaGraph<TargetGraphInputs>>,
    embed_tokens: candle_nn::Embedding,
    layers: Vec<HunyuanDecoderLayer>,
    norm: candle_nn::RmsNorm,
    rotary: RotaryEmbedding,
    decode_cos: Tensor,
    decode_sin: Tensor,
    /// XDRoPE section sizes (`config.rope_scaling.xdrope_section`). Used once
    /// per `forward` to section-mix the rotary `cos`/`sin` tensors before they
    /// fan out to every layer.
    xdrope_section: Vec<usize>,
    // Must stay the last field: it drops last and drains CUDA errors the
    // other fields' frees may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

impl HunyuanLlm {
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
            self.cuda_graphs = enabled;
            if !enabled {
                self.invalidate_cuda_graph();
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    pub fn load(
        cfg: &HunyuanOcrConfig,
        vb: candle_nn::VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load embed_tokens", e))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(HunyuanDecoderLayer::load(
                cfg,
                vb.pp(format!("layers.{i}")),
                quant,
            )?);
        }
        let norm = candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load final norm", e))?;

        let rope_theta = match cfg.rope_scaling.alpha {
            Some(alpha) if alpha != 0.0 => {
                cfg.rope_theta * alpha.powf(cfg.head_dim as f64 / (cfg.head_dim as f64 - 2.0))
            }
            _ => cfg.rope_theta,
        };
        let rotary = RotaryEmbedding::new_multi_axis(cfg.head_dim, rope_theta, 4, vb.device())?;
        let decode_rotary = RotaryEmbedding::new_dynamic(cfg.head_dim, rope_theta, vb.device())?;
        let decode_positions = Tensor::arange(0i64, DECODE_ROPE_CACHE_LEN as i64, vb.device())
            .and_then(|x| x.reshape((1, 1, DECODE_ROPE_CACHE_LEN)))
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode rope positions", e))?;
        let (decode_cos, decode_sin) =
            decode_rotary.forward_multi_axis(&decode_positions, vb.dtype())?;
        // Decode positions use the same scalar on every XDRoPE axis, so the
        // section selection collapses to ordinary 1-D RoPE. Preserve the
        // official BF16 quantization point, then hoist the per-round F32 cast.
        let decode_cos = decode_cos
            .to_dtype(candle_core::DType::F32)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode rope cos f32", e))?;
        let decode_sin = decode_sin
            .to_dtype(candle_core::DType::F32)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode rope sin f32", e))?;

        #[cfg(feature = "cuda")]
        let _drain_guard = CudaGraphDrainGuard::new(vb.device());
        Ok(Self {
            #[cfg(feature = "cuda")]
            cuda_graphs: true,
            #[cfg(feature = "cuda")]
            quantization: quant,
            #[cfg(feature = "cuda")]
            decode_graph: GraphSlot::default(),
            embed_tokens,
            layers,
            norm,
            rotary,
            decode_cos,
            decode_sin,
            xdrope_section: cfg.rope_scaling.xdrope_section.clone(),
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "embed tokens", e))
    }

    pub fn token_embedding_weight(&self) -> Tensor {
        self.embed_tokens.embeddings().clone()
    }

    pub fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        Ok(self
            .forward_with_aux(inputs_embeds, position_ids, causal_mask, &[])?
            .hidden_states)
    }

    /// Forward the target decoder and optionally retain intermediate features.
    ///
    /// Layer ids are one-based boundary ids: id `1` is the output after the
    /// first decoder layer. DFlash checkpoint ids are zero-based layer indices,
    /// so callers must add one before passing them here (as vLLM does).
    pub(crate) fn forward_with_aux(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        causal_mask: Option<&Tensor>,
        aux_layer_ids: &[usize],
    ) -> Result<HunyuanLlmOutput, Error> {
        use candle_core::DType;

        let (cos, sin) = self
            .rotary
            .forward_multi_axis(position_ids, inputs_embeds.dtype())?;

        // XDRoPE section-mix + F32 cast: the result is layer-invariant
        // (depends only on position_ids and xdrope_section), so do it once
        // here instead of per layer inside the rotary apply.
        // Saves ~num_layers × (2 select_rope_sections + 2 to_dtype) ops per
        // forward.
        let cos = select_rope_sections(&cos, &self.xdrope_section, 4)?
            .to_dtype(DType::F32)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "xdrope cos to_dtype f32", e))?;
        let sin = select_rope_sections(&sin, &self.xdrope_section, 4)?
            .to_dtype(DType::F32)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "xdrope sin to_dtype f32", e))?;

        self.forward_with_aux_prepared(inputs_embeds, &cos, &sin, causal_mask, aux_layer_ids)
    }

    pub(crate) fn forward_with_aux_decode(
        &self,
        inputs_embeds: &Tensor,
        start: usize,
        causal_mask: Option<&Tensor>,
        aux_layer_ids: &[usize],
    ) -> Result<HunyuanLlmOutput, Error> {
        let len = inputs_embeds
            .dim(1)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode sequence length", e))?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if inputs_embeds.device().is_metal() && causal_mask.is_none() && len > 8 {
            let mut hidden = Vec::new();
            let mut aux = Vec::new();
            for offset in (0..len).step_by(8) {
                let block = inputs_embeds.narrow(1, offset, (len - offset).min(8))?;
                let output =
                    self.forward_with_aux_decode(&block, start + offset, None, aux_layer_ids)?;
                hidden.push(output.hidden_states);
                aux.extend(output.aux_hidden_states);
            }
            return Ok(HunyuanLlmOutput {
                hidden_states: Tensor::cat(&hidden, 1)?,
                aux_hidden_states: if aux.is_empty() {
                    None
                } else {
                    Some(Tensor::cat(&aux, 1)?)
                },
                logits: None,
            });
        }
        if start + len > DECODE_ROPE_CACHE_LEN {
            #[cfg(feature = "cuda")]
            self.invalidate_cuda_graph();
            let positions: Vec<i64> = (start..start + len)
                .flat_map(|position| [position as i64; 4])
                .collect();
            let positions = Tensor::new(positions, inputs_embeds.device())
                .and_then(|t| t.reshape((len, 4)))
                .and_then(|t| t.transpose(0, 1))
                .and_then(|t| t.unsqueeze(1))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode positions", e))?;
            return self.forward_with_aux(inputs_embeds, &positions, causal_mask, aux_layer_ids);
        }
        let cos = self
            .decode_cos
            .narrow(2, start, len)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode rope cos slice", e))?;
        let sin = self
            .decode_sin
            .narrow(2, start, len)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "decode rope sin slice", e))?;
        #[cfg(feature = "cuda")]
        if let Some(output) =
            self.replay_cuda_graph(inputs_embeds, &cos, &sin, start + len, aux_layer_ids)?
        {
            return Ok(output);
        }
        self.forward_with_aux_prepared(inputs_embeds, &cos, &sin, causal_mask, aux_layer_ids)
    }

    #[cfg(feature = "cuda")]
    fn replay_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        kv_len: usize,
        aux_layer_ids: &[usize],
    ) -> Result<Option<HunyuanLlmOutput>, Error> {
        let captured_ref = self.decode_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if kv_len > captured.cache_len {
            drop(captured_ref);
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        if inputs_embeds.shape() != captured.inputs.hidden.shape()
            || cos.shape() != captured.inputs.cos.shape()
            || sin.shape() != captured.inputs.sin.shape()
            || aux_layer_ids != captured.inputs.aux_layer_ids
        {
            return Ok(None);
        }
        captured
            .inputs
            .hidden
            .slice_set(inputs_embeds, 0, 0)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "copy full graph hidden", e))?;
        captured
            .inputs
            .cos
            .slice_set(cos, 0, 0)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "copy full graph cos", e))?;
        captured
            .inputs
            .sin
            .slice_set(sin, 0, 0)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "copy full graph sin", e))?;
        captured.inputs.kv_lengths.update(kv_len).map_err(|e| {
            candle_to_ocr_inference("HunyuanOCR", "update full graph KV lengths", e)
        })?;
        captured
            .graph
            .launch()
            .map_err(|e| cuda_graph_error("HunyuanOCR", "launch full target decoder graph", e))?;
        for layer in &self.layers {
            layer.set_kv_cache_len(kv_len)?;
        }
        Ok(Some(HunyuanLlmOutput {
            hidden_states: captured.outputs[0].clone(),
            logits: Some(captured.outputs[1].clone()),
            aux_hidden_states: captured.outputs.get(2).cloned(),
        }))
    }

    fn forward_with_aux_prepared(
        &self,
        inputs_embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
        aux_layer_ids: &[usize],
    ) -> Result<HunyuanLlmOutput, Error> {
        #[cfg(feature = "cuda")]
        {
            let incoming_len = inputs_embeds.dim(1).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "prepared sequence length", e)
            })?;
            let required = self.kv_cache_len().saturating_add(incoming_len);
            let graph_capacity = self
                .decode_graph
                .borrow()
                .as_ref()
                .map(|graph| graph.cache_len);
            if graph_capacity.is_some_and(|capacity| required > capacity) {
                self.invalidate_cuda_graph();
            }
        }
        // Decode invokes the same non-contiguous elementwise layouts thousands
        // of times. Candle otherwise uploads their dims/strides for every
        // kernel. Restrict the built-in HtoD cache to the pure model forward so
        // dynamic token tensors created by the caller are never retained.
        #[cfg(feature = "cuda")]
        let _cuda_htod_cache = match inputs_embeds.device() {
            Device::Cuda(device) => Some(device.enable_cuda_graph_htod_cache()),
            _ => None,
        };
        if aux_layer_ids
            .iter()
            .any(|&id| id == 0 || id > self.layers.len())
        {
            return Err(Error::Config {
                message: format!(
                    "HunyuanOCR: DFlash target layer ids must be in 1..={}, got {:?}",
                    self.layers.len(),
                    aux_layer_ids
                ),
            });
        }
        let mut hidden_states = inputs_embeds.clone();
        #[cfg(feature = "cuda")]
        let cos_sin = if inputs_embeds.device().is_cuda()
            && inputs_embeds.dtype() == candle_core::DType::BF16
        {
            Some(Tensor::cat(&[cos, sin], 0).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "pack decoder XDRoPE cos/sin", e)
            })?)
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let cos_sin: Option<Tensor> = None;
        let mut aux = Vec::with_capacity(aux_layer_ids.len());
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(inputs_embeds) && !self.layers.is_empty() {
            use crate::runtime::metal::norm_add::{NextNorm, norm_add_rms};
            let mut normalized = self.layers[0].input_layernorm.forward(inputs_embeds)?;
            for (i, layer) in self.layers.iter().enumerate() {
                let attn = &layer.self_attn;
                let (q, k, v) = attn.project_qkv(&normalized, cos, sin, None)?;
                let delta =
                    attn.attend_projected(&q, &k, &v, inputs_embeds.dtype(), causal_mask)?;
                let (sum, post) =
                    residual_rms_norm(&hidden_states, &delta, &layer.post_attention_layernorm)?;
                let mlp = layer.mlp.forward(&post)?;
                let next = self
                    .layers
                    .get(i + 1)
                    .map_or(&self.norm, |layer| &layer.input_layernorm);
                (hidden_states, normalized) =
                    norm_add_rms(&sum, &mlp, None, next, NextNorm::Standalone)?;
                if aux_layer_ids.contains(&(i + 1)) {
                    aux.push(hidden_states.clone());
                }
            }
            return Ok(HunyuanLlmOutput {
                hidden_states: normalized,
                aux_hidden_states: if aux.is_empty() {
                    None
                } else {
                    Some(Tensor::cat(&aux, 2)?)
                },
                logits: None,
            });
        }
        for (index, layer) in self.layers.iter().enumerate() {
            hidden_states =
                layer.forward(&hidden_states, cos, sin, cos_sin.as_ref(), causal_mask)?;
            if aux_layer_ids.contains(&(index + 1)) {
                aux.push(hidden_states.clone());
            }
        }
        let aux_hidden_states = if aux.is_empty() {
            None
        } else {
            let refs: Vec<&Tensor> = aux.iter().collect();
            Some(Tensor::cat(&refs, 2).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "concatenate DFlash target features", e)
            })?)
        };
        let hidden_states = self
            .norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "llm final norm", e))?;
        Ok(HunyuanLlmOutput {
            hidden_states,
            logits: None,
            aux_hidden_states,
        })
    }

    #[cfg(feature = "cuda")]
    fn forward_with_aux_dynamic(
        &self,
        inputs_embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
        aux_layer_ids: &[usize],
    ) -> Result<HunyuanLlmOutput, Error> {
        let mut hidden_states = inputs_embeds.clone();
        let cos_sin = if inputs_embeds.dtype() == candle_core::DType::BF16 {
            Some(Tensor::cat(&[cos, sin], 0).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "pack dynamic XDRoPE cos/sin", e)
            })?)
        } else {
            None
        };
        let mut aux = Vec::with_capacity(aux_layer_ids.len());
        for (index, layer) in self.layers.iter().enumerate() {
            hidden_states = layer.forward_dynamic(
                &hidden_states,
                cos,
                sin,
                cos_sin.as_ref(),
                query_lengths,
                kv_lengths,
            )?;
            if aux_layer_ids.contains(&(index + 1)) {
                aux.push(hidden_states.clone());
            }
        }
        let aux_hidden_states = if aux.is_empty() {
            None
        } else {
            let refs: Vec<&Tensor> = aux.iter().collect();
            Some(Tensor::cat(&refs, 2).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "dynamic target auxiliary states", e)
            })?)
        };
        let hidden_states = self
            .norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "dynamic target final norm", e))?;
        Ok(HunyuanLlmOutput {
            hidden_states,
            logits: None,
            aux_hidden_states,
        })
    }

    #[cfg(feature = "cuda")]
    fn project_logits(&self, hidden_states: &Tensor) -> Result<Tensor, Error> {
        let (batch_size, sequence_length, hidden_size) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "graph hidden shape", e))?;
        let weight_t = self
            .embed_tokens
            .embeddings()
            .transpose(0, 1)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "transpose LM head", e))?;
        let vocab_size = weight_t
            .dim(1)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "LM head vocab size", e))?;
        hidden_states
            .reshape((batch_size * sequence_length, hidden_size))
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "flatten graph hidden", e))?
            .matmul(&weight_t)
            .and_then(|logits| logits.reshape((batch_size, sequence_length, vocab_size)))
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "project graph logits", e))
    }

    pub fn clear_kv_cache(&self) {
        for layer in &self.layers {
            layer.clear_kv_cache();
        }
    }

    pub(crate) fn prepare_dflash_cuda_graphs(
        &self,
        query_len: usize,
        aux_layer_ids: &[usize],
    ) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs
            || !crate::runtime::decoder_graph::supports_graph_rows(self.quantization, query_len)
        {
            #[cfg(feature = "cuda")]
            self.invalidate_cuda_graph();
            return Ok(());
        }
        // Dynamic target attention pins an F16 KV cache for graph replay.
        // F32 keeps its higher-precision eager path instead of failing capture
        // when the append kernel sees F32 Q/K/V and F16 cache storage.
        #[cfg(feature = "cuda")]
        if self.decode_cos.device().is_cuda()
            && target_cuda_graph_dtype_supported(self.embed_tokens.embeddings().dtype())
        {
            let reusable = self.decode_graph.borrow().as_ref().is_some_and(|graph| {
                graph.inputs.hidden.dim(1).ok() == Some(query_len)
                    && graph.cache_len == DECODE_ROPE_CACHE_LEN
                    && graph.inputs.aux_layer_ids == aux_layer_ids
            });
            if reusable {
                return Ok(());
            }
            self.invalidate_cuda_graph();
            let cos = self.decode_cos.narrow(2, 0, query_len).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "graph decode cos template", e)
            })?;
            let sin = self.decode_sin.narrow(2, 0, query_len).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "graph decode sin template", e)
            })?;
            self.capture_cuda_graph(query_len, DECODE_ROPE_CACHE_LEN, &cos, &sin, aux_layer_ids)?;
        }
        let _ = query_len;
        let _ = aux_layer_ids;
        Ok(())
    }

    /// Lazily capture the single-token autoregressive decoder. Capacity is
    /// selected per workload and rounded up so short requests do not reserve
    /// the full 16K-token graph cache. A later larger request transparently
    /// recaptures with a larger bucket.
    pub(crate) fn prepare_ar_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
    ) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs {
            #[cfg(feature = "cuda")]
            self.invalidate_cuda_graph();
            return Ok(());
        }
        if max_new_tokens == 0 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if self.decode_cos.device().is_cuda()
            && target_cuda_graph_dtype_supported(self.embed_tokens.embeddings().dtype())
        {
            let Some(cache_len) = ar_cuda_graph_capacity(prompt_len, max_new_tokens) else {
                self.invalidate_cuda_graph();
                return Ok(());
            };
            let required = prompt_len
                .saturating_add(max_new_tokens)
                .min(DECODE_ROPE_CACHE_LEN);
            let reusable = self.decode_graph.borrow().as_ref().is_some_and(|graph| {
                graph.inputs.hidden.dim(1).ok() == Some(1)
                    && graph.cache_len >= required
                    && graph.inputs.aux_layer_ids.is_empty()
            });
            if reusable {
                return Ok(());
            }
            self.invalidate_cuda_graph();
            let cos = self.decode_cos.narrow(2, 0, 1).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "AR graph decode cos template", e)
            })?;
            let sin = self.decode_sin.narrow(2, 0, 1).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "AR graph decode sin template", e)
            })?;
            self.capture_cuda_graph(1, cache_len, &cos, &sin, &[])?;
        }
        let _ = prompt_len;
        let _ = max_new_tokens;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_graph(
        &self,
        query_len: usize,
        cache_len: usize,
        cos_template: &Tensor,
        sin_template: &Tensor,
        aux_layer_ids: &[usize],
    ) -> Result<(), Error> {
        if self.decode_graph.is_some() {
            return Ok(());
        }
        let device = self.decode_cos.device();
        if !device.is_cuda() {
            return Ok(());
        }
        for layer in &self.layers {
            layer
                .self_attn
                .prepare_dynamic_cache(query_len, cache_len)?;
        }
        let hidden_size = self
            .embed_tokens
            .embeddings()
            .dim(1)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "graph hidden size", e))?;
        let dtype = self.embed_tokens.embeddings().dtype();
        let device = self.decode_cos.device();
        let inputs = TargetGraphInputs {
            hidden: Tensor::zeros((1, query_len, hidden_size), dtype, device)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "full graph hidden input", e))?,
            cos: Tensor::zeros(cos_template.shape(), cos_template.dtype(), device)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "full graph cos input", e))?,
            sin: Tensor::zeros(sin_template.shape(), sin_template.dtype(), device)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "full graph sin input", e))?,
            query_lengths: Tensor::new(&[0u32, query_len as u32], device).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR", "full graph query lengths", e)
            })?,
            kv_lengths: CudaGraphKvLengths::new(query_len, device)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "full graph KV lengths", e))?,
            aux_layer_ids: aux_layer_ids.to_vec(),
        };
        let graph = try_capture_decoder_graph(
            device,
            "HunyuanOCR",
            self,
            inputs,
            Self::graph_body,
            cache_len,
        );
        self.clear_kv_cache();
        if let Some(graph) = graph {
            self.decode_graph.replace(graph);
        }
        Ok(())
    }

    /// The captured target step: hidden states, logits and (when
    /// configured) the auxiliary layer taps, as a bare `fn` over the
    /// registered inputs.
    #[cfg(feature = "cuda")]
    fn graph_body(this: &Self, inputs: &TargetGraphInputs) -> Result<Vec<Tensor>, Error> {
        let output = this.forward_with_aux_dynamic(
            &inputs.hidden,
            &inputs.cos,
            &inputs.sin,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
            &inputs.aux_layer_ids,
        )?;
        let logits = this.project_logits(&output.hidden_states)?;
        let mut out = vec![output.hidden_states, logits];
        if let Some(aux) = output.aux_hidden_states {
            out.push(aux);
        }
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    fn invalidate_cuda_graph(&self) {
        // Eager cache growth reallocates the storage whose raw pointers were
        // captured by the graph. Dropping it before growth also prevents a
        // stale replay after the logical cache is reset for another document.
        self.decode_graph.clear();
    }

    /// Drop any captured target-decoder CUDA graph.
    ///
    /// Callers must invoke this before feeding a batch shape the graph
    /// wasn't captured for (e.g. a multi-image request that disables DFlash
    /// and falls back to plain batched prefill): the batched append would
    /// otherwise reallocate the per-layer KV storage the graph's raw device
    /// pointers still reference, and a later single-image DFlash decode
    /// could replay the graph against that freed memory.
    pub(crate) fn invalidate_target_cuda_graph(&self) {
        #[cfg(feature = "cuda")]
        self.invalidate_cuda_graph();
    }

    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        for layer in &self.layers {
            layer.trim_kv_cache(len)?;
        }
        Ok(())
    }

    pub(crate) fn kv_cache_len(&self) -> usize {
        self.layers
            .first()
            .map_or(0, HunyuanDecoderLayer::kv_cache_len)
    }
}

#[cfg(test)]
mod tests {
    use super::{DECODE_ROPE_CACHE_LEN, ar_cuda_graph_capacity, target_cuda_graph_dtype_supported};
    use candle_core::DType;

    #[test]
    fn target_cuda_graph_skips_unsupported_dtypes() {
        assert!(target_cuda_graph_dtype_supported(DType::F16));
        assert!(target_cuda_graph_dtype_supported(DType::BF16));
        assert!(!target_cuda_graph_dtype_supported(DType::F32));
        assert!(!target_cuda_graph_dtype_supported(DType::F64));
    }

    #[test]
    fn ar_graph_capacity_uses_bounded_power_of_two_buckets() {
        assert_eq!(ar_cuda_graph_capacity(1500, 256), Some(2048));
        assert_eq!(ar_cuda_graph_capacity(2000, 4096), Some(8192));
        assert_eq!(
            ar_cuda_graph_capacity(10_000, 20_000),
            Some(DECODE_ROPE_CACHE_LEN)
        );
        assert_eq!(ar_cuda_graph_capacity(100, 0), None);
        assert_eq!(ar_cuda_graph_capacity(DECODE_ROPE_CACHE_LEN, 1), None);
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
pub(super) mod metal_tests {
    use super::*;
    use candle_core::{D, DType, Device, Shape};
    use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};

    // Fixed nonuniform weights, including learned per-dimension Q/K norms.
    struct Weights;
    impl SimpleBackend for Weights {
        fn get(
            &self,
            shape: Shape,
            name: &str,
            _: Init,
            dtype: DType,
            device: &Device,
        ) -> candle_core::Result<Tensor> {
            let mut seed = name
                .bytes()
                .fold(1u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
            let values = (0..shape.elem_count())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let value = ((seed >> 16) as f32 - 32768.) / 32768.;
                    if name.contains("norm") {
                        1. + value * 0.25
                    } else {
                        value * 0.025
                    }
                })
                .collect();
            Tensor::from_vec(values, shape, device)?.to_dtype(dtype)
        }

        fn contains_tensor(&self, _: &str) -> bool {
            true
        }
        fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> candle_core::Result<Tensor> {
            candle_core::bail!("missing shape for test weight {name}")
        }
    }

    pub(crate) fn weights(dtype: DType, device: &Device) -> VarBuilder<'static> {
        VarBuilder::from_backend(Box::new(Weights), dtype, device.clone())
    }
    pub(crate) fn config() -> Result<HunyuanOcrConfig, Error> {
        let mut cfg = HunyuanOcrConfig::from_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/models/hunyuanocr/fixtures/nested_config.json"
        ))?;
        cfg.hidden_size = 512;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.intermediate_size = 768;
        cfg.vocab_size = 256;
        Ok(cfg)
    }

    #[test]
    fn metal_prefill_and_verify_match_causal_ar() -> Result<(), Error> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let cfg = config()?;
        for dtype in [DType::F16, DType::BF16] {
            for quant in [
                crate::Quantization::None,
                crate::Quantization::Q8,
                crate::Quantization::Q4,
            ] {
                let model = HunyuanLlm::load(&cfg, weights(dtype, &dev), quant)?;
                let prefix = model.embed(&Tensor::new(&[[9u32, 5, 31, 17]], &dev)?)?;
                let pos = Tensor::arange(0i64, 4, &dev)?
                    .reshape((1, 1, 4))?
                    .broadcast_as((4, 1, 4))?;
                let mask = crate::attention::create_causal_mask(4, 4, dtype, &dev)?;
                let prefill = |mask: Option<&Tensor>| {
                    model.clear_kv_cache();
                    model.forward_with_aux(&prefix, &pos, mask, &[1, 2])
                };
                let masked = prefill(Some(&mask))?.hidden_states;
                let implicit = prefill(None)?.hidden_states;
                let err = (&masked.to_dtype(DType::F32)? - &implicit.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(err <= 1e-3, "{dtype:?}/{quant:?} prefill {err}");
                let project = |t: &Tensor| -> candle_core::Result<Vec<u32>> {
                    t.squeeze(0)?
                        .matmul(&model.token_embedding_weight().t()?)?
                        .argmax(D::Minus1)?
                        .to_vec1()
                };
                assert_eq!(project(&masked)?, project(&implicit)?);
                for n in [4, 16] {
                    let embeds =
                        model.embed(&Tensor::arange(1u32, 1 + n as u32, &dev)?.unsqueeze(0)?)?;
                    prefill(None)?;
                    let verified = model.forward_with_aux_decode(&embeds, 4, None, &[1, 2])?;
                    prefill(None)?;
                    let mut hidden = Vec::new();
                    let mut aux = Vec::new();
                    for i in 0..n {
                        let row = model.forward_with_aux_decode(
                            &embeds.narrow(1, i, 1)?,
                            4 + i,
                            None,
                            &[1, 2],
                        )?;
                        hidden.push(row.hidden_states);
                        aux.push(row.aux_hidden_states.unwrap());
                    }
                    for (block, rows) in [
                        (verified.hidden_states, hidden),
                        (verified.aux_hidden_states.unwrap(), aux),
                    ] {
                        let reference = Tensor::cat(&rows, 1)?;
                        assert_eq!(
                            block
                                .ne(&reference)?
                                .to_dtype(DType::U32)?
                                .sum_all()?
                                .to_scalar::<u32>()?,
                            0,
                            "{dtype:?}/{quant:?} {n} rows"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
