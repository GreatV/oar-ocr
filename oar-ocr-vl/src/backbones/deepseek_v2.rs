//! DeepSeek-V2 MoE decoder shared by checkpoints with the
//! `deepseek_vl_v2`-family architecture.
//!
//! Ported from `modeling_deepseekv2.py` (the `use_mla=false` path): plain
//! multi-head attention without biases, standard Llama-style RoPE on plain
//! sequential positions, and a mixture-of-experts feed-forward — a dense MLP
//! on the first `first_k_dense_replace` layers, then `n_routed_experts`
//! routed plus `n_shared_experts` shared experts with greedy top-k softmax
//! routing and no weight normalization. Model crates own tokenization,
//! prompt assembly, and generation; the backbone only maps tensors to
//! tensors.
//!
//! CUDA and Metal half-precision routing and expert evaluation stay on the device.

use crate::error::Error;
use crate::runtime::attention::{RotaryEmbedding, flash_attention, speculative_decode_attention};
use crate::runtime::cache::TrimmableKvCache;
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::{LinearLayer, ParallelLinear, SwiGluMlp, residual_rms_norm, silu_mul};
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::runtime::metal::moe::{self, ExpertStack, MetalQuantizedExperts};
use crate::runtime::tensor::rope_native;
use candle_core::{DType, IndexOp, Tensor};
use candle_nn::{Embedding, Module, RmsNorm, VarBuilder, embedding, rms_norm};
use std::cell::RefCell;

#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::DynamicKvAppend;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, CudaGraphInputs, DecoderCudaGraph, DisposableGraph, GraphSlot,
    decoder_cache_capacity, try_capture_decoder_graph,
};
#[cfg(feature = "cuda")]
use candle_core::Device;

const MODEL_NAME: &str = "DeepSeek-V2";

/// Bound the shared-memory token sort in each grouped GEMM.
#[cfg(feature = "cuda")]
const FUSED_MOE_MAX_PAIRS: usize = 4096;

/// Upper bound for graph-backed decode KV buckets, mirroring the context the
/// checkpoints are actually used with.
#[cfg(feature = "cuda")]
const DECODE_CACHE_LEN: usize = 16_384;

/// The captured verification graph plus its block width, which the reuse
/// check in `prepare_verification_cuda_graph` matches against.
#[cfg(feature = "cuda")]
struct VerificationGraph {
    graph: DecoderCudaGraph<CudaGraphInputs>,
    query_len: usize,
}

#[cfg(feature = "cuda")]
impl DisposableGraph for VerificationGraph {
    fn dispose(self) {
        self.graph.dispose();
    }
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for VerificationGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerificationGraph")
            .field("query_len", &self.query_len)
            .field("cache_len", &self.graph.cache_len)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
fn decode_capacity(prompt_len: usize, max_new_tokens: usize) -> Option<usize> {
    decoder_cache_capacity(prompt_len, max_new_tokens, DECODE_CACHE_LEN)
}

fn default_scoring_func() -> String {
    "softmax".to_string()
}

fn default_topk_method() -> String {
    "greedy".to_string()
}

fn default_hidden_act() -> String {
    "silu".to_string()
}

fn default_one() -> usize {
    1
}

fn default_one_f32() -> f32 {
    1.0
}

/// Text-decoder configuration shared by DeepSeek-V2 MoE checkpoints (the
/// flattened decoder fields of the root `config.json`).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct DeepSeekV2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub first_k_dense_replace: usize,
    pub moe_layer_freq: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    #[serde(default = "default_topk_method")]
    pub topk_method: String,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "default_one_f32")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default)]
    pub use_mla: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    /// Dense and expert MLPs are hardwired to SiLU; validated, not ignored.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// DeepSeek-V3-style MLP biases; this port loads every projection with
    /// `linear_no_bias`, so a checkpoint carrying biases would be silently
    /// dropped — validated instead.
    #[serde(default)]
    pub mlp_bias: bool,
    /// MLA shape fields. Accepted for schema compatibility with the reference
    /// configs; `validate` rejects non-default values because this port is
    /// plain MHA only (`use_mla=false` covers the headline switch, these guard
    /// the weight shapes).
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    #[serde(default)]
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    #[serde(default)]
    pub v_head_dim: usize,
}

impl DeepSeekV2TextConfig {
    pub fn head_dim(&self) -> Result<usize, Error> {
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::Config {
                message: format!(
                    "DeepSeek-V2 hidden_size {} must be divisible by num_attention_heads {}",
                    self.hidden_size, self.num_attention_heads
                ),
            });
        }
        Ok(self.hidden_size / self.num_attention_heads)
    }

    /// Invariants this port relies on; `hidden_act` is fixed to SiLU like the
    /// reference checkpoint family.
    pub fn validate(&self) -> Result<(), Error> {
        if self.attention_bias {
            return Err(Error::Config {
                message: "DeepSeek-V2 backbone does not support attention_bias=true: attention projections are loaded without bias".to_string(),
            });
        }
        if self.mlp_bias {
            return Err(Error::Config {
                message: "DeepSeek-V2 backbone does not support mlp_bias=true: MLP projections are loaded without bias".to_string(),
            });
        }
        if self.hidden_act != "silu" {
            return Err(Error::Config {
                message: format!(
                    "DeepSeek-V2 backbone hardwires SiLU MLPs; hidden_act '{}' is not supported",
                    self.hidden_act
                ),
            });
        }
        if self.tie_word_embeddings {
            return Err(Error::Config {
                message: "DeepSeek-V2 backbone loads a separate lm_head; tie_word_embeddings=true is not supported".to_string(),
            });
        }
        if self.q_lora_rank.is_some()
            || self.kv_lora_rank.is_some()
            || self.qk_nope_head_dim != 0
            || self.qk_rope_head_dim != 0
            || self.v_head_dim != 0
        {
            return Err(Error::Config {
                message: "DeepSeek-V2 backbone is plain MHA: MLA shape fields (q_lora_rank, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim) must be null/zero".to_string(),
            });
        }
        if self.use_mla {
            return Err(Error::Config {
                message: "DeepSeek-V2 backbone requires use_mla=false (plain MHA decoder)"
                    .to_string(),
            });
        }
        if self.topk_method != "greedy"
            || self.scoring_func != "softmax"
            || self.norm_topk_prob
            || self.routed_scaling_factor != 1.0
            || self.n_group != 1
            || self.topk_group != 1
        {
            return Err(Error::Config {
                message: "DeepSeek-V2 backbone supports the greedy softmax MoE router without normalization only"
                    .to_string(),
            });
        }
        if self.num_experts_per_tok == 0
            || self.n_routed_experts == 0
            || self.n_shared_experts == 0
            || self.num_experts_per_tok > self.n_routed_experts
        {
            return Err(Error::Config {
                message: "DeepSeek-V2 MoE expert counts must be non-zero with top-k <= experts"
                    .to_string(),
            });
        }
        if self.first_k_dense_replace == 0 || self.moe_layer_freq == 0 {
            return Err(Error::Config {
                message: "DeepSeek-V2 first_k_dense_replace and moe_layer_freq must be non-zero"
                    .to_string(),
            });
        }
        for (name, count) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("vocab_size", self.vocab_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("max_position_embeddings", self.max_position_embeddings),
            ("moe_intermediate_size", self.moe_intermediate_size),
        ] {
            if count == 0 {
                return Err(Error::Config {
                    message: format!("DeepSeek-V2 {name} must be non-zero"),
                });
            }
        }
        if self.num_key_value_heads != self.num_attention_heads {
            return Err(Error::Config {
                message: format!(
                    "DeepSeek-V2 decoder is multi-head attention; num_key_value_heads ({}) must equal num_attention_heads ({})",
                    self.num_key_value_heads, self.num_attention_heads
                ),
            });
        }
        self.head_dim()?;
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::Config {
                message: format!(
                    "DeepSeek-V2 rope_theta must be finite and positive, got {}",
                    self.rope_theta
                ),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::Config {
                message: format!(
                    "DeepSeek-V2 rms_norm_eps must be finite and positive, got {}",
                    self.rms_norm_eps
                ),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
struct DeepSeekV2Attention {
    qkv: ParallelLinear<3>,
    o_proj: LinearLayer,
    heads: usize,
    head_dim: usize,
    scaling: f64,
    kv_cache: RefCell<TrimmableKvCache>,
}

impl DeepSeekV2Attention {
    fn load(
        cfg: &DeepSeekV2TextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let head_dim = cfg.head_dim()?;
        let qkv = ParallelLinear::load_quantized(
            cfg.hidden_size,
            [
                ("q_proj", cfg.num_attention_heads * head_dim),
                ("k_proj", cfg.num_key_value_heads * head_dim),
                ("v_proj", cfg.num_key_value_heads * head_dim),
            ],
            quant,
            vb.clone(),
        )?;
        let o_proj = LinearLayer::load_no_bias(
            cfg.num_attention_heads * head_dim,
            cfg.hidden_size,
            quant,
            vb.pp("o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load o_proj", e))?;
        Ok(Self {
            qkv,
            o_proj,
            heads: cfg.num_attention_heads,
            head_dim,
            scaling: 1.0 / (head_dim as f64).sqrt(),
            kv_cache: RefCell::new(TrimmableKvCache::new(2, cfg.max_position_embeddings)),
        })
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
        let layout = |x: Tensor| {
            x.reshape((batch, seq_len, self.heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let [q, k, v] = self.qkv.forward(hidden_states)?;
        let (q, k, v) = (layout(q)?, layout(k)?, layout(v)?);
        #[cfg(feature = "cuda")]
        if batch == 1 && q.device().is_cuda() && q.dtype() == DType::BF16 {
            let tables = Tensor::cat(&[cos, sin], 0)?.contiguous()?;
            let rotate = |x: &Tensor| -> candle_core::Result<Tensor> {
                let out = x.zeros_like()?;
                out.inplace_op3(x, &tables, &crate::runtime::cuda::dynamic_kv::FusedRopeBf16)?;
                Ok(out)
            };
            return Ok((rotate(&q)?, rotate(&k)?, v));
        }
        let q = rope_native(&q, cos, sin, MODEL_NAME)?;
        let k = rope_native(&k, cos, sin, MODEL_NAME)?;
        Ok((q, k, v))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (batch, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention input", e))?;
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let (k, v) =
            if attention_mask.is_none() && self.kv_cache.borrow().uses_q8(&q, self.head_dim) {
                if let Some(out) = self
                    .kv_cache
                    .borrow_mut()
                    .append_q8(&q, &k, &v, self.scaling)?
                {
                    return self.project_attention_output(&out, batch, seq_len);
                }
                (k, v)
            } else {
                self.kv_cache.borrow_mut().append(&k, &v)?
            };
        #[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
        let (k, v) = self
            .kv_cache
            .borrow_mut()
            .append(&k, &v)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "KV cache", e))?;

        let flash = if batch == 1 {
            flash_attention(&q, &k, &v, self.scaling, seq_len > 1)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "flash attention", e))?
        } else {
            None
        };
        let output = match flash {
            Some(output) => output,
            None => speculative_decode_attention(
                &q,
                &k,
                &v,
                attention_mask,
                self.scaling,
                attention_mask.is_none(),
                1,
            )
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention", e))?,
        };
        self.project_attention_output(&output, batch, seq_len)
    }

    fn project_attention_output(
        &self,
        attn_output: &Tensor,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor, Error> {
        let attn_output = attn_output
            .transpose(1, 2)
            .and_then(|x| x.reshape((batch, seq_len, self.heads * self.head_dim)))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "attention output layout", e))?;
        self.o_proj
            .forward(&attn_output)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "output projection", e))
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        let (dtype, device) = self.qkv.graph_context()?;
        let template = Tensor::zeros((1, self.heads, query_len, self.head_dim), dtype, &device)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "dynamic KV template", e))?;
        self.kv_cache
            .borrow_mut()
            .initialize_storage_with_capacity(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "initialize dynamic KV", e))
    }

    /// Append to fixed-capacity KV storage using the device-side logical length.
    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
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

        let attn = crate::runtime::attention::dynamic_decode_attention(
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

    fn clear_cache(&self) {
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
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "set dynamic KV length", e))
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.kv_cache
            .borrow_mut()
            .trim_to(len)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "trim KV cache", e))
    }
}

#[derive(Debug)]
enum ExpertWeights {
    /// Gate and up share an `(E, 2I, H)` stack. Down uses `(E, H, I)`.
    Dense { gate_up_w: Tensor, down_w: Tensor },
    #[cfg(all(feature = "metal", target_os = "macos"))]
    MetalQuantized {
        gate_up: MetalQuantizedExperts,
        down: MetalQuantizedExperts,
    },
}

impl ExpertWeights {
    fn dense(&self) -> candle_core::Result<(&Tensor, &Tensor)> {
        match self {
            Self::Dense { gate_up_w, down_w } => Ok((gate_up_w, down_w)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::MetalQuantized { .. } => candle_core::bail!("dense expert storage required"),
        }
    }
}

/// Greedy FP32 routing over the stacked experts plus the always-on shared MLP.
#[derive(Debug)]
pub(crate) struct MoeFeedForward {
    gate_f32_t: Tensor,
    experts: ExpertWeights,
    shared_experts: SwiGluMlp,
    top_k: usize,
    n_experts: usize,
    intermediate: usize,
}

impl MoeFeedForward {
    fn load(
        cfg: &DeepSeekV2TextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let gate = vb
            .pp("gate")
            .get((cfg.n_routed_experts, cfg.hidden_size), "weight")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load MoE gate", e))?;
        let experts = Self::load_expert_weights(
            vb.pp("experts"),
            cfg.n_routed_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            quant,
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load MoE expert weights", e))?;
        let shared_experts = SwiGluMlp::load_quantized(
            cfg.hidden_size,
            cfg.moe_intermediate_size * cfg.n_shared_experts,
            quant,
            vb.pp("shared_experts"),
        )?;
        Ok(Self {
            gate_f32_t: gate.to_dtype(DType::F32)?.t()?,
            experts,
            shared_experts,
            top_k: cfg.num_experts_per_tok,
            n_experts: cfg.n_routed_experts,
            intermediate: cfg.moe_intermediate_size,
        })
    }

    fn load_expert_weights(
        vb: VarBuilder,
        experts: usize,
        hidden: usize,
        intermediate: usize,
        _quant: crate::Quantization,
    ) -> candle_core::Result<ExpertWeights> {
        let device = vb.device().clone();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if moe::supports_quantization(&device, vb.dtype(), _quant, hidden, intermediate) {
            let gate_up = MetalQuantizedExperts::from_experts(
                &device,
                (experts, 2 * intermediate, hidden),
                vb.dtype(),
                _quant,
                |index| {
                    let expert = vb.pp(index);
                    Ok([
                        expert.get((intermediate, hidden), "gate_proj.weight")?,
                        expert.get((intermediate, hidden), "up_proj.weight")?,
                    ])
                },
            )?;
            let down = MetalQuantizedExperts::from_experts(
                &device,
                (experts, hidden, intermediate),
                vb.dtype(),
                _quant,
                |index| {
                    Ok([vb
                        .pp(index)
                        .get((hidden, intermediate), "down_proj.weight")?])
                },
            )?;
            return Ok(ExpertWeights::MetalQuantized { gate_up, down });
        }
        // On Metal, cat/stack would queue thousands of blits and keep their
        // source buffers resident alongside power-of-two-sized destinations.
        // Upload just the two finished, exact-sized stacks per layer instead.
        let vb = if device.is_metal() {
            vb.set_device(candle_core::Device::Cpu)
        } else {
            vb
        };
        let mut gate_up = Vec::with_capacity(experts);
        let mut down = Vec::with_capacity(experts);
        for index in 0..experts {
            let expert = vb.pp(index);
            let gate = expert.get((intermediate, hidden), "gate_proj.weight")?;
            let up = expert.get((intermediate, hidden), "up_proj.weight")?;
            gate_up.push(Tensor::cat(&[gate, up], 0)?);
            down.push(expert.get((hidden, intermediate), "down_proj.weight")?);
        }
        let stack_and_transfer = |parts: Vec<Tensor>| {
            let stacked = Tensor::stack(&parts, 0)?;
            drop(parts);
            stacked.to_device(&device)
        };
        Ok(ExpertWeights::Dense {
            gate_up_w: stack_and_transfer(gate_up)?,
            down_w: stack_and_transfer(down)?,
        })
    }

    /// Router scores and the on-device greedy top-k (descending, unnormalized
    /// — `norm_topk_prob` is false and `routed_scaling_factor` is 1).
    fn route(&self, flat: &Tensor) -> Result<(Tensor, Tensor), Error> {
        let input = flat.to_dtype(DType::F32)?;
        let (rows, hidden) = input.dims2()?;
        let logits = if input.device().is_metal() && (2..=8).contains(&rows) {
            input
                .reshape((rows, 1, hidden))?
                .matmul(&self.gate_f32_t.broadcast_left(rows)?)?
                .squeeze(1)?
        } else {
            input.matmul(&self.gate_f32_t)?
        };
        #[cfg(feature = "cuda")]
        if flat.device().is_cuda()
            && matches!(flat.dtype(), DType::BF16 | DType::F16)
            && flat.dim(0)? <= 8
            && self.n_experts <= 256
            && self.top_k <= 16
        {
            return Ok(crate::runtime::cuda::moe::topk_softmax(
                &logits, self.top_k,
            )?);
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::moe::supported(flat.device())
            && self.n_experts <= 256
            && (1..=self.n_experts.min(16)).contains(&self.top_k)
        {
            return Ok(crate::runtime::metal::moe::topk_softmax(
                &logits, self.top_k,
            )?);
        }
        let scores = candle_nn::ops::softmax_last_dim(&logits)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE router softmax", e))?;
        let topk_ids = scores
            .arg_sort_last_dim(false)
            .and_then(|order| order.narrow(candle_core::D::Minus1, 0, self.top_k))
            .and_then(|ids| ids.contiguous())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE router top-k", e))?;
        let topk_weights = scores
            .gather(&topk_ids, candle_core::D::Minus1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE router gather", e))?;
        Ok((topk_ids, topk_weights))
    }

    /// Fused `moe_gemm` path for CUDA half-precision tensors (the kernel only
    /// accepts f16/bf16).
    #[cfg(feature = "cuda")]
    fn forward_fused(
        &self,
        flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Tensor, Error> {
        use candle_nn::moe::moe_gemm;

        let (gate_up_w, down_w) = self.experts.dense()?;

        let (tokens, hidden) = flat.dims2()?;
        let (expert_ids, sorted_token_ids) = topk_ids
            .flatten_all()
            .and_then(|flat| flat.sort_last_dim(true))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE token sort", e))?;
        // In Candle 0.11 the "prefill" variant calls a synchronizing Thrust
        // inclusive_scan. The other WMMA variant accepts the same shapes and
        // builds offsets in a single device block for up to 1024 experts.
        let gate_up = moe_gemm(
            flat,
            gate_up_w,
            &None,
            &sorted_token_ids,
            &expert_ids,
            self.top_k,
            false,
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "fused MoE gate_up gemm", e))?;
        let gate = gate_up.narrow(1, 0, self.intermediate)?;
        let up = gate_up.narrow(1, self.intermediate, self.intermediate)?;
        let down_inputs = silu_mul(&gate, &up)?;
        let routed = moe_gemm(
            &down_inputs,
            down_w,
            &Some(topk_weights.clone()),
            &sorted_token_ids,
            &expert_ids,
            self.top_k,
            false,
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "fused MoE down gemm", e))?
        .reshape((tokens, (), hidden))
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "fused MoE down reshape", e))?
        .to_dtype(DType::F32)
        .and_then(|y| y.sum(candle_core::D::Minus2))
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "fused MoE combine", e))?;
        Ok(routed)
    }

    /// Indexed fallback: one small router-id readback groups
    /// (token, slot) pairs by expert, each expert runs one dense batch, and
    /// the f32 combine uses `index_add` in expert order. The reference sums
    /// unsorted router slots, so floating-point accumulation can differ.
    fn forward_indexed(
        &self,
        flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Tensor, Error> {
        let (gate_up_stack, down_stack) = self.experts.dense()?;
        let (tokens, hidden) = flat
            .dims2()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE input shape", e))?;
        let ids: Vec<u32> = topk_ids
            .flatten_all()
            .and_then(|ids| ids.to_vec1::<u32>())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "read router ids", e))?;
        let weights_flat = topk_weights
            .reshape((tokens * self.top_k,))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "flatten router weights", e))?;
        let device = flat.device();

        let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.n_experts];
        for (slot, &id) in ids.iter().enumerate() {
            by_expert[id as usize].push((slot / self.top_k, slot));
        }

        let mut combined = Tensor::zeros((tokens, hidden), DType::F32, device)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE combine buffer", e))?;
        for (expert, slots) in by_expert.iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            let rows: Vec<u32> = slots.iter().map(|&(token, _)| token as u32).collect();
            let slot_ids: Vec<u32> = slots.iter().map(|&(_, slot)| slot as u32).collect();
            let row_index = Tensor::from_vec(rows, slots.len(), device)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE row index", e))?;
            let slot_index = Tensor::from_vec(slot_ids, slots.len(), device)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE slot index", e))?;
            let routed = flat
                .index_select(&row_index, 0)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE gather rows", e))?;
            let gate_up_w = gate_up_stack
                .i((expert, ..))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE expert weights", e))?;
            let act = self
                .indexed_activation(&routed, &gate_up_w)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE expert gate/up", e))?;
            let down_w = down_stack
                .i((expert, ..))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE expert down weight", e))?;
            let expert_out = act
                .matmul(&down_w.t()?)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE expert down", e))?;
            let weights = weights_flat
                .index_select(&slot_index, 0)
                .and_then(|w| w.reshape((slots.len(), 1)))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE slot weights", e))?;
            let weighted = expert_out
                .to_dtype(DType::F32)?
                .broadcast_mul(&weights)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE weight outputs", e))?;
            combined = combined
                .index_add(&row_index, &weighted, 0)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE combine", e))?;
        }
        Ok(combined)
    }

    fn indexed_activation(
        &self,
        routed: &Tensor,
        gate_up_w: &Tensor,
    ) -> candle_core::Result<Tensor> {
        // Preserve the CUDA indexed fallback for dtypes outside the fused path.
        #[cfg(feature = "cuda")]
        if routed.device().is_cuda() {
            let gate = gate_up_w.narrow(0, 0, self.intermediate)?;
            let up = gate_up_w.narrow(0, self.intermediate, self.intermediate)?;
            return candle_nn::ops::silu(&routed.matmul(&gate.t()?)?)? * routed.matmul(&up.t()?)?;
        }
        let packed = routed.matmul(&gate_up_w.t()?)?;
        silu_mul(
            &packed.narrow(1, 0, self.intermediate)?,
            &packed.narrow(1, self.intermediate, self.intermediate)?,
        )
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn forward_metal(
        &self,
        flat: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        verify: bool,
    ) -> Result<Tensor, Error> {
        let (tokens, hidden) = flat.dims2()?;
        // Grouped GEMM reaches its crossover earlier in F16 on M1 Pro. During
        // target verification each expert must accumulate as in one-token GEMV.
        let (gate_up_w, down_w, direct_limit) = match &self.experts {
            ExpertWeights::Dense { gate_up_w, down_w } => (
                ExpertStack::Dense(gate_up_w),
                ExpertStack::Dense(down_w),
                if flat.dtype() == DType::BF16 { 2 } else { 1 },
            ),
            ExpertWeights::MetalQuantized { gate_up, down } => (
                ExpertStack::Quantized(gate_up),
                ExpertStack::Quantized(down),
                8,
            ),
        };
        if !verify
            && tokens > direct_limit
            && hidden.is_multiple_of(32)
            && self.intermediate.is_multiple_of(32)
            && self.n_experts <= 256
            && self.top_k <= 16
        {
            // Bound the scratch space for packed projections and expert slot lists.
            let chunk = 2048;
            let grouped = |x: &Tensor, ids: &Tensor, weights: &Tensor| {
                moe::grouped(x, gate_up_w, down_w, ids, weights)
            };
            if tokens <= chunk {
                return Ok(grouped(flat, ids, weights)?);
            }
            let mut out = Vec::new();
            for start in (0..tokens).step_by(chunk) {
                let len = chunk.min(tokens - start);
                out.push(grouped(
                    &flat.narrow(0, start, len)?,
                    &ids.narrow(0, start, len)?,
                    &weights.narrow(0, start, len)?,
                )?);
            }
            return Ok(Tensor::cat(&out, 0)?);
        }
        let act = moe::gate_up_silu(flat, gate_up_w, ids)?;
        Ok(moe::down_weighted_sum(&act, down_w, ids, weights)?)
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda(
        &self,
        flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Tensor, Error> {
        let (tokens, hidden) = flat.dims2()?;
        let (gate_up_w, down_w) = self.experts.dense()?;
        let active = |x: &Tensor, ids: &Tensor, weights: &Tensor| {
            let act = crate::runtime::cuda::moe::gate_up_silu(x, gate_up_w, ids)?;
            crate::runtime::cuda::moe::down_weighted_sum(&act, down_w, ids, weights)
        };
        if tokens <= 8 {
            return Ok(active(flat, topk_ids, topk_weights)?);
        }
        // Candle's WMMA kernels load eight aligned half values per transaction.
        let use_gemv = self.n_experts > 1024
            || !hidden.is_multiple_of(8)
            || !self.intermediate.is_multiple_of(8);
        let limit = if use_gemv {
            8
        } else {
            (FUSED_MOE_MAX_PAIRS / self.top_k).max(1)
        };
        let mut chunks = Vec::new();
        for start in (0..tokens).step_by(limit) {
            let len = limit.min(tokens - start);
            let x = flat.narrow(0, start, len)?;
            let ids = topk_ids.narrow(0, start, len)?;
            let weights = topk_weights.narrow(0, start, len)?;
            chunks.push(if use_gemv {
                active(&x, &ids, &weights)?
            } else {
                // moe_gemm uses the storage base pointer, ignoring the view's offset.
                let at_base = |t: Tensor| {
                    if t.layout().start_offset() == 0 {
                        t.contiguous()
                    } else {
                        t.force_contiguous()
                    }
                };
                self.forward_fused(&at_base(x)?, &ids, &at_base(weights)?)?
                    .to_dtype(flat.dtype())?
            });
        }
        Ok(Tensor::cat(&chunks, 0)?)
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor, Error> {
        self.forward_routed(xs, false)
    }

    fn forward_routed(&self, xs: &Tensor, verify: bool) -> Result<Tensor, Error> {
        let (batch, seq, hidden) = xs
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE input shape", e))?;
        let tokens = batch * seq;
        let flat = xs
            .reshape((tokens, hidden))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE flatten", e))?;
        let (topk_ids, topk_weights) = self.route(&flat)?;
        let routed = match (flat.device(), flat.dtype()) {
            #[cfg(feature = "cuda")]
            (candle_core::Device::Cuda(_), DType::BF16 | DType::F16) => {
                self.forward_cuda(&flat, &topk_ids, &topk_weights)?
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            (device, DType::BF16 | DType::F16) if crate::runtime::metal::moe::supported(device) => {
                self.forward_metal(&flat, &topk_ids, &topk_weights, verify)?
            }
            _ => self.forward_indexed(&flat, &topk_ids, &topk_weights)?,
        };

        let shared = if verify && xs.device().is_metal() {
            self.shared_experts.forward(xs)?.reshape((tokens, hidden))?
        } else {
            self.shared_experts.forward(&flat)?
        };
        let combined = routed
            .to_dtype(xs.dtype())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE routed cast", e))?;
        (&combined + &shared)?
            .reshape((batch, seq, hidden))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "MoE output", e))
    }
}

#[derive(Debug)]
struct DecoderLayer {
    attention: DeepSeekV2Attention,
    mlp: FeedForward,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

/// The feed-forward block of one decoder layer: the dense MLP for the first
/// `first_k_dense_replace` layers, the MoE block after them. Shared with
/// checkpoints that keep this MLP but replace the attention.
#[derive(Debug)]
pub(crate) enum FeedForward {
    Dense(SwiGluMlp),
    Moe(MoeFeedForward),
}

impl FeedForward {
    /// Load layer `index`'s `mlp` block; `vb` is the layer prefix.
    pub(crate) fn load(
        cfg: &DeepSeekV2TextConfig,
        index: usize,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let is_moe = cfg.n_routed_experts > 0
            && index >= cfg.first_k_dense_replace
            && index.is_multiple_of(cfg.moe_layer_freq);
        Ok(if is_moe {
            Self::Moe(MoeFeedForward::load(cfg, vb.pp("mlp"), quant)?)
        } else {
            Self::Dense(SwiGluMlp::load_quantized(
                cfg.hidden_size,
                cfg.intermediate_size,
                quant,
                vb.pp("mlp"),
            )?)
        })
    }

    pub(crate) fn forward(&self, normalized: &Tensor) -> Result<Tensor, Error> {
        match self {
            Self::Dense(mlp) => Ok(mlp.forward(normalized)?),
            Self::Moe(moe) => moe.forward(normalized),
        }
    }
}

impl DecoderLayer {
    fn load(
        cfg: &DeepSeekV2TextConfig,
        index: usize,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        Ok(Self {
            attention: DeepSeekV2Attention::load(cfg, vb.pp("self_attn"), quant)?,
            mlp: FeedForward::load(cfg, index, vb.clone(), quant)?,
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

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let normalized = self.input_layernorm.forward(hidden_states)?;
        let mixed = self
            .attention
            .forward(&normalized, cos, sin, attention_mask)?;
        let verify = hidden_states.device().is_metal()
            && matches!(hidden_states.dims(), [1, 2..=8, _])
            && self.attention.kv_cache.borrow().current_seq_len() > hidden_states.dim(1)?;
        self.finish(hidden_states, &mixed, verify)
    }

    fn finish(&self, residual: &Tensor, mixed: &Tensor, verify: bool) -> Result<Tensor, Error> {
        let (sum, normalized) = residual_rms_norm(residual, mixed, &self.post_attention_layernorm)?;
        let output = match &self.mlp {
            FeedForward::Moe(moe) if verify => moe.forward_routed(&normalized, true)?,
            mlp => mlp.forward(&normalized)?,
        };
        Ok((sum + output)?)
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
        let normalized = self.input_layernorm.forward(hidden_states)?;
        let mixed =
            self.attention
                .forward_dynamic(&normalized, cos, sin, query_lengths, kv_lengths)?;
        self.finish(hidden_states, &mixed, false)
    }

    fn clear_cache(&self) {
        self.attention.clear_cache();
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        self.attention.prepare_dynamic_cache(query_len, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.attention.kv_cache_len()
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.attention.set_kv_cache_len(len)
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.attention.trim_kv_cache(len)
    }

    /// Snapshot the live KV contents (`((k, v, len),)` triples per layer
    /// dimension), so a mid-generation graph capture can restore them after
    /// its warmup runs disturb the shared storage.
    #[cfg(feature = "cuda")]
    fn save_kv_cache(&self) -> Result<(Tensor, Tensor, usize), Error> {
        let cache = self.attention.kv_cache.borrow();
        let len = cache.current_seq_len();
        let Some((storage_k, storage_v)) = cache.storage() else {
            let device = storage_k_device(&cache);
            return Ok((Tensor::new(0f32, &device)?, Tensor::new(0f32, &device)?, 0));
        };
        let k = storage_k
            .narrow(2, 0, len)
            .and_then(|k| k.contiguous())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "snapshot KV keys", e))?;
        let v = storage_v
            .narrow(2, 0, len)
            .and_then(|v| v.contiguous())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "snapshot KV values", e))?;
        drop(cache);
        Ok((k, v, len))
    }

    #[cfg(feature = "cuda")]
    fn restore_kv_cache(&self, (k, v, len): &(Tensor, Tensor, usize)) -> Result<(), Error> {
        if *len == 0 {
            self.attention.clear_cache();
            return Ok(());
        }
        {
            let cache = self.attention.kv_cache.borrow_mut();
            let (storage_k, storage_v) = cache.storage().ok_or_else(|| Error::Config {
                message: format!("{MODEL_NAME} KV storage missing during restore"),
            })?;
            storage_k
                .slice_set(k, 2, 0)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "restore KV keys", e))?;
            storage_v
                .slice_set(v, 2, 0)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "restore KV values", e))?;
        }
        self.attention.set_kv_cache_len(*len)
    }
}

/// Device of a cache's storage for empty snapshots.
#[cfg(feature = "cuda")]
fn storage_k_device(cache: &TrimmableKvCache) -> Device {
    cache
        .storage()
        .map(|(k, _)| k.device().clone())
        .unwrap_or(Device::Cpu)
}

pub(crate) struct DeepSeekV2TextModel {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    decode_graph: GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
    #[cfg(feature = "cuda")]
    verification_graph: GraphSlot<VerificationGraph>,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    rotary: RotaryEmbedding,
    // Must stay the last field: it drops last and drains CUDA errors the
    // other fields' frees may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

impl DeepSeekV2TextModel {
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

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_graphs_enabled(&self) -> bool {
        self.cuda_graphs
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
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    pub(crate) fn load(
        cfg: &DeepSeekV2TextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load token embeddings", e))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for index in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(
                cfg,
                index,
                vb.pp(format!("layers.{index}")),
                quant,
            )?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load final norm", e))?;
        let rotary = RotaryEmbedding::new_dynamic(cfg.head_dim()?, cfg.rope_theta, vb.device())?;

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
            verification_graph: GraphSlot::default(),
            embed_tokens,
            layers,
            norm,
            rotary,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    pub(crate) fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "token embedding", e))
    }

    pub(crate) fn token_embedding_weight(&self) -> Tensor {
        self.embed_tokens.embeddings().clone()
    }

    /// The final RMSNorm weight, shared zero-copy with speculative draft
    /// heads (`mtp_share_norm`).
    pub(crate) fn final_norm_weight(&self) -> Tensor {
        self.norm.weight().clone()
    }

    /// `(B, seq, hidden)` final hidden states (post final norm) at the plain
    /// sequential positions given by `position_ids` (`(1, B, seq)`).
    pub(crate) fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self
            .rotary
            .forward_multi_axis(position_ids, inputs_embeds.dtype())?;
        // (1, batch, seq, head_dim) -> (batch, 1, seq, head_dim): broadcast
        // over heads in the attention projections.
        let cos = cos.squeeze(0)?.unsqueeze(1)?;
        let sin = sin.squeeze(0)?.unsqueeze(1)?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, &cos, &sin, attention_mask)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "final norm", e))
    }

    /// Logits of the single last position, for step-wise greedy decoding.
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

    /// Per-position logits over a whole query block, for greedy verification.
    fn project_all_logits(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "verification LM head", e))
    }

    /// One eager or graph-replayed decode step at `position_ids`; batch rows
    /// beyond the first require `attention_mask` (graphs are batch-1 only).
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
            if let Some((logits, _)) =
                self.replay_cuda_graph(inputs_embeds, position_ids, kv_len)?
            {
                return Ok(logits);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, attention_mask)?;
        self.project_logits(&hidden, lm_head)
    }

    /// Decode step that also returns the fed token's post-final-norm hidden
    /// state — the state a speculative draft head needs to re-sync after a
    /// pause. Graph replay exports both when available.
    pub(crate) fn forward_decode_logits_and_hidden(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        lm_head: &LinearLayer,
    ) -> Result<(Tensor, Tensor), Error> {
        #[cfg(feature = "cuda")]
        {
            let kv_len = self.kv_cache_len().saturating_add(1);
            if let Some(output) = self.replay_cuda_graph(inputs_embeds, position_ids, kv_len)? {
                return Ok(output);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, None)?;
        let logits = self.project_logits(&hidden, lm_head)?;
        let token_hidden = hidden
            .i((0, 0, ..))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "decode hidden", e))?;
        Ok((logits, token_hidden))
    }

    /// Verify a fixed block of speculative tokens in one causal target pass.
    ///
    /// Returns the target's post-final-norm hidden states (which the FastMTP
    /// draft consumes on its next sync pass) and the block's per-position
    /// logits; the caller applies greedy decoding logit processors host-side
    /// before argmaxing, so speculation cannot change the official recipe.
    pub(crate) fn forward_verification_tokens(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        lm_head: &LinearLayer,
    ) -> Result<(Tensor, Tensor), Error> {
        #[cfg(feature = "cuda")]
        let query_len = inputs_embeds
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "verification query length", e))?;
        #[cfg(feature = "cuda")]
        {
            let kv_len = self.kv_cache_len().saturating_add(query_len);
            if let Some(output) =
                self.replay_verification_cuda_graph(inputs_embeds, position_ids, kv_len)?
            {
                return Ok(output);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, None)?;
        let logits = self.project_all_logits(&hidden, lm_head)?;
        Ok((hidden, logits))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self
            .rotary
            .forward_multi_axis(position_ids, inputs_embeds.dtype())?;
        let cos = cos.squeeze(0)?.unsqueeze(1)?;
        let sin = sin.squeeze(0)?.unsqueeze(1)?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states =
                layer.forward_dynamic(&hidden_states, &cos, &sin, query_lengths, kv_lengths)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "final norm", e))
    }

    /// Capture the batch-1 single-token decode graph when eligible.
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
            let Some(cache_len) = decode_capacity(prompt_len, max_new_tokens) else {
                self.invalidate_cuda_graph();
                return Ok(());
            };
            let required = prompt_len
                .saturating_add(max_new_tokens)
                .min(DECODE_CACHE_LEN);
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

    /// Capture the fixed-width MTP verification block; returns the shared
    /// cache bucket the draft model should capture against.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_verification_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
        query_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<Option<usize>, Error> {
        if query_len == 0
            || !self.cuda_graphs
            || !crate::runtime::decoder_graph::supports_graph_rows(self.quantization, query_len)
            || !lm_head.supports_cuda_graph(query_len)
        {
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        if !self.embed_tokens.embeddings().device().is_cuda()
            || !matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            self.invalidate_cuda_graph();
            return Ok(None);
        }

        // Verification can temporarily place a complete query block in KV
        // beyond the user-visible output limit, so reserve one extra block.
        let Some(cache_len) = decode_capacity(prompt_len, max_new_tokens.saturating_add(query_len))
        else {
            self.invalidate_cuda_graph();
            return Ok(None);
        };
        let required = prompt_len
            .saturating_add(max_new_tokens)
            .saturating_add(query_len)
            .min(DECODE_CACHE_LEN);
        let retained_cache_len = self
            .verification_graph
            .borrow()
            .as_ref()
            .filter(|graph| graph.query_len == query_len && graph.graph.cache_len >= required)
            .map(|graph| graph.graph.cache_len);
        if let Some(retained_cache_len) = retained_cache_len {
            // The draft graph shares this capacity contract. Returning the
            // newly computed (possibly smaller) bucket would force it to
            // recapture even though the retained target graph is reusable.
            return Ok(Some(retained_cache_len));
        }

        self.invalidate_cuda_graph();
        self.capture_verification_cuda_graph(cache_len, query_len, lm_head)?;
        Ok(self.verification_graph.is_some().then_some(cache_len))
    }

    /// Capture the decode graph against an existing fixed-capacity bucket
    /// (e.g. one a verification graph already holds, so the shared storage is
    /// reused instead of reallocated). No-op when a decode graph exists.
    #[cfg(feature = "cuda")]
    pub(crate) fn capture_ar_cuda_graph_with_capacity(
        &self,
        cache_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<(), Error> {
        if !self.cuda_graphs {
            return Ok(());
        }
        self.capture_cuda_graph(cache_len, lm_head)
    }

    /// The captured decode step: a bare `fn` so the captured region can only
    /// read model-owned weights and the registered inputs. Exports the logits
    /// and the fed token's hidden state (the MTP cooldown keeps the hidden
    /// for the next draft rebuild).
    #[cfg(feature = "cuda")]
    fn decode_graph_body(this: &Self, inputs: &CudaGraphInputs) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic(
            &inputs.hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
        )?;
        let token_hidden = hidden
            .i((0, 0, ..))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "graph hidden slice", e))?;
        let logits = this.project_logits(&hidden, &inputs.lm_head)?;
        Ok(vec![logits, token_hidden])
    }

    #[cfg(feature = "cuda")]
    fn capture_graph(
        &self,
        query_len: usize,
        cache_len: usize,
        lm_head: &LinearLayer,
        body: fn(&Self, &CudaGraphInputs) -> Result<Vec<Tensor>, Error>,
    ) -> Result<Option<DecoderCudaGraph<CudaGraphInputs>>, Error> {
        let embeddings = self.embed_tokens.embeddings();
        let device = embeddings.device();
        if !device.is_cuda() {
            return Ok(None);
        }
        for layer in &self.layers {
            layer.prepare_dynamic_cache(query_len, cache_len)?;
        }
        let hidden_size = embeddings
            .dim(1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "graph hidden size", e))?;
        let inputs = CudaGraphInputs::new(
            MODEL_NAME,
            hidden_size,
            query_len,
            1,
            DType::U32,
            embeddings.dtype(),
            query_len,
            None,
            lm_head.clone(),
            device,
        )?;
        let graph = try_capture_decoder_graph(device, MODEL_NAME, self, inputs, body, cache_len);
        self.clear_kv_cache();
        Ok(graph)
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_graph(&self, cache_len: usize, lm_head: &LinearLayer) -> Result<(), Error> {
        if self.decode_graph.is_some() {
            return Ok(());
        }
        if let Some(graph) = self.capture_graph(1, cache_len, lm_head, Self::decode_graph_body)? {
            self.decode_graph.replace(graph);
        }
        Ok(())
    }

    /// The captured verification block: hidden states plus per-position
    /// logits, as a bare `fn` over the registered inputs.
    #[cfg(feature = "cuda")]
    fn verification_graph_body(
        this: &Self,
        inputs: &CudaGraphInputs,
    ) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic(
            &inputs.hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
        )?;
        let logits = this.project_all_logits(&hidden, &inputs.lm_head)?;
        Ok(vec![hidden, logits])
    }

    #[cfg(feature = "cuda")]
    fn capture_verification_cuda_graph(
        &self,
        cache_len: usize,
        query_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<(), Error> {
        if let Some(graph) =
            self.capture_graph(query_len, cache_len, lm_head, Self::verification_graph_body)?
        {
            self.verification_graph
                .replace(VerificationGraph { graph, query_len });
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn replay_captured_pair(
        &self,
        captured: &DecoderCudaGraph<CudaGraphInputs>,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<(Tensor, Tensor)>, Error> {
        if !captured.replay(MODEL_NAME, inputs_embeds, position_ids, kv_len)? {
            return Ok(None);
        }
        for layer in &self.layers {
            layer.set_kv_cache_len(kv_len)?;
        }
        // Return owned copies: the next replay overwrites the captured output
        // buffers, and callers keep hidden states across later replays.
        Ok(Some((
            captured.outputs[0]
                .copy()
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "copy graph output 0", e))?,
            captured.outputs[1]
                .copy()
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "copy graph output 1", e))?,
        )))
    }

    #[cfg(feature = "cuda")]
    fn replay_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<(Tensor, Tensor)>, Error> {
        let captured_ref = self.decode_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if kv_len > captured.cache_len {
            drop(captured_ref);
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        self.replay_captured_pair(captured, inputs_embeds, position_ids, kv_len)
    }

    #[cfg(feature = "cuda")]
    fn replay_verification_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<(Tensor, Tensor)>, Error> {
        let captured_ref = self.verification_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if kv_len > captured.graph.cache_len {
            drop(captured_ref);
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        self.replay_captured_pair(&captured.graph, inputs_embeds, position_ids, kv_len)
    }

    #[cfg(feature = "cuda")]
    fn invalidate_cuda_graph(&self) {
        self.decode_graph.clear();
        self.verification_graph.clear();
    }

    pub(crate) fn invalidate_ar_cuda_graph(&self) {
        #[cfg(feature = "cuda")]
        self.invalidate_cuda_graph();
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn live_q8_len(&self) -> Option<usize> {
        let len = self.kv_cache_len();
        (len > 0
            && self
                .layers
                .iter()
                .all(|l| l.attention.kv_cache.borrow().storage().is_none()))
        .then_some(len)
    }

    /// Whether the decode and verification graphs are currently captured —
    /// lets the GPU self-check assert the mid-generation captures really ran
    /// (they are bf16/f16-gated).
    #[cfg(all(feature = "cuda", test))]
    pub(crate) fn graphs_captured(&self) -> (bool, bool) {
        (
            self.decode_graph.is_some(),
            self.verification_graph.is_some(),
        )
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        let len = self.layers.first().map_or(0, |layer| layer.kv_cache_len());
        debug_assert!(self.layers.iter().all(|layer| layer.kv_cache_len() == len));
        len
    }

    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        for layer in &self.layers {
            layer.trim_kv_cache(len)?;
        }
        Ok(())
    }

    /// Snapshot every layer's live KV contents. Mid-generation graph captures
    /// reuse the fixed storage but their warmup runs overwrite the first
    /// positions and reset the logical length; this saves what must be
    /// restored afterwards.
    #[cfg(feature = "cuda")]
    pub(crate) fn save_kv_cache(&self) -> Result<Vec<(Tensor, Tensor, usize)>, Error> {
        let mut saved = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            saved.push(layer.save_kv_cache()?);
        }
        Ok(saved)
    }

    /// Restore a [`Self::save_kv_cache`] snapshot into the live storage.
    #[cfg(feature = "cuda")]
    pub(crate) fn restore_kv_cache(&self, saved: &[(Tensor, Tensor, usize)]) -> Result<(), Error> {
        for (layer, snapshot) in self.layers.iter().zip(saved) {
            layer.restore_kv_cache(snapshot)?;
        }
        Ok(())
    }

    pub(crate) fn clear_kv_cache(&self) {
        for layer in &self.layers {
            layer.clear_cache();
        }
    }
}

/// Reusable dense decoder block for speculative draft layers.
///
/// The FastMTP draft reuses the target's attention/MLP structure with a dense
/// feed-forward (`n_routed_experts` forced to zero); weights load from the
/// `mtp_block` subtree of a draft head.
#[derive(Debug)]
pub(crate) struct DeepSeekV2MtpBlock(DecoderLayer);

impl DeepSeekV2MtpBlock {
    pub(crate) fn configure_kv_quantization(&mut self, mode: crate::KvCacheQuantization) {
        self.0
            .attention
            .kv_cache
            .get_mut()
            .configure_quantization(mode);
    }

    pub(crate) fn load(
        cfg: &DeepSeekV2TextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let mut dense_cfg = cfg.clone();
        dense_cfg.n_routed_experts = 0;
        Ok(Self(DecoderLayer::load(&dense_cfg, 0, vb, quant)?))
    }

    pub(crate) fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, Error> {
        self.0.forward(hidden_states, cos, sin, None)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        self.0
            .forward_dynamic(hidden_states, cos, sin, query_lengths, kv_lengths)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_dynamic_cache(
        &self,
        query_len: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        self.0.prepare_dynamic_cache(query_len, cache_len)
    }

    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.0.trim_kv_cache(len)
    }

    pub(crate) fn clear_kv_cache(&self) {
        self.0.clear_cache();
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.0.set_kv_cache_len(len)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn kv_cache_len(&self) -> usize {
        self.0.kv_cache_len()
    }
}

#[cfg(test)]
mod indexed_tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn cpu_indexed_experts_match_separate_gate_and_up_projections() -> Result<(), Error> {
        let dev = &Device::Cpu;
        let (e, h, i, k) = (3, 8, 5, 2);
        let values = |shape: &[usize], seed| {
            let data = (0..shape.iter().product())
                .map(|n| (((n * 7 + seed) % 29) as f32 - 14.) / 32.)
                .collect();
            Tensor::from_vec(data, shape, dev)
        };
        let moe = MoeFeedForward {
            gate_f32_t: values(&[h, e], 1usize)?,
            experts: ExpertWeights::Dense {
                gate_up_w: values(&[e, 2 * i, h], 3)?,
                down_w: values(&[e, h, i], 11)?,
            },
            shared_experts: SwiGluMlp::load(h, i, VarBuilder::zeros(DType::F32, dev))?,
            top_k: k,
            n_experts: e,
            intermediate: i,
        };
        let x = values(&[4, h], 5)?;
        let (ids, weights) = moe.route(&x)?;
        let routed = moe.forward_indexed(&x, &ids, &weights)?.to_vec2::<f32>()?;
        let ids = ids.to_vec2::<u32>()?;
        let weights = weights.to_vec2::<f32>()?;
        let (gate_up_w, down_w) = moe.experts.dense()?;
        for (t, row) in routed.iter().enumerate() {
            let x = x.narrow(0, t, 1)?;
            let mut sum = vec![0.; h];
            for (&id, &weight) in ids[t].iter().zip(&weights[t]) {
                let gu = gate_up_w.get(id as usize)?;
                let gate = x.matmul(&gu.narrow(0, 0, i)?.t()?)?.silu()?;
                let up = x.matmul(&gu.narrow(0, i, i)?.t()?)?;
                let y = (gate * up)?
                    .matmul(&down_w.get(id as usize)?.t()?)?
                    .get(0)?
                    .to_vec1::<f32>()?;
                for (v, y) in sum.iter_mut().zip(y) {
                    *v += weight * y;
                }
            }
            assert!(row.iter().zip(sum).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod metal_tests {
    use super::*;
    use candle_core::{Device, Storage};
    use std::collections::HashMap;

    #[test]
    fn metal_routed_and_shared_moe_match_indexed() -> Result<(), Error> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let (h, i, e, k) = (64, 32, 7, 3);
        for dtype in [DType::F16, DType::BF16] {
            let values = |shape: &[usize], seed: u32, scale: f32| -> candle_core::Result<Tensor> {
                let mut state = seed;
                let values = (0..shape.iter().product())
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 8) as f32 / 8388608. - 1.) * scale
                    })
                    .collect();
                Tensor::from_vec(values, shape, &dev)?.to_dtype(dtype)
            };
            let mut shared = HashMap::new();
            for (seed, name, shape) in [
                (1, "gate_proj", [i, h]),
                (2, "up_proj", [i, h]),
                (3, "down_proj", [h, i]),
            ] {
                shared.insert(format!("{name}.weight"), values(&shape, seed, 0.2)?);
            }
            let moe = MoeFeedForward {
                gate_f32_t: values(&[h, e], 9, 0.5)?.to_dtype(DType::F32)?,
                experts: ExpertWeights::Dense {
                    gate_up_w: values(&[e, 2 * i, h], 17, 0.2)?,
                    down_w: values(&[e, h, i], 71, 0.2)?,
                },
                shared_experts: SwiGluMlp::load(
                    h,
                    i,
                    VarBuilder::from_tensors(shared, dtype, &dev),
                )?,
                top_k: k,
                n_experts: e,
                intermediate: i,
            };
            for t in [1, 2, 37, 2051] {
                let x = values(&[t + 1, h], 23, 0.8)?.narrow(0, 1, t)?;
                let (ids, weights) = moe.route(&x)?;
                let reference = moe.forward_indexed(&x, &ids, &weights)?.to_dtype(dtype)?;
                let close = |actual: Tensor, expected: &Tensor| -> candle_core::Result<()> {
                    assert_eq!(actual.shape(), expected.shape());
                    assert_eq!(actual.dtype(), expected.dtype());
                    let tol = if dtype == DType::BF16 { 0.008 } else { 0.001 };
                    let delta = (actual.to_dtype(DType::F32)? - expected.to_dtype(DType::F32)?)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert!(delta <= tol, "{dtype:?}, {t} tokens: max error {delta}");
                    Ok(())
                };
                for verify in [false, true] {
                    close(moe.forward_metal(&x, &ids, &weights, verify)?, &reference)?;
                }
                let combined = (&reference + moe.shared_experts.forward(&x)?)?;
                close(moe.forward(&x.unsqueeze(0)?)?.squeeze(0)?, &combined)?;
                if t == 37 {
                    // All rows use the same experts, leaving empty lists and an
                    // uneven final tile for the active experts.
                    let ids = Tensor::from_vec([6u32, 2, 3].repeat(t), (t, k), &dev)?;
                    let (gate_up_w, down_w) = moe.experts.dense()?;
                    close(
                        crate::runtime::metal::moe::grouped(&x, gate_up_w, down_w, &ids, &weights)?,
                        &moe.forward_indexed(&x, &ids, &weights)?.to_dtype(dtype)?,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn metal_expert_stacks_match_cpu_without_allocation_padding() -> candle_core::Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        // Three experts make both stacks a non-power-of-two number of pages.
        let (experts, hidden, intermediate) = (3, 128, 64);
        let mut weights = HashMap::new();
        for expert in 0..experts {
            for (part, (name, shape)) in [
                ("gate_proj", (intermediate, hidden)),
                ("up_proj", (intermediate, hidden)),
                ("down_proj", (hidden, intermediate)),
            ]
            .into_iter()
            .enumerate()
            {
                let data = (0..hidden * intermediate)
                    .map(|i| ((i + expert * 19 + part * 41) % 127) as f32)
                    .collect::<Vec<_>>();
                weights.insert(
                    format!("{expert}.{name}.weight"),
                    Tensor::from_vec(data, shape, &Device::Cpu)?,
                );
            }
        }
        let vb = VarBuilder::from_tensors(weights, DType::BF16, &Device::Cpu);
        let cpu = MoeFeedForward::load_expert_weights(
            vb.clone(),
            experts,
            hidden,
            intermediate,
            crate::Quantization::None,
        )?;
        let gpu = MoeFeedForward::load_expert_weights(
            vb.set_device(metal.clone()),
            experts,
            hidden,
            intermediate,
            crate::Quantization::None,
        )?;
        let (gpu, cpu) = (gpu.dense()?, cpu.dense()?);
        for (actual, expected) in [(gpu.0, cpu.0), (gpu.1, cpu.1)] {
            assert!(actual.device().same_device(&metal));
            assert_eq!(actual.dims(), expected.dims());
            assert_eq!(
                actual.flatten_all()?.to_vec1::<half::bf16>()?,
                expected.flatten_all()?.to_vec1::<half::bf16>()?,
            );
            let (storage, _) = actual.storage_and_layout();
            let Storage::Metal(storage) = &*storage else {
                unreachable!()
            };
            assert_eq!(
                storage.buffer().length(),
                actual.elem_count() * actual.dtype().size_in_bytes(),
            );
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn prefill_second_chunk_uses_its_own_tokens_and_weights() -> candle_core::Result<()> {
        let Ok(dev) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let (experts, k, h, i) = (4, 3, 16, 24);
        let boundary = FUSED_MOE_MAX_PAIRS / k;
        let tokens = boundary + 19;
        let values = |shape: &[usize], seed: usize| {
            let data = (0..shape.iter().product())
                .map(|n| (((n * 37 + seed) % 101) as f32 - 50.) / 128.)
                .collect::<Vec<_>>();
            Tensor::from_vec(data, shape, &dev)?.to_dtype(DType::BF16)
        };
        let moe = MoeFeedForward {
            gate_f32_t: Tensor::zeros((h, experts), DType::F32, &dev)?,
            experts: ExpertWeights::Dense {
                gate_up_w: values(&[experts, 2 * i, h], 3)?,
                down_w: values(&[experts, h, i], 9)?,
            },
            shared_experts: SwiGluMlp::load(h, i, VarBuilder::zeros(DType::BF16, &dev)).unwrap(),
            top_k: k,
            n_experts: experts,
            intermediate: i,
        };
        let x = values(&[tokens, h], 11)?;
        let ids = Tensor::from_vec(
            (0..tokens * k).map(|p| (p % experts) as u32).collect(),
            (tokens, k),
            &dev,
        )?;
        let weights = values(&[tokens, k], 1)?.to_dtype(DType::F32)?;
        let all = moe.forward_cuda(&x, &ids, &weights).unwrap();
        let tail = |t: &Tensor| t.narrow(0, boundary, 19)?.force_contiguous();
        let expected = moe
            .forward_cuda(&tail(&x)?, &tail(&ids)?, &tail(&weights)?)
            .unwrap();
        assert_eq!(
            tail(&all)?.to_vec2::<half::bf16>()?,
            expected.to_vec2::<half::bf16>()?
        );
        Ok(())
    }
}
