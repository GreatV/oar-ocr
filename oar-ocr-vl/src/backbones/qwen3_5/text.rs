//! Qwen3.5 text decoder shared by the OvisOCR2 and Xiaomi-OCR-0 towers.
//!
//! Qwen3.5 alternates three Gated DeltaNet layers with one full-attention
//! layer. Its decoder RMSNorm checkpoints are zero-centred (`1 + weight`),
//! while Gated DeltaNet's internal gated RMSNorm is conventionally centred at
//! one. Its multimodal RoPE frequencies are interleaved T/H/W.
//!
//! The checkpoint-facing [`Qwen35TextConfig`] and the decode-graph lifecycle
//! live here so both models stay byte-identical in behavior; each model
//! contributes its own display name and CUDA graph setting.

use super::gated_delta::gated_delta_rule;
use crate::attention::{flash_attention, scaled_dot_product_attention_gqa};
use crate::backbones::qwen3_vl::text::InterleavedMropeEmbedding;
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::attention::{
    dynamic_decode_attention, dynamic_decode_mask, dynamic_mask_positions,
};
use crate::runtime::cache::TrimmableKvCache;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::DynamicKvAppend;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, CudaGraphKvLengths, DecoderCudaGraph, DecoderGraphInputs,
    capture_decoder_graph, cuda_graph_error, drain_cuda_context_errors, drop_and_drain,
    next_decode_bucket, prompt_decode_bucket,
};
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::{ParallelLinear, silu_mul};
use crate::runtime::tensor::rope_partial;
use candle_core::{D, DType, Tensor};
#[cfg(feature = "cuda")]
use candle_core::{Device, IndexOp};
use candle_nn::{
    Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm,
};
use serde::Deserialize;
use std::cell::RefCell;

fn default_partial_rotary_factor() -> f64 {
    0.25
}

fn default_rope_theta() -> f64 {
    10_000_000.0
}

/// Nested `rope_parameters` block of a Qwen3.5 text config.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen35RopeParameters {
    pub rope_type: String,
    pub mrope_section: Vec<usize>,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
}

/// Text-decoder configuration shared by Qwen3.5 checkpoints.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen35TextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: candle_nn::Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: Qwen35RopeParameters,
    pub layer_types: Vec<String>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub eos_token_id: u32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f32,
    #[serde(default)]
    pub attn_output_gate: bool,
    #[serde(default)]
    pub initializer_range: f64,
    #[serde(default)]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub use_cache: bool,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub mamba_ssm_dtype: Option<String>,
}

impl Qwen35TextConfig {
    /// Architecture-level validation. `model` names the calling checkpoint in
    /// every message, so both models report their own name from shared code.
    pub fn validate_for(&self, model: &str) -> Result<(), Error> {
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
                message: format!("{model} text dimensions must be non-zero"),
            });
        }
        if self.model_type != "qwen3_5_text" {
            return Err(Error::Config {
                message: format!(
                    "{model} expected text model_type 'qwen3_5_text', got '{}'",
                    self.model_type
                ),
            });
        }
        if self.hidden_act != candle_nn::Activation::Silu {
            return Err(Error::Config {
                message: format!(
                    "{model} text decoder supports hidden_act 'silu', got {:?}",
                    self.hidden_act
                ),
            });
        }
        if self.attention_bias {
            return Err(Error::Config {
                message: format!("{model} attention_bias=true is not supported"),
            });
        }
        if !self.attn_output_gate {
            return Err(Error::Config {
                message: format!("{model} requires attn_output_gate=true"),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::Config {
                message: format!(
                    "{model} rms_norm_eps must be finite and positive, got {}",
                    self.rms_norm_eps
                ),
            });
        }
        if self.eos_token_id as usize >= self.vocab_size {
            return Err(Error::Config {
                message: format!(
                    "{model} eos_token_id {} is outside vocab_size {}",
                    self.eos_token_id, self.vocab_size
                ),
            });
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{model} num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(Error::Config {
                message: format!(
                    "{model} layer_types length ({}) must equal num_hidden_layers ({})",
                    self.layer_types.len(),
                    self.num_hidden_layers
                ),
            });
        }
        if self
            .layer_types
            .iter()
            .any(|kind| kind != "linear_attention" && kind != "full_attention")
        {
            return Err(Error::Config {
                message: format!("{model} layer_types contains an unsupported layer type"),
            });
        }
        if self.linear_conv_kernel_dim == 0
            || self.linear_key_head_dim == 0
            || self.linear_value_head_dim == 0
            || self.linear_num_key_heads == 0
            || self.linear_num_value_heads == 0
        {
            return Err(Error::Config {
                message: format!("{model} linear-attention dimensions must be non-zero"),
            });
        }
        if self.linear_key_head_dim != self.linear_value_head_dim {
            return Err(Error::Config {
                message: format!(
                    "{model} requires equal linear key/value head dims, got {}/{}",
                    self.linear_key_head_dim, self.linear_value_head_dim
                ),
            });
        }
        if !self
            .linear_num_value_heads
            .is_multiple_of(self.linear_num_key_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{model} linear_num_value_heads ({}) must be divisible by linear_num_key_heads ({})",
                    self.linear_num_value_heads, self.linear_num_key_heads
                ),
            });
        }
        if self.rope_parameters.rope_type != "default" {
            return Err(Error::Config {
                message: format!(
                    "{model} unsupported rope_type '{}'",
                    self.rope_parameters.rope_type
                ),
            });
        }
        if !self.rope_parameters.mrope_interleaved {
            return Err(Error::Config {
                message: format!("{model} requires interleaved MRoPE"),
            });
        }
        if self.rope_parameters.mrope_section.len() != 3
            || self.rope_parameters.mrope_section.contains(&0)
        {
            return Err(Error::Config {
                message: format!("{model} mrope_section must contain three non-zero entries"),
            });
        }
        if !self.rope_parameters.rope_theta.is_finite() || self.rope_parameters.rope_theta <= 0.0 {
            return Err(Error::Config {
                message: format!(
                    "{model} rope_theta must be finite and positive, got {}",
                    self.rope_parameters.rope_theta
                ),
            });
        }
        let partial = self.rope_parameters.partial_rotary_factor;
        if !partial.is_finite() || !(0.0..=1.0).contains(&partial) || partial == 0.0 {
            return Err(Error::Config {
                message: format!("{model} partial_rotary_factor must be in (0, 1], got {partial}"),
            });
        }
        let rotary_dim = (self.head_dim as f64 * partial) as usize;
        let section_sum = self
            .rope_parameters
            .mrope_section
            .iter()
            .try_fold(0usize, |sum, &value| sum.checked_add(value))
            .ok_or_else(|| Error::Config {
                message: format!("{model} mrope_section sum overflow"),
            })?;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || section_sum != rotary_dim / 2 {
            return Err(Error::Config {
                message: format!(
                    "{model} mrope_section {:?} must sum to rotary_dim/2 ({})",
                    self.rope_parameters.mrope_section,
                    rotary_dim / 2
                ),
            });
        }
        Ok(())
    }

    /// Validation with the generic backbone name in messages.
    pub fn validate(&self) -> Result<(), Error> {
        self.validate_for("Qwen3.5")
    }
}

#[derive(Debug, Clone)]
struct AdditiveRmsNorm {
    scale: Tensor,
    eps: f64,
    model_name: &'static str,
}

impl AdditiveRmsNorm {
    fn load(dim: usize, eps: f64, model_name: &'static str, vb: VarBuilder) -> Result<Self, Error> {
        let scale = vb
            .get(dim, "weight")
            .and_then(|weight| weight.to_dtype(DType::F32))
            .and_then(|weight| weight + 1.0)
            .map_err(|e| candle_to_ocr_inference(model_name, "load additive RMSNorm", e))?;
        Ok(Self {
            scale,
            eps,
            model_name,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor, Error> {
        #[cfg(feature = "cuda")]
        if xs.device().is_cuda() {
            // The pretrained offset can be much smaller than one BF16 ulp.
            return Ok(xs.contiguous()?.apply_op2_no_bwd(
                &self.scale,
                &crate::runtime::cuda::dynamic_kv::AdditiveRms {
                    eps: self.eps as f32,
                },
            )?);
        }
        let dtype = xs.dtype();
        let xs = xs
            .to_dtype(DType::F32)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "RMSNorm input cast", e))?;
        let variance = xs
            .sqr()
            .and_then(|xs| xs.mean_keepdim(D::Minus1))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "RMSNorm variance", e))?;
        let normalized = xs
            .broadcast_div(
                &(variance + self.eps)
                    .and_then(|variance| variance.sqrt())
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "RMSNorm rsqrt", e))?,
            )
            .map_err(|e| candle_to_ocr_inference(self.model_name, "RMSNorm normalize", e))?;
        normalized
            .broadcast_mul(&self.scale)
            .and_then(|xs| xs.to_dtype(dtype))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "RMSNorm output", e))
    }
}

#[derive(Debug, Clone)]
struct Qwen35Mlp {
    gate_up_proj: ParallelLinear<2>,
    down_proj: Linear,
    model_name: &'static str,
}

impl Qwen35Mlp {
    fn load(
        cfg: &Qwen35TextConfig,
        model_name: &'static str,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let gate_up_proj = ParallelLinear::load(
            cfg.hidden_size,
            [
                ("gate_proj", cfg.intermediate_size),
                ("up_proj", cfg.intermediate_size),
            ],
            vb.clone(),
        )
        .map_err(|e| candle_to_ocr_inference(model_name, "load gate/up projection", e))?;
        let down_proj = linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))
            .map_err(|e| candle_to_ocr_inference(model_name, "load MLP down_proj", e))?;
        Ok(Self {
            gate_up_proj,
            down_proj,
            model_name,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor, Error> {
        let [gate, up] = self.gate_up_proj.forward(xs)?;
        self.down_proj
            .forward(&silu_mul(&gate, &up)?)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "MLP down", e))
    }
}

#[derive(Debug)]
struct GatedDeltaNet {
    in_proj: ParallelLinear<4>,
    decode_conv_weight: Tensor,
    dt_bias: Tensor,
    neg_a: Tensor,
    #[cfg(feature = "cuda")]
    gate_params: Tensor,
    norm: RmsNorm,
    out_proj: Linear,
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    conv_kernel_size: usize,
    conv_state: RefCell<Option<Tensor>>,
    recurrent_state: RefCell<Option<Tensor>>,
    model_name: &'static str,
}

/// Causal depthwise convolution over `context`, which holds the
/// `kernel_size - 1` preceding inputs followed by the `seq_len` new ones,
/// as `kernel_size` shifted multiply-adds accumulated in F32 like
/// [`cached_depthwise_conv_step`]. Candle runs a grouped `Conv1d` as one
/// convolution per channel, thousands of launches per layer, so prefill
/// avoids it too.
fn depthwise_causal_conv(
    context: &Tensor,
    weight: &Tensor,
    kernel_size: usize,
    seq_len: usize,
) -> candle_core::Result<Tensor> {
    let dtype = context.dtype();
    let context = context.to_dtype(DType::F32)?;
    let mut output = context
        .narrow(2, 0, seq_len)?
        .broadcast_mul(&weight.narrow(2, 0, 1)?)?;
    for tap in 1..kernel_size {
        output = (output
            + context
                .narrow(2, tap, seq_len)?
                .broadcast_mul(&weight.narrow(2, tap, 1)?)?)?;
    }
    output.to_dtype(dtype)
}

fn cached_depthwise_conv_step(
    state: &Tensor,
    mixed: &Tensor,
    weight: &Tensor,
    kernel_size: usize,
) -> candle_core::Result<(Tensor, Tensor)> {
    let tail = state.narrow(2, 1, kernel_size - 1)?;
    let new_state = Tensor::cat(&[&tail, mixed], 2)?;
    let output = match mixed.dtype() {
        DType::BF16 | DType::F16 => new_state
            .to_dtype(DType::F32)?
            .broadcast_mul(weight)?
            .sum_keepdim(2)?
            .to_dtype(mixed.dtype())?,
        _ => new_state.broadcast_mul(weight)?.sum_keepdim(2)?,
    };
    Ok((output, new_state))
}

/// Store the next Gated DeltaNet state, writing in place when the slot
/// already holds a buffer of the same shape. Decode steps therefore keep one
/// fixed allocation per state, which the CUDA-graph capture can safely hold
/// a pointer to, and an eager fallback after a replay reads the values the
/// graph last wrote — one buffer, no synchronization between the two paths.
///
/// The slot must hold a contiguous tensor from the very first write:
/// `slice_set` requires both sides contiguous, and producers such as
/// `Tensor::narrow` hand in non-contiguous views. Replacing the buffer on a
/// later non-contiguous write is not an option — a captured graph keeps a
/// pointer to this exact allocation — so contiguity is enforced here, at
/// the funnel through which every state write passes.
fn store_state(
    slot: &RefCell<Option<Tensor>>,
    new_state: Tensor,
    model_name: &'static str,
    context: &'static str,
) -> Result<(), Error> {
    // A no-op clone when `new_state` is already contiguous.
    let new_state = new_state
        .contiguous()
        .map_err(|e| candle_to_ocr_inference(model_name, context, e))?;
    let mut borrow = slot.borrow_mut();
    if let Some(existing) = borrow.as_ref()
        && existing.shape() == new_state.shape()
    {
        // Guaranteed contiguous: the slot is only ever filled above.
        debug_assert!(existing.is_contiguous());
        existing
            .slice_set(&new_state, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, context, e))?;
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if let Some(old) = borrow.take() {
        drop_and_drain(old, new_state.device());
    }
    *borrow = Some(new_state);
    Ok(())
}

impl GatedDeltaNet {
    fn load(
        cfg: &Qwen35TextConfig,
        model_name: &'static str,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        if !cfg
            .linear_num_value_heads
            .is_multiple_of(cfg.linear_num_key_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{model_name}: linear_num_value_heads ({}) must be divisible by linear_num_key_heads ({})",
                    cfg.linear_num_value_heads, cfg.linear_num_key_heads
                ),
            });
        }
        if cfg.linear_key_head_dim != cfg.linear_value_head_dim {
            return Err(Error::Config {
                message: format!(
                    "{model_name} currently requires equal Gated DeltaNet key/value head dims, got {}/{}",
                    cfg.linear_key_head_dim, cfg.linear_value_head_dim
                ),
            });
        }

        let in_proj = ParallelLinear::load(
            cfg.hidden_size,
            [
                ("in_proj_qkv", conv_dim),
                ("in_proj_z", value_dim),
                ("in_proj_b", cfg.linear_num_value_heads),
                ("in_proj_a", cfg.linear_num_value_heads),
            ],
            vb.clone(),
        )
        .map_err(|e| candle_to_ocr_inference(model_name, "load GDN projections", e))?;
        let conv_weight = vb
            .get((conv_dim, 1, cfg.linear_conv_kernel_dim), "conv1d.weight")
            .map_err(|e| candle_to_ocr_inference(model_name, "load GDN conv1d", e))?;
        let decode_conv_weight = conv_weight
            .to_dtype(DType::F32)
            .and_then(|weight| weight.squeeze(1))
            .and_then(|weight| weight.unsqueeze(0))
            .map_err(|e| candle_to_ocr_inference(model_name, "load GDN decode conv weight", e))?;
        let dt_bias = vb
            .get(cfg.linear_num_value_heads, "dt_bias")
            .and_then(|x| x.to_dtype(DType::F32))
            .map_err(|e| candle_to_ocr_inference(model_name, "load GDN dt_bias", e))?;
        let neg_a = vb
            .get(cfg.linear_num_value_heads, "A_log")
            .and_then(|x| x.to_dtype(DType::F32))
            .and_then(|x| x.exp())
            .and_then(|x| x.neg())
            .map_err(|e| candle_to_ocr_inference(model_name, "load GDN A_log", e))?;
        // Qwen3_5RMSNormGated initializes this weight to one and applies a
        // plain RMSNorm before the SiLU gate. It intentionally differs from
        // the zero-centred AdditiveRmsNorm used by the decoder layers.
        let norm = rms_norm(cfg.linear_value_head_dim, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference(model_name, "load GDN norm", e))?;
        let out_proj = linear_no_bias(value_dim, cfg.hidden_size, vb.pp("out_proj"))
            .map_err(|e| candle_to_ocr_inference(model_name, "load GDN out_proj", e))?;

        Ok(Self {
            in_proj,
            decode_conv_weight,
            #[cfg(feature = "cuda")]
            gate_params: Tensor::stack(&[&dt_bias, &neg_a], 0)?,
            dt_bias,
            neg_a,
            norm,
            out_proj,
            num_key_heads: cfg.linear_num_key_heads,
            num_value_heads: cfg.linear_num_value_heads,
            key_head_dim: cfg.linear_key_head_dim,
            value_head_dim: cfg.linear_value_head_dim,
            conv_kernel_size: cfg.linear_conv_kernel_dim,
            conv_state: RefCell::new(None),
            recurrent_state: RefCell::new(None),
            model_name,
        })
    }

    fn causal_conv(&self, mixed: &Tensor) -> Result<Tensor, Error> {
        let (batch, channels, seq_len) = mixed
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN convolution input", e))?;
        let previous = self.conv_state.borrow().clone();
        let (output, new_state) = match previous.as_ref() {
            None => {
                let output = Tensor::zeros(
                    (batch, channels, self.conv_kernel_size - 1),
                    mixed.dtype(),
                    mixed.device(),
                )
                .and_then(|padding| Tensor::cat(&[&padding, mixed], 2))
                .and_then(|context| {
                    depthwise_causal_conv(
                        &context,
                        &self.decode_conv_weight,
                        self.conv_kernel_size,
                        seq_len,
                    )
                })
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "GDN causal convolution", e)
                })?;
                let new_state = if seq_len >= self.conv_kernel_size {
                    mixed.narrow(2, seq_len - self.conv_kernel_size, self.conv_kernel_size)
                } else {
                    let padding = Tensor::zeros(
                        (batch, channels, self.conv_kernel_size - seq_len),
                        mixed.dtype(),
                        mixed.device(),
                    )
                    .map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "pad GDN conv state", e)
                    })?;
                    Tensor::cat(&[&padding, mixed], 2)
                }
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "GDN update conv state", e)
                })?;
                (output, new_state)
            }
            Some(state) if seq_len == 1 => {
                // A grouped Conv1d launch with one group per channel is very
                // expensive for autoregressive decoding. For a single token,
                // the same depthwise convolution is just a weighted sum of the
                // shifted cache and the new projection.
                cached_depthwise_conv_step(
                    state,
                    mixed,
                    &self.decode_conv_weight,
                    self.conv_kernel_size,
                )
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "GDN decode convolution", e)
                })?
            }
            Some(state) => {
                let joined = Tensor::cat(&[state, mixed], 2).map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "join GDN convolution context", e)
                })?;
                let output = joined
                    .narrow(2, 1, self.conv_kernel_size - 1 + seq_len)
                    .and_then(|context| {
                        depthwise_causal_conv(
                            &context,
                            &self.decode_conv_weight,
                            self.conv_kernel_size,
                            seq_len,
                        )
                    })
                    .map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "GDN causal convolution", e)
                    })?;
                let context_len = joined.dim(2).map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "GDN convolution cache length", e)
                })?;
                let new_state = joined
                    .narrow(
                        2,
                        context_len - self.conv_kernel_size,
                        self.conv_kernel_size,
                    )
                    .map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "GDN update conv state", e)
                    })?;
                (output, new_state)
            }
        };
        store_state(
            &self.conv_state,
            new_state,
            self.model_name,
            "GDN store conv state",
        )?;

        candle_nn::ops::silu(&output)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN convolution SiLU", e))
    }

    /// Update the K history slots from a chunk of packed projection rows.
    /// The extra slot belongs to the single-token convolution kernel.
    #[cfg(any(test, feature = "cuda"))]
    fn prefill_conv(&self, conv: &Tensor, proj: &Tensor) -> candle_core::Result<Tensor> {
        let taps = self.conv_kernel_size;
        let seq = proj.dim(1)?;
        let history = conv.narrow(2, 1, taps - 1)?;
        let x = proj.narrow(2, 0, conv.dim(1)?)?.transpose(1, 2)?;
        let joined = Tensor::cat(&[&history, &x], 2)?;
        let raw = depthwise_causal_conv(&joined, &self.decode_conv_weight, taps, seq)?;
        conv.slice_set(&joined.narrow(2, seq - 1, taps)?.contiguous()?, 2, 0)?;
        candle_nn::ops::silu(&raw)?.transpose(1, 2)?.contiguous()
    }

    #[cfg(feature = "cuda")]
    fn forward_tiled(&self, hidden: &Tensor) -> candle_core::Result<Tensor> {
        use super::gated_delta::cuda::{NormGate, conv_step, tiled_delta};
        let (batch, seq, _) = hidden.dims3()?;
        let channels = (2 * self.num_key_heads + self.num_value_heads) * 128;
        let taps = self.conv_kernel_size;
        let proj = self.in_proj.forward_packed(hidden)?;
        let state = |slot: &RefCell<Option<Tensor>>,
                     shape: &[usize],
                     dtype|
         -> candle_core::Result<Tensor> {
            let mut slot = slot.borrow_mut();
            if let Some(state) = slot.as_ref().filter(|s| s.dims() == shape) {
                return Ok(state.clone());
            }
            let state = Tensor::zeros(shape, dtype, hidden.device())?;
            if let Some(old) = slot.replace(state.clone()) {
                drop_and_drain(old, hidden.device());
            }
            Ok(state)
        };
        let conv = state(
            &self.conv_state,
            &[batch, channels, taps + 1],
            hidden.dtype(),
        )?;
        let recurrent = state(
            &self.recurrent_state,
            &[batch, self.num_value_heads, 129, 128],
            DType::F32,
        )?;
        let mixed = if seq == 1 {
            conv_step(&conv, &proj, &self.decode_conv_weight)?
        } else {
            self.prefill_conv(&conv, &proj)?
        };
        let core = tiled_delta(
            &recurrent,
            &mixed,
            &proj,
            &self.gate_params,
            self.num_key_heads,
        )?;
        let out = core.apply_op3_no_bwd(
            &proj,
            self.norm.weight(),
            &NormGate {
                eps: self.norm.eps() as f32,
            },
        )?;
        self.out_proj.forward(&out)
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor, Error> {
        #[cfg(feature = "cuda")]
        if hidden_states.device().is_cuda()
            && self.key_head_dim == 128
            && self.conv_kernel_size <= 8
        {
            return self
                .forward_tiled(hidden_states)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "tiled Gated DeltaNet", e));
        }
        self.forward_general(hidden_states)
    }

    fn forward_general(&self, hidden_states: &Tensor) -> Result<Tensor, Error> {
        let (batch, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN input shape", e))?;
        let [mixed, z, b, a] = self.in_proj.forward(hidden_states)?;
        let mixed = mixed
            .transpose(1, 2)
            .and_then(|x| x.contiguous())
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN qkv projection", e))?;
        let mixed = self
            .causal_conv(&mixed)?
            .transpose(1, 2)
            .and_then(|x| x.contiguous())
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN qkv layout", e))?;

        let key_dim = self.num_key_heads * self.key_head_dim;
        let value_dim = self.num_value_heads * self.value_head_dim;
        let query = mixed
            .narrow(D::Minus1, 0, key_dim)
            .and_then(|x| x.reshape((batch, seq_len, self.num_key_heads, self.key_head_dim)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN query", e))?;
        let key = mixed
            .narrow(D::Minus1, key_dim, key_dim)
            .and_then(|x| x.reshape((batch, seq_len, self.num_key_heads, self.key_head_dim)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN key", e))?;
        let value = mixed
            .narrow(D::Minus1, key_dim * 2, value_dim)
            .and_then(|x| x.reshape((batch, seq_len, self.num_value_heads, self.value_head_dim)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN value", e))?;

        let repeat = self.num_value_heads / self.num_key_heads;
        let query = if repeat == 1 {
            query
        } else {
            query
                .unsqueeze(3)
                .and_then(|x| x.repeat((1, 1, 1, repeat, 1)))
                .and_then(|x| x.reshape((batch, seq_len, self.num_value_heads, self.key_head_dim)))
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "GDN repeat query heads", e)
                })?
        };
        let key = if repeat == 1 {
            key
        } else {
            key.unsqueeze(3)
                .and_then(|x| x.repeat((1, 1, 1, repeat, 1)))
                .and_then(|x| x.reshape((batch, seq_len, self.num_value_heads, self.key_head_dim)))
                .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN repeat key heads", e))?
        };
        let packed_qkv = Tensor::cat(&[&query, &key, &value], D::Minus1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN pack qkv", e))?;

        let beta = candle_nn::ops::sigmoid(&b)
            .and_then(|x| x.to_dtype(DType::F32))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN beta", e))?;
        let a = a
            .to_dtype(DType::F32)
            .and_then(|x| x.broadcast_add(&self.dt_bias))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN decay projection", e))?;
        // Stable equivalent of log(1 + exp(a)), matching torch softplus
        // without overflowing for large positive decay logits.
        let softplus = a
            .relu()
            .and_then(|positive| {
                a.abs()
                    .and_then(|magnitude| magnitude.neg())
                    .and_then(|negative| negative.exp())
                    .and_then(|correction| correction + 1.0)
                    .and_then(|correction| correction.log())
                    .and_then(|correction| positive + correction)
            })
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN softplus", e))?;
        let g = softplus
            .broadcast_mul(&self.neg_a)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN decay", e))?;
        let gb = Tensor::stack(&[&g, &beta], D::Minus1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN pack decay/beta", e))?;

        let initial_state = match self.recurrent_state.borrow().as_ref() {
            Some(state) => state.clone(),
            None => Tensor::zeros(
                (
                    batch,
                    self.num_value_heads,
                    self.key_head_dim,
                    self.value_head_dim,
                ),
                DType::F32,
                hidden_states.device(),
            )
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN initial state", e))?,
        };
        let (core, final_state) = gated_delta_rule(&packed_qkv, &gb, &initial_state)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN recurrence", e))?;
        store_state(
            &self.recurrent_state,
            final_state,
            self.model_name,
            "GDN store recurrent state",
        )?;

        let z = z
            .reshape((batch, seq_len, self.num_value_heads, self.value_head_dim))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN z projection", e))?;
        let core = self
            .norm
            .forward(&core)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN output norm", e))?;
        let gate = z
            .to_dtype(DType::F32)
            .and_then(|z| candle_nn::ops::silu(&z))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN output gate", e))?;
        let core = core
            .to_dtype(DType::F32)
            .and_then(|core| core.broadcast_mul(&gate))
            .and_then(|core| core.to_dtype(hidden_states.dtype()))
            .and_then(|core| core.reshape((batch, seq_len, value_dim)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN gated output", e))?;
        self.out_proj
            .forward(&core)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "GDN output projection", e))
    }

    /// Release the state buffers. Under CUDA a captured decode graph has
    /// referenced them (it writes them in place during replay), so they go
    /// through the drain path rather than a plain drop — unconditionally,
    /// since the drain is a no-op when nothing was ever captured.
    #[cfg(feature = "cuda")]
    fn clear_cache(&self) {
        for slot in [&self.conv_state, &self.recurrent_state] {
            if let Some(state) = slot.borrow_mut().take() {
                let device = state.device().clone();
                drop_and_drain(state, &device);
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    fn clear_cache(&self) {
        *self.conv_state.borrow_mut() = None;
        *self.recurrent_state.borrow_mut() = None;
    }
}

#[derive(Debug)]
struct FullAttention {
    qkv_proj: ParallelLinear<3>,
    o_proj: Linear,
    q_norm: AdditiveRmsNorm,
    k_norm: AdditiveRmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    kv_cache: RefCell<TrimmableKvCache>,
    model_name: &'static str,
}

impl FullAttention {
    fn load(
        cfg: &Qwen35TextConfig,
        model_name: &'static str,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "{model_name}: num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_proj = ParallelLinear::load(
            cfg.hidden_size,
            [
                ("q_proj", cfg.num_attention_heads * cfg.head_dim * 2),
                ("k_proj", kv_dim),
                ("v_proj", kv_dim),
            ],
            vb.clone(),
        )
        .map_err(|e| candle_to_ocr_inference(model_name, "load QKV projection", e))?;
        let o_proj = linear_no_bias(
            cfg.num_attention_heads * cfg.head_dim,
            cfg.hidden_size,
            vb.pp("o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference(model_name, "load attention o_proj", e))?;
        let q_norm =
            AdditiveRmsNorm::load(cfg.head_dim, cfg.rms_norm_eps, model_name, vb.pp("q_norm"))?;
        let k_norm =
            AdditiveRmsNorm::load(cfg.head_dim, cfg.rms_norm_eps, model_name, vb.pp("k_norm"))?;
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
            model_name,
        })
    }

    fn apply_rope(&self, tensor: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, Error> {
        let cos = cos
            .unsqueeze(1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention cos layout", e))?;
        let sin = sin
            .unsqueeze(1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention sin layout", e))?;
        rope_partial(tensor, &cos, &sin, self.model_name)
    }

    fn project_qkv_gate(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), Error> {
        let (batch, seq_len, _) = hidden_states.dims3()?;
        let [q, k, v] = self.qkv_proj.forward(hidden_states)?;
        let qg = q
            .reshape((batch, seq_len, self.num_heads, self.head_dim * 2))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention q/g projection", e))?;
        let q = qg
            .narrow(D::Minus1, 0, self.head_dim)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention q slice", e))?;
        let gate = qg
            .narrow(D::Minus1, self.head_dim, self.head_dim)
            .and_then(|x| x.reshape((batch, seq_len, self.num_heads * self.head_dim)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention gate slice", e))?;
        let q = self
            .q_norm
            .forward(&q)?
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention q layout", e))?;
        let k = k
            .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention k projection", e))?;
        let k = self
            .k_norm
            .forward(&k)?
            .transpose(1, 2)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention k layout", e))?;
        let v = v
            .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))
            .and_then(|x| x.transpose(1, 2))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention v projection", e))?;
        let q = self
            .apply_rope(&q, cos, sin)?
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention q contiguous", e))?;
        let k = self
            .apply_rope(&k, cos, sin)?
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention k contiguous", e))?;
        let v = v
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention v contiguous", e))?;
        Ok((q, k, v, gate))
    }

    fn project_output(&self, output: &Tensor, gate: &Tensor) -> Result<Tensor, Error> {
        let (batch, seq_len, _) = gate.dims3()?;
        let output = output
            .transpose(1, 2)
            .and_then(|x| x.reshape((batch, seq_len, self.num_heads * self.head_dim)))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention output layout", e))?;
        let gate = candle_nn::ops::sigmoid(gate)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention output gate", e))?;
        self.o_proj
            .forward(&(&output * &gate).map_err(|e| {
                candle_to_ocr_inference(self.model_name, "attention gated output", e)
            })?)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention output projection", e))
    }

    fn forward(&self, hidden_states: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, Error> {
        let (_, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention input", e))?;
        let (q, k, v, gate) = self.project_qkv_gate(hidden_states, cos, sin)?;
        let (k, v) = self
            .kv_cache
            .borrow_mut()
            .append(&k, &v)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "attention KV cache", e))?;

        let output = match flash_attention(&q, &k, &v, self.scaling, seq_len > 1)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "flash attention", e))?
        {
            Some(output) => output,
            None => scaled_dot_product_attention_gqa(
                &q,
                &k,
                &v,
                None,
                self.scaling,
                true,
                self.num_kv_groups,
            )
            .map_err(|e| candle_to_ocr_inference(self.model_name, "grouped-query attention", e))?,
        };
        self.project_output(&output, &gate)
    }

    fn clear_cache(&self) {
        self.kv_cache.borrow_mut().reset();
    }

    /// Bring the fixed-capacity KV storage to `cache_len`, preserving the
    /// appended history. Runs after the (eager) prefill, before capture.
    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, cache_len: usize) -> Result<(), Error> {
        let template = Tensor::zeros(
            (1, self.num_kv_heads, 1, self.head_dim),
            self.qkv_proj.weight().dtype(),
            self.qkv_proj.weight().device(),
        )
        .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic KV template", e))?;
        let released = self
            .kv_cache
            .borrow_mut()
            .grow_fixed_storage(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "prepare dynamic KV", e))?;
        // The replaced bucket was referenced by the graph disposed before
        // this growth: release it through the drain path, not a plain drop.
        if let Some((k, v)) = released {
            let device = template.device();
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
        Ok(())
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

    /// Shrink the fixed KV bucket back to the organic eager form after a
    /// failed capture, preserving the live history and freeing the spare
    /// capacity next to a context drain.
    #[cfg(feature = "cuda")]
    fn release_dynamic_cache(&self, device: &Device) -> Result<(), Error> {
        match self
            .kv_cache
            .borrow_mut()
            .shrink_fixed_storage_preserving_history()
        {
            Ok(Some((k, v))) => {
                drop_and_drain(k, device);
                drop_and_drain(v, device);
            }
            Ok(None) => {}
            // A failed shrink (OOM) is a hard error: keeping the
            // graph-referenced bucket would let a later organic append
            // plain-drop it, so the page fails instead.
            Err(error) => {
                return Err(candle_to_ocr_inference(
                    self.model_name,
                    "shrink KV bucket",
                    error,
                ));
            }
        }
        Ok(())
    }

    /// Layout of the KV storage, `(batch, capacity)`, while any storage
    /// exists — after a shrink the organic storage reports the live length.
    #[cfg(all(test, feature = "cuda"))]
    fn fixed_storage_layout(&self) -> Option<(usize, usize)> {
        self.kv_cache.borrow().fixed_storage_layout()
    }

    /// Release storage after its graph has been retired.
    #[cfg(feature = "cuda")]
    fn drop_fixed_storage(&self, device: &Device) {
        if let Some((k, v)) = self.kv_cache.borrow_mut().take_fixed_storage() {
            drop_and_drain(k, device);
            drop_and_drain(v, device);
        }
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
        let model_name = self.model_name;
        let (batch, seq_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic attention input", e))?;
        if batch != 1 {
            return Err(Error::Config {
                message: format!(
                    "{model_name} CUDA-graph attention requires batch size 1, got {batch}"
                ),
            });
        }
        let (q, k, v, gate) = self.project_qkv_gate(hidden_states, cos, sin)?;

        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: format!("{model_name} dynamic KV storage is not initialized"),
        })?;
        drop(cache);
        let append = DynamicKvAppend {
            query_len: seq_len,
            cache_len,
        };
        cache_k
            .inplace_op3(&k, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic key cache append", e))?;
        cache_v.inplace_op3(&v, kv_lengths, &append).map_err(|e| {
            candle_to_ocr_inference(self.model_name, "dynamic value cache append", e)
        })?;

        let output = dynamic_decode_attention(
            &q,
            &cache_k,
            &cache_v,
            query_lengths,
            kv_lengths,
            attention_mask,
            self.scaling,
        )
        .map_err(|e| candle_to_ocr_inference(self.model_name, "dynamic attention", e))?;
        self.project_output(&output, &gate)
    }
}

#[derive(Debug)]
enum TokenMixer {
    Linear(GatedDeltaNet),
    Full(FullAttention),
}

#[derive(Debug)]
struct DecoderLayer {
    mixer: TokenMixer,
    mlp: Qwen35Mlp,
    input_layernorm: AdditiveRmsNorm,
    post_attention_layernorm: AdditiveRmsNorm,
    model_name: &'static str,
}

impl DecoderLayer {
    fn load(
        cfg: &Qwen35TextConfig,
        layer_type: &str,
        model_name: &'static str,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let mixer = match layer_type {
            "linear_attention" => {
                TokenMixer::Linear(GatedDeltaNet::load(cfg, model_name, vb.pp("linear_attn"))?)
            }
            "full_attention" => {
                TokenMixer::Full(FullAttention::load(cfg, model_name, vb.pp("self_attn"))?)
            }
            other => {
                return Err(Error::Config {
                    message: format!("{model_name}: unsupported decoder layer type '{other}'"),
                });
            }
        };
        Ok(Self {
            mixer,
            mlp: Qwen35Mlp::load(cfg, model_name, vb.pp("mlp"))?,
            input_layernorm: AdditiveRmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                model_name,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: AdditiveRmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                model_name,
                vb.pp("post_attention_layernorm"),
            )?,
            model_name,
        })
    }

    fn residual_norm(&self, x: &Tensor, delta: &Tensor) -> Result<(Tensor, Tensor), Error> {
        let norm = &self.post_attention_layernorm;
        #[cfg(feature = "cuda")]
        if let Some(pair) =
            crate::runtime::layers::fused_residual_norm(x, delta, &norm.scale, norm.eps)?
        {
            return Ok(pair);
        }
        let residual = (x + delta)?;
        let normalized = norm.forward(&residual)?;
        Ok((residual, normalized))
    }

    fn forward(&self, hidden_states: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let normalized = self.input_layernorm.forward(hidden_states)?;
        let mixed = match &self.mixer {
            TokenMixer::Linear(layer) => layer.forward(&normalized)?,
            TokenMixer::Full(layer) => layer.forward(&normalized, cos, sin)?,
        };
        let (residual, hidden_states) = self.residual_norm(&residual, &mixed)?;
        let hidden_states = self.mlp.forward(&hidden_states)?;
        (&residual + &hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "decoder MLP residual", e))
    }

    fn clear_cache(&self) {
        match &self.mixer {
            TokenMixer::Linear(layer) => layer.clear_cache(),
            TokenMixer::Full(layer) => layer.clear_cache(),
        }
    }

    /// CUDA-graph decode step: linear-attention layers run their regular
    /// forward (their states live in fixed buffers updated in place), only
    /// full-attention layers need the dynamic KV path.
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
        let mixed = match &self.mixer {
            TokenMixer::Linear(layer) => layer.forward(&normalized)?,
            TokenMixer::Full(layer) => layer.forward_dynamic(
                &normalized,
                cos,
                sin,
                query_lengths,
                kv_lengths,
                attention_mask,
            )?,
        };
        let (residual, hidden_states) = self.residual_norm(&residual, &mixed)?;
        let hidden_states = self.mlp.forward(&hidden_states)?;
        (&residual + &hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "decoder MLP residual", e))
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, cache_len: usize) -> Result<(), Error> {
        match &self.mixer {
            TokenMixer::Linear(_) => Ok(()),
            TokenMixer::Full(layer) => layer.prepare_dynamic_cache(cache_len),
        }
    }

    /// Live KV length of a full-attention layer; `None` for linear layers.
    #[cfg(feature = "cuda")]
    fn full_kv_cache_len(&self) -> Option<usize> {
        match &self.mixer {
            TokenMixer::Linear(_) => None,
            TokenMixer::Full(layer) => Some(layer.kv_cache_len()),
        }
    }

    #[cfg(feature = "cuda")]
    fn set_full_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        match &self.mixer {
            TokenMixer::Linear(_) => Ok(()),
            TokenMixer::Full(layer) => layer.set_kv_cache_len(len),
        }
    }

    #[cfg(feature = "cuda")]
    fn release_dynamic_cache(&self, device: &Device) -> Result<(), Error> {
        if let TokenMixer::Full(layer) = &self.mixer {
            layer.release_dynamic_cache(device)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn drop_fixed_storage(&self, device: &Device) {
        if let TokenMixer::Full(layer) = &self.mixer {
            layer.drop_fixed_storage(device);
        }
    }

    #[cfg(all(test, feature = "cuda"))]
    fn fixed_storage_layout(&self) -> Option<(usize, usize)> {
        match &self.mixer {
            TokenMixer::Linear(_) => None,
            TokenMixer::Full(layer) => layer.fixed_storage_layout(),
        }
    }
}

pub(crate) struct Qwen35TextModel {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: AdditiveRmsNorm,
    rotary_emb: InterleavedMropeEmbedding,
    /// Display name used in every error message and log line.
    model_name: &'static str,
    #[cfg(feature = "cuda")]
    decode_graph: RefCell<Option<DecoderCudaGraph<Qwen35DecodeGraphInputs>>>,
    /// Bucket a lazy capture will use at the first decode step, set by
    /// `prepare_decode_graph`. Capture waits until a second token is
    /// actually needed: a generation whose first token stops it never pays
    /// for a graph it would never replay.
    #[cfg(feature = "cuda")]
    pending_capture_bucket: RefCell<Option<usize>>,
    /// Test-only failure injection; production builds compile this out.
    #[cfg(all(test, feature = "cuda"))]
    hooks: TestHooks,
    /// Test-only counter for `TestHooks::fail_body_on_call`.
    #[cfg(all(test, feature = "cuda"))]
    body_calls: std::cell::Cell<usize>,
    /// Declared last so it drops last: the model's `Drop` disposes the
    /// cached graph, and this guard drains whatever the remaining fields'
    /// frees stash on the CUDA context afterwards.
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    drain_guard: CudaGraphDrainGuard,
}

/// Largest KV bucket a captured decode graph covers; sized to the official
/// generation limit so a full-length decode never leaves the graph path.
#[cfg(feature = "cuda")]
const QWEN35_DECODE_CACHE_LEN: usize = 16_384;

/// Inputs the decode graph captures, named and typed. The bundle owns every
/// tensor the captured region reads that no model field holds, so nothing
/// outside it can dangle under a live graph.
#[cfg(feature = "cuda")]
struct Qwen35DecodeGraphInputs {
    hidden: Tensor,
    positions: Tensor,
    query_lengths: Tensor,
    kv_lengths: CudaGraphKvLengths,
    /// Static [0, cache_len) slot positions; a capture-time constant the
    /// attention mask compares against, retained here for the graph's
    /// lifetime.
    kv_positions: Option<Tensor>,
    /// The LM head read inside the captured region.
    lm_head: Linear,
}

#[cfg(feature = "cuda")]
impl DecoderGraphInputs for Qwen35DecodeGraphInputs {
    fn dispose(self, device: &Device) {
        let Self {
            hidden,
            positions,
            query_lengths,
            kv_lengths,
            kv_positions,
            lm_head,
        } = self;
        drop_and_drain(query_lengths, device);
        drop_and_drain(kv_lengths, device);
        drop_and_drain(kv_positions, device);
        drop_and_drain(positions, device);
        drop_and_drain(hidden, device);
        drop_and_drain(lm_head, device);
    }
}

/// Test probe: how many times a captured decode graph has replayed.
#[cfg(all(test, feature = "cuda"))]
static DECODE_GRAPH_REPLAYS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test-only capture failure injection, mirroring the qwen3_vl hooks.
/// Every field defaults to off and production builds compile none of this
/// in.
#[cfg(all(test, feature = "cuda"))]
#[derive(Default)]
pub(crate) struct TestHooks {
    /// Fail the decode-graph capture right after the KV buckets are
    /// allocated, leaving them resident for the recovery to shrink.
    pub fail_capture: bool,
    /// Fail the decode-graph body on its nth invocation (1 = warmup, 2 =
    /// capture, exercising the shared helper's drained teardown).
    pub fail_body_on_call: Option<usize>,
    /// Fail the bucket allocation right after 0-based layer `n`'s
    /// `prepare_dynamic_cache`, leaving a partially allocated bucket set
    /// behind (e.g. an OOM on a later layer).
    pub fail_prepare_after_layer: Option<usize>,
    /// Keep a failed capture's buckets instead of shrinking them (the
    /// control that proves the layout assertions can fail).
    pub skip_release: bool,
    /// Pin the decode bucket ceiling small so tests can reach the ladder
    /// ceiling quickly.
    pub decode_cache_ceiling: Option<usize>,
}

impl Qwen35TextModel {
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
            self.cuda_graphs = enabled;
            if !enabled {
                self.pending_capture_bucket.borrow_mut().take();
                if self.decode_graph.borrow().is_some() && self.kv_cache_len() == 0 {
                    self.clear_cache();
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    /// Load the decoder from `model.language_model` weights.
    ///
    /// `model_name` prefixes errors and log messages.
    pub(crate) fn load(
        cfg: &Qwen35TextConfig,
        model_name: &'static str,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            return Err(Error::Config {
                message: format!(
                    "{model_name}: layer_types has {} entries, expected {}",
                    cfg.layer_types.len(),
                    cfg.num_hidden_layers
                ),
            });
        }
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference(model_name, "load token embeddings", e))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (index, layer_type) in cfg.layer_types.iter().enumerate() {
            layers.push(DecoderLayer::load(
                cfg,
                layer_type,
                model_name,
                vb.pp(format!("layers.{index}")),
            )?);
        }
        let norm =
            AdditiveRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, model_name, vb.pp("norm"))?;
        let rotary_dim = (cfg.head_dim as f64 * cfg.rope_parameters.partial_rotary_factor) as usize;
        let rotary_emb = InterleavedMropeEmbedding::new(
            rotary_dim,
            cfg.rope_parameters.rope_theta,
            &cfg.rope_parameters.mrope_section,
            model_name,
            vb.device(),
        )?;
        Ok(Self {
            model_name,
            embed_tokens,
            layers,
            norm,
            rotary_emb,
            #[cfg(feature = "cuda")]
            cuda_graphs: true,
            #[cfg(feature = "cuda")]
            decode_graph: RefCell::new(None),
            #[cfg(feature = "cuda")]
            pending_capture_bucket: RefCell::new(None),
            #[cfg(all(test, feature = "cuda"))]
            hooks: TestHooks::default(),
            #[cfg(all(test, feature = "cuda"))]
            body_calls: std::cell::Cell::new(0),
            #[cfg(feature = "cuda")]
            drain_guard: CudaGraphDrainGuard::new(vb.device()),
        })
    }

    pub(crate) fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "token embedding", e))
    }

    pub(crate) fn token_embedding_weight(&self) -> Tensor {
        self.embed_tokens.embeddings().clone()
    }

    pub(crate) fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
    ) -> Result<Tensor, Error> {
        // A prefill may outgrow a previous page's captured bucket before
        // prepare_decode_graph gets called. Retire it before append can move it.
        #[cfg(feature = "cuda")]
        {
            let (batch, steps, _) = inputs_embeds.dims3()?;
            if self.decode_graph.borrow().as_ref().is_some_and(|graph| {
                !self.cuda_graphs
                    || batch != 1
                    || self.kv_cache_len().saturating_add(steps) > graph.cache_len
            }) {
                self.invalidate_decode_graph();
                self.release_dynamic_caches()?;
            }
        }
        let (cos, sin) = self
            .rotary_emb
            .forward(position_ids, inputs_embeds.dtype())?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, &cos, &sin)?;
        }
        self.norm.forward(&hidden_states)
    }

    pub(crate) fn clear_cache(&self) {
        #[cfg(feature = "cuda")]
        {
            self.pending_capture_bucket.borrow_mut().take();
            if self.cuda_graphs && self.decode_graph.borrow().is_some() {
                let reset = self
                    .layers
                    .iter()
                    .try_for_each(|layer| -> candle_core::Result<()> {
                        match &layer.mixer {
                            TokenMixer::Full(attn) => attn.clear_cache(),
                            TokenMixer::Linear(gdn) => {
                                for slot in [&gdn.conv_state, &gdn.recurrent_state] {
                                    if let Some(state) = slot.borrow().as_ref() {
                                        state.zero_set()?;
                                    }
                                }
                            }
                        }
                        Ok(())
                    });
                match reset {
                    Ok(()) => return,
                    Err(error) => {
                        tracing::warn!("discarding decoder graph after state reset failed: {error}")
                    }
                }
            }
            self.invalidate_decode_graph();
            let device = self.embed_tokens.embeddings().device();
            for layer in &self.layers {
                layer.drop_fixed_storage(device);
            }
            drain_cuda_context_errors(device);
        }
        for layer in &self.layers {
            layer.clear_cache();
        }
    }

    /// Record the decode bucket after a prefill; the capture itself is lazy
    /// and happens at the first decode step (see `decode_step_graph`), so a
    /// generation stopped by its very first token never captures. Buckets
    /// follow the shared ladder; anything ineligible stays eager.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_decode_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
    ) -> Result<(), Error> {
        // A single-token generation takes no decode step at all (the one
        // token comes from the prefill's own logits), so a captured graph
        // would sit unused: run it eager.
        if max_new_tokens <= 1 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs {
            if self.decode_graph.borrow().is_some() {
                self.invalidate_decode_graph();
                self.release_dynamic_caches()?;
            }
            self.pending_capture_bucket.borrow_mut().take();
            return Ok(());
        }
        let embeddings = self.embed_tokens.embeddings();
        if !embeddings.device().is_cuda() || !matches!(embeddings.dtype(), DType::BF16 | DType::F16)
        {
            return Ok(());
        }
        // A short page starts with a small allocation. A retained graph
        // can cover this page even if it originally captured a larger bucket.
        let Some(cache_len) = prompt_decode_bucket(prompt_len, self.decode_cache_ceiling()) else {
            // The prompt alone does not fit the largest bucket; no graph may
            // stay alive over it.
            if self.decode_graph.borrow().is_some() {
                self.invalidate_decode_graph();
                self.release_dynamic_caches()?;
            }
            self.pending_capture_bucket.borrow_mut().take();
            return Ok(());
        };
        if self
            .decode_graph
            .borrow()
            .as_ref()
            .is_some_and(|graph| graph.cache_len >= cache_len)
        {
            return Ok(());
        }
        self.invalidate_decode_graph();
        *self.pending_capture_bucket.borrow_mut() = Some(cache_len);
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn prepare_decode_graph(
        &self,
        _prompt_len: usize,
        _max_new_tokens: usize,
    ) -> Result<(), Error> {
        Ok(())
    }

    /// Capture once the prefill has run: the full-attention KV history moves
    /// into fixed storage (contents preserved), the linear-attention states
    /// already live in fixed buffers thanks to the in-place decode updates.
    /// The capture helper runs the body three times (warmup, capture, warm
    /// launch), which would advance the recurrent states with scratch input;
    /// the states are snapshotted first and restored afterwards. The KV
    /// warmup appends only into the scratch slot at `prompt_len`, so the
    /// history is never touched.
    /// Everything up to and including the capture is a soft failure
    /// (`Ok(false)`): the caller shrinks the preallocated buckets and
    /// continues eager — a bucket-allocation OOM must not fail the page.
    /// Once the states are snapshotted they are restored before the soft
    /// return, and only a rollback failure is a hard error: continuing
    /// eager on half-restored states would silently corrupt the output.
    #[cfg(feature = "cuda")]
    fn capture_decode_graph(
        &self,
        cache_len: usize,
        prompt_len: usize,
        lm_head: &Linear,
    ) -> Result<bool, Error> {
        let model_name = self.model_name;
        let prepared: Result<(), Error> =
            self.layers
                .iter()
                .enumerate()
                .try_for_each(|(_index, layer)| {
                    layer.prepare_dynamic_cache(cache_len)?;
                    #[cfg(all(test, feature = "cuda"))]
                    if self
                        .hooks
                        .fail_prepare_after_layer
                        .is_some_and(|target| _index + 1 == target)
                    {
                        return Err(Error::Config {
                            message: "injected prepare failure (test)".to_string(),
                        });
                    }
                    Ok(())
                });
        if let Err(error) = prepared {
            tracing::warn!(
                "{model_name} decoder graph bucket preparation failed: {error}; continuing eager"
            );
            return Ok(false);
        }
        #[cfg(all(test, feature = "cuda"))]
        if self.hooks.fail_capture {
            // Injected failure with the buckets already allocated, exercising
            // the caller's recovery path.
            return Ok(false);
        }
        let snapshots = match self.snapshot_linear_states() {
            Ok(snapshots) => snapshots,
            Err(error) => {
                tracing::warn!(
                    "{model_name} decoder graph state snapshot failed: {error}; continuing eager"
                );
                return Ok(false);
            }
        };
        let embeddings = self.embed_tokens.embeddings();
        let device = embeddings.device().clone();
        let inputs: Result<Qwen35DecodeGraphInputs, Error> = (|| {
            let hidden_size = embeddings
                .dim(1)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "graph hidden size", e))?;
            Ok(Qwen35DecodeGraphInputs {
                hidden: Tensor::zeros((1, 1, hidden_size), embeddings.dtype(), &device).map_err(
                    |e| candle_to_ocr_inference(self.model_name, "graph hidden input", e),
                )?,
                positions: Tensor::zeros((1, 1, 1), DType::I64, &device).map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "graph position input", e)
                })?,
                // The append kernel derives the write slot from the
                // cumulative END, hence prompt_len + one decode step.
                query_lengths: Tensor::new(&[0u32, 1], &device)?,
                kv_lengths: CudaGraphKvLengths::new(prompt_len + 1, &device)
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "graph KV lengths", e))?,
                kv_positions: dynamic_mask_positions(
                    self.layers
                        .iter()
                        .find_map(|layer| match &layer.mixer {
                            TokenMixer::Full(attn) => Some(attn.head_dim),
                            _ => None,
                        })
                        .unwrap_or(0),
                    embeddings.dtype(),
                    cache_len,
                    &device,
                )?,
                lm_head: lm_head.clone(),
            })
        })();
        let inputs = match inputs {
            Ok(inputs) => inputs,
            Err(error) => {
                // The snapshot is already taken: roll the states back before
                // the soft return (a failed rollback is the hard error).
                self.restore_linear_states(snapshots)?;
                tracing::warn!(
                    "{model_name} decoder graph input allocation failed: {error}; continuing eager"
                );
                return Ok(false);
            }
        };
        let captured = capture_decoder_graph(
            &device,
            self.model_name,
            self,
            inputs,
            Self::decode_graph_body,
            cache_len,
        );
        let graph = match captured {
            Ok(graph) => graph,
            Err(capture_error) => {
                // The warmup may have advanced the linear-attention states
                // with scratch input: put the prefill's values back into the
                // fixed buffers so the eager fallback reads them intact.
                self.restore_linear_states(snapshots)?;
                tracing::warn!(
                    "{model_name} decoder graph capture failed: {capture_error}; continuing eager"
                );
                return Ok(false);
            }
        };
        if let Err(error) = self.restore_linear_states(snapshots) {
            // A plainly dropped graph returns graph-bound buffers to the
            // allocator and poisons it: dispose before propagating.
            graph.dispose();
            return Err(error);
        }
        tracing::info!("{model_name} decoder graph captured: bucket={cache_len}");
        *self.decode_graph.borrow_mut() = Some(graph);
        Ok(true)
    }

    /// Captured region of the decode graph: one decode step plus the LM
    /// head, reading only the registered bundle and model-owned state.
    #[cfg(feature = "cuda")]
    fn decode_graph_body(
        this: &Self,
        inputs: &Qwen35DecodeGraphInputs,
    ) -> Result<Vec<Tensor>, Error> {
        #[cfg(all(test, feature = "cuda"))]
        {
            let call = this.body_calls.get() + 1;
            this.body_calls.set(call);
            if this.hooks.fail_body_on_call.is_some_and(|n| call == n) {
                return Err(Error::Config {
                    message: "injected capture-body failure (test)".to_string(),
                });
            }
        }
        let (cos, sin) = this
            .rotary_emb
            .scalar_angles(&inputs.positions, inputs.hidden.dtype())?;
        let mask = dynamic_decode_mask(
            inputs.kv_positions.as_ref(),
            inputs.kv_lengths.tensor(),
            inputs.hidden.dtype(),
        )?;
        let mut hidden_states = inputs.hidden.clone();
        for layer in &this.layers {
            hidden_states = layer.forward_dynamic(
                &hidden_states,
                &cos,
                &sin,
                &inputs.query_lengths,
                inputs.kv_lengths.tensor(),
                mask.as_ref(),
            )?;
        }
        let hidden = this.norm.forward(&hidden_states)?;
        // Match the eager LM head's GEMM shape exactly: the eager path
        // selects the last row to (H) and unsqueezes to (1, H) before the
        // projection, so the graph does the same rather than projecting the
        // (1, 1, H) tensor (a different cublas shape can round differently).
        let logits = inputs
            .lm_head
            .forward(
                &hidden
                    .i((0, 0, ..))
                    .and_then(|last| last.unsqueeze(0))
                    .map_err(|e| {
                        candle_to_ocr_inference(this.model_name, "graph LM head input", e)
                    })?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference(this.model_name, "decode LM head", e))?;
        Ok(vec![logits])
    }

    /// Replay the captured graph for one decode step. Returns `None` when no
    /// graph fits this step (not captured, shape mismatch, or past the
    /// ladder ceiling) and the caller should run the eager path. The first
    /// call after `prepare_decode_graph` captures on demand: by then the
    /// generation loop has emitted a non-stop token, so the graph is known
    /// to be needed.
    #[cfg(feature = "cuda")]
    pub(crate) fn decode_step_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        lm_head: &Linear,
    ) -> Result<Option<Tensor>, Error> {
        let model_name = self.model_name;
        if !self.cuda_graphs {
            return Ok(None);
        }
        // A caller can supply a different head even when the bucket fits.
        if self.decode_graph.borrow().as_ref().is_some_and(|graph| {
            graph.inputs.lm_head.weight().id() != lm_head.weight().id()
                || graph.inputs.lm_head.bias().map(Tensor::id) != lm_head.bias().map(Tensor::id)
        }) {
            let old = self.decode_graph.borrow_mut().take().unwrap();
            let capacity = old.cache_len;
            old.dispose();
            let Some(required) =
                prompt_decode_bucket(self.kv_cache_len(), self.decode_cache_ceiling())
            else {
                self.release_dynamic_caches()?;
                return Ok(None);
            };
            *self.pending_capture_bucket.borrow_mut() = Some(capacity.max(required));
        }
        if self.decode_graph.borrow().is_none() {
            let Some(cache_len) = self.pending_capture_bucket.borrow_mut().take() else {
                return Ok(None);
            };
            let prompt_len = self.kv_cache_len();
            // A soft capture failure already logged itself; release the
            // preallocated buckets so the eager fallback and later pages do
            // not carry them. A rollback failure is a hard error and
            // propagates.
            if !self.capture_decode_graph(cache_len, prompt_len, lm_head)? {
                self.recover_failed_capture()?;
                return Ok(None);
            }
        }
        let kv_len = self.kv_cache_len().saturating_add(1);
        let overflow = self
            .decode_graph
            .borrow()
            .as_ref()
            .is_some_and(|graph| kv_len > graph.cache_len);
        if overflow {
            let cache_len = self
                .decode_graph
                .borrow()
                .as_ref()
                .map(|graph| graph.cache_len)
                .expect("overflow implies Some");
            let Some(next) = next_decode_bucket(cache_len, self.decode_cache_ceiling()) else {
                // Ladder ceiling: the rest of this generation decodes eager.
                // The retiring graph referenced the fixed buckets: shrink
                // them back to organic storage now, so the eager append
                // path's later growth never plain-drops graph-referenced
                // memory.
                self.invalidate_decode_graph();
                self.release_dynamic_caches()?;
                return Ok(None);
            };
            // Grow the fixed buckets and re-capture; the appended history is
            // preserved and the warmup appends at the live end.
            self.invalidate_decode_graph();
            for layer in &self.layers {
                if let Err(error) = layer.prepare_dynamic_cache(next) {
                    tracing::warn!(
                        "{model_name} decoder KV growth to bucket {next} failed: {error}; continuing eager"
                    );
                    self.recover_failed_capture()?;
                    return Ok(None);
                }
            }
            if !self.capture_decode_graph(next, kv_len - 1, lm_head)? {
                self.recover_failed_capture()?;
                return Ok(None);
            }
            tracing::info!("{model_name} decoder graph ladder: bucket {cache_len} -> {next}");
        }
        let captured_ref = self.decode_graph.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if inputs_embeds.shape() != captured.inputs.hidden.shape()
            || !InterleavedMropeEmbedding::copy_decode_position(
                &captured.inputs.positions,
                position_ids,
            )?
        {
            return Ok(None);
        }
        captured
            .inputs
            .hidden
            .slice_set(inputs_embeds, 0, 0)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "copy graph hidden", e))?;
        captured
            .inputs
            .kv_lengths
            .update(kv_len)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "update graph KV lengths", e))?;
        captured
            .graph
            .launch()
            .map_err(|e| cuda_graph_error(self.model_name, "launch decoder CUDA graph", e))?;
        for layer in &self.layers {
            layer.set_full_kv_cache_len(kv_len)?;
        }
        #[cfg(test)]
        DECODE_GRAPH_REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Owned copy: a later replay overwrites the captured output buffer,
        // and callers may hold the logits past it.
        Ok(Some(captured.outputs[0].copy().map_err(|e| {
            candle_to_ocr_inference(self.model_name, "copy graph logits", e)
        })?))
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn decode_step_graph(
        &self,
        _inputs_embeds: &Tensor,
        _position_ids: &Tensor,
        _lm_head: &Linear,
    ) -> Result<Option<Tensor>, Error> {
        Ok(None)
    }

    #[cfg(feature = "cuda")]
    fn invalidate_decode_graph(&self) {
        if let Some(graph) = self.decode_graph.borrow_mut().take() {
            graph.dispose();
        }
    }

    /// Shrink every full-attention layer's fixed KV bucket back to the
    /// organic eager form, preserving the live history. Runs after a failed
    /// capture and at the ladder ceiling: the retiring (or never installed)
    /// graph referenced those buckets, and the organic growth that follows
    /// must never plain-drop graph-referenced storage.
    #[cfg(feature = "cuda")]
    fn release_dynamic_caches(&self) -> Result<(), Error> {
        let device = self.embed_tokens.embeddings().device().clone();
        for layer in &self.layers {
            layer.release_dynamic_cache(&device)?;
        }
        drain_cuda_context_errors(&device);
        Ok(())
    }

    /// Tear down what a failed capture left behind — the graph (never
    /// installed, but cheap to drop) and every full-attention layer's
    /// preallocated KV bucket, shrunk back to the organic eager form with
    /// the prompt history preserved. The eager fallback exists for
    /// low-memory situations; buckets a decode will never use would only
    /// starve it and the pages after it.
    #[cfg(feature = "cuda")]
    fn recover_failed_capture(&self) -> Result<(), Error> {
        self.invalidate_decode_graph();
        self.pending_capture_bucket.borrow_mut().take();
        #[cfg(all(test, feature = "cuda"))]
        if self.hooks.skip_release {
            // Test-only control: keep the buckets so the layout assertions
            // can prove they catch a missing release.
            return Ok(());
        }
        self.release_dynamic_caches()
    }

    /// Decode bucket ceiling; tests may pin it small to reach the ladder
    /// ceiling quickly.
    #[cfg(feature = "cuda")]
    fn decode_cache_ceiling(&self) -> usize {
        #[cfg(all(test, feature = "cuda"))]
        if let Some(ceiling) = self.hooks.decode_cache_ceiling {
            return ceiling;
        }
        QWEN35_DECODE_CACHE_LEN
    }

    /// Live KV length of the full-attention layers (all share one length).
    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        let len = self
            .layers
            .iter()
            .find_map(|layer| layer.full_kv_cache_len())
            .unwrap_or(0);
        debug_assert!(
            self.layers
                .iter()
                .filter_map(|layer| layer.full_kv_cache_len())
                .all(|layer_len| layer_len == len)
        );
        len
    }

    /// Value snapshots of every linear-attention layer's conv and recurrent
    /// states, taken before a capture so the warmup's scratch steps can be
    /// rolled back into the same fixed buffers.
    #[cfg(feature = "cuda")]
    fn snapshot_linear_states(&self) -> Result<Vec<(Tensor, Tensor)>, Error> {
        let model_name = self.model_name;
        let mut snapshots = Vec::new();
        for layer in &self.layers {
            let TokenMixer::Linear(layer) = &layer.mixer else {
                continue;
            };
            let conv = layer.conv_state.borrow().as_ref().map(|state| {
                state
                    .copy()
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "snapshot conv state", e))
            });
            let recurrent = layer.recurrent_state.borrow().as_ref().map(|state| {
                state.copy().map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "snapshot recurrent state", e)
                })
            });
            match (conv, recurrent) {
                (Some(conv), Some(recurrent)) => snapshots.push((conv?, recurrent?)),
                // No prefill has run: nothing to preserve, and the capture
                // starts the states from zeros like the eager path would.
                (None, None) => {}
                _ => {
                    return Err(Error::Config {
                        message: format!(
                            "{model_name} partial Gated DeltaNet state at graph capture"
                        ),
                    });
                }
            }
        }
        Ok(snapshots)
    }

    #[cfg(feature = "cuda")]
    fn restore_linear_states(&self, snapshots: Vec<(Tensor, Tensor)>) -> Result<(), Error> {
        let mut snapshots = snapshots.into_iter();
        for layer in &self.layers {
            let TokenMixer::Linear(layer) = &layer.mixer else {
                continue;
            };
            let Some((conv, recurrent)) = snapshots.next() else {
                continue;
            };
            store_state(
                &layer.conv_state,
                conv,
                self.model_name,
                "restore conv state",
            )?;
            store_state(
                &layer.recurrent_state,
                recurrent,
                self.model_name,
                "restore recurrent state",
            )?;
        }
        Ok(())
    }

    /// Whether the decode graph is currently captured — asserted by the
    /// CUDA graph test.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn decode_graph_captured(&self) -> bool {
        self.decode_graph.borrow().is_some()
    }
}

#[cfg(feature = "cuda")]
impl Drop for Qwen35TextModel {
    fn drop(&mut self) {
        // A cached graph must go through dispose: plainly dropping it
        // returns graph-bound buffers to the allocator and poisons it.
        self.invalidate_decode_graph();
        let device = self.embed_tokens.embeddings().device();
        for layer in &self.layers {
            layer.drop_fixed_storage(device);
            layer.clear_cache();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, IndexOp};
    use candle_nn::{Conv1d, Conv1dConfig};

    #[test]
    fn additive_norm_preserves_f32_offset() -> Result<(), Error> {
        let dev = &Device::Cpu;
        let offset = Tensor::new(&[0.003f32, -0.003, 0.125, -0.25], dev)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let weight = offset.to_dtype(dtype)?;
            let vb = VarBuilder::from_tensors(
                [("weight".to_string(), weight.clone())].into(),
                dtype,
                dev,
            );
            let norm = AdditiveRmsNorm::load(4, 1.0e-6, "test", vb)?;
            let x = Tensor::new(&[1.25f32, -3.0, 0.625, 2.0], dev)?.to_dtype(dtype)?;
            let actual = norm.forward(&x)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let x = x.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / 4. + 1.0e-6).sqrt();
            let expected: Vec<f32> = x
                .iter()
                .zip(weight.to_dtype(DType::F32)?.to_vec1::<f32>()?)
                .map(|(v, w)| (v / rms) * (1. + w))
                .collect();
            let expected = Tensor::new(expected.as_slice(), dev)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            for (a, e) in actual.iter().zip(expected) {
                assert!((a - e).abs() <= 2. * f32::EPSILON);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_conv_history_survives_short_continuation_chunks() -> Result<(), Error> {
        let device = &Device::Cpu;
        let cfg = tiny_graph_config();
        let vb = VarBuilder::from_tensors(tiny_graph_tensors(&cfg, device), DType::F32, device)
            .pp("layers.0.linear_attn");
        let gdn = GatedDeltaNet::load(&cfg, "test", vb)?;
        let (_, channels, taps) = gdn.decode_conv_weight.dims3()?;
        let width = channels + cfg.linear_num_value_heads * (cfg.linear_value_head_dim + 2);
        let proj = Tensor::arange(0u32, (2 * 7 * width) as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((2, 7, width))?;
        let state = Tensor::zeros((2, channels, taps + 1), DType::F32, device)?;
        state.narrow(2, taps, 1)?.one_set()?;
        let expected = gdn.prefill_conv(&state.copy()?, &proj)?;
        let a = gdn.prefill_conv(&state, &proj.narrow(1, 0, 5)?)?;
        let b = gdn.prefill_conv(&state, &proj.narrow(1, 5, 2)?)?;
        assert_eq!(
            Tensor::cat(&[a, b], 1)?.flatten_all()?.to_vec1::<f32>()?,
            expected.flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            state.narrow(2, taps, 1)?.sum_all()?.to_scalar::<f32>()?,
            (2 * channels) as f32
        );
        assert_eq!(
            state
                .narrow(2, 0, taps)?
                .transpose(1, 2)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            proj.narrow(1, 7 - taps, taps)?
                .narrow(2, 0, channels)?
                .flatten_all()?
                .to_vec1::<f32>()?
        );
        Ok(())
    }

    /// Exercise the specialized kernel against the original general recurrence
    /// on the same weights. Include a continuation prefill and grouped K heads.
    #[cfg(feature = "cuda")]
    #[test]
    fn tiled_gdn_matches_general_across_state_updates() -> Result<(), Error> {
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut cfg = tiny_graph_config();
        cfg.linear_num_key_heads = 1;
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let vb = VarBuilder::from_tensors(tiny_graph_tensors(&cfg, &device), dtype, &device)
                .pp("layers.0.linear_attn");
            let tiled = GatedDeltaNet::load(&cfg, "test", vb.clone())?;
            let general = GatedDeltaNet::load(&cfg, "test", vb)?;
            for seq in [3usize, 1, 1, 4, 1] {
                let x = Tensor::arange(0u32, (2 * seq * cfg.hidden_size) as u32, &device)?
                    .to_dtype(DType::F32)?
                    .affine(0.001, -0.1)?
                    .to_dtype(dtype)?
                    .reshape((2, seq, cfg.hidden_size))?;
                let output = tiled.forward(&x)?;
                let expected = general.forward_general(&x)?;
                let tol = if dtype == DType::F32 { 1e-6 } else { 0.0 };
                let out_delta = max_abs_delta(&output, &expected);
                assert!(
                    out_delta <= tol,
                    "GDN output {seq}/{dtype:?}: delta {out_delta} > {tol}"
                );
                let state = tiled
                    .recurrent_state
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .narrow(2, 0, 128)?;
                let state_delta =
                    max_abs_delta(&state, general.recurrent_state.borrow().as_ref().unwrap());
                assert!(
                    state_delta <= tol,
                    "GDN state {seq}/{dtype:?}: delta {state_delta} > {tol}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn decode_state_updates_write_in_place() {
        let device = Device::Cpu;
        let slot = RefCell::new(Some(Tensor::zeros((1, 2, 4), DType::F32, &device).unwrap()));
        let id_before = slot.borrow().as_ref().unwrap().id();
        store_state(
            &slot,
            Tensor::ones((1, 2, 4), DType::F32, &device).unwrap(),
            "Qwen3.5-test",
            "test store",
        )
        .unwrap();
        {
            let borrow = slot.borrow();
            let state = borrow.as_ref().unwrap();
            // Same buffer, new values: a captured graph keeps pointing at it.
            assert_eq!(state.id(), id_before);
            assert_eq!(
                state.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                vec![1.0; 8]
            );
        }
        // A shape change (a fresh prefill) replaces the buffer instead.
        store_state(
            &slot,
            Tensor::zeros((2, 2, 4), DType::F32, &device).unwrap(),
            "Qwen3.5-test",
            "test store",
        )
        .unwrap();
        assert_eq!(slot.borrow().as_ref().unwrap().dims(), &[2, 2, 4]);
    }

    /// Regression test for the production eager path: prefill stores the GDN
    /// conv state as a non-contiguous `narrow` view, and every following
    /// decode step must still be able to store the next state in place.
    /// Exercises a tiny three-layer model (linear/full/linear attention)
    /// through the same `forward` the generation loop drives, on CPU — no
    /// CUDA graph involved. Runs in well under 50ms.
    #[test]
    fn prefill_then_decode_steps_store_states() -> Result<(), Error> {
        let device = Device::Cpu;
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let model = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;

        // Prefill four tokens through the production forward.
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            &device,
        )
        .unwrap();
        let embeds = model.embed(&prompt)?;
        model.forward(&embeds, &prompt_positions)?;

        // Three decode steps through the same production forward.
        let token = Tensor::from_vec(vec![7u32], (1, 1), &device).unwrap();
        for step in 0..3 {
            let position = 4 + step as i64;
            let positions = Tensor::from_vec(vec![position; 3], (3, 1, 1), &device).unwrap();
            let embed = model.embed(&token)?;
            model.forward(&embed, &positions)?;
        }
        Ok(())
    }

    #[test]
    fn cached_depthwise_step_matches_grouped_convolution() -> candle_core::Result<()> {
        let state = Tensor::from_vec(
            vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
            (1, 2, 4),
            &Device::Cpu,
        )?;
        let mixed = Tensor::from_vec(vec![9f32, 10.], (1, 2, 1), &Device::Cpu)?;
        let weight = Tensor::from_vec(
            vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.25, 0.75, 1.0],
            (2, 1, 4),
            &Device::Cpu,
        )?;
        let decode_weight = weight.squeeze(1)?.unsqueeze(0)?;
        let (actual, new_state) = cached_depthwise_conv_step(&state, &mixed, &decode_weight, 4)?;

        let joined = Tensor::cat(&[&state, &mixed], 2)?;
        let conv = Conv1d::new(
            weight,
            None,
            Conv1dConfig {
                groups: 2,
                ..Default::default()
            },
        );
        let expected = conv.forward(&joined)?.narrow(2, 1, 1)?;
        assert_eq!(actual.to_vec3::<f32>()?, expected.to_vec3::<f32>()?);
        assert_eq!(
            new_state.to_vec3::<f32>()?,
            joined.narrow(2, 1, 4)?.to_vec3::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn prefill_depthwise_conv_matches_padded_grouped_convolution() -> candle_core::Result<()> {
        let mixed = Tensor::arange(0f32, 12., &Device::Cpu)?.reshape((1, 2, 6))?;
        let weight = Tensor::from_vec(
            vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.25, 0.75, 1.0],
            (2, 1, 4),
            &Device::Cpu,
        )?;
        let decode_weight = weight.squeeze(1)?.unsqueeze(0)?;
        let context = Tensor::cat(
            &[&Tensor::zeros((1, 2, 3), DType::F32, &Device::Cpu)?, &mixed],
            2,
        )?;
        let actual = depthwise_causal_conv(&context, &decode_weight, 4, 6)?;
        let conv = Conv1d::new(
            weight,
            None,
            Conv1dConfig {
                padding: 3,
                groups: 2,
                ..Default::default()
            },
        );
        let expected = conv.forward(&mixed)?.narrow(2, 0, 6)?;
        let (actual, expected) = (actual.to_vec3::<f32>()?, expected.to_vec3::<f32>()?);
        for (a, e) in actual
            .iter()
            .flatten()
            .flatten()
            .zip(expected.iter().flatten().flatten())
        {
            assert!((a - e).abs() < 1e-5, "{actual:?} != {expected:?}");
        }
        Ok(())
    }

    #[test]
    fn cached_depthwise_step_matches_low_precision_convolution() -> candle_core::Result<()> {
        for dtype in [DType::BF16, DType::F16] {
            let state = Tensor::from_vec(
                vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
                (1, 2, 4),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?;
            let mixed =
                Tensor::from_vec(vec![9f32, 10.], (1, 2, 1), &Device::Cpu)?.to_dtype(dtype)?;
            let weight = Tensor::from_vec(
                vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.25, 0.75, 1.0],
                (2, 1, 4),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?;
            let decode_weight = weight.to_dtype(DType::F32)?.squeeze(1)?.unsqueeze(0)?;
            let (actual, _) = cached_depthwise_conv_step(&state, &mixed, &decode_weight, 4)?;
            let expected = match dtype {
                DType::BF16 => vec![vec![vec![5.59375f32], vec![14.75]]],
                DType::F16 => vec![vec![vec![5.597_656_3f32], vec![14.75]]],
                _ => unreachable!(),
            };
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(
                actual.to_dtype(DType::F32)?.to_vec3::<f32>()?,
                expected,
                "cached convolution mismatch for {dtype:?}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cached_depthwise_step_matches_cuda_low_precision_convolution() -> candle_core::Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            let state =
                Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6., 7., 8.], (1, 2, 4), &device)?
                    .to_dtype(dtype)?;
            let mixed = Tensor::from_vec(vec![9f32, 10.], (1, 2, 1), &device)?.to_dtype(dtype)?;
            let weight = Tensor::from_vec(
                vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.25, 0.75, 1.0],
                (2, 1, 4),
                &device,
            )?
            .to_dtype(dtype)?;
            let decode_weight = weight.to_dtype(DType::F32)?.squeeze(1)?.unsqueeze(0)?;
            let (actual, _) = cached_depthwise_conv_step(&state, &mixed, &decode_weight, 4)?;

            let joined = Tensor::cat(&[&state, &mixed], 2)?;
            let conv = Conv1d::new(
                weight,
                None,
                Conv1dConfig {
                    groups: 2,
                    ..Default::default()
                },
            );
            let expected = conv.forward(&joined)?.narrow(2, 1, 1)?;
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(
                actual
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .to_vec3::<f32>()?,
                expected
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .to_vec3::<f32>()?,
                "cached convolution mismatch for {dtype:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen35_mrope_axes_are_interleaved() {
        let rotary_dim = 64;
        let sections = [11, 11, 10];
        let rope = InterleavedMropeEmbedding::new(
            rotary_dim,
            1.0,
            &sections,
            "Qwen3.5-test",
            &Device::Cpu,
        )
        .unwrap();
        let ids = Tensor::from_vec(
            [vec![10i64; 32], vec![20i64; 32], vec![30i64; 32]].concat(),
            (3, 1, 32),
            &Device::Cpu,
        )
        .unwrap();
        let (cos, _) = rope.forward(&ids, DType::F32).unwrap();
        let values = cos.i((0, 0)).unwrap().to_vec1::<f32>().unwrap();
        assert!((values[0] - 10f32.cos()).abs() < 1e-6);
        assert!((values[1] - 20f32.cos()).abs() < 1e-6);
        assert!((values[2] - 30f32.cos()).abs() < 1e-6);
        assert!((values[31] - 20f32.cos()).abs() < 1e-6);
    }

    fn tiny_graph_config() -> Qwen35TextConfig {
        Qwen35TextConfig {
            model_type: "qwen3_5_text".to_string(),
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            hidden_act: candle_nn::Activation::Silu,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            rope_parameters: super::Qwen35RopeParameters {
                rope_type: "default".to_string(),
                mrope_section: vec![3, 3, 2],
                mrope_interleaved: true,
                rope_theta: 10_000.0,
                partial_rotary_factor: 0.5,
            },
            layer_types: vec![
                "linear_attention".to_string(),
                "full_attention".to_string(),
                "linear_attention".to_string(),
            ],
            linear_conv_kernel_dim: 3,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            eos_token_id: 5,
            attention_bias: false,
            attention_dropout: 0.0,
            attn_output_gate: true,
            initializer_range: 0.02,
            full_attention_interval: 0,
            mlp_only_layers: Vec::new(),
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            tie_word_embeddings: true,
            use_cache: true,
            dtype: None,
            mamba_ssm_dtype: None,
        }
    }

    fn tiny_graph_tensors(
        cfg: &Qwen35TextConfig,
        device: &Device,
    ) -> std::collections::HashMap<String, Tensor> {
        let mut tensors = std::collections::HashMap::new();
        // Deterministic stand-in for randn (xorshift64*, uniform on
        // [-0.1, 0.1)): the graph/eager comparisons must not flake on
        // unseeded draws.
        let rng = std::cell::Cell::new(0x9E3779B97F4A7C15u64);
        let det = |shape: &[usize]| -> Tensor {
            let len: usize = shape.iter().product();
            let mut state = rng.get();
            let values: Vec<f32> = (0..len)
                .map(|_| {
                    state ^= state >> 12;
                    state ^= state << 25;
                    state ^= state >> 27;
                    state = state.wrapping_mul(0x2545F4914F6CDD1D);
                    let u = (state >> 40) as f32 / (1u64 << 24) as f32;
                    (u - 0.5) * 0.2
                })
                .collect();
            rng.set(state);
            Tensor::from_vec(values, shape.to_vec(), device).unwrap()
        };
        let randn = |rows: usize, cols: usize| det(&[rows, cols]);
        let hidden = cfg.hidden_size;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        tensors.insert(
            "embed_tokens.weight".to_string(),
            randn(cfg.vocab_size, hidden),
        );
        tensors.insert("norm.weight".to_string(), det(&[hidden]));
        for (index, layer_type) in cfg.layer_types.iter().enumerate() {
            let prefix = format!("layers.{index}");
            if layer_type == "linear_attention" {
                let attn = format!("{prefix}.linear_attn");
                tensors.insert(
                    format!("{attn}.in_proj_qkv.weight"),
                    randn(conv_dim, hidden),
                );
                tensors.insert(format!("{attn}.in_proj_z.weight"), randn(value_dim, hidden));
                tensors.insert(
                    format!("{attn}.in_proj_b.weight"),
                    randn(cfg.linear_num_value_heads, hidden),
                );
                tensors.insert(
                    format!("{attn}.in_proj_a.weight"),
                    randn(cfg.linear_num_value_heads, hidden),
                );
                tensors.insert(
                    format!("{attn}.conv1d.weight"),
                    det(&[conv_dim, 1, cfg.linear_conv_kernel_dim]),
                );
                tensors.insert(
                    format!("{attn}.dt_bias"),
                    det(&[cfg.linear_num_value_heads]),
                );
                tensors.insert(format!("{attn}.A_log"), det(&[cfg.linear_num_value_heads]));
                tensors.insert(
                    format!("{attn}.norm.weight"),
                    Tensor::ones(cfg.linear_value_head_dim, DType::F32, device).unwrap(),
                );
                tensors.insert(format!("{attn}.out_proj.weight"), randn(hidden, value_dim));
            } else {
                let attn = format!("{prefix}.self_attn");
                tensors.insert(
                    format!("{attn}.q_proj.weight"),
                    randn(cfg.num_attention_heads * cfg.head_dim * 2, hidden),
                );
                tensors.insert(
                    format!("{attn}.k_proj.weight"),
                    randn(cfg.num_key_value_heads * cfg.head_dim, hidden),
                );
                tensors.insert(
                    format!("{attn}.v_proj.weight"),
                    randn(cfg.num_key_value_heads * cfg.head_dim, hidden),
                );
                tensors.insert(
                    format!("{attn}.o_proj.weight"),
                    randn(hidden, cfg.num_attention_heads * cfg.head_dim),
                );
                tensors.insert(format!("{attn}.q_norm.weight"), det(&[cfg.head_dim]));
                tensors.insert(format!("{attn}.k_norm.weight"), det(&[cfg.head_dim]));
            }
            tensors.insert(format!("{prefix}.input_layernorm.weight"), det(&[hidden]));
            tensors.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                det(&[hidden]),
            );
            tensors.insert(
                format!("{prefix}.mlp.gate_proj.weight"),
                randn(cfg.intermediate_size, hidden),
            );
            tensors.insert(
                format!("{prefix}.mlp.up_proj.weight"),
                randn(cfg.intermediate_size, hidden),
            );
            tensors.insert(
                format!("{prefix}.mlp.down_proj.weight"),
                randn(hidden, cfg.intermediate_size),
            );
        }
        tensors
    }

    /// Proves the decode CUDA graph is captured and replayed through the
    /// same entry points the generation loop in `model.rs` calls
    /// (`prepare_decode_graph` after prefill, `decode_step_graph` per
    /// token): the capture flag and the replay probe must both move, and
    /// the replayed logits must match an identical eager model. A tiny
    /// three-layer model keeps capture plus two replays around a second;
    /// without a CUDA device the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn decode_graph_captures_and_replays() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: concurrent CUDA-graph
        // captures on one device are not safe.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);

        let vb = VarBuilder::from_tensors(tensors.clone(), DType::BF16, &device);
        let graphed = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        // Tied LM head, built exactly as `OvisOcr2::from_dir` builds it.
        let lm_head = Linear::new(graphed.token_embedding_weight(), None);

        // Prefill four tokens, then let the first decode step capture — the
        // production ordering. Preparing alone must not capture: a page
        // stopped by its first token never pays for a graph.
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            &device,
        )
        .unwrap();
        let embeds = graphed.embed(&prompt)?;
        graphed.forward(&embeds, &prompt_positions)?;
        graphed.prepare_decode_graph(4, 16)?;
        assert!(
            !graphed.decode_graph_captured(),
            "capture is lazy until the first decode step"
        );
        DECODE_GRAPH_REPLAYS.store(0, std::sync::atomic::Ordering::Relaxed);

        let token = Tensor::from_vec(vec![7u32], (1, 1), &device).unwrap();
        let pos4 = Tensor::from_vec(vec![4i64; 3], (3, 1, 1), &device).unwrap();
        let embed = graphed.embed(&token)?;
        let logits = graphed.decode_step_graph(&embed, &pos4, &lm_head)?;
        let logits_graph = logits.expect("the captured graph should serve the step");
        assert!(
            graphed.decode_graph_captured(),
            "the first decode step must capture the graph"
        );
        assert_eq!(logits_graph.dims(), &[cfg.vocab_size]);
        let embed = graphed.embed(&token)?;
        let pos5 = Tensor::from_vec(vec![5i64; 3], (3, 1, 1), &device).unwrap();
        graphed
            .decode_step_graph(&embed, &pos5, &lm_head)?
            .expect("the captured graph should serve the second step");
        assert_eq!(
            DECODE_GRAPH_REPLAYS.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "decode steps must replay the graph, not fall back to eager"
        );

        // Eager reference: an identical model without a captured graph.
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &device);
        let eager = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        let embeds = eager.embed(&prompt)?;
        eager.forward(&embeds, &prompt_positions)?;
        let hidden = eager.forward(&eager.embed(&token)?, &pos4)?;
        let logits_eager = Linear::new(eager.token_embedding_weight(), None)
            .forward(
                &hidden
                    .i((0, 0, ..))
                    .and_then(|last| last.unsqueeze(0))
                    .map_err(|e| {
                        candle_to_ocr_inference("qwen3_5 self-test", "eager reference input", e)
                    })?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| {
                candle_to_ocr_inference("qwen3_5 self-test", "eager reference logits", e)
            })?;
        // The graph attends with masked SDPA while the eager path uses
        // flash attention; same math to bf16 resolution.
        let graph_f32 = logits_graph.to_dtype(DType::F32).unwrap();
        let eager_f32 = logits_eager.to_dtype(DType::F32).unwrap();
        let worst = (graph_f32 - eager_f32)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .fold(0f32, f32::max);
        assert!(
            worst < 0.05,
            "graph logits diverged from eager: max|delta| = {worst}"
        );
        Ok(())
    }

    /// Scenario outcome: the model, the eager step's logits, and the KV
    /// storage layouts read right after the recovery.
    #[cfg(feature = "cuda")]
    type FailedCaptureOutcome = (Qwen35TextModel, Tensor, Vec<(usize, usize)>);

    /// Runs a prefill plus one lazy-capture decode step under the given hook
    /// configuration, then one eager step. Returns the model, the eager
    /// step's logits, and the KV storage layouts read right after the
    /// recovery (a further eager step grows the organic storage again and
    /// would mask the shrink).
    #[cfg(feature = "cuda")]
    fn failed_capture_scenario(
        cfg: &Qwen35TextConfig,
        tensors: &std::collections::HashMap<String, Tensor>,
        device: &Device,
        configure: fn(&mut TestHooks),
    ) -> Result<FailedCaptureOutcome, Error> {
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            device,
        )
        .unwrap();
        let token = Tensor::from_vec(vec![7u32], (1, 1), device).unwrap();
        let pos4 = Tensor::from_vec(vec![4i64; 3], (3, 1, 1), device).unwrap();
        let vb = VarBuilder::from_tensors(tensors.clone(), DType::BF16, device);
        let mut model = Qwen35TextModel::load(cfg, "Qwen3.5-test", vb)?;
        configure(&mut model.hooks);
        let lm_head = Linear::new(model.token_embedding_weight(), None);
        let embeds = model.embed(&prompt)?;
        model.forward(&embeds, &prompt_positions)?;
        model.prepare_decode_graph(4, 16)?;
        // The first decode step triggers the lazy capture; the hook fails it.
        let embed = model.embed(&token)?;
        let served = model.decode_step_graph(&embed, &pos4, &lm_head)?;
        assert!(served.is_none(), "a failed capture must fall back eager");
        assert!(!model.decode_graph_captured());
        let layouts = model
            .layers
            .iter()
            .filter_map(|layer| layer.fixed_storage_layout())
            .collect();
        // Eager decode continues on the preserved prompt history.
        let hidden = model.forward(&embed, &pos4)?;
        let logits = lm_head
            .forward(
                &hidden
                    .i((0, 0, ..))
                    .and_then(|last| last.unsqueeze(0))
                    .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "eager input", e))?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "eager logits", e))?;
        Ok((model, logits, layouts))
    }

    /// One prefill plus eager step on a clean model that never tried to
    /// capture: the reference the recovered model's output must match.
    #[cfg(feature = "cuda")]
    fn eager_reference_logits(
        cfg: &Qwen35TextConfig,
        tensors: std::collections::HashMap<String, Tensor>,
        device: &Device,
    ) -> Result<Tensor, Error> {
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            device,
        )
        .unwrap();
        let pos4 = Tensor::from_vec(vec![4i64; 3], (3, 1, 1), device).unwrap();
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, device);
        let reference = Qwen35TextModel::load(cfg, "Qwen3.5-test", vb)?;
        let lm_head = Linear::new(reference.token_embedding_weight(), None);
        let embeds = reference.embed(&prompt)?;
        reference.forward(&embeds, &prompt_positions)?;
        let embed = reference.embed(&Tensor::from_vec(vec![7u32], (1, 1), device).unwrap())?;
        let hidden = reference.forward(&embed, &pos4)?;
        lm_head
            .forward(
                &hidden
                    .i((0, 0, ..))
                    .and_then(|last| last.unsqueeze(0))
                    .map_err(|e| {
                        candle_to_ocr_inference("qwen3_5 self-test", "reference input", e)
                    })?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "reference logits", e))
    }

    /// max |a-b| in F32.
    #[cfg(feature = "cuda")]
    fn max_abs_delta(a: &Tensor, b: &Tensor) -> f32 {
        let a = a.to_dtype(DType::F32).unwrap();
        let b = b.to_dtype(DType::F32).unwrap();
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .fold(0f32, f32::max)
    }

    /// A failed capture must shrink the preallocated KV buckets back to the
    /// organic eager form — preserving the prompt history — so the eager
    /// fallback and later pages do not carry the spare capacity. The
    /// `skip_release` control proves the layout assertions catch a missing
    /// release. Without a CUDA device the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn failed_capture_shrinks_buckets_and_eager_decode_survives() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: see GPU_SELFTEST_LOCK.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);

        // prompt_decode_bucket(4) is 8: before the fix the bucket stayed at
        // (1, 8) through the eager fallback.
        let (_recovered, logits, layouts) =
            failed_capture_scenario(&cfg, &tensors, &device, |hooks| {
                hooks.fail_capture = true;
            })?;
        assert_eq!(
            layouts,
            vec![(1, 4)],
            "buckets must shrink to the live prompt KV, got {layouts:?}"
        );

        // The control: skipping the release keeps the preallocated bucket,
        // proving the assertion above can fail.
        let (_kept, _, layouts) = failed_capture_scenario(&cfg, &tensors, &device, |hooks| {
            hooks.fail_capture = true;
            hooks.skip_release = true;
        })?;
        assert_eq!(
            layouts,
            vec![(1, 8)],
            "control kept its bucket: {layouts:?}"
        );

        // The preserved history must produce the same logits as a clean
        // eager model that never tried to capture.
        let reference = eager_reference_logits(&cfg, tensors, &device)?;
        let worst = max_abs_delta(&logits, &reference);
        assert!(
            worst < 0.05,
            "eager decode after a failed capture diverged: max|delta| = {worst}"
        );
        Ok(())
    }

    /// A failure while allocating the buckets (e.g. an OOM on a large
    /// bucket) is likewise soft: the page decodes eager on the preserved
    /// history and the partially allocated buckets shrink. Without a CUDA
    /// device the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn failed_bucket_allocation_shrinks_and_decodes_eager() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: see GPU_SELFTEST_LOCK.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);

        // Fail right after layer 1 (the full-attention layer) allocated its
        // bucket, leaving the set partially resident.
        let (_recovered, logits, layouts) =
            failed_capture_scenario(&cfg, &tensors, &device, |hooks| {
                hooks.fail_prepare_after_layer = Some(2);
            })?;
        assert_eq!(
            layouts,
            vec![(1, 4)],
            "partial buckets must shrink to the live prompt KV, got {layouts:?}"
        );
        let reference = eager_reference_logits(&cfg, tensors, &device)?;
        let worst = max_abs_delta(&logits, &reference);
        assert!(
            worst < 0.05,
            "eager decode after a failed bucket allocation diverged: max|delta| = {worst}"
        );
        Ok(())
    }

    /// A failure inside the capture body must leave the CUDA context clean:
    /// the shared helper releases the capture-referenced buffers through the
    /// drain path, so the eager fallback reads no stale
    /// CUDA_ERROR_INVALID_VALUE. Without a CUDA device the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn failed_capture_body_drains_and_eager_decode_survives() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: see GPU_SELFTEST_LOCK.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            &device,
        )
        .unwrap();
        let token = Tensor::from_vec(vec![7u32], (1, 1), &device).unwrap();
        let pos4 = Tensor::from_vec(vec![4i64; 3], (3, 1, 1), &device).unwrap();

        let vb = VarBuilder::from_tensors(tensors.clone(), DType::BF16, &device);
        let mut model = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        // The body's second invocation is the capture itself.
        model.hooks.fail_body_on_call = Some(2);
        let lm_head = Linear::new(model.token_embedding_weight(), None);
        let embeds = model.embed(&prompt)?;
        model.forward(&embeds, &prompt_positions)?;
        model.prepare_decode_graph(4, 16)?;
        let embed = model.embed(&token)?;
        let served = model.decode_step_graph(&embed, &pos4, &lm_head)?;
        assert!(served.is_none(), "a failed capture must fall back eager");

        // The failed capture's output buffers and input bundle were
        // referenced by the capture; plain-dropping them would stash an
        // INVALID_VALUE on the context.
        let Device::Cuda(cuda) = &device else {
            unreachable!()
        };
        let status = cuda.cuda_stream().context().check_err();
        assert!(
            status.is_ok(),
            "stashed CUDA error after failed capture: {status:?}"
        );

        // Fresh allocations and the eager fallback both work afterwards.
        Tensor::zeros((256, 256), DType::BF16, &device)
            .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "post-failure alloc", e))?;
        let hidden = model.forward(&embed, &pos4)?;
        let logits = lm_head
            .forward(
                &hidden
                    .i((0, 0, ..))
                    .and_then(|last| last.unsqueeze(0))
                    .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "eager input", e))?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "eager logits", e))?;
        let reference = eager_reference_logits(&cfg, tensors, &device)?;
        let worst = max_abs_delta(&logits, &reference);
        assert!(
            worst < 0.05,
            "eager decode after a failed capture body diverged: max|delta| = {worst}"
        );
        Ok(())
    }
    /// Crossing the ladder ceiling retires the graph: the buckets it
    /// referenced must shrink back to organic storage right then, so the
    /// eager tail's organic growth never plain-drops graph-referenced
    /// memory. Ceiling pinned to 8 via the test hook; the prompt is 7
    /// tokens, so ONE replayed step fills the bucket — keeping the numeric
    /// comparison at a single shared step. Longer compounding horizons
    /// flaked under concurrent GPU load on this random-weight model (cause
    /// not located; one candidate mechanism is cuBLAS picking different
    /// algorithms when memory/workspace is tight). Without a CUDA device
    /// the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn ceiling_retirement_shrinks_buckets_and_decodes_eager() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: see GPU_SELFTEST_LOCK.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);
        let prompt = Tensor::from_vec((1u32..8).collect::<Vec<_>>(), (1, 7), &device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![
                0i64, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6,
            ],
            (3, 1, 7),
            &device,
        )
        .unwrap();
        let token = Tensor::from_vec(vec![7u32], (1, 1), &device).unwrap();
        let position_at = |p: i64| Tensor::from_vec(vec![p; 3], (3, 1, 1), &device).unwrap();

        // prompt_decode_bucket(7, 8) = 8: one replayed step fills the
        // bucket (KV 7 -> 8); the second step retires the graph.
        let vb = VarBuilder::from_tensors(tensors.clone(), DType::BF16, &device);
        let mut model = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        model.hooks.decode_cache_ceiling = Some(8);
        let lm_head = Linear::new(model.token_embedding_weight(), None);
        let embeds = model.embed(&prompt)?;
        model.forward(&embeds, &prompt_positions)?;
        model.prepare_decode_graph(7, 16)?;
        let embed = model.embed(&token)?;
        let served = model.decode_step_graph(&embed, &position_at(7), &lm_head)?;
        assert!(served.is_some(), "the first step should replay the graph");
        assert!(model.decode_graph_captured());

        let embed = model.embed(&token)?;
        let served = model.decode_step_graph(&embed, &position_at(8), &lm_head)?;
        assert!(served.is_none(), "past the ceiling the step decodes eager");
        assert!(!model.decode_graph_captured());
        // Right after retirement — before the eager append grows the
        // storage organically — the bucket hugs the live length. (At the
        // ceiling the bucket is exactly full, so capacity == cur_len holds
        // either way; the replacement guarantee itself is covered by the
        // cache-level shrink tests.)
        let layouts: Vec<_> = model
            .layers
            .iter()
            .filter_map(|layer| layer.fixed_storage_layout())
            .collect();
        assert_eq!(
            layouts,
            vec![(1, 8)],
            "buckets must shrink to the live KV at the ceiling, got {layouts:?}"
        );
        // The retired path continues eager on the shrunk storage.
        let hidden = model.forward(&model.embed(&token)?, &position_at(8))?;
        let logits = lm_head
            .forward(
                &hidden
                    .i((0, 0, ..))
                    .and_then(|last| last.unsqueeze(0))
                    .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "eager input", e))?,
            )
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference("qwen3_5 self-test", "eager logits", e))?;

        // Reference: a model whose ceiling stays high replays the second
        // step too (the ladder re-captures at bucket 32). Both sides share
        // exactly one graph step, and the second step is a single
        // eager-vs-graph comparison — the same horizon the
        // decode_graph_captures_and_replays tolerance covers.
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &device);
        let reference = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        let lm_head_ref = Linear::new(reference.token_embedding_weight(), None);
        let embeds = reference.embed(&prompt)?;
        reference.forward(&embeds, &prompt_positions)?;
        reference.prepare_decode_graph(7, 16)?;
        let embed = reference.embed(&token)?;
        assert!(
            reference
                .decode_step_graph(&embed, &position_at(7), &lm_head_ref)?
                .is_some()
        );
        let embed = reference.embed(&token)?;
        let reference_logits = reference
            .decode_step_graph(&embed, &position_at(8), &lm_head_ref)?
            .expect("the ladder re-captures and serves the second step");
        let worst = max_abs_delta(&logits, &reference_logits);
        assert!(
            worst < 0.05,
            "ceiling-retired eager decode diverged from the graphed path: max|delta| = {worst}"
        );
        Ok(())
    }

    /// A shrink failure at the ladder ceiling is a hard error: the GPU is
    /// out of memory by then, and continuing eager would let a later
    /// organic append plain-drop the graph-referenced bucket. Without a
    /// CUDA device the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn ceiling_shrink_failure_fails_the_page() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: see GPU_SELFTEST_LOCK.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cfg = tiny_graph_config();
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            &device,
        )
        .unwrap();
        let token = Tensor::from_vec(vec![7u32], (1, 1), &device).unwrap();
        let position_at = |p: i64| Tensor::from_vec(vec![p; 3], (3, 1, 1), &device).unwrap();

        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &device);
        let mut model = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        model.hooks.decode_cache_ceiling = Some(8);
        let lm_head = Linear::new(model.token_embedding_weight(), None);
        let embeds = model.embed(&prompt)?;
        model.forward(&embeds, &prompt_positions)?;
        model.prepare_decode_graph(4, 16)?;
        for step in 0..4 {
            let embed = model.embed(&token)?;
            let served = model.decode_step_graph(&embed, &position_at(4 + step), &lm_head)?;
            assert!(served.is_some(), "step {step} should replay the graph");
        }

        // The ceiling step's shrink fails (injected at the V copy): the
        // page must fail, not continue eager on the graph-referenced bucket.
        crate::runtime::cache::FAIL_SHRINK_V_COPY.with(|flag| flag.set(true));
        let embed = model.embed(&token)?;
        let result = model.decode_step_graph(&embed, &position_at(8), &lm_head);
        crate::runtime::cache::FAIL_SHRINK_V_COPY.with(|flag| flag.set(false));
        assert!(
            result.is_err(),
            "a shrink failure at the ceiling must fail the page"
        );
        Ok(())
    }

    /// Between pages, clear_cache must free the fixed KV buckets (drained),
    /// not just the logical length: the next page's longer prompt would
    /// otherwise make the prefill append plain-drop graph-referenced
    /// storage. Without a CUDA device the test is a no-op.
    #[cfg(feature = "cuda")]
    #[test]
    fn clear_cache_reuses_graph_and_resets_page_state() -> Result<(), Error> {
        // Serialize with the other GPU self-tests: see GPU_SELFTEST_LOCK.
        let _gpu = crate::backbones::qwen3_vl::text::GPU_SELFTEST_LOCK.lock();
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut cfg = tiny_graph_config();
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.validate()?;
        let tensors = tiny_graph_tensors(&cfg, &device);
        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &device).unwrap();
        let prompt_positions = Tensor::from_vec(
            vec![0i64, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            (3, 1, 4),
            &device,
        )
        .unwrap();
        let token = Tensor::from_vec(vec![7u32], (1, 1), &device).unwrap();
        let pos4 = Tensor::from_vec(vec![4i64; 3], (3, 1, 1), &device).unwrap();

        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &device);
        let model = Qwen35TextModel::load(&cfg, "Qwen3.5-test", vb)?;
        let lm_head = Linear::new(model.token_embedding_weight(), None);
        let embeds = model.embed(&prompt)?;
        model.forward(&embeds, &prompt_positions)?;
        model.prepare_decode_graph(4, 16)?;
        // Two decode steps: the first captures, so the buckets are
        // graph-referenced now.
        let embed = model.embed(&token)?;
        let first = model.decode_step_graph(&embed, &pos4, &lm_head)?.unwrap();
        let layouts: Vec<_> = model
            .layers
            .iter()
            .filter_map(|layer| layer.fixed_storage_layout())
            .collect();
        assert_eq!(layouts, vec![(1, 8)], "bucket live while decoding");

        model.clear_cache();
        let layouts: Vec<_> = model
            .layers
            .iter()
            .filter_map(|layer| layer.fixed_storage_layout())
            .collect();
        assert_eq!(layouts, vec![(1, 8)]);
        assert!(model.decode_graph_captured());
        assert_eq!(model.kv_cache_len(), 0);
        let calls = model.body_calls.get();
        model.forward(&embeds, &prompt_positions)?;
        model.prepare_decode_graph(4, 16)?;
        let second = model.decode_step_graph(&embed, &pos4, &lm_head)?.unwrap();
        assert_eq!(
            model.body_calls.get(),
            calls,
            "page two must replay the original capture"
        );
        assert_eq!(max_abs_delta(&first, &second), 0.);
        model.clear_cache();
        // Force a longer prefill to retire the graph before eager append grows
        // its fixed storage. The new capture must cover the expanded prefix.
        let longer = Tensor::ones((1, 9), DType::U32, &device)?;
        model.forward(
            &model.embed(&longer)?,
            &Tensor::zeros((3, 1, 9), DType::I64, &device)?,
        )?;
        assert!(!model.decode_graph_captured());
        model.prepare_decode_graph(9, 16)?;
        assert!(model.decode_step_graph(&embed, &pos4, &lm_head)?.is_some());
        assert_eq!(model.kv_cache_len(), 10);
        Ok(())
    }
}
