//! Pixtral vision encoder: a pre-norm ViT with SwiGLU feed-forward blocks and 2D rotary positions.
//!
//! The patch embedding is a bias-free `patch_size` convolution, applied here as a matrix product
//! over flattened `(channel, row, column)` patches. Each patch's rotary angles come from its row
//! (even frequencies) and column (odd frequencies), as in Transformers' `PixtralRotaryEmbedding`.
//! One image is encoded at a time with full bidirectional attention.

use crate::error::Error;
use crate::runtime::attention::global_vision_attention;
use crate::runtime::errors::candle_to_ocr_inference;
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Activation, Linear, Module, RmsNorm, VarBuilder, linear_no_bias, rms_norm};

/// Epsilon of every Pixtral RMSNorm (fixed in the reference, not read from the config).
const NORM_EPS: f64 = 1e-5;

#[derive(Debug, Clone)]
pub(crate) struct PixtralVisionConfig {
    pub(crate) model_name: &'static str,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_hidden_layers: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_channels: usize,
    /// Largest image side; sets the row stride of the rotary table.
    pub(crate) image_size: usize,
    pub(crate) patch_size: usize,
    pub(crate) rope_theta: f64,
    pub(crate) hidden_act: Activation,
}

impl PixtralVisionConfig {
    pub(crate) fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let model = self.model_name;
        if [
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_channels,
            self.image_size,
            self.patch_size,
        ]
        .contains(&0)
        {
            return Err(Error::config(format!(
                "{model}: vision dimensions must be non-zero"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || !self.head_dim().is_multiple_of(4)
        {
            return Err(Error::config(format!(
                "{model}: vision head_dim must be a multiple of 4 for 2D RoPE, got hidden_size {} over {} heads",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(Error::config(format!(
                "{model}: vision rope_theta must be positive, got {}",
                self.rope_theta
            )));
        }
        Ok(())
    }

    /// Length of one flattened patch, `channels * patch_size²`.
    pub(crate) fn patch_dim(&self) -> usize {
        self.num_channels * self.patch_size * self.patch_size
    }
}

struct Layer {
    attention_norm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    ffn_norm: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

pub(crate) struct PixtralVision {
    cfg: PixtralVisionConfig,
    patch_embed: Linear,
    ln_pre: RmsNorm,
    layers: Vec<Layer>,
}

impl PixtralVision {
    pub(crate) fn load(cfg: &PixtralVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        cfg.validate()?;
        let model = cfg.model_name;
        let err = |what: &'static str| move |e| candle_to_ocr_inference(model, what, e);
        let (hidden, patch) = (cfg.hidden_size, cfg.patch_size);
        let weight = vb
            .get(
                (hidden, cfg.num_channels, patch, patch),
                "patch_conv.weight",
            )
            .and_then(|w| w.reshape((hidden, cfg.patch_dim())))
            .map_err(err("load vision patch_conv"))?;
        let ln_pre =
            rms_norm(hidden, NORM_EPS, vb.pp("ln_pre")).map_err(err("load vision ln_pre"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for index in 0..cfg.num_hidden_layers {
            let vb = vb.pp(format!("transformer.layers.{index}"));
            let (attention, ffn) = (vb.pp("attention"), vb.pp("feed_forward"));
            let inter = cfg.intermediate_size;
            let layer = || -> candle_core::Result<Layer> {
                Ok(Layer {
                    attention_norm: rms_norm(hidden, NORM_EPS, vb.pp("attention_norm"))?,
                    q_proj: linear_no_bias(hidden, hidden, attention.pp("q_proj"))?,
                    k_proj: linear_no_bias(hidden, hidden, attention.pp("k_proj"))?,
                    v_proj: linear_no_bias(hidden, hidden, attention.pp("v_proj"))?,
                    o_proj: linear_no_bias(hidden, hidden, attention.pp("o_proj"))?,
                    ffn_norm: rms_norm(hidden, NORM_EPS, vb.pp("ffn_norm"))?,
                    gate_proj: linear_no_bias(hidden, inter, ffn.pp("gate_proj"))?,
                    up_proj: linear_no_bias(hidden, inter, ffn.pp("up_proj"))?,
                    down_proj: linear_no_bias(inter, hidden, ffn.pp("down_proj"))?,
                })
            };
            layers.push(layer().map_err(err("load vision layer"))?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            patch_embed: Linear::new(weight, None),
            ln_pre,
            layers,
        })
    }

    /// Encode one image given as flattened patches `(rows * cols, channels * patch²)` in row-major
    /// patch order; returns `(rows * cols, hidden_size)`.
    pub(crate) fn forward(
        &self,
        patches: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, Error> {
        let model = self.cfg.model_name;
        let err = |what: &'static str| move |e| candle_to_ocr_inference(model, what, e);
        let max_side = self.cfg.image_size / self.cfg.patch_size;
        if rows == 0 || cols == 0 || rows > max_side || cols > max_side {
            return Err(Error::invalid_input(format!(
                "{model}: vision patch grid {rows}x{cols} must be within 1..={max_side}"
            )));
        }
        let mut hidden = self
            .patch_embed
            .forward(patches)
            .and_then(|x| self.ln_pre.forward(&x))
            .and_then(|x| x.unsqueeze(0))
            .map_err(err("vision patch embedding"))?;
        let (cos, sin) = self.rotary_tables(rows, cols, hidden.dtype(), hidden.device())?;
        for layer in &self.layers {
            hidden = layer
                .forward(&hidden, &cos, &sin, &self.cfg)
                .map_err(err("vision layer"))?;
        }
        hidden.squeeze(0).map_err(err("vision output"))
    }

    /// `cos`/`sin` of each patch's angles, `(rows * cols, head_dim)`, computed in `f32` and cast
    /// to the model dtype like the reference.
    fn rotary_tables(
        &self,
        rows: usize,
        cols: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor), Error> {
        let head_dim = self.cfg.head_dim();
        let theta = self.cfg.rope_theta as f32;
        // `1 / theta ** (arange(0, dim, 2) / dim)`; rows take the even entries, columns the odd ones.
        let freqs: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let quarter = head_dim / 4;
        let mut angles = Vec::with_capacity(rows * cols * head_dim);
        for row in 0..rows {
            for col in 0..cols {
                let start = angles.len();
                angles.extend((0..quarter).map(|i| row as f32 * freqs[2 * i]));
                angles.extend((0..quarter).map(|i| col as f32 * freqs[2 * i + 1]));
                angles.extend_from_within(start..start + 2 * quarter);
            }
        }
        let table = |f: fn(f32) -> f32| {
            Tensor::from_vec(
                angles.iter().map(|&a| f(a)).collect::<Vec<f32>>(),
                (rows * cols, head_dim),
                device,
            )
            .and_then(|t| t.to_dtype(dtype))
            .map_err(|e| candle_to_ocr_inference(self.cfg.model_name, "vision rotary table", e))
        };
        Ok((table(f32::cos)?, table(f32::sin)?))
    }
}

fn rotate_half(x: &Tensor) -> candle_core::Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let first = x.narrow(D::Minus1, 0, half)?;
    let second = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&second.neg()?, &first], D::Minus1)
}

impl Layer {
    fn forward(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cfg: &PixtralVisionConfig,
    ) -> candle_core::Result<Tensor> {
        let (batch, len, _) = hidden.dims3()?;
        let (heads, head_dim) = (cfg.num_attention_heads, cfg.head_dim());
        let normed = self.attention_norm.forward(hidden)?;
        let split = |proj: &Linear| {
            proj.forward(&normed)?
                .reshape((batch, len, heads, head_dim))?
                .transpose(1, 2)
        };
        let rotate = |x: Tensor| -> candle_core::Result<Tensor> {
            (x.broadcast_mul(cos)? + rotate_half(&x)?.broadcast_mul(sin)?)?.contiguous()
        };
        let query = rotate(split(&self.q_proj)?)?;
        let key = rotate(split(&self.k_proj)?)?;
        let value = split(&self.v_proj)?.contiguous()?;
        let context = global_vision_attention(&query, &key, &value)?
            .transpose(1, 2)?
            .reshape((batch, len, heads * head_dim))?;
        let hidden = (hidden + self.o_proj.forward(&context)?)?;
        let normed = self.ffn_norm.forward(&hidden)?;
        let gate = self.gate_proj.forward(&normed)?.apply(&cfg.hidden_act)?;
        let ffn = self
            .down_proj
            .forward(&(gate * self.up_proj.forward(&normed)?)?)?;
        hidden + ffn
    }
}
