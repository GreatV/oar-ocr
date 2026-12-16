//! Small building blocks shared by the PP-DocLayout encoder and decoder.

use super::err::InferenceResult;
pub(super) use crate::backbones::hgnetv2::Activation;
use crate::backbones::hgnetv2::{FastConv2d, load_folded_conv};
use crate::error::Error;
use candle_core::Tensor;
use candle_nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear};

impl Activation {
    /// Resolves an activation name from `config.json`.
    pub(super) fn parse(name: &str) -> Result<Self, Error> {
        match name {
            "relu" => Ok(Self::Relu),
            "silu" | "swish" => Ok(Self::Silu),
            "gelu" => Ok(Self::Gelu),
            "identity" | "none" => Ok(Self::Identity),
            other => Err(Error::Config {
                message: format!("PP-DocLayout: unsupported activation '{other}'"),
            }),
        }
    }

    pub(super) fn apply(&self, x: &Tensor) -> Result<Tensor, Error> {
        self.forward(x).infer("activation")
    }
}

/// Convolution, batch norm and an optional activation, the RT-DETR
/// `ConvNormLayer`, with the batch norm folded into the convolution.
#[derive(Debug)]
pub(super) struct ConvNormLayer {
    conv: FastConv2d,
    activation: Activation,
}

impl ConvNormLayer {
    /// `padding` defaults to `(kernel_size - 1) / 2` when `None`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: Option<usize>,
        activation: Activation,
        batch_norm_eps: f64,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let cfg = Conv2dConfig {
            padding: padding.unwrap_or(kernel_size.saturating_sub(1) / 2),
            stride,
            dilation: 1,
            groups: 1,
            ..Default::default()
        };
        Ok(Self {
            conv: load_folded_conv(
                in_channels,
                out_channels,
                kernel_size,
                cfg,
                batch_norm_eps,
                vb.pp("conv"),
                vb.pp("norm"),
            )?,
            activation,
        })
    }

    /// The folded convolution.
    pub(super) fn conv(&self) -> &Conv2d {
        self.conv.conv()
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        self.conv
            .forward_with_act(x, self.activation)
            .infer("conv-norm convolution")
    }

    /// V3 mask convolutions are stored under the ResNet-style parameter names.
    pub(super) fn mask(
        input: usize,
        output: usize,
        eps: f64,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            conv: load_folded_conv(
                input,
                output,
                3,
                cfg,
                eps,
                vb.pp("convolution"),
                vb.pp("normalization"),
            )?,
            activation: Activation::Silu,
        })
    }
}

/// Encoder and decoder input projections are unactivated 1x1 convolutions
/// followed by batch normalization, stored as numeric children.
pub(super) fn input_projections(
    inputs: &[usize],
    width: usize,
    eps: f64,
    vb: VarBuilder,
) -> Result<Vec<FastConv2d>, Error> {
    inputs
        .iter()
        .enumerate()
        .map(|(i, &channels)| {
            let layer = vb.pp(i);
            load_folded_conv(
                channels,
                width,
                1,
                Conv2dConfig::default(),
                eps,
                layer.pp(0),
                layer.pp(1),
            )
        })
        .collect()
}

/// Self-attention with position added to query and key before projection.
#[derive(Debug)]
pub(super) struct SelfAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    output: Linear,
    heads: usize,
    head_dim: usize,
    scale: f64,
}

impl SelfAttention {
    pub(super) fn load(width: usize, heads: usize, vb: VarBuilder) -> Result<Self, Error> {
        let projection = |name| linear(width, width, vb.pp(name)).infer(name);
        let head_dim = width / heads;
        Ok(Self {
            q: projection("q_proj")?,
            k: projection("k_proj")?,
            v: projection("v_proj")?,
            output: projection("out_proj")?,
            heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    pub(super) fn forward(
        &self,
        hidden: &Tensor,
        query_key: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (batch, seq, width) = hidden.dims3()?;
        let project = |layer: &Linear, input: &Tensor| {
            layer
                .forward(input)?
                .reshape((batch, seq, self.heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let query = project(&self.q, query_key)?;
        let key = project(&self.k, query_key)?;
        let value = project(&self.v, hidden)?;
        let scores = (query.matmul(&key.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        let context = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&value)?;
        self.output
            .forward(&context.transpose(1, 2)?.reshape((batch, seq, width))?)
    }
}

/// Two feed-forward projections, residual addition and post-normalization.
#[derive(Debug)]
pub(super) struct FeedForward {
    fc1: Linear,
    fc2: Linear,
    norm: LayerNorm,
    activation: Activation,
}

impl FeedForward {
    pub(super) fn load(
        width: usize,
        inner: usize,
        eps: f64,
        activation: &str,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        Ok(Self {
            fc1: linear(width, inner, vb.pp("fc1")).infer("load fc1")?,
            fc2: linear(inner, width, vb.pp("fc2")).infer("load fc2")?,
            norm: layer_norm(width, eps, vb.pp("final_layer_norm"))
                .infer("load final_layer_norm")?,
            activation: Activation::parse(activation)?,
        })
    }

    pub(super) fn forward(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        let inner = self
            .activation
            .apply(&self.fc1.forward(hidden).infer("fc1")?)?;
        let output = self.fc2.forward(&inner).infer("fc2")?;
        self.norm
            .forward(&(hidden + output).infer("ffn residual")?)
            .infer("ffn norm")
    }
}
