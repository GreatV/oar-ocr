//! Small building blocks shared by the PP-DocLayout encoder and decoder.

use super::dw_conv2d::FastConv2d;
use super::err::{InferenceResult, infer_err};
use crate::error::Error;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear};

/// The activations these checkpoints use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Activation {
    Identity,
    Relu,
    Silu,
    Gelu,
}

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

    pub(super) fn forward(self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Identity => Ok(x.clone()),
            Self::Relu => x.relu(),
            Self::Silu => x.silu(),
            Self::Gelu => x.gelu_erf(),
        }
    }
}

/// Loads `Conv2d(bias=False)` followed by an eval-mode `BatchNorm2d` and folds
/// the normalization into one biased convolution, so inference runs a single
/// convolution: per output channel `s = gamma / sqrt(var + eps)`,
/// `w' = w * s` and `b' = beta - mean * s`. The fold is computed in f64.
pub(super) fn load_folded_conv(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    batch_norm_eps: f64,
    conv_vb: VarBuilder,
    norm_vb: VarBuilder,
) -> Result<FastConv2d, Error> {
    let err = |e| infer_err("load folded convolution", e);
    let weight = conv_vb
        .to_dtype(DType::F32)
        .get(
            (
                out_channels,
                in_channels / cfg.groups,
                kernel_size,
                kernel_size,
            ),
            "weight",
        )
        .map_err(err)?;
    let norm_vb = norm_vb.to_dtype(DType::F32);
    let norm = |name: &str| norm_vb.get(out_channels, name).map_err(err);
    let (weight, bias) = fold_batch_norm(
        &weight,
        &norm("weight")?,
        &norm("bias")?,
        &norm("running_mean")?,
        &norm("running_var")?,
        batch_norm_eps,
    )
    .infer("fold batch norm")?;
    let (device, dtype) = (conv_vb.device(), conv_vb.dtype());
    let place = |t: Tensor| {
        t.to_dtype(dtype)
            .and_then(|t| t.to_device(device))
            .map_err(err)
    };
    FastConv2d::new(Conv2d::new(place(weight)?, Some(place(bias)?), cfg))
}

/// Folds batch-norm statistics into a bias-free convolution weight, returning
/// the f64 CPU weight and bias.
fn fold_batch_norm(
    weight: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    mean: &Tensor,
    var: &Tensor,
    eps: f64,
) -> candle_core::Result<(Tensor, Tensor)> {
    let host = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F64);
    let scale = (host(gamma)? / (host(var)? + eps)?.sqrt()?)?;
    let channels = scale.dim(0)?;
    let folded = host(weight)?.broadcast_mul(&scale.reshape((channels, 1, 1, 1))?)?;
    let bias = (host(beta)? - (host(mean)? * &scale)?)?;
    Ok((folded, bias))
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

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::{BatchNormConfig, ModuleT};
    use std::collections::HashMap;

    #[test]
    fn half_convolution_folds_before_rounding_small_batch_norm_variance() -> candle_core::Result<()>
    {
        let device = Device::Cpu;
        // The variance rounds to zero in F16. Folding after conversion would
        // overstate this weight by sqrt(2).
        let mut weights = HashMap::new();
        weights.insert(
            "conv.weight".into(),
            Tensor::ones((1, 1, 1, 1), DType::F32, &device)?,
        );
        for (name, value) in [
            ("weight", 1e-4f32),
            ("bias", 0.),
            ("running_mean", 0.),
            ("running_var", 1e-8),
        ] {
            weights.insert(format!("norm.{name}"), Tensor::new(&[value], &device)?);
        }
        let vb = VarBuilder::from_tensors(weights, DType::F16, &device);
        let conv = load_folded_conv(
            1,
            1,
            1,
            Conv2dConfig::default(),
            1e-8,
            vb.pp("conv"),
            vb.pp("norm"),
        )
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let folded = conv.conv().weight();
        assert_eq!(folded.dtype(), DType::F16);
        let value = folded
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?[0];
        assert!((value - std::f32::consts::FRAC_1_SQRT_2).abs() < 5e-4);
        Ok(())
    }

    /// The folded convolution equals convolution then eval-mode batch norm,
    /// for plain and grouped (depthwise) convolutions.
    #[test]
    fn folded_convolution_matches_conv_then_batch_norm() -> candle_core::Result<()> {
        let device = Device::Cpu;
        for (in_channels, out_channels, groups, kernel) in [(6, 4, 1, 3), (8, 8, 8, 5)] {
            let mut tensors = HashMap::new();
            let weight = Tensor::randn(
                0f32,
                1.,
                (out_channels, in_channels / groups, kernel, kernel),
                &device,
            )?;
            tensors.insert("conv.weight".to_string(), weight.clone());
            tensors.insert(
                "norm.weight".to_string(),
                Tensor::rand(0.5f32, 1.5, out_channels, &device)?,
            );
            tensors.insert(
                "norm.bias".to_string(),
                Tensor::randn(0f32, 1., out_channels, &device)?,
            );
            tensors.insert(
                "norm.running_mean".to_string(),
                Tensor::randn(0f32, 1., out_channels, &device)?,
            );
            tensors.insert(
                "norm.running_var".to_string(),
                Tensor::rand(0.5f32, 2., out_channels, &device)?,
            );
            let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
            let cfg = Conv2dConfig {
                padding: kernel / 2,
                groups,
                ..Default::default()
            };
            let folded = load_folded_conv(
                in_channels,
                out_channels,
                kernel,
                cfg,
                1e-5,
                vb.pp("conv"),
                vb.pp("norm"),
            )
            .unwrap();
            let norm = candle_nn::batch_norm(
                out_channels,
                BatchNormConfig {
                    eps: 1e-5,
                    ..Default::default()
                },
                vb.pp("norm"),
            )?;
            let x = Tensor::randn(0f32, 1., (1, in_channels, 9, 7), &device)?;
            let reference = norm.forward_t(&Conv2d::new(weight, None, cfg).forward(&x)?, false)?;
            let max_abs = |t: &Tensor| -> candle_core::Result<f32> {
                t.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
            };
            // Relative to the output magnitude: f32 rounding of the two orders.
            let diff =
                max_abs(&(folded.forward(&x)? - &reference)?)? / max_abs(&reference)?.max(1.);
            assert!(
                diff < 1e-5,
                "groups {groups}: folded convolution off by {diff}"
            );
        }
        Ok(())
    }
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
