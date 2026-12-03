//! Small building blocks shared by the PP-DocLayout encoder and decoder.

use super::dw_conv2d::FastConv2d;
use super::err::infer_err;
use crate::error::Error;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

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
        match self {
            Self::Identity => Ok(x.clone()),
            Self::Relu => x.relu().map_err(|e| infer_err("relu", e)),
            Self::Silu => x.silu().map_err(|e| infer_err("silu", e)),
            Self::Gelu => x.gelu_erf().map_err(|e| infer_err("gelu", e)),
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
    let norm = |name: &str| norm_vb.get(out_channels, name).map_err(err);
    let (weight, bias) = fold_batch_norm(
        &weight,
        &norm("weight")?,
        &norm("bias")?,
        &norm("running_mean")?,
        &norm("running_var")?,
        batch_norm_eps,
    )?;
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
) -> Result<(Tensor, Tensor), Error> {
    let err = |e| infer_err("fold batch norm", e);
    let host = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F64))
    };
    let scale = (host(gamma).map_err(err)?
        / (host(var).map_err(err)? + eps)
            .and_then(|t| t.sqrt())
            .map_err(err)?)
    .map_err(err)?;
    let channels = scale.dim(0).map_err(err)?;
    let folded = host(weight)
        .and_then(|w| w.broadcast_mul(&scale.reshape((channels, 1, 1, 1))?))
        .map_err(err)?;
    let bias = (host(beta).map_err(err)? - (host(mean).map_err(err)? * &scale).map_err(err)?)
        .map_err(err)?;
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
        let x = self
            .conv
            .forward(x)
            .map_err(|e| infer_err("conv-norm convolution", e))?;
        self.activation.apply(&x)
    }
}

/// `nn.Sequential(Conv2d(bias=False), BatchNorm2d)`, stored with numeric child
/// names in the checkpoints, with the batch norm folded into the convolution.
#[derive(Debug)]
pub(super) struct SequentialConvNorm {
    conv: FastConv2d,
}

impl SequentialConvNorm {
    pub(super) fn load(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        batch_norm_eps: f64,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let cfg = Conv2dConfig {
            padding: kernel_size.saturating_sub(1) / 2,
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
                vb.pp(0),
                vb.pp(1),
            )?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        self.conv
            .forward(x)
            .map_err(|e| infer_err("input projection convolution", e))
    }
}

/// Convolution, batch norm and activation stored under the `convolution` /
/// `normalization` names (`ResNetConvLayer` upstream), with the batch norm
/// folded into the convolution.
#[derive(Debug)]
pub(super) struct NamedConvNormLayer {
    conv: FastConv2d,
    activation: Activation,
}

impl NamedConvNormLayer {
    pub(super) fn load(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        activation: Activation,
        batch_norm_eps: f64,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let cfg = Conv2dConfig {
            padding: kernel_size.saturating_sub(1) / 2,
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
                vb.pp("convolution"),
                vb.pp("normalization"),
            )?,
            activation,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let x = self
            .conv
            .forward(x)
            .map_err(|e| infer_err("mask convolution", e))?;
        self.activation.apply(&x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::{BatchNormConfig, ModuleT};
    use std::collections::HashMap;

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
