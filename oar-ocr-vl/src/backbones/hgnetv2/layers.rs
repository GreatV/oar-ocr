//! Folded convolutions and activations used by HGNetV2 and its heads.
use super::{FastConv2d, infer_err};
use crate::error::Error;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};

/// The activations these checkpoints use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activation {
    Identity,
    Relu,
    Silu,
    Gelu,
}

impl Activation {
    pub(crate) fn forward(self, x: &Tensor) -> candle_core::Result<Tensor> {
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
pub(crate) fn load_folded_conv(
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
    .map_err(err)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::{BatchNormConfig, Module, ModuleT};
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
