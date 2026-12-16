//! RT-DETR hybrid encoder: AIFI on the coarsest level, then a top-down FPN and
//! a bottom-up PAN over the projected backbone features.
//!
//! Ported from `transformers/models/rt_detr/modeling_rt_detr.py`
//! (`RTDetrHybridEncoder` and friends). The checkpoints store the AIFI stack
//! under `model.encoder.encoder.*`, which is the name used here.

use super::config::PpDocLayoutConfig;
use super::err::{InferenceResult, infer_err};
use super::layers::{Activation, ConvNormLayer};
use super::layers::{FeedForward, SelfAttention};
use super::mask_head::MaskFeatureHead;
use crate::backbones::hgnetv2::FastConv2d;
use crate::error::Error;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, LayerNorm, Module, VarBuilder, layer_norm};

/// One post-norm transformer encoder layer.
#[derive(Debug)]
struct EncoderLayer {
    self_attn: SelfAttention,
    self_attn_layer_norm: LayerNorm,
    ffn: FeedForward,
}

impl EncoderLayer {
    fn load(cfg: &PpDocLayoutConfig, vb: VarBuilder) -> Result<Self, Error> {
        let hidden = cfg.encoder_hidden_dim;
        Ok(Self {
            self_attn: SelfAttention::load(
                hidden,
                cfg.encoder_attention_heads,
                vb.pp("self_attn"),
            )?,
            self_attn_layer_norm: layer_norm(
                hidden,
                cfg.layer_norm_eps,
                vb.pp("self_attn_layer_norm"),
            )
            .infer("load encoder self_attn_layer_norm")?,
            ffn: FeedForward::load(
                hidden,
                cfg.encoder_ffn_dim,
                cfg.layer_norm_eps,
                &cfg.encoder_activation_function,
                vb.clone(),
            )?,
        })
    }

    fn forward(&self, hidden: &Tensor, position: Option<&Tensor>) -> Result<Tensor, Error> {
        let query_key = match position {
            Some(pos) => hidden.broadcast_add(pos).infer("encoder position add")?,
            None => hidden.clone(),
        };
        let attn = self
            .self_attn
            .forward(hidden, &query_key)
            .infer("encoder self-attention")?;
        let hidden = (hidden + attn).infer("encoder attention residual")?;
        let hidden = self
            .self_attn_layer_norm
            .forward(&hidden)
            .infer("encoder attention norm")?;

        self.ffn.forward(&hidden)
    }
}

/// Attention-based intra-scale feature interaction over a single feature map.
#[derive(Debug)]
struct AifiLayer {
    layers: Vec<EncoderLayer>,
    embed_dim: usize,
    temperature: f64,
    /// Position embedding for the map size of the fixed 800x800 input.
    cached_position: Option<((usize, usize), Tensor)>,
}

impl AifiLayer {
    /// `side` is the expected square map size, `800 / stride`.
    fn load(cfg: &PpDocLayoutConfig, side: usize, vb: VarBuilder) -> Result<Self, Error> {
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            layers.push(EncoderLayer::load(cfg, layers_vb.pp(i))?);
        }
        let cached = sine_position_embedding(
            side,
            side,
            cfg.encoder_hidden_dim,
            cfg.positional_encoding_temperature,
            vb.device(),
            vb.dtype(),
        )?;
        Ok(Self {
            layers,
            embed_dim: cfg.encoder_hidden_dim,
            temperature: cfg.positional_encoding_temperature,
            cached_position: Some(((side, side), cached)),
        })
    }

    fn forward(&self, feature_map: &Tensor) -> Result<Tensor, Error> {
        let (batch, channels, height, width) = feature_map.dims4().infer("aifi input shape")?;
        let mut hidden = feature_map
            .flatten_from(2)
            .and_then(|t| t.permute((0, 2, 1)))
            .and_then(|t| t.contiguous())
            .infer("aifi flatten")?;

        let position = match &self.cached_position {
            Some((size, position))
                if *size == (height, width)
                    && position.dtype() == feature_map.dtype()
                    && position.device().same_device(feature_map.device()) =>
            {
                position.clone()
            }
            _ => sine_position_embedding(
                height,
                width,
                self.embed_dim,
                self.temperature,
                feature_map.device(),
                feature_map.dtype(),
            )?,
        };

        for layer in &self.layers {
            hidden = layer.forward(&hidden, Some(&position))?;
        }

        hidden
            .permute((0, 2, 1))
            .and_then(|t| t.reshape((batch, channels, height, width)))
            .and_then(|t| t.contiguous())
            .infer("aifi reshape")
    }
}

/// 2D sinusoidal position embedding laid out as `[sin_h | cos_h | sin_w |
/// cos_w]` in row-major (height-outer) order, shaped `(1, height*width, dim)`.
fn sine_position_embedding(
    height: usize,
    width: usize,
    embed_dim: usize,
    temperature: f64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor, Error> {
    if !embed_dim.is_multiple_of(4) {
        return Err(Error::Config {
            message: format!("PP-DocLayout: encoder_hidden_dim {embed_dim} must be divisible by 4"),
        });
    }
    let pos_dim = embed_dim / 4;
    // Torch builds these in f64 before casting, so do the same to stay
    // bit-comparable at the tail frequencies.
    let omega: Vec<f64> = (0..pos_dim)
        .map(|i| 1.0 / temperature.powf(i as f64 / pos_dim as f64))
        .collect();

    let mut data = vec![0f64; height * width * embed_dim];
    for h in 0..height {
        for w in 0..width {
            let base = (h * width + w) * embed_dim;
            for (k, &om) in omega.iter().enumerate() {
                let ph = h as f64 * om;
                let pw = w as f64 * om;
                data[base + k] = ph.sin();
                data[base + pos_dim + k] = ph.cos();
                data[base + 2 * pos_dim + k] = pw.sin();
                data[base + 3 * pos_dim + k] = pw.cos();
            }
        }
    }

    // Build and downcast on CPU: Metal has no F64, so materializing the f64
    // table on the target device fails there. Casting before upload keeps the
    // values identical on every backend.
    Tensor::from_vec(data, (1, height * width, embed_dim), &Device::Cpu)
        .and_then(|t| t.to_dtype(dtype))
        .and_then(|t| t.to_device(device))
        .infer("build position embedding")
}

/// RepVGG block: a 3x3 and a 1x1 branch summed, then activated.
///
/// Both branches are linear once their batch norms are folded, so they are
/// re-parameterized at load time into one 3x3 convolution: the 1x1 kernel is
/// added to the centre tap and the biases are summed.
#[derive(Debug)]
struct RepVggBlock {
    conv: FastConv2d,
    activation: Activation,
}

impl RepVggBlock {
    fn load(cfg: &PpDocLayoutConfig, vb: VarBuilder) -> Result<Self, Error> {
        let hidden = (cfg.encoder_hidden_dim as f64 * cfg.hidden_expansion) as usize;
        let branch = |kernel, name: &str| {
            ConvNormLayer::load(
                hidden,
                hidden,
                kernel,
                1,
                None,
                Activation::Identity,
                cfg.batch_norm_eps,
                vb.pp(name),
            )
        };
        let conv1 = branch(3, "conv1")?;
        let conv2 = branch(1, "conv2")?;
        Self::reparameterize(&conv1, &conv2, Activation::parse(&cfg.activation_function)?)
    }

    /// Merges the 3x3 and 1x1 branches into one 3x3 convolution.
    fn reparameterize(
        conv3x3: &ConvNormLayer,
        conv1x1: &ConvNormLayer,
        activation: Activation,
    ) -> Result<Self, Error> {
        let err = |e| infer_err("repvgg re-parameterization", e);
        let (a, b) = (conv3x3.conv(), conv1x1.conv());
        let centred = b
            .weight()
            .pad_with_zeros(2, 1, 1)
            .and_then(|t| t.pad_with_zeros(3, 1, 1))
            .map_err(err)?;
        let weight = (a.weight() + centred).map_err(err)?;
        let bias = match (a.bias(), b.bias()) {
            (Some(x), Some(y)) => Some((x + y).map_err(err)?),
            (x, y) => x.or(y).cloned(),
        };
        Ok(Self {
            conv: FastConv2d::new(Conv2d::new(weight, bias, *a.config()))?,
            activation,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        self.conv
            .forward_with_act(x, self.activation)
            .infer("repvgg convolution")
    }
}

/// Cross-stage-partial layer with three RepVGG bottlenecks.
#[derive(Debug)]
struct CspRepLayer {
    conv1: ConvNormLayer,
    conv2: ConvNormLayer,
    bottlenecks: Vec<RepVggBlock>,
}

impl CspRepLayer {
    const NUM_BLOCKS: usize = 3;

    fn load(cfg: &PpDocLayoutConfig, vb: VarBuilder) -> Result<Self, Error> {
        let in_channels = cfg.encoder_hidden_dim * 2;
        let out_channels = cfg.encoder_hidden_dim;
        let hidden = (out_channels as f64 * cfg.hidden_expansion) as usize;
        if hidden != out_channels {
            return Err(Error::Config {
                message: "PP-DocLayout: hidden_expansion != 1.0 is not supported".to_string(),
            });
        }
        let activation = Activation::parse(&cfg.activation_function)?;
        let bottlenecks_vb = vb.pp("bottlenecks");
        let mut bottlenecks = Vec::with_capacity(Self::NUM_BLOCKS);
        for i in 0..Self::NUM_BLOCKS {
            bottlenecks.push(RepVggBlock::load(cfg, bottlenecks_vb.pp(i))?);
        }
        let project = |name: &str| {
            ConvNormLayer::load(
                in_channels,
                hidden,
                1,
                1,
                None,
                activation,
                cfg.batch_norm_eps,
                vb.pp(name),
            )
        };
        Ok(Self {
            conv1: project("conv1")?,
            conv2: project("conv2")?,
            bottlenecks,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let mut branch = self.conv1.forward(x)?;
        for block in &self.bottlenecks {
            branch = block.forward(&branch)?;
        }
        let other = self.conv2.forward(x)?;
        (branch + other).infer("csp merge")
    }
}

/// The full hybrid encoder.
#[derive(Debug)]
pub(super) struct HybridEncoder {
    aifi: Vec<AifiLayer>,
    encode_proj_layers: Vec<usize>,
    fpn: Vec<(ConvNormLayer, CspRepLayer)>,
    pan: Vec<(ConvNormLayer, CspRepLayer)>,
    mask_head: Option<MaskFeatureHead>,
}

impl HybridEncoder {
    /// `with_mask_head` loads the V3 mask branch.
    pub(super) fn load(
        cfg: &PpDocLayoutConfig,
        with_mask_head: bool,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let num_stages = cfg.encoder_in_channels.len().saturating_sub(1);
        let hidden = cfg.encoder_hidden_dim;
        let activation = Activation::parse(&cfg.activation_function)?;

        // Upstream calls this stack `aifi`; the checkpoints store it as
        // `encoder`, which is the name we have to load from.
        let aifi_vb = vb.pp("encoder");
        let mut aifi = Vec::with_capacity(cfg.encode_proj_layers.len());
        let strides = cfg.strides();
        for (i, &level) in cfg.encode_proj_layers.iter().enumerate() {
            let stride = strides.get(level).copied().unwrap_or(32);
            let side = super::processing::INPUT_SIZE as usize / stride;
            aifi.push(AifiLayer::load(cfg, side, aifi_vb.pp(i))?);
        }

        let stages = |convs: &str, blocks: &str, kernel, stride| {
            (0..num_stages)
                .map(|i| {
                    Ok((
                        ConvNormLayer::load(
                            hidden,
                            hidden,
                            kernel,
                            stride,
                            None,
                            activation,
                            cfg.batch_norm_eps,
                            vb.pp(convs).pp(i),
                        )?,
                        CspRepLayer::load(cfg, vb.pp(blocks).pp(i))?,
                    ))
                })
                .collect::<Result<Vec<_>, Error>>()
        };

        Ok(Self {
            aifi,
            encode_proj_layers: cfg.encode_proj_layers.clone(),
            fpn: stages("lateral_convs", "fpn_blocks", 1, 1)?,
            pan: stages("downsample_convs", "pan_blocks", 3, 2)?,
            mask_head: with_mask_head
                .then(|| MaskFeatureHead::load(cfg, vb.clone()))
                .transpose()?,
        })
    }

    /// Runs the V3 mask branch over the fused levels, if this encoder has one.
    pub(super) fn mask_features(
        &self,
        pan: &[Tensor],
        x4: &Tensor,
    ) -> Result<Option<Tensor>, Error> {
        self.mask_head
            .as_ref()
            .map(|head| head.forward(pan, x4))
            .transpose()
    }

    /// Fuses the projected backbone features, returning one map per level in
    /// fine-to-coarse order.
    pub(super) fn forward(&self, features: &[Tensor]) -> Result<Vec<Tensor>, Error> {
        let mut features = features.to_vec();
        for (i, &level) in self.encode_proj_layers.iter().enumerate() {
            let Some(feature) = features.get(level) else {
                return Err(Error::Config {
                    message: format!(
                        "PP-DocLayout: encode_proj_layers references level {level} but only \
                         {} feature levels are available",
                        features.len()
                    ),
                });
            };
            features[level] = self.aifi[i].forward(feature)?;
        }

        let num_stages = self.fpn.len();
        let mut fpn = vec![features[features.len() - 1].clone()];
        for (idx, (lateral, block)) in self.fpn.iter().enumerate() {
            let backbone_feature = &features[num_stages - idx - 1];
            let top = lateral.forward(&fpn[fpn.len() - 1])?;
            let last = fpn.len() - 1;
            fpn[last] = top.clone();

            let (_, _, height, width) = top.dims4().infer("fpn upsample shape")?;
            let upsampled = top
                .upsample_nearest2d(height * 2, width * 2)
                .infer("fpn upsample")?;
            let fused = Tensor::cat(&[&upsampled, backbone_feature], 1).infer("fpn concat")?;
            fpn.push(block.forward(&fused)?);
        }
        fpn.reverse();

        let mut pan = vec![fpn[0].clone()];
        for (idx, (downsample, block)) in self.pan.iter().enumerate() {
            let downsampled = downsample.forward(&pan[pan.len() - 1])?;
            let fused = Tensor::cat(&[&downsampled, &fpn[idx + 1]], 1).infer("pan concat")?;
            pan.push(block.forward(&fused)?);
        }

        Ok(pan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// The re-parameterized block equals the activated sum of its two
    /// folded branches.
    #[test]
    fn repvgg_reparameterization_matches_the_two_branches() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let channels = 6;
        let mut tensors = HashMap::new();
        for (branch, kernel) in [("conv1", 3), ("conv2", 1)] {
            tensors.insert(
                format!("{branch}.conv.weight"),
                Tensor::randn(0f32, 1., (channels, channels, kernel, kernel), &device)?,
            );
            for (name, low, high) in [
                ("weight", 0.5f32, 1.5f32),
                ("bias", -1., 1.),
                ("running_mean", -1., 1.),
                ("running_var", 0.5, 2.),
            ] {
                tensors.insert(
                    format!("{branch}.norm.{name}"),
                    Tensor::rand(low, high, channels, &device)?,
                );
            }
        }
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let load = |name: &str, kernel: usize, padding: usize| {
            ConvNormLayer::load(
                channels,
                channels,
                kernel,
                1,
                Some(padding),
                Activation::Identity,
                1e-5,
                vb.pp(name),
            )
            .unwrap()
        };
        let (conv1, conv2) = (load("conv1", 3, 1), load("conv2", 1, 0));
        let block = RepVggBlock::reparameterize(&conv1, &conv2, Activation::Silu).unwrap();
        let x = Tensor::randn(0f32, 1., (1, channels, 8, 5), &device)?;
        let reference = (conv1.forward(&x).unwrap() + conv2.forward(&x).unwrap())?.silu()?;
        let max_abs = |t: &Tensor| -> candle_core::Result<f32> {
            t.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
        };
        let diff =
            max_abs(&(block.forward(&x).unwrap() - &reference)?)? / max_abs(&reference)?.max(1.);
        assert!(diff < 1e-5, "re-parameterized block off by {diff}");
        Ok(())
    }
}
