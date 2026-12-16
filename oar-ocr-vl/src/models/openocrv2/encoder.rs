//! SVTRv2 visual encoder shared by the two recognition architectures.
use crate::api::error::Result;
use crate::backbones::hgnetv2::{FastConv2d, load_folded_conv};
use candle_core::{D, Device, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, LayerNorm, Linear, Module, RmsNorm, VarBuilder, conv2d, linear,
    linear_no_bias, rms_norm, rotary_emb::rope_i,
};

pub(super) struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    pub(super) fn load(d: usize, v: VarBuilder) -> Result<Self> {
        let hidden = match d {
            256 => 640,
            _ => 1024,
        };
        Ok(Self {
            gate: linear_no_bias(d, hidden, v.pp("w1"))?,
            up: linear_no_bias(d, hidden, v.pp("w3"))?,
            down: linear_no_bias(hidden, d, v.pp("w2"))?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok((x.apply(&self.gate)?.silu()? * x.apply(&self.up)?)?.apply(&self.down)?)
    }
}

pub(super) struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    // All heads have width 32. The encoder splits pairs evenly between row
    // and column coordinates, while decoder pairs use the token position.
    pub(super) fn new(len: usize, width: Option<usize>, device: &Device) -> Result<Self> {
        let mut angles = Vec::with_capacity(len * 16);
        for pos in 0..len {
            for pair in 0..16 {
                let (coord, i, n) = match width {
                    Some(w) => (if pair < 8 { pos / w } else { pos % w }, pair % 8, 8),
                    None => (pos, pair, 16),
                };
                angles.push(coord as f32 / 10000f32.powf(i as f32 / n as f32));
            }
        }
        let angles = Tensor::from_vec(angles, (len, 16), device)?;
        Ok(Self {
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }

    pub(super) fn at(&self, pos: usize) -> Result<Self> {
        Ok(Self {
            cos: self.cos.narrow(0, pos, 1)?,
            sin: self.sin.narrow(0, pos, 1)?,
        })
    }

    pub(super) fn qkv(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, n, d) = x.dims3()?;
        let parts = x
            .reshape((b, n, 3, d / 96, 32))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        let rotate = |i| rope_i(&parts.get(i)?, &self.cos, &self.sin);
        Ok((rotate(0)?, rotate(1)?, parts.get(2)?))
    }
}

pub(super) fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let logits = (q.matmul(&k.t()?)? / 32f64.sqrt())?;
    let weights = candle_nn::ops::softmax_last_dim(&logits)?;
    Ok(weights
        .matmul(v)?
        .transpose(1, 2)?
        .contiguous()?
        .flatten_from(2)?)
}

struct Global {
    norm1: RmsNorm,
    qkv: Linear,
    proj: Linear,
    norm2: RmsNorm,
    mlp: Mlp,
}

impl Global {
    fn load(d: usize, v: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: rms_norm(d, 1e-6, v.pp("norm1"))?,
            qkv: linear(d, 3 * d, v.pp("qkv"))?,
            proj: linear(d, d, v.pp("proj"))?,
            norm2: rms_norm(d, 1e-6, v.pp("norm2"))?,
            mlp: Mlp::load(d, v.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor, rotary: &Rotary) -> Result<Tensor> {
        let (q, k, v) = rotary.qkv(&x.apply(&self.norm1)?.apply(&self.qkv)?)?;
        let x = (x + attention(&q, &k, &v)?.apply(&self.proj)?)?;
        Ok((&x + self.mlp.forward(&x.apply(&self.norm2)?)?)?)
    }
}

struct ConvBlock {
    depthwise: FastConv2d,
    norm: LayerNorm,
    up: Linear,
    down: Linear,
}

impl ConvBlock {
    fn load(d: usize, v: VarBuilder) -> Result<Self> {
        let config = Conv2dConfig {
            groups: d,
            padding: 3,
            ..Default::default()
        };
        Ok(Self {
            depthwise: FastConv2d::new(conv2d(d, d, 7, config, v.pp("dwconv"))?)?,
            norm: candle_nn::layer_norm(d, 1e-6, v.pp("norm"))?,
            up: linear(d, 4 * d, v.pp("pw1"))?,
            down: linear(4 * d, d, v.pp("pw2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let y = self
            .depthwise
            .forward(x)?
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((b, h * w, c))?
            .apply(&self.norm)?
            .apply(&self.up)?
            .gelu_erf()?
            .apply(&self.down)?;
        Ok((x + y.reshape((b, h, w, c))?.permute((0, 3, 1, 2))?)?)
    }
}

struct Stage {
    local: Vec<ConvBlock>,
    global: Vec<Global>,
    down: Option<(Conv2d, RmsNorm, usize)>,
}

impl Stage {
    fn load(d: usize, next: Option<(usize, usize)>, local: usize, v: VarBuilder) -> Result<Self> {
        let block = |i: usize| v.pp("blocks").pp(i);
        let down = if let Some((out, row_stride)) = next {
            let v = v.pp("downsample");
            Some((
                conv2d(
                    d,
                    out,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    v.pp("conv"),
                )?,
                rms_norm(out, 1e-6, v.pp("norm"))?,
                row_stride,
            ))
        } else {
            None
        };
        Ok(Self {
            local: (0..local)
                .map(|i| ConvBlock::load(d, block(i)))
                .collect::<Result<_>>()?,
            global: (local..6)
                .map(|i| Global::load(d, block(i)))
                .collect::<Result<_>>()?,
            down,
        })
    }

    fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for block in &self.local {
            x = block.forward(&x)?;
        }
        if !self.global.is_empty() {
            let (b, c, h, w) = x.dims4()?;
            let rotary = Rotary::new(h * w, Some(w), x.device())?;
            x = x.flatten_from(2)?.transpose(1, 2)?.contiguous()?;
            for block in &self.global {
                x = block.forward(&x, &rotary)?;
            }
            x = x.transpose(1, 2)?.reshape((b, c, h, w))?.contiguous()?;
        }
        if let Some((conv, norm, row_stride)) = &self.down {
            x = x.apply(conv)?;
            // The second transition has stride (2,1). Candle's convolution
            // has a scalar stride, so retain every other output row.
            if *row_stride > 1 {
                let h = x.dim(2)?;
                let rows = Tensor::arange_step(0u32, h as u32, *row_stride as u32, x.device())?;
                x = x.index_select(&rows, 2)?;
            }
            x = x
                .permute((0, 2, 3, 1))?
                .contiguous()?
                .apply(norm)?
                .permute((0, 3, 1, 2))?
                .contiguous()?;
        }
        Ok(x)
    }
}

pub(super) struct Encoder {
    stem: [FastConv2d; 2],
    stages: [Stage; 3],
    pool: Option<Linear>,
}

impl Encoder {
    pub(super) fn load(v: VarBuilder, ctc: bool) -> Result<Self> {
        let stem = |i: usize, input, output| {
            let v = v.pp("pope").pp(i);
            load_folded_conv(
                input,
                output,
                3,
                Conv2dConfig {
                    stride: 2,
                    padding: 1,
                    ..Default::default()
                },
                1e-5,
                v.pp("conv"),
                v.pp("norm"),
            )
        };
        let stages = v.pp("stages");
        Ok(Self {
            stem: [stem(0, 3, 64)?, stem(1, 64, 128)?],
            stages: [
                Stage::load(128, Some((256, 1)), 6, stages.pp(0))?,
                Stage::load(256, Some((384, 2)), 2, stages.pp(1))?,
                Stage::load(384, None, 0, stages.pp(2))?,
            ],
            pool: if ctc {
                Some(linear_no_bias(
                    384,
                    256,
                    v.pp("last_stage_layer.last_conv"),
                )?)
            } else {
                None
            },
        })
    }

    pub(super) fn forward(&self, images: &Tensor) -> Result<Tensor> {
        let mut x = images.clone();
        for conv in &self.stem {
            x = x.apply(conv)?.gelu_erf()?;
        }
        for stage in &self.stages {
            x = stage.forward(x)?;
        }
        if let Some(pool) = &self.pool {
            let x = x.mean(2)?.transpose(1, 2)?.contiguous()?.apply(pool)?;
            let gate = ((&x + 3.)?.clamp(0f32, 6f32)? / 6.)?;
            Ok((x * gate)?)
        } else {
            Ok(x.flatten_from(D::Minus2)?.transpose(1, 2)?.contiguous()?)
        }
    }
}
