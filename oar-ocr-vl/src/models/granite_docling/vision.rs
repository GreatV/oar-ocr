use super::config::VisionConfig;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::runtime::layers::ParallelLinear;
use crate::runtime::layers::linear_forward;
use crate::runtime::{
    attention::global_vision_attention,
    tensor::{gelu_tanh, merge_heads},
};
use candle_core::{Result, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, LayerNorm, Linear, Module, VarBuilder, conv2d, layer_norm, linear,
    linear_no_bias,
};

struct Layer {
    input: LayerNorm,
    post: LayerNorm,
    qkv: VisionQkv,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
}

enum VisionQkv {
    Separate([Linear; 3]),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Packed(ParallelLinear<3>),
}

impl VisionQkv {
    fn load(d: usize, attn: VarBuilder) -> Result<Self> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if attn.device().is_metal()
            && matches!(
                attn.dtype(),
                candle_core::DType::F16 | candle_core::DType::BF16
            )
        {
            return ParallelLinear::load_with_bias(
                d,
                [("q_proj", d), ("k_proj", d), ("v_proj", d)],
                true,
                attn,
            )
            .map(Self::Packed);
        }
        let project = |name| linear(d, d, attn.pp(name));
        Ok(Self::Separate([
            project("q_proj")?,
            project("k_proj")?,
            project("v_proj")?,
        ]))
    }

    fn heads(&self, x: &Tensor, heads: usize) -> Result<[Tensor; 3]> {
        let (b, s, d) = x.dims3()?;
        let dim = d / heads;
        match self {
            Self::Separate([q, k, v]) => {
                let project = |p: &Linear| {
                    p.forward(x)?
                        .reshape((b, s, heads, dim))?
                        .transpose(1, 2)?
                        .contiguous()
                };
                Ok([project(q)?, project(k)?, project(v)?])
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Packed(qkv) => {
                let projected = qkv.forward_packed(x)?.reshape((b, s, 3, heads, dim))?;
                let packed = match crate::runtime::metal::ops::try_pack_qkv(&projected, None, None)
                {
                    Some(result) => result?,
                    None => projected.permute((2, 0, 3, 1, 4))?.contiguous()?,
                };
                Ok([packed.get(0)?, packed.get(1)?, packed.get(2)?])
            }
        }
    }
}

impl Layer {
    fn load(cfg: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let attn = vb.pp("self_attn");
        Ok(Self {
            input: layer_norm(d, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            post: layer_norm(d, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            qkv: VisionQkv::load(d, attn.clone())?,
            out: linear(d, d, attn.pp("out_proj"))?,
            fc1: linear(d, cfg.intermediate_size, vb.pp("mlp.fc1"))?,
            fc2: linear(cfg.intermediate_size, d, vb.pp("mlp.fc2"))?,
            heads: cfg.num_attention_heads,
        })
    }
    fn mlp_hidden(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(activated) = crate::runtime::metal::ops::try_linear_gelu(
            &self.fc1,
            x,
            crate::runtime::metal::ops::GeluMetal::Tanh,
        ) {
            return activated;
        }
        gelu_tanh(&self.fc1.forward(x)?)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let norm = self.input.forward(x)?;
        let [q, k, v] = self.qkv.heads(&norm, self.heads)?;
        let attn = merge_heads(&global_vision_attention(&q, &k, &v)?, x.shape().clone())?;
        let x = (x + linear_forward(&self.out, &attn)?)?;
        let mid = self.mlp_hidden(&self.post.forward(&x)?)?;
        x + linear_forward(&self.fc2, &mid)?
    }
}

struct Merger {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}
pub(super) struct Vision {
    patch: Conv2d,
    position: Tensor,
    layers: Vec<Layer>,
    post: LayerNorm,
    taps: Vec<usize>,
    input: LayerNorm,
    projection: Linear,
    position_2d: Tensor,
    mergers: Vec<Merger>,
    mid: LayerNorm,
    fc2: Linear,
    out: LayerNorm,
}

fn shuffle(x: &Tensor) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let side = s.isqrt();
    x.reshape((b, side, side / 2, d * 2))?
        .transpose(1, 2)?
        .reshape((b, side / 2, side / 2, d * 4))?
        .transpose(1, 2)?
        .reshape((b, s / 4, d * 4))
}
fn position_2d(side: usize, d: usize, vb: &VarBuilder) -> Result<Tensor> {
    let quarter = d / 4;
    let mut values = Vec::with_capacity(side * side * d);
    for y in 0..side {
        for x in 0..side {
            for pos in [x, y] {
                for cosine in [false, true] {
                    for i in 0..quarter {
                        let angle = pos as f64 * 10000f64.powf(-(i as f64) / quarter as f64);
                        values.push(if cosine { angle.cos() } else { angle.sin() } as f32);
                    }
                }
            }
        }
    }
    Tensor::from_vec(values, (side * side, d), vb.device())?.to_dtype(vb.dtype())
}
impl Vision {
    pub fn load(c: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        let d = c.hidden_size;
        let o = c.out_hidden_size;
        let em = vb.pp("embeddings");
        let side = c.image_size / c.patch_size;
        let con = vb.pp("connector");
        let coarse = con.pp("coarse");
        let mut mergers = Vec::new();
        for i in 0..c.deepstack_visual_indexes.len() {
            let vb = coarse.pp("deepstack_mergers").pp(i);
            mergers.push(Merger {
                norm: layer_norm(4 * d, 1e-5, vb.pp("layer_norm"))?,
                fc1: linear(4 * d, o, vb.pp("linear_1"))?,
                fc2: linear(o, o, vb.pp("linear_2"))?,
            });
        }
        Ok(Self {
            patch: conv2d(
                3,
                d,
                c.patch_size,
                Conv2dConfig {
                    stride: c.patch_size,
                    ..Default::default()
                },
                em.pp("patch_embedding"),
            )?,
            position: em
                .pp("position_embedding")
                .get((side * side, d), "weight")?,
            layers: (0..c.num_hidden_layers)
                .map(|i| Layer::load(c, vb.pp("encoder.layers").pp(i)))
                .collect::<Result<_>>()?,
            post: layer_norm(d, c.layer_norm_eps, vb.pp("post_layernorm"))?,
            taps: c.deepstack_visual_indexes.clone(),
            input: layer_norm(d, 1e-5, con.pp("ln_in"))?,
            projection: linear_no_bias(4 * d, o, coarse.pp("projection"))?,
            position_2d: position_2d(side / 2, o, &vb)?,
            mergers,
            mid: layer_norm(o, 1e-5, con.pp("ln_mid"))?,
            fc2: linear_no_bias(o, o, con.pp("mlp_fc2"))?,
            out: layer_norm(o, 1e-5, con.pp("ln_out"))?,
        })
    }
    pub fn forward(&self, pixels: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let mut x = self
            .patch
            .forward(pixels)?
            .flatten_from(2)?
            .transpose(1, 2)?
            .broadcast_add(&self.position)?;
        let mut deep = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x)?;
            if self.taps.get(deep.len()) == Some(&i) {
                let merger = &self.mergers[deep.len()];
                let tap = merger.norm.forward(&shuffle(&x)?)?;
                deep.push(
                    linear_forward(&merger.fc2, &linear_forward(&merger.fc1, &tap)?.gelu_erf()?)?
                        .flatten(0, 1)?,
                );
            }
        }
        let x = self.input.forward(&self.post.forward(&x)?)?;
        let x =
            linear_forward(&self.projection, &shuffle(&x)?)?.broadcast_add(&self.position_2d)?;
        let x = linear_forward(&self.fc2, &self.mid.forward(&x)?.gelu_erf()?)?;
        Ok((self.out.forward(&x)?.flatten(0, 1)?, deep))
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use super::*;
    use crate::runtime::metal::float_bits;
    use candle_core::{DType, Device};

    #[test]
    fn packed_vision_heads_match_separate_projections() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let (d, heads) = (64, 4);
        for dtype in [DType::F16, DType::BF16] {
            let fixture = |len: usize, step: usize| {
                let values = (0..len)
                    .map(|i| ((i * step % 251) as f32 - 125.) / 211.)
                    .collect();
                Tensor::from_vec(values, len, &dev)?.to_dtype(dtype)
            };
            let w = fixture(3 * d * d, 23)?.reshape((3 * d, d))?;
            let bias = fixture(3 * d, 41)?;
            let part = |i| -> Result<Linear> {
                Ok(Linear::new(
                    w.narrow(0, i * d, d)?,
                    Some(bias.narrow(0, i * d, d)?),
                ))
            };
            let separate = VisionQkv::Separate([part(0)?, part(1)?, part(2)?]);
            let packed = VisionQkv::Packed(ParallelLinear::from_fused(
                Linear::new(w, Some(bias)),
                [d; 3],
            ));
            for shape in [(1, 17, d), (2, 65, d)] {
                let input = fixture(shape.0 * shape.1 * d, 59)?.reshape(shape)?;
                let want = separate.heads(&input, heads)?;
                let got = packed.heads(&input, heads)?;
                for (got, want) in got.iter().zip(&want) {
                    assert_eq!(got.dims(), [shape.0, heads, shape.1, d / heads]);
                    assert_eq!(float_bits(got)?, float_bits(want)?);
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[test]
fn tile_batch_preserves_visual_tokens_and_connector_taps() -> Result<()> {
    use crate::runtime::metal::vision_fixture::weights;
    use candle_core::{DType, Device};
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let cfg = VisionConfig {
        image_size: 32,
        patch_size: 4,
        scale_factor: 2,
        hidden_size: 64,
        out_hidden_size: 64,
        num_attention_heads: 1,
        intermediate_size: 96,
        num_hidden_layers: 2,
        use_fine_route: false,
        layer_norm_eps: 1e-6,
        deepstack_visual_indexes: vec![0, 1],
    };
    let vb = weights(DType::F16, &device);
    let tower = Vision::load(&cfg, vb.clone())?;
    let pixels = vb.get((3, 3, 32, 32), "pixels")?;
    let (vis, taps) = tower.forward(&pixels)?;
    for tile in 0..3 {
        let (reference, refs) = tower.forward(&pixels.narrow(0, tile, 1)?)?;
        assert_eq!(refs.len(), taps.len());
        for (actual, expected) in std::iter::once(&vis)
            .chain(&taps)
            .zip(std::iter::once(&reference).chain(&refs))
        {
            let rows = expected.dim(0)?;
            let delta = (actual.narrow(0, tile * rows, rows)?.to_dtype(DType::F32)?
                - expected.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
            assert!(delta < 1e-2, "tile {tile} error {delta}");
        }
    }
    Ok(())
}
