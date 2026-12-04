use super::config::VisionConfig;
use crate::runtime::{attention::global_vision_attention, tensor::gelu_tanh};
use candle_core::{Result, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, LayerNorm, Linear, Module, VarBuilder, conv2d, layer_norm, linear,
    linear_no_bias,
};

struct Layer {
    input: LayerNorm,
    post: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
}
impl Layer {
    fn load(cfg: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let attn = vb.pp("self_attn");
        let project = |key| linear(d, d, attn.pp(key));
        Ok(Self {
            input: layer_norm(d, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            post: layer_norm(d, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            q: project("q_proj")?,
            k: project("k_proj")?,
            v: project("v_proj")?,
            out: project("out_proj")?,
            fc1: linear(d, cfg.intermediate_size, vb.pp("mlp.fc1"))?,
            fc2: linear(cfg.intermediate_size, d, vb.pp("mlp.fc2"))?,
            heads: cfg.num_attention_heads,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let norm = self.input.forward(x)?;
        let (b, s, d) = x.dims3()?;
        let project = |layer: &Linear| {
            layer
                .forward(&norm)?
                .reshape((b, s, self.heads, d / self.heads))?
                .transpose(1, 2)?
                .contiguous()
        };
        let attn =
            global_vision_attention(&project(&self.q)?, &project(&self.k)?, &project(&self.v)?)?
                .transpose(1, 2)?
                .reshape((b, s, d))?;
        let x = (x + self.out.forward(&attn)?)?;
        let mid = gelu_tanh(&self.fc1.forward(&self.post.forward(&x)?)?)?;
        x + self.fc2.forward(&mid)?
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
                    merger
                        .fc2
                        .forward(&merger.fc1.forward(&tap)?.gelu_erf()?)?
                        .flatten(0, 1)?,
                );
            }
        }
        let x = self.input.forward(&self.post.forward(&x)?)?;
        let x = self
            .projection
            .forward(&shuffle(&x)?)?
            .broadcast_add(&self.position_2d)?;
        let x = self.fc2.forward(&self.mid.forward(&x)?.gelu_erf()?)?;
        Ok((self.out.forward(&x)?.flatten(0, 1)?, deep))
    }
}
