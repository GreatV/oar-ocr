//! RT-DETR transformer decoder with multi-scale deformable cross-attention.
//!
//! Ported from `transformers/models/rt_detr/modeling_rt_detr.py`
//! (`RTDetrDecoder`, `RTDetrDecoderLayer`, `RTDetrMultiscaleDeformableAttention`
//! and the shared `MultiScaleDeformableAttention` sampler).

use super::config::PpDocLayoutConfig;
use super::err::{InferenceResult, infer_err};
use super::layers::{FeedForward, SelfAttention};
use crate::error::Error;
use candle_core::{DType, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear};

/// Spatial size of one feature level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LevelShape {
    pub height: usize,
    pub width: usize,
}

impl LevelShape {
    pub(super) fn len(&self) -> usize {
        self.height * self.width
    }
}

/// The plain MLP head RT-DETR uses for boxes and query positions: ReLU between
/// every layer but the last.
#[derive(Debug)]
pub(super) struct MlpPredictionHead {
    layers: Vec<Linear>,
}

impl MlpPredictionHead {
    pub(super) fn load(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        num_layers: usize,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let in_dim = if i == 0 { input_dim } else { hidden_dim };
            let out_dim = if i + 1 == num_layers {
                output_dim
            } else {
                hidden_dim
            };
            layers.push(linear(in_dim, out_dim, layers_vb.pp(i)).infer("load mlp head layer")?);
        }
        Ok(Self { layers })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let mut hidden = x.clone();
        let last = self.layers.len().saturating_sub(1);
        for (i, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(&hidden).infer("mlp head layer")?;
            if i != last {
                hidden = hidden.relu().infer("mlp head relu")?;
            }
        }
        Ok(hidden)
    }
}

/// Multi-scale deformable attention: each head samples `n_points` locations per
/// feature level around the query's reference box and blends them with learned
/// weights.
#[derive(Debug)]
struct DeformableAttention {
    sampling_offsets: Linear,
    attention_weights: Linear,
    value_proj: Linear,
    output_proj: Linear,
    num_heads: usize,
    num_levels: usize,
    num_points: usize,
}

impl DeformableAttention {
    fn load(cfg: &PpDocLayoutConfig, vb: VarBuilder) -> Result<Self, Error> {
        let num_heads = cfg.decoder_attention_heads;
        if !cfg.d_model.is_multiple_of(num_heads) {
            return Err(Error::Config {
                message: format!(
                    "PP-DocLayout: d_model {} is not divisible by decoder_attention_heads {}",
                    cfg.d_model, num_heads
                ),
            });
        }
        let num_levels = cfg.num_feature_levels;
        let num_points = cfg.decoder_n_points;
        Ok(Self {
            sampling_offsets: linear(
                cfg.d_model,
                num_heads * num_levels * num_points * 2,
                vb.pp("sampling_offsets"),
            )
            .infer("load sampling_offsets")?,
            attention_weights: linear(
                cfg.d_model,
                num_heads * num_levels * num_points,
                vb.pp("attention_weights"),
            )
            .infer("load attention_weights")?,
            value_proj: linear(cfg.d_model, cfg.d_model, vb.pp("value_proj"))
                .infer("load value_proj")?,
            output_proj: linear(cfg.d_model, cfg.d_model, vb.pp("output_proj"))
                .infer("load output_proj")?,
            num_heads,
            num_levels,
            num_points,
        })
    }

    /// `reference_points` is `(batch, num_queries, 4)` in cxcywh form.
    fn forward(
        &self,
        hidden: &Tensor,
        encoder_hidden: &Tensor,
        position: &Tensor,
        reference_points: &Tensor,
        shapes: &[LevelShape],
    ) -> Result<Tensor, Error> {
        let hidden = (hidden + position).infer("deformable position add")?;
        let (batch, num_queries, _) = hidden.dims3().infer("deformable query shape")?;
        let value = self
            .value_proj
            .forward(encoder_hidden)
            .infer("deformable value projection")?;

        let offsets = self
            .sampling_offsets
            .forward(&hidden)
            .and_then(|t| {
                t.reshape((
                    batch,
                    num_queries,
                    self.num_heads,
                    self.num_levels,
                    self.num_points,
                    2,
                ))
            })
            .infer("deformable sampling offsets")?;

        let weights = self
            .attention_weights
            .forward(&hidden)
            .and_then(|t| {
                t.reshape((
                    batch,
                    num_queries,
                    self.num_heads,
                    self.num_levels * self.num_points,
                ))
            })
            .infer("deformable attention weights")?;
        let weights = weights
            .to_dtype(DType::F32)
            .infer("deformable weight dtype")?;
        let weights = candle_nn::ops::softmax_last_dim(&weights)
            .and_then(|t| {
                t.reshape((
                    batch,
                    num_queries,
                    self.num_heads,
                    self.num_levels,
                    self.num_points,
                ))
            })
            .infer("deformable weight softmax")?;

        let reference = reference_points
            .reshape((batch, num_queries, 1, 1, 1, 4))
            .infer("deformable reference reshape")?;
        let centers = reference
            .narrow(5, 0, 2)
            .infer("deformable reference centers")?;
        let sizes = reference
            .narrow(5, 2, 2)
            .infer("deformable reference sizes")?;

        let offsets = offsets
            .to_dtype(DType::F32)
            .infer("deformable coordinate dtype")?;
        let scaled_offsets = ((offsets / self.num_points as f64)
            .infer("deformable offset scale")?
            .broadcast_mul(&sizes)
            .infer("deformable offset size")?
            * 0.5)
            .infer("deformable offset half")?;
        let locations = scaled_offsets
            .broadcast_add(&centers)
            .infer("deformable sampling locations")?;

        let output = if super::deformable_attn::supports(&value, shapes) {
            super::deformable_attn::multi_scale_deformable_attention(
                &value,
                &locations,
                &weights,
                shapes,
                self.num_heads,
            )?
        } else {
            reference_attention(
                &value.to_dtype(DType::F32).infer("sampling value dtype")?,
                &locations,
                &weights,
                shapes,
                self.num_heads,
            )?
            .to_dtype(value.dtype())
            .infer("sampling output dtype")?
        };
        self.output_proj
            .forward(&output)
            .infer("deformable output projection")
    }
}

/// Multi-scale deformable attention with Candle tensor ops: bilinear
/// sampling as `grid_sample(align_corners=False, padding_mode="zeros")`,
/// weighted over levels and points.
///
/// `value` is `(batch, sum(h*w), d_model)`, `locations`
/// `(batch, queries, heads, levels, points, 2)` and `weights`
/// `(batch, queries, heads, levels, points)`; returns
/// `(batch, queries, d_model)`.
pub(super) fn reference_attention(
    value: &Tensor,
    locations: &Tensor,
    weights: &Tensor,
    shapes: &[LevelShape],
    num_heads: usize,
) -> Result<Tensor, Error> {
    let &[batch, num_queries, _, num_levels, num_points, 2] = locations.dims() else {
        return Err(Error::Config {
            message: format!(
                "PP-DocLayout: expected 6-d sampling locations, got {:?}",
                locations.shape()
            ),
        });
    };
    let d_model = value.dim(2).infer("deformable value shape")?;
    let head_dim = d_model / num_heads;
    let sampled = sample(
        value,
        locations,
        shapes,
        [batch, num_heads, num_queries, num_points, head_dim],
    )
    .infer("deformable bilinear sampling")?;

    let weights = weights
        .permute((0, 2, 1, 3, 4))
        .and_then(|t| t.contiguous())
        .and_then(|t| t.reshape((batch, num_heads, num_queries, num_levels, num_points, 1)))
        .infer("deformable weight permute")?;
    // Fold levels and points into one axis so each channel accumulates its
    // weighted samples in a single reduction.
    let blended = sampled
        .broadcast_mul(&weights)
        .and_then(|t| t.contiguous())
        .and_then(|t| {
            t.reshape((
                batch * num_heads * num_queries,
                num_levels * num_points,
                head_dim,
            ))
        })
        .and_then(|t| t.sum(1))
        .and_then(|t| t.reshape((batch, num_heads, num_queries, head_dim)))
        .infer("deformable blend")?;

    blended
        .permute((0, 2, 1, 3))
        .and_then(|t| t.contiguous())
        .and_then(|t| t.reshape((batch, num_queries, d_model)))
        .infer("deformable output reshape")
}

/// Bilinear sampling equivalent to `grid_sample(..., align_corners=False,
/// padding_mode="zeros")`, returning `(batch, heads, queries, levels,
/// points, head_dim)`.
fn sample(
    value: &Tensor,
    locations: &Tensor,
    shapes: &[LevelShape],
    [batch, num_heads, num_queries, num_points, head_dim]: [usize; 5],
) -> candle_core::Result<Tensor> {
    let device = value.device();
    let value = value
        .reshape((batch, (), num_heads, head_dim))?
        .permute((0, 2, 1, 3))?
        .contiguous()?;

    let mut level_outputs = Vec::with_capacity(shapes.len());
    let mut offset = 0usize;
    for (level, shape) in shapes.iter().enumerate() {
        let (height, width) = (shape.height, shape.width);
        let level_value = value
            .narrow(2, offset, shape.len())?
            .contiguous()?
            .reshape((batch * num_heads * shape.len(), head_dim))?;
        offset += shape.len();

        let level_loc = locations
            .narrow(3, level, 1)?
            .squeeze(3)?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        // align_corners=False maps each normalized axis into pixel space.
        let axis = |index, size: usize| -> candle_core::Result<_> {
            let coord = level_loc.narrow(4, index, 1)?.squeeze(4)?;
            let grid = ((coord * size as f64)? - 0.5)?;
            let base = grid.floor()?;
            let fraction = (&grid - &base)?;
            Ok((base, fraction))
        };
        let (x0, wx) = axis(0, width)?;
        let (y0, wy) = axis(1, height)?;

        let plane = plane_offsets(
            batch,
            num_heads,
            shape.len(),
            num_queries,
            num_points,
            device,
        )?;

        let corner = |dx: f64, dy: f64| -> candle_core::Result<Tensor> {
            let xi = (&x0 + dx)?;
            let yi = (&y0 + dy)?;
            let valid = in_range(&xi, width)?.mul(&in_range(&yi, height)?)?;
            let xc = xi.clamp(0f64, (width - 1) as f64)?;
            let yc = yi.clamp(0f64, (height - 1) as f64)?;
            let index = (((yc * width as f64)? + xc)? + &plane)?;
            let flat = index.flatten_all()?.to_dtype(DType::U32)?;
            let gathered = level_value.index_select(&flat, 0)?.reshape((
                batch,
                num_heads,
                num_queries,
                num_points,
                head_dim,
            ))?;
            let ax = if dx == 0.0 { (1.0 - &wx)? } else { wx.clone() };
            let ay = if dy == 0.0 { (1.0 - &wy)? } else { wy.clone() };
            let weight = ((ax * ay)? * valid)?.unsqueeze(4)?;
            gathered.broadcast_mul(&weight)
        };
        let mut sampled = corner(0., 0.)?;
        for (dx, dy) in [(1., 0.), (0., 1.), (1., 1.)] {
            sampled = (sampled + corner(dx, dy)?)?;
        }
        level_outputs.push(sampled.unsqueeze(3)?);
    }

    Tensor::cat(&level_outputs, 3)
}

/// `1.0` where `coord` is a valid index into `[0, size)`, else `0.0`.
fn in_range(coord: &Tensor, size: usize) -> candle_core::Result<Tensor> {
    let low = coord.ge(0f64)?;
    let high = coord.le((size - 1) as f64)?;
    low.mul(&high)?.to_dtype(coord.dtype())
}

/// Per-(batch, head) base offsets into the flattened level buffer, broadcast to
/// `(batch, heads, queries, points)`.
fn plane_offsets(
    batch: usize,
    num_heads: usize,
    level_len: usize,
    num_queries: usize,
    num_points: usize,
    device: &candle_core::Device,
) -> candle_core::Result<Tensor> {
    let values: Vec<f32> = (0..batch * num_heads)
        .map(|i| (i * level_len) as f32)
        .collect();
    Tensor::from_vec(values, (batch, num_heads, 1, 1), device)?
        .broadcast_as((batch, num_heads, num_queries, num_points))?
        .contiguous()
}

/// One decoder layer: query self-attention, deformable cross-attention, MLP.
#[derive(Debug)]
struct DecoderLayer {
    self_attn: SelfAttention,
    self_attn_layer_norm: LayerNorm,
    encoder_attn: DeformableAttention,
    encoder_attn_layer_norm: LayerNorm,
    ffn: FeedForward,
}

impl DecoderLayer {
    fn load(cfg: &PpDocLayoutConfig, vb: VarBuilder) -> Result<Self, Error> {
        let hidden = cfg.d_model;
        Ok(Self {
            self_attn: SelfAttention::load(
                hidden,
                cfg.decoder_attention_heads,
                vb.pp("self_attn"),
            )?,
            self_attn_layer_norm: layer_norm(
                hidden,
                cfg.layer_norm_eps,
                vb.pp("self_attn_layer_norm"),
            )
            .infer("load decoder self_attn_layer_norm")?,
            encoder_attn: DeformableAttention::load(cfg, vb.pp("encoder_attn"))?,
            encoder_attn_layer_norm: layer_norm(
                hidden,
                cfg.layer_norm_eps,
                vb.pp("encoder_attn_layer_norm"),
            )
            .infer("load decoder encoder_attn_layer_norm")?,
            ffn: FeedForward::load(
                hidden,
                cfg.decoder_ffn_dim,
                cfg.layer_norm_eps,
                &cfg.decoder_activation_function,
                vb.clone(),
            )?,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        position: &Tensor,
        reference_points: &Tensor,
        encoder_hidden: &Tensor,
        shapes: &[LevelShape],
    ) -> Result<Tensor, Error> {
        let query_key = (hidden + position).infer("decoder query position add")?;
        let attn = self
            .self_attn
            .forward(hidden, &query_key)
            .infer("decoder self-attention")?;
        let hidden = (hidden + attn).infer("decoder self residual")?;
        let hidden = self
            .self_attn_layer_norm
            .forward(&hidden)
            .infer("decoder self norm")?;

        let cross = self.encoder_attn.forward(
            &hidden,
            encoder_hidden,
            position,
            reference_points,
            shapes,
        )?;
        let hidden = (hidden + cross).infer("decoder cross residual")?;
        let hidden = self
            .encoder_attn_layer_norm
            .forward(&hidden)
            .infer("decoder cross norm")?;

        self.ffn.forward(&hidden)
    }
}

/// Decoder output kept by the detection heads.
pub(super) struct DecoderOutput {
    /// Hidden states of the last layer, `(batch, queries, d_model)`.
    pub last_hidden_state: Tensor,
    /// Class logits of the last layer, `(batch, queries, num_labels)`.
    pub logits: Tensor,
    /// Refined boxes of the last layer in cxcywh form, `(batch, queries, 4)`.
    pub reference_points: Tensor,
}

/// Detection heads driving the per-layer box refinement.
///
/// V2 stores one class and box head per decoder layer. V3 shares a single pair
/// with the encoder head and normalizes the hidden states before classifying,
/// so those heads are supplied by the caller.
#[derive(Debug)]
pub(super) enum DecoderHeads {
    /// One head pair per layer, loaded from `decoder.class_embed` /
    /// `decoder.bbox_embed`.
    PerLayer {
        class_embed: Vec<Linear>,
        bbox_embed: Vec<MlpPredictionHead>,
    },
    /// Heads tied to `enc_score_head` / `enc_bbox_head`, passed in per call.
    Shared,
}

/// Heads and norm a shared-head decoder borrows for one forward pass.
pub(super) struct SharedHeads<'a> {
    pub class_embed: &'a Linear,
    pub bbox_embed: &'a MlpPredictionHead,
    pub norm: &'a LayerNorm,
}

/// The RT-DETR decoder stack with iterative box refinement.
#[derive(Debug)]
pub(super) struct Decoder {
    layers: Vec<DecoderLayer>,
    query_pos_head: MlpPredictionHead,
    heads: DecoderHeads,
    num_coords: usize,
}

impl Decoder {
    /// `shared_heads` selects the V3 layout, where the class and box heads are
    /// tied to the encoder head instead of being stored per layer.
    /// `num_coords` is 4 for `cxcywh` boxes (V2/V3) and 10 for the V4 quads.
    pub(super) fn load(
        cfg: &PpDocLayoutConfig,
        shared_heads: bool,
        num_coords: usize,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.decoder_layers);
        for i in 0..cfg.decoder_layers {
            layers.push(DecoderLayer::load(cfg, layers_vb.pp(i))?);
        }

        let heads = if shared_heads {
            DecoderHeads::Shared
        } else {
            let class_vb = vb.pp("class_embed");
            let bbox_vb = vb.pp("bbox_embed");
            let mut class_embed = Vec::with_capacity(cfg.decoder_layers);
            let mut bbox_embed = Vec::with_capacity(cfg.decoder_layers);
            for i in 0..cfg.decoder_layers {
                class_embed.push(
                    linear(cfg.d_model, cfg.num_labels(), class_vb.pp(i))
                        .infer("load decoder class head")?,
                );
                bbox_embed.push(MlpPredictionHead::load(
                    cfg.d_model,
                    cfg.d_model,
                    num_coords,
                    3,
                    bbox_vb.pp(i),
                )?);
            }
            DecoderHeads::PerLayer {
                class_embed,
                bbox_embed,
            }
        };

        Ok(Self {
            layers,
            query_pos_head: MlpPredictionHead::load(
                num_coords,
                2 * cfg.d_model,
                cfg.d_model,
                2,
                vb.pp("query_pos_head"),
            )?,
            heads,
            num_coords,
        })
    }

    /// `reference_points` arrives unactivated (logit space), as produced by the
    /// encoder head.
    pub(super) fn forward(
        &self,
        queries: &Tensor,
        encoder_hidden: &Tensor,
        reference_points: &Tensor,
        shapes: &[LevelShape],
        shared: Option<SharedHeads<'_>>,
    ) -> Result<DecoderOutput, Error> {
        let mut hidden = queries.clone();
        let mut reference =
            candle_nn::ops::sigmoid(reference_points).infer("decoder reference sigmoid")?;
        let mut logits = None;

        for (idx, layer) in self.layers.iter().enumerate() {
            let position = self.query_pos_head.forward(
                &reference
                    .to_dtype(hidden.dtype())
                    .infer("position projection dtype")?,
            )?;
            // V4 quads place the deformable sampling grid on their enclosing
            // rectangle, while the position embedding sees the full quad.
            let sampling_box = if self.num_coords == 4 {
                reference.clone()
            } else {
                quad_to_rect(&reference)?
            };
            hidden = layer.forward(&hidden, &position, &sampling_box, encoder_hidden, shapes)?;

            let (corners, class_logits) = match (&self.heads, &shared) {
                (
                    DecoderHeads::PerLayer {
                        class_embed,
                        bbox_embed,
                    },
                    _,
                ) => (
                    bbox_embed[idx].forward(&hidden)?,
                    class_embed[idx]
                        .forward(&hidden)
                        .infer("decoder class head")?,
                ),
                (DecoderHeads::Shared, Some(shared)) => {
                    // Boxes come off the raw states, classes off the normalized
                    // ones, matching PP-DocLayoutV3.
                    let normed = shared.norm.forward(&hidden).infer("decoder shared norm")?;
                    (
                        shared.bbox_embed.forward(&hidden)?,
                        shared
                            .class_embed
                            .forward(&normed)
                            .infer("decoder shared class head")?,
                    )
                }
                (DecoderHeads::Shared, None) => {
                    return Err(Error::Config {
                        message: "PP-DocLayout: shared decoder heads were not supplied".to_string(),
                    });
                }
            };

            let refined = (corners.to_dtype(DType::F32).infer("box refinement dtype")?
                + inverse_sigmoid(&reference)?)
            .infer("decoder box refinement")?;
            reference = candle_nn::ops::sigmoid(&refined).infer("decoder box sigmoid")?;
            logits = Some(class_logits);
        }

        let logits = logits.ok_or_else(|| Error::Config {
            message: "PP-DocLayout: decoder_layers must be at least 1".to_string(),
        })?;

        Ok(DecoderOutput {
            last_hidden_state: hidden,
            logits,
            reference_points: reference,
        })
    }
}

/// Converts `[cx, cy, dx1, dy1, ..., dx4, dy4]` quads (offsets shifted by
/// `+0.5`) to `[cx, cy, w, h]`: the predicted centre plus the full extent of
/// the corner offsets, as `quad_to_rect` in PP-DocLayoutV4.
pub(super) fn quad_to_rect(quad: &Tensor) -> Result<Tensor, Error> {
    let err = |e| infer_err("quad rect", e);
    let last = quad.rank() - 1;
    let mut corners_shape = quad.dims()[..last].to_vec();
    corners_shape.extend([4, 2]);
    // `(..., 4, 2)` corner offsets; reducing over the corner axis gives the
    // x and y extents together.
    let offsets = quad
        .narrow(last, 2, 8)
        .and_then(|t| t.reshape(corners_shape))
        .map_err(err)?;
    let extent = (offsets.max_keepdim(last).map_err(err)?
        - offsets.min_keepdim(last).map_err(err)?)
    .and_then(|t| t.squeeze(last))
    .map_err(err)?;
    let center = quad.narrow(last, 0, 2).map_err(err)?;
    Tensor::cat(&[center, extent], last).map_err(err)
}

/// `log(x / (1 - x))` with the upstream clamping.
pub(super) fn inverse_sigmoid(x: &Tensor) -> Result<Tensor, Error> {
    const EPS: f64 = 1e-5;
    let x = x
        .to_dtype(DType::F32)
        .infer("inverse sigmoid dtype")?
        .clamp(0f64, 1f64)
        .infer("inverse sigmoid clamp")?;
    let numerator = x
        .clamp(EPS, f64::INFINITY)
        .infer("inverse sigmoid numerator")?;
    let denominator = (1.0 - &x)
        .and_then(|t| t.clamp(EPS, f64::INFINITY))
        .infer("inverse sigmoid denominator")?;
    (numerator / denominator)
        .and_then(|t| t.log())
        .infer("inverse sigmoid log")
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Tensor};

    /// The rect is the predicted centre plus the corner-offset extents, not
    /// the corner centroid.
    #[test]
    fn quad_to_rect_uses_the_predicted_center_and_offset_extents() {
        let quad = Tensor::new(
            &[[[0.3f32, 0.6, 0.4, 0.45, 0.62, 0.4, 0.6, 0.55, 0.38, 0.6]]],
            &Device::Cpu,
        )
        .unwrap();
        let rect = super::quad_to_rect(&quad)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let expected = [0.3, 0.6, 0.62 - 0.38, 0.6 - 0.4];
        for (got, want) in rect.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{rect:?}");
        }
    }

    /// The folded rank-3 reduction must equal the rank-6 `sum(4).sum(3)` form
    /// it stands in for.
    #[test]
    fn folded_blend_matches_rank6_reduction() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let (batch, heads, queries, levels, points, head_dim) = (1, 8, 12, 3, 4, 32);

        let sampled = Tensor::randn(
            0f32,
            1f32,
            (batch, heads, queries, levels, points, head_dim),
            &device,
        )?;
        let weights = Tensor::randn(
            0f32,
            1f32,
            (batch, heads, queries, levels, points, 1),
            &device,
        )?;

        let want = sampled.broadcast_mul(&weights)?.sum(4)?.sum(3)?;
        let got = sampled
            .broadcast_mul(&weights)?
            .contiguous()?
            .reshape((batch * heads * queries, levels * points, head_dim))?
            .sum(1)?
            .reshape((batch, heads, queries, head_dim))?;

        assert_eq!(want.dims(), got.dims());
        let diff = (want - got)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-4, "folded blend diverged by {diff}");
        Ok(())
    }

    /// Check the non-final axis reduction and the decoder's folded form against CPU.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_rank5_strided_reduce_matches_cpu() -> candle_core::Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        let dims = (2, 3, 4, 5, 6);
        let cpu_t = Tensor::randn(0f32, 1f32, dims, &Device::Cpu)?;
        let metal_t = cpu_t.to_device(&metal)?;

        let max_diff = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
            (a - b.to_device(&Device::Cpu)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()
        };

        let strided = max_diff(&cpu_t.sum(3)?, &metal_t.sum(3)?)?;
        assert!(
            strided < 1e-4,
            "Metal rank-5 strided reduction diverged from CPU by {strided}"
        );

        let fold = |t: &Tensor| -> candle_core::Result<Tensor> {
            t.contiguous()?.reshape((2 * 3 * 4, 5, 6))?.sum(1)
        };
        let folded = max_diff(&fold(&cpu_t)?, &fold(&metal_t)?)?;
        assert!(
            folded < 1e-4,
            "Metal folded rank-3 reduction diverged from CPU by {folded}"
        );
        Ok(())
    }
}
