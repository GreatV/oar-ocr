//! PP-DocLayoutV2 reading-order pointer network.
//!
//! Ported from `transformers/models/pp_doclayout_v2/modular_pp_doclayout_v2.py`
//! (`PPDocLayoutV2ReadingOrder`), which is LayoutLMv3's encoder with a
//! box-relation attention bias and a global-pointer head on top.
//!
//! The network sees the surviving detections as a token sequence
//! `[start, pred * n, end, pad ...]` and emits a pairwise "comes before" logit
//! matrix that [`super::order`] turns into a reading sequence.

use super::config::ReadingOrderConfig;
use super::err::InferenceResult;
use crate::error::Error;
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear, Module, VarBuilder, embedding, layer_norm,
    linear,
};

/// Softmax variant from the CogView paper, used verbatim by LayoutLMv3.
fn cogview_softmax(scores: &Tensor) -> Result<Tensor, Error> {
    const ALPHA: f64 = 32.0;
    let scaled = (scores / ALPHA).infer("cogview scale")?;
    let max = scaled.max_keepdim(D::Minus1).infer("cogview max")?;
    let shifted =
        (scaled.broadcast_sub(&max).infer("cogview shift")? * ALPHA).infer("cogview rescale")?;
    candle_nn::ops::softmax_last_dim(&shifted).infer("cogview softmax")
}

/// LayoutLM-style token, position and spatial embeddings.
#[derive(Debug)]
struct TextEmbeddings {
    word_embeddings: Embedding,
    token_type_embeddings: Embedding,
    position_embeddings: Embedding,
    x_position_embeddings: Embedding,
    y_position_embeddings: Embedding,
    h_position_embeddings: Embedding,
    w_position_embeddings: Embedding,
    spatial_proj: Linear,
    norm: LayerNorm,
    padding_idx: u32,
    max_2d_position: usize,
}

impl TextEmbeddings {
    fn load(cfg: &ReadingOrderConfig, vb: VarBuilder) -> Result<Self, Error> {
        let hidden = cfg.hidden_size;
        let spatial_dim = 4 * cfg.coordinate_size + 2 * cfg.shape_size;
        let table = |name, count, dim| embedding(count, dim, vb.pp(name)).infer(name);
        let spatial = |name, dim| table(name, cfg.max_2d_position_embeddings, dim);
        Ok(Self {
            word_embeddings: table("word_embeddings", cfg.vocab_size, hidden)?,
            token_type_embeddings: table("token_type_embeddings", cfg.type_vocab_size, hidden)?,
            position_embeddings: table("position_embeddings", cfg.max_position_embeddings, hidden)?,
            x_position_embeddings: spatial("x_position_embeddings", cfg.coordinate_size)?,
            y_position_embeddings: spatial("y_position_embeddings", cfg.coordinate_size)?,
            h_position_embeddings: spatial("h_position_embeddings", cfg.shape_size)?,
            w_position_embeddings: spatial("w_position_embeddings", cfg.shape_size)?,
            spatial_proj: linear(spatial_dim, hidden, vb.pp("spatial_proj"))
                .infer("load reading-order spatial projection")?,
            norm: layer_norm(hidden, cfg.layer_norm_eps, vb.pp("norm"))
                .infer("load reading-order embedding norm")?,
            padding_idx: cfg.pad_token_id,
            max_2d_position: cfg.max_2d_position_embeddings,
        })
    }

    /// `input_ids` is `(batch, seq)`, `boxes` is `(batch, seq, 4)` xyxy in the
    /// 0..=1000 range.
    fn forward(
        &self,
        input_ids: &[Vec<u32>],
        boxes: &[Vec<[u32; 4]>],
        device: &Device,
    ) -> Result<Tensor, Error> {
        let batch = input_ids.len();
        let seq = input_ids[0].len();

        let flat_ids: Vec<u32> = input_ids.iter().flatten().copied().collect();
        let ids =
            Tensor::from_vec(flat_ids, (batch, seq), device).infer("reading-order input ids")?;
        let words = self
            .word_embeddings
            .forward(&ids)
            .infer("reading-order word lookup")?;

        let position_ids: Vec<u32> = input_ids
            .iter()
            .flat_map(|row| {
                let mut running = 0u32;
                row.iter()
                    .map(|&id| {
                        if id != self.padding_idx {
                            running += 1;
                            running + self.padding_idx
                        } else {
                            self.padding_idx
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let positions = Tensor::from_vec(position_ids, (batch, seq), device)
            .infer("reading-order position ids")?;
        let position_embeddings = self
            .position_embeddings
            .forward(&positions)
            .infer("reading-order position lookup")?;

        let token_types =
            Tensor::zeros((batch, seq), DType::U32, device).infer("reading-order token types")?;
        let token_type_embeddings = self
            .token_type_embeddings
            .forward(&token_types)
            .infer("reading-order token type lookup")?;

        let spatial = self.spatial_embeddings(boxes, batch, seq, device)?;
        let spatial = self
            .spatial_proj
            .forward(&spatial)
            .infer("reading-order spatial projection")?;

        let embeddings = (words + token_type_embeddings)
            .and_then(|t| t + position_embeddings)
            .and_then(|t| t + spatial)
            .infer("reading-order embedding sum")?;
        Ok(embeddings)
    }

    fn spatial_embeddings(
        &self,
        boxes: &[Vec<[u32; 4]>],
        batch: usize,
        seq: usize,
        device: &Device,
    ) -> Result<Tensor, Error> {
        let limit = (self.max_2d_position - 1) as u32;
        let mut coords: [Vec<u32>; 6] = std::array::from_fn(|_| Vec::with_capacity(batch * seq));
        for bbox in boxes.iter().flatten() {
            let [x0, y0, x1, y1] = bbox.map(|v| v.min(limit));
            let height = y1.saturating_sub(y0).min(1023);
            let width = x1.saturating_sub(x0).min(1023);
            for (axis, value) in coords.iter_mut().zip([x0, y0, x1, y1, height, width]) {
                axis.push(value);
            }
        }

        let tables = [
            &self.x_position_embeddings,
            &self.y_position_embeddings,
            &self.x_position_embeddings,
            &self.y_position_embeddings,
            &self.h_position_embeddings,
            &self.w_position_embeddings,
        ];
        let parts = coords
            .into_iter()
            .zip(tables)
            .map(|(values, table)| table.forward(&Tensor::from_vec(values, (batch, seq), device)?))
            .collect::<candle_core::Result<Vec<_>>>()
            .infer("reading-order spatial embedding")?;
        Tensor::cat(&parts, D::Minus1).infer("reading-order spatial concat")
    }
}

/// Pairwise box-relation attention bias: a RoPE-style encoding of relative
/// positions and sizes, projected to one bias per attention head.
#[derive(Debug)]
struct PositionRelationEmbedding {
    pos_proj: Conv2d,
    inv_freq: Vec<f64>,
    scale: f64,
}

impl PositionRelationEmbedding {
    fn load(cfg: &ReadingOrderConfig, vb: VarBuilder) -> Result<Self, Error> {
        let dim = cfg.relation_bias_embed_dim;
        let half_dim = dim / 2;
        let inv_freq = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / cfg.relation_bias_theta.powf(i as f64 / half_dim as f64))
            .collect();
        Ok(Self {
            pos_proj: candle_nn::conv2d(
                dim * 4,
                cfg.num_attention_heads,
                1,
                Conv2dConfig::default(),
                vb.pp("pos_proj"),
            )
            .infer("load reading-order relation projection")?,
            inv_freq,
            scale: cfg.relation_bias_scale,
        })
    }

    /// `boxes` is `(batch, seq, 4)` in cxcywh form; returns `(batch, heads,
    /// seq, seq)`.
    fn forward(&self, boxes: &[Vec<[f32; 4]>], device: &Device) -> Result<Tensor, Error> {
        const EPSILON: f64 = 1e-5;
        let batch = boxes.len();
        let seq = boxes[0].len();
        let freq_len = self.inv_freq.len();
        let channels = 4 * 2 * freq_len;

        let mut data = vec![0f32; batch * channels * seq * seq];
        for (b, row) in boxes.iter().enumerate() {
            for i in 0..seq {
                let source = row[i];
                for (j, &target) in row.iter().enumerate() {
                    let relative = [
                        ((source[0] - target[0]).abs() as f64 / (source[2] as f64 + EPSILON) + 1.0)
                            .ln(),
                        ((source[1] - target[1]).abs() as f64 / (source[3] as f64 + EPSILON) + 1.0)
                            .ln(),
                        ((source[2] as f64 + EPSILON) / (target[2] as f64 + EPSILON)).ln(),
                        ((source[3] as f64 + EPSILON) / (target[3] as f64 + EPSILON)).ln(),
                    ];
                    for (r, value) in relative.iter().enumerate() {
                        for (k, &freq) in self.inv_freq.iter().enumerate() {
                            let angle = value * self.scale * freq;
                            let sin_channel = r * 2 * freq_len + k;
                            let cos_channel = sin_channel + freq_len;
                            let plane = b * channels * seq * seq + i * seq + j;
                            data[plane + sin_channel * seq * seq] = angle.sin() as f32;
                            data[plane + cos_channel * seq * seq] = angle.cos() as f32;
                        }
                    }
                }
            }
        }

        let embedding = Tensor::from_vec(data, (batch, channels, seq, seq), device)
            .infer("reading-order relation embedding")?;
        self.pos_proj
            .forward(
                &embedding
                    .to_dtype(self.pos_proj.weight().dtype())
                    .infer("relation projection dtype")?,
            )
            .infer("reading-order relation projection")
    }
}

/// One LayoutLMv3-style encoder layer with the relation bias added to the raw
/// attention scores.
#[derive(Debug)]
struct EncoderLayer {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_output: Linear,
    attention_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
    num_heads: usize,
    head_dim: usize,
}

impl EncoderLayer {
    fn load(cfg: &ReadingOrderConfig, vb: VarBuilder) -> Result<Self, Error> {
        let hidden = cfg.hidden_size;
        let attention_vb = vb.pp("attention");
        let self_vb = attention_vb.pp("self");
        let output_vb = attention_vb.pp("output");
        Ok(Self {
            query: linear(hidden, hidden, self_vb.pp("query")).infer("load reading-order query")?,
            key: linear(hidden, hidden, self_vb.pp("key")).infer("load reading-order key")?,
            value: linear(hidden, hidden, self_vb.pp("value")).infer("load reading-order value")?,
            attention_output: linear(hidden, hidden, output_vb.pp("dense"))
                .infer("load reading-order attention output")?,
            attention_norm: layer_norm(hidden, cfg.layer_norm_eps, output_vb.pp("norm"))
                .infer("load reading-order attention norm")?,
            intermediate: linear(
                hidden,
                cfg.intermediate_size,
                vb.pp("intermediate").pp("dense"),
            )
            .infer("load reading-order intermediate")?,
            output: linear(cfg.intermediate_size, hidden, vb.pp("output").pp("dense"))
                .infer("load reading-order output")?,
            output_norm: layer_norm(hidden, cfg.layer_norm_eps, vb.pp("output").pp("norm"))
                .infer("load reading-order output norm")?,
            num_heads: cfg.num_attention_heads,
            head_dim: hidden / cfg.num_attention_heads,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        attention_mask: &Tensor,
        relation_bias: &Tensor,
    ) -> Result<Tensor, Error> {
        let (batch, seq, _) = hidden.dims3().infer("reading-order layer shape")?;
        let split = |t: Tensor| -> Result<Tensor, Error> {
            t.reshape((batch, seq, self.num_heads, self.head_dim))
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .infer("reading-order head split")
        };

        let query = split(
            self.query
                .forward(hidden)
                .infer("reading-order query projection")?,
        )?;
        let key = split(
            self.key
                .forward(hidden)
                .infer("reading-order key projection")?,
        )?;
        let value = split(
            self.value
                .forward(hidden)
                .infer("reading-order value projection")?,
        )?;

        // Upstream scales the query rather than the scores to avoid overflow.
        let scaled_query =
            (query / (self.head_dim as f64).sqrt()).infer("reading-order query scale")?;
        let scores = scaled_query
            .to_dtype(DType::F32)
            .infer("reading-order query dtype")?
            .matmul(
                &key.to_dtype(DType::F32)
                    .and_then(|t| t.transpose(2, 3))
                    .and_then(|t| t.contiguous())
                    .infer("reading-order key transpose")?,
            )
            .infer("reading-order scores")?;
        // The relation bias is added unscaled, unlike LayoutLMv3.
        let scores = (scores
            + relation_bias
                .to_dtype(DType::F32)
                .infer("order bias dtype")?)
        .infer("reading-order relation bias")?
        .broadcast_add(attention_mask)
        .infer("reading-order attention mask")?;

        let probs = cogview_softmax(&scores)?
            .to_dtype(value.dtype())
            .infer("attention probability dtype")?;
        let context = probs
            .matmul(&value)
            .infer("reading-order context")?
            .transpose(1, 2)
            .infer("reading-order context transpose")?
            .reshape((batch, seq, self.num_heads * self.head_dim))
            .infer("reading-order context reshape")?;

        let attention = self
            .attention_output
            .forward(&context)
            .infer("reading-order attention output")?;
        let hidden = self
            .attention_norm
            .forward(&(attention + hidden).infer("reading-order attention residual")?)
            .infer("reading-order attention norm")?;

        let intermediate = self
            .intermediate
            .forward(&hidden)
            .and_then(|t| t.gelu_erf())
            .infer("reading-order intermediate")?;
        let output = self
            .output
            .forward(&intermediate)
            .infer("reading-order output")?;
        self.output_norm
            .forward(&(output + &hidden).infer("reading-order output residual")?)
            .infer("reading-order output norm")
    }
}

/// Global pointer head: projects to query/key halves and scores every ordered
/// pair, keeping only the strictly upper triangle.
#[derive(Debug)]
pub(super) struct GlobalPointer {
    dense: Linear,
    head_size: usize,
    tril_mask: bool,
}

impl GlobalPointer {
    pub(super) fn load(
        hidden_size: usize,
        head_size: usize,
        tril_mask: bool,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        Ok(Self {
            dense: linear(hidden_size, head_size * 2, vb.pp("dense"))
                .infer("load global pointer")?,
            head_size,
            tril_mask,
        })
    }

    pub(super) fn forward(&self, inputs: &Tensor) -> Result<Tensor, Error> {
        let (batch, seq, _) = inputs.dims3().infer("global pointer shape")?;
        let projected = self
            .dense
            .forward(inputs)
            .and_then(|t| t.reshape((batch, seq, 2, self.head_size)))
            .infer("global pointer projection")?;
        let queries = projected
            .narrow(2, 0, 1)
            .and_then(|t| t.squeeze(2))
            .and_then(|t| t.contiguous())
            .infer("global pointer queries")?;
        let keys = projected
            .narrow(2, 1, 1)
            .and_then(|t| t.squeeze(2))
            .and_then(|t| t.contiguous())
            .infer("global pointer keys")?;

        let logits = queries
            .to_dtype(DType::F32)
            .infer("global pointer score dtype")?
            .matmul(
                &keys
                    .to_dtype(DType::F32)
                    .infer("global pointer key dtype")?
                    .transpose(1, 2)
                    .and_then(|t| t.contiguous())
                    .infer("global pointer key transpose")?,
            )
            .infer("global pointer logits")?;
        let logits = (logits / (self.head_size as f64).sqrt()).infer("global pointer scale")?;

        if !self.tril_mask {
            return Ok(logits);
        }
        let keep: Vec<u8> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| u8::from(i < j)))
            .collect();
        let keep = Tensor::from_vec(keep, (1, seq, seq), logits.device())
            .and_then(|t| t.broadcast_as(logits.shape()))
            .and_then(|t| t.contiguous())
            .infer("global pointer mask")?;
        let masked = Tensor::full(-1e4f32, logits.shape(), logits.device())
            .and_then(|t| t.to_dtype(logits.dtype()))
            .infer("global pointer fill")?;
        keep.where_cond(&logits, &masked)
            .infer("global pointer masking")
    }
}

/// The complete V2 reading-order network.
#[derive(Debug)]
pub(super) struct ReadingOrder {
    embeddings: TextEmbeddings,
    label_embeddings: Embedding,
    label_features_projection: Linear,
    layers: Vec<EncoderLayer>,
    relation_bias: PositionRelationEmbedding,
    relative_head: GlobalPointer,
    config: ReadingOrderConfig,
}

impl ReadingOrder {
    pub(super) fn load(cfg: &ReadingOrderConfig, vb: VarBuilder) -> Result<Self, Error> {
        let encoder_vb = vb.pp("encoder");
        let layers_vb = encoder_vb.pp("layer");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(EncoderLayer::load(cfg, layers_vb.pp(i))?);
        }
        Ok(Self {
            embeddings: TextEmbeddings::load(cfg, vb.pp("embeddings"))?,
            label_embeddings: embedding(
                cfg.num_classes,
                cfg.hidden_size,
                vb.pp("label_embeddings"),
            )
            .infer("load reading-order label embeddings")?,
            label_features_projection: linear(
                cfg.hidden_size,
                cfg.hidden_size,
                vb.pp("label_features_projection"),
            )
            .infer("load reading-order label projection")?,
            layers,
            relation_bias: PositionRelationEmbedding::load(cfg, encoder_vb.pp("rel_bias_module"))?,
            relative_head: GlobalPointer::load(
                cfg.hidden_size,
                cfg.global_pointer_head_size,
                cfg.tril_mask,
                vb.pp("relative_head"),
            )?,
            config: cfg.clone(),
        })
    }

    /// `boxes` are xyxy on a 0..=1000 grid, `labels` are reading-order
    /// categories, and `num_valid` is how many leading entries are real
    /// detections. Returns `(1, num_boxes, num_boxes)` order logits.
    ///
    /// Upstream truncates the boxes to integers for the embedding lookups but
    /// keeps the fractional values for the relation bias, so both forms are
    /// derived here from the same input.
    pub(super) fn forward(
        &self,
        boxes: &[[f32; 4]],
        labels: &[u32],
        num_valid: usize,
        device: &Device,
    ) -> Result<Tensor, Error> {
        let seq_len = boxes.len();
        let padded_len = seq_len + 2;

        let mut input_ids = vec![self.config.pad_token_id; padded_len];
        input_ids[0] = self.config.start_token_id;
        for slot in input_ids.iter_mut().take(num_valid + 1).skip(1) {
            *slot = self.config.pred_token_id;
        }
        input_ids[num_valid + 1] = self.config.end_token_id;

        let mut padded_boxes = Vec::with_capacity(padded_len);
        padded_boxes.push([0f32; 4]);
        padded_boxes.extend_from_slice(boxes);
        padded_boxes.push([0f32; 4]);
        let integer_boxes: Vec<[u32; 4]> = padded_boxes
            .iter()
            .map(|b| [b[0] as u32, b[1] as u32, b[2] as u32, b[3] as u32])
            .collect();

        let embeddings = self
            .embeddings
            .forward(&[input_ids], &[integer_boxes], device)?;

        let label_ids = Tensor::from_vec(labels.to_vec(), (1, seq_len), device)
            .infer("reading-order labels")?;
        let label_projection = self
            .label_embeddings
            .forward(&label_ids)
            .and_then(|t| self.label_features_projection.forward(&t))
            .infer("reading-order label projection")?;
        let pad = Tensor::zeros(
            (1, 1, self.config.hidden_size),
            label_projection.dtype(),
            device,
        )
        .infer("reading-order label padding")?;
        let label_projection =
            Tensor::cat(&[&pad, &label_projection, &pad], 1).infer("reading-order label concat")?;

        let hidden = (embeddings + label_projection).infer("reading-order embedding merge")?;
        let mut hidden = self
            .embeddings
            .norm
            .forward(&hidden)
            .infer("reading-order embedding norm")?;

        let mask_row: Vec<f32> = (0..padded_len)
            .map(|i| if i < num_valid + 2 { 0.0 } else { f32::MIN })
            .collect();
        let attention_mask = Tensor::from_vec(mask_row, (1, 1, 1, padded_len), device)
            .infer("reading-order attention mask")?;

        let relation_boxes: Vec<[f32; 4]> = padded_boxes
            .iter()
            .map(|b| {
                [
                    (b[0] + b[2]) * 0.5,
                    (b[1] + b[3]) * 0.5,
                    (b[2] - b[0]).max(1e-3),
                    (b[3] - b[1]).max(1e-3),
                ]
            })
            .collect();
        let relation_bias = self.relation_bias.forward(&[relation_boxes], device)?;

        for layer in &self.layers {
            hidden = layer.forward(&hidden, &attention_mask, &relation_bias)?;
        }

        let tokens = hidden
            .narrow(1, 1, seq_len)
            .and_then(|t| t.contiguous())
            .infer("reading-order token slice")?;
        self.relative_head.forward(&tokens)
    }
}
