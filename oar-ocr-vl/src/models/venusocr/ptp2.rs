//! PTPv2 parallel draft for VenusOCR (speculators `PTP2DraftModel`, served by the checkpoint's vLLM patch as
//! `PTP2Qwen3ForCausalLM`).
//!
//! The draft is a small Qwen3 decoder. Every verified target token contributes context K/V computed from the target's
//! auxiliary hidden states (`fc`, then `hidden_norm`, then each layer's `k_proj`/`k_norm`/RoPE and `v_proj`). A draft
//! step queries `[bonus, mask x (block_size - 1)]` causally, where the mask positions embed with the learned
//! `mask_embedding`, and samples every position: `block_size` proposals at once. Each query sees the context from
//! `anchor - sliding_window` on, the fixed window the draft was trained with. Positions are plain sequence indices.

use super::MODEL_NAME;
use super::config::Ptp2Config;
use super::greedy_rows;
use crate::error::Error;
use crate::runtime::attention::{flash_attention, scaled_dot_product_attention_gqa};
use crate::runtime::cache::TrimmableKvCache;
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::tensor::rope_native;
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_b, rms_norm};
use std::cell::{Cell, RefCell};
use std::path::Path;

fn err(context: &'static str) -> impl Fn(candle_core::Error) -> Error {
    move |e| candle_to_ocr_inference(MODEL_NAME, format!("PTPv2 {context}"), e)
}

struct DraftLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    /// Context K/V of every verified token, `(1, kv_heads, len, head_dim)`.
    context: RefCell<TrimmableKvCache>,
}

impl DraftLayer {
    fn load(cfg: &Ptp2Config, layer: usize, vb: VarBuilder) -> Result<Self, Error> {
        let c = &cfg.transformer_layer_config;
        let (hidden, head_dim) = (c.hidden_size, c.head_dim);
        let bias = c.attention_bias;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        Ok(Self {
            q_proj: linear_b(
                hidden,
                c.num_attention_heads * head_dim,
                bias,
                attn.pp("q_proj"),
            )
            .map_err(err("load q_proj"))?,
            k_proj: linear_b(
                hidden,
                c.num_key_value_heads * head_dim,
                bias,
                attn.pp("k_proj"),
            )
            .map_err(err("load k_proj"))?,
            v_proj: linear_b(
                hidden,
                c.num_key_value_heads * head_dim,
                bias,
                attn.pp("v_proj"),
            )
            .map_err(err("load v_proj"))?,
            o_proj: linear_b(
                c.num_attention_heads * head_dim,
                hidden,
                bias,
                attn.pp("o_proj"),
            )
            .map_err(err("load o_proj"))?,
            q_norm: rms_norm(head_dim, c.rms_norm_eps, attn.pp("q_norm"))
                .map_err(err("load q_norm"))?,
            k_norm: rms_norm(head_dim, c.rms_norm_eps, attn.pp("k_norm"))
                .map_err(err("load k_norm"))?,
            input_layernorm: rms_norm(hidden, c.rms_norm_eps, vb.pp("input_layernorm"))
                .map_err(err("load input_layernorm"))?,
            post_attention_layernorm: rms_norm(
                hidden,
                c.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )
            .map_err(err("load post_attention_layernorm"))?,
            gate_proj: linear_b(hidden, c.intermediate_size, false, mlp.pp("gate_proj"))
                .map_err(err("load gate_proj"))?,
            up_proj: linear_b(hidden, c.intermediate_size, false, mlp.pp("up_proj"))
                .map_err(err("load up_proj"))?,
            down_proj: linear_b(c.intermediate_size, hidden, false, mlp.pp("down_proj"))
                .map_err(err("load down_proj"))?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            head_dim,
            window: cfg.layer_window(layer),
            context: RefCell::new(TrimmableKvCache::new(2, 1 << 16)),
        })
    }

    /// `(1, len, hidden)` to `(1, heads, len, head_dim)`, with the per-head norm when given.
    fn split_heads(
        &self,
        proj: &Linear,
        norm: Option<&RmsNorm>,
        heads: usize,
        x: &Tensor,
    ) -> Result<Tensor, Error> {
        let (_, len, _) = x.dims3().map_err(err("hidden shape"))?;
        let y = proj
            .forward(x)
            .and_then(|y| y.reshape((1, len, heads, self.head_dim)))
            .map_err(err("projection"))?;
        let y = match norm {
            Some(norm) => norm.forward(&y).map_err(err("head norm"))?,
            None => y,
        };
        y.transpose(1, 2)
            .and_then(|y| y.contiguous())
            .map_err(err("head layout"))
    }

    fn append_context(&self, context: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<(), Error> {
        let k = self.split_heads(&self.k_proj, Some(&self.k_norm), self.kv_heads, context)?;
        let k = rope_native(&k, cos, sin, MODEL_NAME)?
            .contiguous()
            .map_err(err("context key"))?;
        let v = self.split_heads(&self.v_proj, None, self.kv_heads, context)?;
        self.context
            .borrow_mut()
            .append(&k, &v)
            .map_err(err("append context"))?;
        Ok(())
    }

    /// One layer over the query block at `anchor`, the position of its first token.
    fn forward(
        &self,
        hidden: &Tensor,
        anchor: usize,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, Error> {
        let (_, block, width) = hidden.dims3().map_err(err("block shape"))?;
        let x = self
            .input_layernorm
            .forward(hidden)
            .map_err(err("input_layernorm"))?;
        let q = rope_native(
            &self.split_heads(&self.q_proj, Some(&self.q_norm), self.heads, &x)?,
            cos,
            sin,
            MODEL_NAME,
        )?;
        let k = rope_native(
            &self.split_heads(&self.k_proj, Some(&self.k_norm), self.kv_heads, &x)?,
            cos,
            sin,
            MODEL_NAME,
        )?;
        let v = self.split_heads(&self.v_proj, None, self.kv_heads, &x)?;
        // Every query sees the context from `anchor - window` on.
        let start = self
            .window
            .map_or(0, |window| anchor.saturating_sub(window));
        let context = self.context.borrow();
        let (k, v) = match (context.k(), context.v()) {
            (Some(ck), Some(cv)) if anchor > start => {
                let ck = ck.narrow(2, start, anchor - start).map_err(err("window"))?;
                let cv = cv.narrow(2, start, anchor - start).map_err(err("window"))?;
                (
                    Tensor::cat(&[&ck, &k], 2).map_err(err("keys"))?,
                    Tensor::cat(&[&cv, &v], 2).map_err(err("values"))?,
                )
            }
            _ => (k, v),
        };
        drop(context);
        let q = q.contiguous().map_err(err("query"))?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let attention = match flash_attention(&q, &k, &v, scale, true).map_err(err("attention"))? {
            Some(attention) => attention,
            None => scaled_dot_product_attention_gqa(
                &q,
                &k,
                &v,
                None,
                scale,
                true,
                self.heads / self.kv_heads,
            )
            .map_err(err("attention"))?,
        };
        let attention = attention
            .transpose(1, 2)
            .and_then(|a| a.reshape((1, block, self.heads * self.head_dim)))
            .and_then(|a| self.o_proj.forward(&a))
            .map_err(err("o_proj"))?;
        let hidden = (hidden + attention).map_err(err("attention residual"))?;
        let x = self
            .post_attention_layernorm
            .forward(&hidden)
            .map_err(err("post_attention_layernorm"))?;
        let gate = self
            .gate_proj
            .forward(&x)
            .and_then(|g| candle_nn::ops::silu(&g))
            .map_err(err("gate"))?;
        let up = self.up_proj.forward(&x).map_err(err("up"))?;
        let mlp = (gate * up)
            .and_then(|m| self.down_proj.forward(&m))
            .map_err(err("down"))?;
        let out = (hidden + mlp).map_err(err("mlp residual"))?;
        debug_assert_eq!(out.dim(2).ok(), Some(width));
        Ok(out)
    }
}

/// The PTPv2 draft with its own context cache for one sequence at a time.
pub(crate) struct Ptp2Draft {
    cfg: Ptp2Config,
    embed_tokens: Embedding,
    /// `(1, hidden)` embedding of every mask position.
    mask_embedding: Tensor,
    fc: Linear,
    hidden_norm: RmsNorm,
    layers: Vec<DraftLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    inv_freq: Vec<f32>,
    context_len: Cell<usize>,
    device: Device,
    dtype: DType,
}

impl Ptp2Draft {
    pub(crate) fn load(
        dir: &Path,
        cfg: Ptp2Config,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, Error> {
        let c = &cfg.transformer_layer_config;
        let files = crate::runtime::checkpoint::collect_safetensors(dir, MODEL_NAME)?;
        // SAFETY: the memory-mapped weight files must not change while the model is alive.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, device) }
            .map_err(err("load safetensors"))?;
        let aux = cfg.aux_hidden_state_layer_ids.len();
        let target_hidden = cfg.target_hidden_size.unwrap_or(c.hidden_size);
        let layers = (0..c.num_hidden_layers)
            .map(|layer| DraftLayer::load(&cfg, layer, vb.pp(format!("layers.{layer}"))))
            .collect::<Result<_, _>>()?;
        let half = c.head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| {
                (1. / c
                    .rope_parameters
                    .rope_theta
                    .powf((2 * i) as f64 / c.head_dim as f64)) as f32
            })
            .collect();
        Ok(Self {
            embed_tokens: embedding(c.vocab_size, c.hidden_size, vb.pp("embed_tokens"))
                .map_err(err("load embed_tokens"))?,
            mask_embedding: vb
                .get((1, c.hidden_size), "mask_embedding.weight")
                .map_err(err("load mask_embedding"))?,
            fc: linear_b(target_hidden * aux, c.hidden_size, false, vb.pp("fc"))
                .map_err(err("load fc"))?,
            hidden_norm: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("hidden_norm"))
                .map_err(err("load hidden_norm"))?,
            layers,
            norm: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("norm"))
                .map_err(err("load norm"))?,
            lm_head: linear_b(c.hidden_size, c.vocab_size, false, vb.pp("lm_head"))
                .map_err(err("load lm_head"))?,
            inv_freq,
            context_len: Cell::new(0),
            device: device.clone(),
            dtype,
            cfg,
        })
    }

    pub(crate) fn block_size(&self) -> usize {
        self.cfg.block_size
    }

    /// Target layers whose hidden states feed the context, in `fc` input order.
    pub(crate) fn aux_layers(&self) -> &[usize] {
        &self.cfg.aux_hidden_state_layer_ids
    }

    /// RoPE tables `(1, 1, len, head_dim)` for positions `start..start + len`, computed in f32.
    fn rope(&self, start: usize, len: usize) -> Result<(Tensor, Tensor), Error> {
        let half = self.inv_freq.len();
        let mut freqs = Vec::with_capacity(len * half * 2);
        for position in start..start + len {
            let row: Vec<f32> = self.inv_freq.iter().map(|f| position as f32 * f).collect();
            freqs.extend_from_slice(&row);
            freqs.extend_from_slice(&row);
        }
        let freqs = Tensor::from_vec(freqs, (1, 1, len, half * 2), &self.device)
            .map_err(err("rope positions"))?;
        let cos = freqs
            .cos()
            .and_then(|t| t.to_dtype(self.dtype))
            .map_err(err("rope cos"))?;
        let sin = freqs
            .sin()
            .and_then(|t| t.to_dtype(self.dtype))
            .map_err(err("rope sin"))?;
        Ok((cos, sin))
    }

    /// Drop the context of the previous sequence.
    pub(crate) fn reset(&self) {
        for layer in &self.layers {
            layer.context.borrow_mut().reset();
        }
        self.context_len.set(0);
    }

    /// Append the context of the next verified tokens from their auxiliary target hidden states, one
    /// `(1, len, hidden)` tensor per layer in [`aux_layers`](Self::aux_layers) order.
    pub(crate) fn append_context(&self, aux: &[Tensor]) -> Result<(), Error> {
        let refs: Vec<&Tensor> = aux.iter().collect();
        let joined = Tensor::cat(&refs, D::Minus1).map_err(err("aux concat"))?;
        let len = joined.dim(1).map_err(err("aux shape"))?;
        if len == 0 {
            return Ok(());
        }
        let context = self
            .fc
            .forward(&joined)
            .and_then(|c| self.hidden_norm.forward(&c))
            .map_err(err("context projection"))?;
        let (cos, sin) = self.rope(self.context_len.get(), len)?;
        for layer in &self.layers {
            layer.append_context(&context, &cos, &sin)?;
        }
        self.context_len.set(self.context_len.get() + len);
        Ok(())
    }

    /// Propose the `block_size` tokens following `bonus`, the next token after the context.
    pub(crate) fn propose(&self, bonus: u32) -> Result<Vec<u32>, Error> {
        let block = self.cfg.block_size;
        let anchor = self.context_len.get();
        let hidden_size = self.cfg.transformer_layer_config.hidden_size;
        let bonus = Tensor::new(&[[bonus]], &self.device)
            .and_then(|ids| self.embed_tokens.forward(&ids))
            .map_err(err("bonus embedding"))?;
        let mut hidden = if block > 1 {
            let masks = self
                .mask_embedding
                .unsqueeze(0)
                .and_then(|m| m.broadcast_as((1, block - 1, hidden_size)))
                .map_err(err("mask embedding"))?;
            Tensor::cat(&[&bonus, &masks], 1).map_err(err("query block"))?
        } else {
            bonus
        };
        let (cos, sin) = self.rope(anchor, block)?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, anchor, &cos, &sin)?;
        }
        let logits = self
            .norm
            .forward(&hidden)
            .and_then(|h| self.lm_head.forward(&h))
            .and_then(|l| l.squeeze(0))
            .map_err(err("logits"))?;
        greedy_rows(&logits)
    }
}
