//! DFlash2 parallel draft for Nemotron Parse family checkpoints.
//!
//! The draft reads context K/V projected from intermediate target decoder layers. Its queries
//! are the newest target token followed by mask tokens, and all of them attend non-causally to
//! that context and to each other in one pass. Each layer wraps attention and its MLP in
//! input-dependent grouped convolutions over the query block. A low-rank candidate selector then
//! walks the top-k tokens of every mask row, scoring each candidate against the previous choice.
//! The target verifies the proposals, so they only affect speed, never the output.
use super::decoder::Decoder;
use crate::{
    Error,
    runtime::{
        attention::{RotaryEmbedding, scaled_dot_product_attention_gqa},
        cache::TrimmableKvCache,
        checkpoint::{collect_safetensors, load_json_config},
        tensor::rope_native,
    },
};
use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, linear_no_bias, rms_norm};
use serde::Deserialize;
use std::path::Path;

const NAME: &str = "Nemotron Parse DFlash2";

#[derive(Debug, Deserialize)]
struct DraftOptions {
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    projector_type: String,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    causal: Option<bool>,
    sample_from_anchor: Option<bool>,
    input_embedding_scale: Option<f64>,
    output_multiplier: Option<f64>,
    final_logit_softcapping: Option<f64>,
    block_size: Option<usize>,
}

/// `dflash2/config.json`.
#[derive(Debug, Deserialize)]
struct Config {
    block_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    hidden_act: String,
    rms_norm_eps: f64,
    rope_theta: f64,
    vocab_size: usize,
    is_causal: Option<bool>,
    dflash_config: DraftOptions,
}

impl Config {
    /// Reject anything this draft does not implement, and any mismatch with the target.
    fn validate(
        &self,
        target_vocab: usize,
        target_hidden: usize,
        target_layers: usize,
    ) -> std::result::Result<(), String> {
        let draft = &self.dflash_config;
        let neutral = |value: Option<f64>, default: f64| value.is_none_or(|v| v == default);
        if draft.projector_type != "dflash2" {
            return Err(format!(
                "unsupported projector type {:?}",
                draft.projector_type
            ));
        }
        if self.is_causal == Some(true)
            || draft.causal == Some(true)
            || draft.sample_from_anchor == Some(true)
            || self.hidden_act != "silu"
            || !neutral(draft.input_embedding_scale, 1.0)
            || !neutral(draft.output_multiplier, 1.0)
            || !neutral(draft.final_logit_softcapping, 0.0)
        {
            return Err("only the non-causal, fill-in, SiLU DFlash2 layout with unscaled embeddings and logits is supported".into());
        }
        if self.vocab_size != target_vocab || self.hidden_size != target_hidden {
            return Err(format!(
                "draft vocab/hidden {}/{} do not match the target's {target_vocab}/{target_hidden}",
                self.vocab_size, self.hidden_size
            ));
        }
        let layers = &draft.target_layer_ids;
        if layers.is_empty()
            || layers.windows(2).any(|pair| pair[0] >= pair[1])
            || layers.iter().any(|&id| id >= target_layers)
        {
            return Err(format!(
                "target layer ids {layers:?} must be strictly increasing and below {target_layers}"
            ));
        }
        if self
            .dflash_config
            .block_size
            .is_some_and(|size| size != self.block_size)
        {
            return Err("dflash_config.block_size differs from block_size".into());
        }
        // `0.is_multiple_of(n)` holds, so zero sizes need their own check.
        if [
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.head_dim,
            self.vocab_size,
        ]
        .contains(&0)
            || self.block_size < 2
            || self.num_hidden_layers == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self.head_dim.is_multiple_of(2)
            || draft.conv_group_size == 0
            || !self.hidden_size.is_multiple_of(draft.conv_group_size)
            || draft.conv_kernel_size == 0
            || draft.selector_rank == 0
            || !(1..=self.vocab_size).contains(&draft.selector_top_k)
            || draft.mask_token_id as usize >= self.vocab_size
        {
            return Err("invalid block, attention, convolution or selector sizes".into());
        }
        Ok(())
    }
}

/// Per-row grouped convolution over the query block. Each of the two sides has a learned base
/// kernel plus a per-row, per-group delta projected from the side's input.
struct GroupedConv {
    base: Tensor,
    projection: Linear,
    taps: usize,
    groups: usize,
    group_size: usize,
}

impl GroupedConv {
    fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let taps = cfg.dflash_config.conv_kernel_size;
        let group_size = cfg.dflash_config.conv_group_size;
        let groups = cfg.hidden_size / group_size;
        Ok(Self {
            base: vb.get((2, taps, cfg.hidden_size), "base_kernel")?,
            projection: linear_no_bias(
                cfg.hidden_size,
                2 * taps * groups,
                vb.pp("kernel_projection"),
            )?,
            taps,
            groups,
            group_size,
        })
    }

    /// Convolve the first side and return the second side's coefficients.
    fn prepare(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let rows = x.dim(0)?;
        let coefficients =
            self.projection
                .forward(x)?
                .reshape((rows, 2, self.taps, self.groups))?;
        let first = self.convolve(x, &coefficients.i((.., 0))?, 0)?;
        Ok((first, coefficients.i((.., 1))?))
    }

    fn finish(&self, x: &Tensor, coefficients: &Tensor) -> Result<Tensor> {
        self.convolve(x, coefficients, 1)
    }

    /// `out[r] = sum_t (base[t] + delta[r, t]) * x[r - t]`, with rows before the block start
    /// treated as zero. The rows are exactly one query block.
    fn convolve(&self, x: &Tensor, delta: &Tensor, side: usize) -> Result<Tensor> {
        let (rows, hidden) = x.dims2()?;
        let blocks = x.reshape((rows, self.groups, self.group_size))?;
        let mut output: Option<Tensor> = None;
        for tap in 0..self.taps.min(rows) {
            let coefficients = self
                .base
                .i((side, tap))?
                .reshape((1, self.groups, self.group_size))?
                .broadcast_add(&delta.i((.., tap))?.unsqueeze(2)?)?;
            let shifted = if tap == 0 {
                blocks.clone()
            } else {
                let zeros =
                    Tensor::zeros((tap, self.groups, self.group_size), x.dtype(), x.device())?;
                Tensor::cat(&[&zeros, &blocks.narrow(0, 0, rows - tap)?], 0)?
            };
            let term = (coefficients * shifted)?;
            output = Some(match output {
                Some(sum) => (sum + term)?,
                None => term,
            });
        }
        output
            .expect("convolution has at least one tap")
            .reshape((rows, hidden))
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (hidden, d) = (cfg.hidden_size, cfg.head_dim);
        let (heads, kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        Ok(Self {
            q: linear_no_bias(hidden, heads * d, vb.pp("q_proj"))?,
            k: linear_no_bias(hidden, kv_heads * d, vb.pp("k_proj"))?,
            v: linear_no_bias(hidden, kv_heads * d, vb.pp("v_proj"))?,
            o: linear_no_bias(heads * d, hidden, vb.pp("o_proj"))?,
            q_norm: rms_norm(d, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(d, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            heads,
            kv_heads,
            head_dim: d,
        })
    }

    /// `(rows, hidden)` to `(1, heads, rows, head_dim)`, optionally normalized per head.
    fn heads(&self, projected: Tensor, heads: usize, norm: Option<&RmsNorm>) -> Result<Tensor> {
        let rows = projected.dim(0)?;
        let projected = projected.reshape((rows, heads, self.head_dim))?;
        let projected = match norm {
            Some(norm) => norm.forward(&projected)?,
            None => projected,
        };
        projected.transpose(0, 1)?.unsqueeze(0)?.contiguous()
    }

    fn project_kv(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<(Tensor, Tensor)> {
        let k = self.heads(self.k.forward(x)?, self.kv_heads, Some(&self.k_norm))?;
        let v = self.heads(self.v.forward(x)?, self.kv_heads, None)?;
        Ok((rope(&k, cos, sin)?, v))
    }

    /// Non-causal attention of the query block to the context and to itself. The query K/V are
    /// removed from `cache` again afterwards.
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut TrimmableKvCache,
    ) -> Result<Tensor> {
        let rows = x.dim(0)?;
        let q = rope(
            &self.heads(self.q.forward(x)?, self.heads, Some(&self.q_norm))?,
            cos,
            sin,
        )?;
        let (k, v) = self.project_kv(x, cos, sin)?;
        let context = cache.current_seq_len();
        let (k, v) = cache.append(&k, &v)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let attended = scaled_dot_product_attention_gqa(
            &q,
            &k,
            &v,
            None,
            scale,
            false,
            self.heads / self.kv_heads,
        );
        cache.trim_to(context)?;
        attended?
            .squeeze(0)?
            .transpose(0, 1)?
            .reshape((rows, self.heads * self.head_dim))?
            .apply(&self.o)
    }
}

fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    rope_native(x, cos, sin, NAME).map_err(|e| candle_core::Error::Msg(e.to_string()))
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Module for Mlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        (candle_nn::ops::silu(&self.gate.forward(x)?)? * self.up.forward(x)?)?.apply(&self.down)
    }
}

struct Layer {
    input_norm: RmsNorm,
    attention_conv: GroupedConv,
    attention: Attention,
    post_norm: RmsNorm,
    mlp_conv: GroupedConv,
    mlp: Mlp,
}

impl Layer {
    fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (hidden, inner) = (cfg.hidden_size, cfg.intermediate_size);
        let mlp = vb.pp("mlp");
        Ok(Self {
            input_norm: rms_norm(hidden, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            attention_conv: GroupedConv::load(cfg, vb.pp("attention_conv"))?,
            attention: Attention::load(cfg, vb.pp("self_attn"))?,
            post_norm: rms_norm(hidden, cfg.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
            mlp_conv: GroupedConv::load(cfg, vb.pp("mlp_conv"))?,
            mlp: Mlp {
                gate: linear_no_bias(hidden, inner, mlp.pp("gate_proj"))?,
                up: linear_no_bias(hidden, inner, mlp.pp("up_proj"))?,
                down: linear_no_bias(inner, hidden, mlp.pp("down_proj"))?,
            },
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut TrimmableKvCache,
    ) -> Result<Tensor> {
        let (x, coefficients) = self
            .attention_conv
            .prepare(&hidden.apply(&self.input_norm)?)?;
        let x = self.attention.forward(&x, cos, sin, cache)?;
        let hidden = (hidden + self.attention_conv.finish(&x, &coefficients)?)?;
        let (x, coefficients) = self.mlp_conv.prepare(&hidden.apply(&self.post_norm)?)?;
        let x = self.mlp.forward(&x)?;
        hidden + self.mlp_conv.finish(&x, &coefficients)?
    }
}

/// Low-rank pairwise scores between consecutive proposals.
struct Selector {
    predecessor: Tensor,
    successor: Tensor,
    hidden: Linear,
    top_k: usize,
}

impl Selector {
    /// `scores[s][p][c]`: candidate `c` of step `s` after candidate `p` of step `s - 1` (or
    /// after `anchor` for the first step), flattened.
    fn scores(
        &self,
        hidden: &Tensor,
        candidates: &[u32],
        unary: &[f32],
        anchor: u32,
    ) -> Result<Vec<f32>> {
        let (steps, k, device) = (hidden.dim(0)?, self.top_k, hidden.device());
        let rank = self.predecessor.dim(1)?;
        let mut previous = vec![anchor; k];
        previous.extend_from_slice(&candidates[..(steps - 1) * k]);
        let gather = |table: &Tensor, ids: &[u32]| -> Result<Tensor> {
            table
                .index_select(&Tensor::new(ids, device)?, 0)?
                .reshape((steps, k, rank))
        };
        let projected = self.hidden.forward(hidden)?.unsqueeze(1)?;
        let edges = gather(&self.predecessor, &previous)?
            .broadcast_mul(&projected)?
            .matmul(&gather(&self.successor, candidates)?.transpose(1, 2)?)?;
        let unary = Tensor::from_slice(unary, (steps, 1, k), device)?;
        edges
            .to_dtype(DType::F32)?
            .broadcast_add(&unary)?
            .flatten_all()?
            .to_vec1()
    }
}

/// The `k` highest finite values of `row` as `(id, value)`, best first, lower ids first on ties.
fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (id, &value) in row.iter().enumerate() {
        if value.is_nan() || (best.len() == k && value <= best[k - 1].1) {
            continue;
        }
        let at = best.partition_point(|&(_, kept)| kept >= value);
        best.insert(at, (id as u32, value));
        best.truncate(k);
    }
    best
}

/// Greedy walk through the pairwise scores: each step takes its best candidate given the
/// previous step's choice.
fn walk(candidates: &[u32], scores: &[f32], k: usize) -> Vec<u32> {
    let mut previous = 0;
    (0..candidates.len() / k)
        .map(|step| {
            let row = &scores[(step * k + previous) * k..][..k];
            previous = (0..k).fold(0, |best, c| if row[c] > row[best] { c } else { best });
            candidates[step * k + previous]
        })
        .collect()
}

pub(super) struct Draft {
    fc: Linear,
    hidden_norm: RmsNorm,
    layers: Vec<Layer>,
    norm: RmsNorm,
    selector: Selector,
    lm_head: Linear,
    rotary: RotaryEmbedding,
    target_layers: Vec<usize>,
    block_size: usize,
    mask_token_id: u32,
    dtype: DType,
    device: Device,
}

impl Draft {
    pub fn load(
        dir: &Path,
        target: &Decoder,
        dtype: DType,
        device: &Device,
    ) -> std::result::Result<Self, Error> {
        if !dir.join("config.json").is_file() {
            return Err(Error::config(format!(
                "{NAME}: no draft config in {}",
                dir.display()
            )));
        }
        let cfg: Config = load_json_config(dir.join("config.json"), NAME, "config.json")?;
        let (vocab, hidden) = target.lm_head_weight().dims2()?;
        cfg.validate(vocab, hidden, target.num_layers())
            .map_err(|message| Error::config(format!("{NAME}: {message}")))?;
        let paths = collect_safetensors(dir, NAME)?;
        // SAFETY: The draft files must remain unchanged while the parser is alive.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&paths, dtype, device)? };
        let selector = vb.pp("candidate_selector");
        let (rank, targets) = (
            cfg.dflash_config.selector_rank,
            cfg.dflash_config.target_layer_ids.len(),
        );
        Ok(Self {
            fc: linear_no_bias(targets * hidden, hidden, vb.pp("fc"))?,
            hidden_norm: rms_norm(hidden, cfg.rms_norm_eps, vb.pp("hidden_norm"))?,
            layers: (0..cfg.num_hidden_layers)
                .map(|i| Layer::load(&cfg, vb.pp("layers").pp(i)))
                .collect::<Result<_>>()?,
            norm: rms_norm(hidden, cfg.rms_norm_eps, vb.pp("norm"))?,
            selector: Selector {
                predecessor: selector.get((vocab, rank), "predecessor_codebook")?,
                successor: selector.get((vocab, rank), "successor_codebook")?,
                hidden: linear_no_bias(hidden, rank, selector.pp("hidden_projection"))?,
                top_k: cfg.dflash_config.selector_top_k,
            },
            lm_head: Linear::new(target.lm_head_weight().clone(), None),
            rotary: RotaryEmbedding::new_dynamic(cfg.head_dim, cfg.rope_theta, device)?,
            target_layers: cfg.dflash_config.target_layer_ids,
            block_size: cfg.block_size,
            mask_token_id: cfg.dflash_config.mask_token_id,
            dtype,
            device: device.clone(),
        })
    }

    /// Zero-based target layers whose outputs form the draft context.
    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    pub fn num_speculative_tokens(&self) -> usize {
        self.block_size - 1
    }

    pub fn cache(&self, capacity: usize) -> Vec<TrimmableKvCache> {
        (0..self.layers.len())
            .map(|_| TrimmableKvCache::new(2, capacity))
            .collect()
    }

    fn rope(&self, start: usize, len: usize) -> std::result::Result<(Tensor, Tensor), Error> {
        let positions: Vec<i64> = (start as i64..(start + len) as i64).collect();
        let positions = Tensor::from_vec(positions, (1, 1, len), &self.device)?;
        self.rotary.forward_multi_axis(&positions, self.dtype)
    }

    /// Project target layer outputs `(1, rows, layers * hidden)` at positions `start..` into
    /// every draft layer's context.
    pub fn append_context(
        &self,
        aux: &Tensor,
        start: usize,
        cache: &mut [TrimmableKvCache],
    ) -> std::result::Result<(), Error> {
        let rows = aux.dim(1)?;
        let x = aux.squeeze(0)?.apply(&self.fc)?.apply(&self.hidden_norm)?;
        let (cos, sin) = self.rope(start, rows)?;
        for (layer, kv) in self.layers.iter().zip(cache.iter_mut()) {
            let (k, v) = layer.attention.project_kv(&x, &cos, &sin)?;
            kv.append(&k, &v)?;
        }
        Ok(())
    }

    /// Propose the tokens that follow `anchor`, the newest target token, which sits right after
    /// the current context.
    pub fn propose(
        &self,
        target: &Decoder,
        anchor: u32,
        cache: &mut [TrimmableKvCache],
    ) -> std::result::Result<Vec<u32>, Error> {
        let mut ids = vec![self.mask_token_id; self.block_size];
        ids[0] = anchor;
        let mut hidden = target.embed(&Tensor::new(ids.as_slice(), &self.device)?)?;
        let (cos, sin) = self.rope(cache[0].current_seq_len(), self.block_size)?;
        for (layer, kv) in self.layers.iter().zip(cache.iter_mut()) {
            hidden = layer.forward(&hidden, &cos, &sin, kv)?;
        }
        let steps = self.block_size - 1;
        let hidden = hidden.narrow(0, 1, steps)?.apply(&self.norm)?;
        let logits = hidden
            .apply(&self.lm_head)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let k = self.selector.top_k;
        let (mut candidates, mut unary) =
            (Vec::with_capacity(steps * k), Vec::with_capacity(steps * k));
        for row in &logits {
            for (id, value) in top_k(row, k) {
                candidates.push(id);
                unary.push(value);
            }
        }
        if candidates.len() != steps * k {
            // Fewer than k finite logits: fall back to the unary order of each row.
            return Ok(logits
                .iter()
                .map(|row| top_k(row, 1).first().map_or(0, |c| c.0))
                .collect());
        }
        let scores = self.selector.scores(&hidden, &candidates, &unary, anchor)?;
        Ok(walk(&candidates, &scores, k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        serde_json::from_str(
            r#"{"block_size": 33, "hidden_size": 1024, "intermediate_size": 4096,
                "num_hidden_layers": 3, "num_attention_heads": 16, "num_key_value_heads": 8,
                "head_dim": 64, "hidden_act": "silu", "rms_norm_eps": 1e-6, "rope_theta": 1e6,
                "vocab_size": 72512, "is_causal": false,
                "dflash_config": {"mask_token_id": 3, "target_layer_ids": [1, 4, 8],
                    "causal": false, "projector_type": "dflash2", "conv_kernel_size": 2,
                    "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                    "block_size": 33}}"#,
        )
        .unwrap()
    }

    #[test]
    fn validates_against_the_target() {
        assert!(config().validate(72512, 1024, 10).is_ok());
        assert!(
            config().validate(72512, 1024, 8).is_err(),
            "layer 8 needs a 9+ layer target"
        );
        assert!(config().validate(70000, 1024, 10).is_err());
        let mut causal = config();
        causal.dflash_config.causal = Some(true);
        assert!(causal.validate(72512, 1024, 10).is_err());
        let mut unsorted = config();
        unsorted.dflash_config.target_layer_ids = vec![4, 1, 8];
        assert!(unsorted.validate(72512, 1024, 10).is_err());
        let mut no_heads = config();
        no_heads.num_attention_heads = 0;
        assert!(no_heads.validate(72512, 1024, 10).is_err());
        let mut block = config();
        block.dflash_config.block_size = Some(17);
        assert!(block.validate(72512, 1024, 10).is_err());
    }

    #[test]
    fn grouped_conv_matches_its_definition() -> Result<()> {
        let device = Device::Cpu;
        let (rows, groups, group_size, taps) = (3, 2, 2, 2);
        let hidden = groups * group_size;
        let base = Tensor::arange(0f32, (2 * taps * hidden) as f32, &device)?
            .reshape((2, taps, hidden))?;
        let conv = GroupedConv {
            base: base.clone(),
            projection: Linear::new(
                Tensor::zeros((2 * taps * groups, hidden), DType::F32, &device)?,
                None,
            ),
            taps,
            groups,
            group_size,
        };
        let x =
            Tensor::arange(1f32, (rows * hidden + 1) as f32, &device)?.reshape((rows, hidden))?;
        let delta = Tensor::arange(0f32, (rows * taps * groups) as f32, &device)?
            .reshape((rows, taps, groups))?;
        let output = conv.convolve(&x, &delta, 1)?.to_vec2::<f32>()?;
        let (x, base, delta) = (
            x.to_vec2::<f32>()?,
            base.to_vec3::<f32>()?,
            delta.to_vec3::<f32>()?,
        );
        for r in 0..rows {
            for c in 0..hidden {
                let expected: f32 = (0..taps)
                    .filter(|&t| r >= t)
                    .map(|t| (base[1][t][c] + delta[r][t][c / group_size]) * x[r - t][c])
                    .sum();
                assert_eq!(output[r][c], expected, "row {r} channel {c}");
            }
        }
        Ok(())
    }

    #[test]
    fn selector_walk_follows_the_previous_choice() {
        assert_eq!(
            top_k(&[0.5, 2.0, f32::NAN, 2.0, -1.0], 3),
            vec![(1, 2.0), (3, 2.0), (0, 0.5)]
        );
        // Two steps of two candidates. Step 0 picks candidate 1 (id 11); step 1 must then read
        // the row after candidate 1, whose best is candidate 0 (id 20), although the row after
        // candidate 0 prefers id 21.
        let candidates = [10, 11, 20, 21];
        let scores = [0.0, 1.0, 0.0, 1.0, 0.0, 5.0, 3.0, 2.0];
        assert_eq!(walk(&candidates, &scores, 2), vec![11, 20]);
    }
}
