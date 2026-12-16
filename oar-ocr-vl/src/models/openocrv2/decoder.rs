//! Greedy CTC and incremental autoregressive decoding.
use super::encoder::{Mlp, Rotary, attention};
use crate::api::error::Result;
use candle_core::{D, Tensor};
use candle_nn::{
    Embedding, Linear, RmsNorm, VarBuilder, embedding, kv_cache::KvCache, linear, linear_no_bias,
    rms_norm,
};

const CLASSES: usize = 19685;
const LIMIT: usize = 200;

struct Block {
    self_qkv: Linear,
    self_out: Linear,
    cross_q: Linear,
    cross_kv: Linear,
    cross_out: Linear,
    first: RmsNorm,
    second: RmsNorm,
    third: RmsNorm,
    ffn: Mlp,
}

impl Block {
    fn load(v: VarBuilder) -> Result<Self> {
        let projection = |name, n| linear_no_bias(384, n, v.pp(name));
        let norm = |i| rms_norm(384, 1e-6, v.pp(format!("norm{i}")));
        Ok(Self {
            self_qkv: projection("self_attn.qkv", 1152)?,
            self_out: projection("self_attn.out_proj", 384)?,
            cross_q: projection("cross_attn.q", 384)?,
            cross_kv: projection("cross_attn.kv", 768)?,
            cross_out: projection("cross_attn.out_proj", 384)?,
            first: norm(1)?,
            second: norm(2)?,
            third: norm(3)?,
            ffn: Mlp::load(384, v.pp("ffn"))?,
        })
    }

    fn memory(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, n, _) = x.dims3()?;
        let kv = x
            .apply(&self.cross_kv)?
            .reshape((b, n, 2, 12, 32))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        Ok((kv.get(0)?, kv.get(1)?))
    }

    fn step(
        &self,
        x: &Tensor,
        memory: &(Tensor, Tensor),
        cache: &mut KvCache,
        rotary: &Rotary,
    ) -> Result<Tensor> {
        let (q, k, v) = rotary.qkv(&x.apply(&self.first)?.apply(&self.self_qkv)?)?;
        let (k, v) = cache.append(&k, &v)?;
        let x = (x + attention(&q, &k.contiguous()?, &v.contiguous()?)?.apply(&self.self_out)?)?;
        let q = x
            .apply(&self.second)?
            .apply(&self.cross_q)?
            .reshape((x.dim(0)?, 12, 1, 32))?;
        let x = (x + attention(&q, &memory.0, &memory.1)?.apply(&self.cross_out)?)?;
        Ok((&x + self.ffn.forward(&x.apply(&self.third)?)?)?)
    }
}

pub(super) struct Ar {
    embedding: Embedding,
    layers: [Block; 2],
    norm: RmsNorm,
    output: Linear,
    rotary: Rotary,
}

impl Ar {
    fn load(v: VarBuilder) -> Result<Self> {
        Ok(Self {
            embedding: embedding(CLASSES + 2, 384, v.pp("embedding"))?,
            layers: [
                Block::load(v.pp("decoder.0"))?,
                Block::load(v.pp("decoder.1"))?,
            ],
            norm: rms_norm(384, 1e-6, v.pp("norm_out"))?,
            output: linear_no_bias(384, CLASSES, v.pp("tgt_word_prj"))?,
            rotary: Rotary::new(LIMIT, None, v.device())?,
        })
    }

    fn run(
        &self,
        x: &Tensor,
        chars: &[String],
        limit: Option<usize>,
    ) -> Result<Vec<(String, f32)>> {
        let batch = x.dim(0)?;
        let memory = self
            .layers
            .iter()
            .map(|l| l.memory(x))
            .collect::<Result<Vec<_>>>()?;
        let mut caches = self.layers.each_ref().map(|_| KvCache::new(2, LIMIT));
        let mut sequences = vec![Vec::new(); batch];
        let mut ids = vec![CLASSES as u32; batch]; // BOS
        for step in 0..limit.unwrap_or(LIMIT).min(LIMIT) {
            let rotary = self.rotary.at(step)?;
            let mut hidden =
                Tensor::from_slice(&ids, (batch, 1), x.device())?.apply(&self.embedding)?;
            for ((layer, kv), cache) in self.layers.iter().zip(&memory).zip(&mut caches) {
                hidden = layer.step(&hidden, kv, cache, &rotary)?;
            }
            let logits = hidden.squeeze(1)?.apply(&self.norm)?.apply(&self.output)?;
            let probs = candle_nn::ops::softmax_last_dim(&logits)?;
            let next = probs.argmax(D::Minus1)?.to_vec1::<u32>()?;
            let scores = probs.max(D::Minus1)?.to_vec1::<f32>()?;
            for i in 0..batch {
                if ids[i] != 0 {
                    ids[i] = next[i];
                    if next[i] != 0 {
                        sequences[i].push((next[i], scores[i]));
                    }
                }
            }
            if ids.iter().all(|&id| id == 0) {
                break;
            }
        }
        Ok(sequences
            .into_iter()
            .map(|s| decode(s, chars, false))
            .collect())
    }
}

pub(super) enum Decoder {
    Ctc(Linear),
    Ar(Box<Ar>),
}

impl Decoder {
    pub(super) fn load(v: VarBuilder, ctc: bool, chars: &[String]) -> Result<Self> {
        let valid = if ctc {
            chars.len() == CLASSES && chars[0] == "blank"
        } else {
            chars.len() == CLASSES + 2
                && chars[0] == "</s>"
                && chars[CLASSES] == "<s>"
                && chars[CLASSES + 1] == "<pad>"
        };
        if !valid {
            return Err(crate::Error::config(
                "OpenOCRv2: incompatible character table",
            ));
        }
        Ok(if ctc {
            Self::Ctc(linear(256, CLASSES, v.pp("fc"))?)
        } else {
            Self::Ar(Box::new(Ar::load(v)?))
        })
    }

    pub(super) fn run(
        &self,
        x: &Tensor,
        chars: &[String],
        limit: Option<usize>,
    ) -> Result<Vec<(String, f32)>> {
        match self {
            Self::Ar(ar) => ar.run(x, chars, limit),
            Self::Ctc(fc) => {
                let probs = candle_nn::ops::softmax_last_dim(&x.apply(fc)?)?;
                let ids = probs.argmax(D::Minus1)?.to_vec2::<u32>()?;
                let scores = probs.max(D::Minus1)?.to_vec2::<f32>()?;
                Ok(ids
                    .into_iter()
                    .zip(scores)
                    .map(|(row, s)| decode(row.into_iter().zip(s), chars, true))
                    .collect())
            }
        }
    }
}

fn decode(
    tokens: impl IntoIterator<Item = (u32, f32)>,
    chars: &[String],
    ctc: bool,
) -> (String, f32) {
    let (mut text, mut sum, mut count, mut previous) = (String::new(), 0., 0, 0);
    for (id, score) in tokens {
        if id != 0 && (!ctc || id != previous) {
            text.push_str(&chars[id as usize]);
            sum += score;
            count += 1;
        }
        previous = id;
    }
    let score = if count == 0 { 0. } else { sum / count as f32 };
    (clean(text, score), score)
}

// The reference folds long periodic tails even when their confidence is high.
fn clean(mut text: String, score: f32) -> String {
    let chars: Vec<_> = text.chars().collect();
    let mut best = 0;
    for period in 1..=3 {
        let mut chunks = chars.rchunks_exact(period);
        let Some(unit) = chunks.next() else { continue };
        let count = 1 + chunks.take_while(|&chunk| chunk == unit).count();
        let run = count * period;
        if count >= 4 && run >= 8 && run * 5 >= chars.len() * 3 && run > best {
            best = run;
            text = chars[..chars.len() - run + period].iter().collect();
        }
    }
    let stripped = text.trim();
    if stripped.is_empty()
        || (best > 0 && stripped.chars().count() < 2)
        || (score < 0.5 && !stripped.chars().any(char::is_alphanumeric))
    {
        String::new()
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_ctc_merges_adjacent_repeats_and_blank_resets_it() {
        let chars = ["".into(), "学".into()];
        let tokens = [(1, 1.), (1, 0.), (0, 0.), (1, 0.5)];
        assert_eq!(decode(tokens, &chars, true), ("学学".into(), 0.75));
        assert_eq!(
            decode(tokens[..2].iter().copied(), &chars, false),
            ("学学".into(), 0.5)
        );
        assert_eq!(clean("abc你好你好你好你好".into(), 0.9), "abc你好");
    }
}
