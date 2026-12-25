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

// Read the packed pairs in one transfer, without a heap allocation per CTC step.
#[cfg(feature = "cuda")]
fn cuda_greedy(logits: &Tensor, uniforms: &Tensor) -> Result<Vec<f32>> {
    let op = crate::runtime::cuda::SampleWithConfidence {
        temperature: 1.,
        greedy: true,
    };
    Ok(logits
        .contiguous()?
        .apply_op2_no_bwd(uniforms, &op)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

#[cfg(any(feature = "cuda", test))]
fn tokens(pairs: &[f32]) -> impl Iterator<Item = (u32, f32)> + '_ {
    pairs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[id, score]| (id as u32, score))
}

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
        // The cache keeps a fixed stride between heads even for a short prefix.
        let x = (x + attention(&q, &k, &v)?.apply(&self.self_out)?)?;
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
        if batch == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cuda")]
        let uniforms = x
            .device()
            .is_cuda()
            .then(|| Tensor::zeros(batch, candle_core::DType::F32, x.device()))
            .transpose()?;
        let greedy = |logits: &Tensor| -> Result<(Vec<u32>, Vec<f32>)> {
            #[cfg(feature = "cuda")]
            if let Some(uniforms) = &uniforms {
                return Ok(tokens(&cuda_greedy(logits, uniforms)?).unzip());
            }
            let probs = candle_nn::ops::softmax_last_dim(logits)?;
            Ok((
                probs.argmax(D::Minus1)?.to_vec1::<u32>()?,
                probs.max(D::Minus1)?.to_vec1::<f32>()?,
            ))
        };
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
            let (next, scores) = greedy(&logits)?;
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
                #[cfg(feature = "cuda")]
                if x.device().is_cuda() {
                    let (batch, steps, _) = x.dims3()?;
                    if batch == 0 || steps == 0 {
                        return Ok(vec![(String::new(), 0.); batch]);
                    }
                    let rows = batch * steps;
                    let uniforms = Tensor::zeros(rows, candle_core::DType::F32, x.device())?;
                    let logits = x.apply(fc)?.reshape((rows, CLASSES))?;
                    let pairs = cuda_greedy(&logits, &uniforms)?;
                    return Ok(decode_ctc_pairs(&pairs, steps, chars));
                }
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

#[cfg(any(feature = "cuda", test))]
fn decode_ctc_pairs(pairs: &[f32], steps: usize, chars: &[String]) -> Vec<(String, f32)> {
    pairs
        .chunks_exact(2 * steps)
        .map(|row| decode(tokens(row), chars, true))
        .collect()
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
    fn cached_prefix_attention_matches_contiguous() -> Result<()> {
        for batch in [1, 4] {
            let mut cache = KvCache::new(2, LIMIT);
            for step in 0..=5 {
                let values = |seed: usize| {
                    let data = (0..batch * 12 * 32)
                        .map(|i| ((i * 13 + seed + step * 29) % 103) as f32 / 51. - 1.)
                        .collect::<Vec<_>>();
                    Tensor::from_vec(data, (batch, 12, 1, 32), &candle_core::Device::Cpu)
                };
                let q = values(1)?;
                let (k, v) = cache.append(&values(7)?, &values(19)?)?;
                assert_eq!(k.stride(), &[12 * LIMIT * 32, LIMIT * 32, 32, 1]);
                let actual = attention(&q, &k, &v)?;
                let expected = attention(&q, &k.contiguous()?, &v.contiguous()?)?;
                assert_eq!(
                    actual.flatten_all()?.to_vec1::<f32>()?,
                    expected.flatten_all()?.to_vec1::<f32>()?
                );
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn fused_f32_greedy_keeps_first_tied_class() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let mut values = vec![-5f32; CLASSES * 2];
        values[17] = 5.;
        values[CLASSES - 1] = 5.;
        values[CLASSES + 1] = 5.;
        let logits = Tensor::from_vec(values, (2, CLASSES), &device)?;
        let uniforms = Tensor::zeros(2, candle_core::DType::F32, &device)?;
        let pairs = cuda_greedy(&logits, &uniforms)?;
        let probs = candle_nn::ops::softmax_last_dim(&logits)?;
        let scores = probs.max(D::Minus1)?.to_vec1::<f32>()?;
        assert_eq!([pairs[0], pairs[2]], [17., 1.]);
        for ((_, actual), expected) in tokens(&pairs).zip(scores) {
            assert!((actual - expected).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn packed_ctc_resets_repeats_between_rows() {
        let chars = ["".into(), "a".into(), "b".into()];
        let pairs = [1., 1., 1., 0.25, 2., 0.5, 2., 0.5, 0., 1., 2., 0.25];
        assert_eq!(
            decode_ctc_pairs(&pairs, 3, &chars),
            [("ab".into(), 0.75), ("bb".into(), 0.375)]
        );
    }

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
