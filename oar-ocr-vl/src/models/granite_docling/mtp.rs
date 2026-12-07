//! The chain advances on verified target rows. Only the speculative suffix of each head's KV is rolled back.
use super::{
    config::TextConfig,
    text::{Block, Rope, Text, greedy_ids},
};
use crate::runtime::cache::TrimmableKvCache;
use candle_core::{D, Result, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, linear_no_bias, rms_norm};

pub(super) struct Head {
    enorm: RmsNorm,
    hnorm: RmsNorm,
    project: Linear,
    block: Block,
    post: RmsNorm,
}
impl Head {
    pub fn load(c: &TextConfig, vb: VarBuilder) -> Result<Self> {
        let norm = |name| rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp(name));
        Ok(Self {
            enorm: norm("enorm")?,
            hnorm: norm("hnorm")?,
            post: norm("post_norm")?,
            project: linear_no_bias(2 * c.hidden_size, c.hidden_size, vb.pp("eh_proj"))?,
            block: Block::load(c, vb, crate::Quantization::None)?,
        })
    }
    fn predict(
        &self,
        emb: &Tensor,
        h: &Tensor,
        kv: &mut TrimmableKvCache,
        rope: &Rope,
    ) -> Result<Tensor> {
        let input = self.project.forward(&Tensor::cat(
            &[self.enorm.forward(emb)?, self.hnorm.forward(h)?],
            D::Minus1,
        )?)?;
        let cs = rope.at(kv.current_seq_len(), input.dim(1)?)?;
        self.post.forward(&self.block.forward(&input, &cs, kv)?)
    }
}

pub(super) struct Chain {
    kv: Vec<TrimmableKvCache>,
    pending: Vec<Option<Tensor>>,
    committed: Vec<usize>,
}
impl Chain {
    pub fn new(count: usize, capacity: usize) -> Self {
        Self {
            kv: (0..count)
                .map(|_| TrimmableKvCache::new(2, capacity))
                .collect(),
            pending: vec![None; count],
            committed: vec![0; count],
        }
    }
    /// Each row of hidden predicted the token at the corresponding index of ids.
    pub fn draft(
        &mut self,
        heads: &[Head],
        text: &Text,
        ids: &[u32],
        hidden: &Tensor,
        rope: &Rope,
    ) -> Result<Vec<u32>> {
        let device = hidden.device();
        let mut embeddings = text
            .embed
            .forward(&Tensor::new(ids, device)?.unsqueeze(0)?)?;
        let mut rows = hidden.clone();
        let mut draft = Vec::new();
        let mut previous_suffix = None;
        for (i, head) in heads.iter().enumerate() {
            self.kv[i].trim_to(self.committed[i])?;
            let mut input = embeddings.clone();
            let mut hidden = rows.clone();
            if i > 0 {
                let len = rows.dim(1)?;
                if len == 0 {
                    break;
                }
                let last = rows.narrow(1, len - 1, 1)?;
                let prefix = rows.narrow(1, 0, len - 1)?;
                rows = if let Some(prev) = self.pending[i].replace(last.clone()) {
                    Tensor::cat(&[prev, prefix], 1)?
                } else {
                    embeddings = embeddings.narrow(1, 1, len - 1)?;
                    prefix
                };
                let mut parts = vec![rows.clone(), last];
                parts.extend(previous_suffix.take());
                hidden = Tensor::cat(&parts, 1)?;
                let draft_embed = text
                    .embed
                    .forward(&Tensor::new(draft.as_slice(), device)?.unsqueeze(0)?)?;
                input = Tensor::cat(&[&embeddings, &draft_embed], 1)?;
            }
            let count = rows.dim(1)?;
            let out = head.predict(&input, &hidden, &mut self.kv[i], rope)?;
            self.committed[i] += count;
            rows = out.narrow(1, 0, count)?;
            previous_suffix = (i > 0).then(|| out.narrow(1, count, i)).transpose()?;
            let logits = text.head.forward(&out.narrow(1, out.dim(1)? - 1, 1)?)?;
            draft.push(greedy_ids(&logits)?[0]);
        }
        Ok(draft)
    }
}
