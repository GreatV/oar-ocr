//! The chain advances on verified target rows. Only the speculative suffix of each head's KV is rolled back.
use super::{
    config::TextConfig,
    text::{Block, Rope, Text, greedy_ids},
};
use crate::runtime::{cache::TrimmableKvCache, layers::LinearLayer, sampling::device_greedy_rows};
use candle_core::{D, Result, Tensor};
use candle_nn::{Module, RmsNorm, VarBuilder, rms_norm};

pub(super) struct Head {
    enorm: RmsNorm,
    hnorm: RmsNorm,
    project: LinearLayer,
    block: Block,
    post: RmsNorm,
}
impl Head {
    pub fn load(c: &TextConfig, vb: VarBuilder, quant: crate::Quantization) -> Result<Self> {
        let norm = |name| rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp(name));
        Ok(Self {
            enorm: norm("enorm")?,
            hnorm: norm("hnorm")?,
            post: norm("post_norm")?,
            project: LinearLayer::load_no_bias(
                2 * c.hidden_size,
                c.hidden_size,
                quant,
                vb.pp("eh_proj"),
            )?,
            block: Block::load(c, vb, quant)?,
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
    pub fn new(count: usize, capacity: usize, kv_quant: crate::KvCacheQuantization) -> Self {
        Self {
            kv: (0..count)
                .map(|_| TrimmableKvCache::new_with_quant(2, capacity, kv_quant))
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
    ) -> Result<Tensor> {
        let device = hidden.device();
        let mut embeddings = text
            .embed
            .forward(&Tensor::new(ids, device)?.unsqueeze(0)?)?;
        let mut rows = hidden.clone();
        let mut draft: Vec<Tensor> = Vec::with_capacity(heads.len());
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
                let draft_embed = text.embed.forward(&Tensor::cat(&draft, 0)?.unsqueeze(0)?)?;
                input = Tensor::cat(&[&embeddings, &draft_embed], 1)?;
            }
            let count = rows.dim(1)?;
            let out = head.predict(&input, &hidden, &mut self.kv[i], rope)?;
            self.committed[i] += count;
            rows = out.narrow(1, 0, count)?;
            previous_suffix = (i > 0).then(|| out.narrow(1, count, i)).transpose()?;
            let last = out.narrow(1, out.dim(1)? - 1, 1)?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if let Some(ids) = text.head.try_metal_greedy_argmax(&last, 1.)? {
                draft.push(ids);
                continue;
            }
            let logits = text.head.forward(&last)?;
            let rows = logits.squeeze(0)?;
            let token = match device_greedy_rows(&rows, "Granite-Docling")
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?
            {
                Some(ids) => ids,
                None => Tensor::new(greedy_ids(&rows)?.as_slice(), device)?,
            };
            draft.push(token);
        }
        Tensor::cat(&draft, 0)
    }
}
