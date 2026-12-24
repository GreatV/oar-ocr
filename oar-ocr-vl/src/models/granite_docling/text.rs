use super::config::TextConfig;
use crate::Quantization;
use crate::runtime::{
    attention::{
        ATTENTION_CHUNK_SCRATCH_BUDGET, attention_query_chunk, flash_attention,
        speculative_decode_attention,
    },
    cache::TrimmableKvCache,
    layers::{LinearLayer, ParallelLinear, SwiGluMlp},
};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
    Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm,
};

/// Select the first vocabulary index on ties, including CUDA half-precision logits.
pub(super) fn greedy_ids(logits: &Tensor) -> Result<Vec<u32>> {
    crate::runtime::sampling::select_greedy_rows(logits, "Granite-Docling")
        .map_err(|e| candle_core::Error::Msg(e.to_string()))
}

/// Half-split RoPE tables shared by the target and the independently positioned MTP heads.
pub(super) struct Rope {
    cos: Tensor,
    sin: Tensor,
}
impl Rope {
    pub fn new(c: &TextConfig, len: usize, dtype: DType, device: &Device) -> Result<Self> {
        let half = c.hidden_size / c.num_attention_heads / 2;
        let freq: Vec<_> = (0..half)
            .map(|i| c.rope_parameters.rope_theta.powf(-(i as f64) / half as f64) as f32)
            .collect();
        let phase = Tensor::arange(0u32, len as u32, device)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?
            .broadcast_mul(&Tensor::from_vec(freq, (1, half), device)?)?;
        Ok(Self {
            cos: phase.cos()?.to_dtype(dtype)?,
            sin: phase.sin()?.to_dtype(dtype)?,
        })
    }
    pub fn at(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        Ok((
            self.cos.narrow(0, start, len)?,
            self.sin.narrow(0, start, len)?,
        ))
    }
}

pub(super) struct Block {
    norm: RmsNorm,
    post: RmsNorm,
    qkv: ParallelLinear<3>,
    out: LinearLayer,
    mlp: SwiGluMlp,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f64,
    residual: f64,
}
impl Block {
    pub fn load(c: &TextConfig, vb: VarBuilder, quant: Quantization) -> Result<Self> {
        let d = c.hidden_size;
        let hd = d / c.num_attention_heads;
        let attn = vb.pp("self_attn");
        let norm = rms_norm(d, c.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post = rms_norm(d, c.rms_norm_eps, vb.pp("post_attention_layernorm"))?;
        let kv = hd * c.num_key_value_heads;
        let qkv = if quant == Quantization::None && !vb.device().is_metal() {
            ParallelLinear::Separate([
                linear_no_bias(d, d, attn.pp("q_proj"))?,
                linear_no_bias(d, kv, attn.pp("k_proj"))?,
                linear_no_bias(d, kv, attn.pp("v_proj"))?,
            ])
        } else {
            ParallelLinear::load_quantized(
                d,
                [("q_proj", d), ("k_proj", kv), ("v_proj", kv)],
                quant,
                attn.clone(),
            )?
        };
        Ok(Self {
            norm,
            post,
            qkv,
            out: LinearLayer::load_no_bias(d, d, quant, attn.pp("o_proj"))?,
            mlp: SwiGluMlp::load_quantized(d, c.intermediate_size, quant, vb.pp("mlp"))?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            head_dim: hd,
            scale: c.attention_multiplier,
            residual: c.residual_multiplier,
        })
    }
    fn qkv(&self, norm: &Tensor, cs: &(Tensor, Tensor)) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, s, _) = norm.dims3()?;
        let project = |p: &Tensor, h| {
            p.reshape((b, s, h, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let rotate = |p| candle_nn::rotary_emb::rope(&p, &cs.0.contiguous()?, &cs.1.contiguous()?);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if norm.device().is_metal() {
            let [q, k, v] = self.qkv.forward_metal_heads(norm, self.head_dim)?;
            return Ok((
                rotate(q.contiguous()?)?,
                rotate(k.contiguous()?)?,
                v.contiguous()?,
            ));
        }
        if let ParallelLinear::Separate([q, k, v]) = &self.qkv {
            // Dense graph capture and eager inference both interleave projection with RoPE.
            return Ok((
                rotate(project(&q.forward(norm)?, self.heads)?)?,
                rotate(project(&k.forward(norm)?, self.kv_heads)?)?,
                project(&v.forward(norm)?, self.kv_heads)?,
            ));
        }
        let [q, k, v] = self.qkv.forward(norm)?;
        Ok((
            rotate(project(&q, self.heads)?)?,
            rotate(project(&k, self.kv_heads)?)?,
            project(&v, self.kv_heads)?,
        ))
    }
    fn project_attention(&self, x: &Tensor, attn: Tensor) -> Result<Tensor> {
        let attn = attn.transpose(1, 2)?.reshape(x.shape())?;
        self.out.forward(&attn)? * self.residual
    }

    fn scaled_mlp(&self, norm: &Tensor) -> Result<Tensor> {
        // Granite's BOS can exceed the F16 range in the intermediate SwiGLU
        // product. Move a power of two across its bias-free down projection.
        let up_scale = if norm.device().is_metal() && norm.dtype() == DType::F16 {
            1.0 / 32.0
        } else {
            1.0
        };
        let projected = self.mlp.forward_with_up_scale(norm, up_scale)?;
        projected * (self.residual / up_scale)
    }
    fn finish(&self, x: &Tensor, attn: Tensor) -> Result<Tensor> {
        let sum = (x + self.project_attention(x, attn)?)?;
        let mlp = self.scaled_mlp(&self.post.forward(&sum)?)?;
        sum + mlp
    }

    pub fn forward(
        &self,
        x: &Tensor,
        cs: &(Tensor, Tensor),
        cache: &mut TrimmableKvCache,
    ) -> Result<Tensor> {
        self.finish(x, self.attention(&self.norm.forward(x)?, cs, cache)?)
    }

    fn attention(
        &self,
        norm: &Tensor,
        cs: &(Tensor, Tensor),
        cache: &mut TrimmableKvCache,
    ) -> Result<Tensor> {
        let (q, k, v) = self.qkv(norm, cs)?;
        let past = cache.current_seq_len();
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let (k, v) = if cache.uses_q8(&q, q.dim(3)?) {
            if let Some(out) = cache.append_q8(&q, &k, &v, self.scale)? {
                return Ok(out);
            }
            (k, v)
        } else {
            cache.append(&k, &v)?
        };
        #[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
        let (k, v) = cache.append(&k, &v)?;
        let len = q.dim(2)?;
        let attn = if let Some(attn) = flash_attention(&q, &k, &v, self.scale, len > 1)? {
            attn
        } else {
            let chunk =
                attention_query_chunk(self.heads, past + len, ATTENTION_CHUNK_SCRATCH_BUDGET);
            let mut chunks = Vec::new();
            for offset in (0..len).step_by(chunk) {
                let count = chunk.min(len - offset);
                let keys = past + offset + count;
                chunks.push(speculative_decode_attention(
                    &q.narrow(2, offset, count)?,
                    &k.narrow(2, 0, keys)?,
                    &v.narrow(2, 0, keys)?,
                    None,
                    self.scale,
                    count > 1,
                    self.heads / self.kv_heads,
                )?);
            }
            Tensor::cat(&chunks, 2)?
        };
        Ok(attn)
    }
    #[cfg(feature = "cuda")]
    pub fn graph_forward(
        &self,
        x: &Tensor,
        cs: &(Tensor, Tensor),
        kv: &(Tensor, Tensor),
        lengths: &Tensor,
        query_lengths: &Tensor,
    ) -> Result<Tensor> {
        use crate::runtime::cuda::dynamic_kv::DynamicKvAppend;
        let (q, k, v) = self.qkv(&self.norm.forward(x)?, cs)?;
        let append = DynamicKvAppend {
            query_len: q.dim(2)?,
            cache_len: kv.0.dim(2)?,
        };
        kv.0.inplace_op3(&k.contiguous()?, lengths, &append)?;
        kv.1.inplace_op3(&v.contiguous()?, lengths, &append)?;
        // Match eager FlashAttention's accumulation; only the live KV bound changes on replay.
        let packed = |t: &Tensor| t.squeeze(0)?.transpose(0, 1);
        let attn = candle_flash_attn::flash_attn_varlen(
            &packed(&q)?,
            &packed(&kv.0)?,
            &packed(&kv.1)?,
            query_lengths,
            lengths,
            append.query_len,
            append.cache_len,
            self.scale as f32,
            append.query_len > 1,
        )?
        .transpose(0, 1)?
        .unsqueeze(0)?;
        self.finish(x, attn)
    }
}

pub(super) struct Text {
    pub embed: Embedding,
    pub blocks: Vec<Block>,
    pub norm: RmsNorm,
    pub head: LinearLayer,
    pub multiplier: f64,
    pub logits_scaling: f64,
}
impl Text {
    pub fn load(c: &TextConfig, vb: VarBuilder, quant: Quantization) -> Result<Self> {
        let text = vb.pp("model.text_model");
        let embed = embedding(c.vocab_size, c.hidden_size, text.pp("embed_tokens"))?;
        let head = if !c.tie_word_embeddings {
            linear_no_bias(c.hidden_size, c.vocab_size, vb.pp("lm_head"))?
        } else {
            Linear::new(embed.embeddings().clone(), None)
        };
        Ok(Self {
            head: LinearLayer::for_lm_head(head, quant)?,
            embed,
            blocks: (0..c.num_hidden_layers)
                .map(|i| Block::load(c, text.pp("layers").pp(i), quant))
                .collect::<Result<_>>()?,
            norm: rms_norm(c.hidden_size, c.rms_norm_eps, text.pp("norm"))?,
            multiplier: c.embedding_multiplier,
            logits_scaling: c.logits_scaling,
        })
    }
    pub fn forward(
        &self,
        emb: &Tensor,
        rope: &Rope,
        kv: &mut [TrimmableKvCache],
        deep: &[Tensor],
        positions: &Tensor,
    ) -> Result<Tensor> {
        let cs = rope.at(kv[0].current_seq_len(), emb.dim(1)?)?;
        let mut x = (emb * self.multiplier)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if deep.is_empty()
            && kv.len() >= self.blocks.len()
            && crate::runtime::metal::compact_half_rows(&x)
            && let Some(first) = self.blocks.first()
        {
            use crate::runtime::metal::norm_add::{NextNorm, norm_add_rms};
            let mut normed = first.norm.forward(&x)?;
            for (i, (block, cache)) in self.blocks.iter().zip(kv.iter_mut()).enumerate() {
                let attn = block.attention(&normed, &cs, cache)?;
                let delta = block.project_attention(&x, attn)?;
                let (sum, post) =
                    norm_add_rms(&x, &delta, None, &block.post, NextNorm::Standalone)?;
                let mlp = block.scaled_mlp(&post)?;
                let next = self.blocks.get(i + 1).map_or(&self.norm, |b| &b.norm);
                (x, normed) = norm_add_rms(&sum, &mlp, None, next, NextNorm::Standalone)?;
            }
            return Ok(normed);
        }
        for (i, (block, cache)) in self.blocks.iter().zip(kv).enumerate() {
            x = block.forward(&x, &cs, cache)?;
            if let Some(tap) = deep.get(i) {
                x = x.squeeze(0)?.index_add(positions, tap, 0)?.unsqueeze(0)?;
            }
        }
        self.norm.forward(&x)
    }
    pub fn predictions(
        &self,
        hidden: &Tensor,
        trace: bool,
    ) -> Result<crate::runtime::sampling::HeadOutput> {
        use crate::runtime::sampling::HeadOutput;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if !trace
            && let Some(ids) = self
                .head
                .try_metal_greedy_argmax(hidden, self.logits_scaling)?
        {
            return Ok(HeadOutput::Greedy(ids));
        }
        let _ = trace;
        Ok(HeadOutput::Logits(self.logits(hidden)?))
    }
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.head.forward(hidden)? / self.logits_scaling
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[test]
fn causal_prefill_matches_eager_prefixes_with_and_without_cached_keys() -> Result<()> {
    use crate::runtime::{
        attention::scaled_dot_product_attention_gqa, metal::vision_fixture::weights,
    };
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let vb = weights(DType::F16, &device);
    for past in [0, 19] {
        let len = 131;
        let scale = 0.125;
        let q = (vb.get((1, 4, len, 64), "q")? * 256.)?;
        let k = (vb.get((1, 2, past + len, 64), "k")? * 256.)?;
        let v = (vb.get(k.shape(), "v")? * 256.)?;
        let actual = candle_nn::ops::sdpa(&q, &k, &v, None, true, scale as f32, 1.)?;
        let cpu = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
        let (q, k, v) = (cpu(&q)?, cpu(&k)?, cpu(&v)?);
        let mut reference = Vec::new();
        for start in (0..len).step_by(17) {
            let count = (len - start).min(17);
            let end = past + start + count;
            reference.push(scaled_dot_product_attention_gqa(
                &q.narrow(2, start, count)?,
                &k.narrow(2, 0, end)?,
                &v.narrow(2, 0, end)?,
                None,
                scale,
                true,
                2,
            )?);
        }
        let delta = (cpu(&actual)? - Tensor::cat(&reference, 2)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(delta < 2e-3, "past={past}, maximum causal error {delta}");
    }
    Ok(())
}
