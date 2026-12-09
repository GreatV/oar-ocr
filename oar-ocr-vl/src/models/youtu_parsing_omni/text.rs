use super::config::TextConfig;
use super::layers::{Mlp, rotary};
use crate::Quantization;
use crate::runtime::attention::{
    ATTENTION_CHUNK_SCRATCH_BUDGET, attention_query_chunk, flash_attention,
    scaled_dot_product_attention,
};
use crate::runtime::cache::TrimmableKvCache;
use crate::runtime::layers::{LinearLayer, residual_rms_norm};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
    Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm,
};
use std::cell::RefCell;

struct Attention {
    query_a: Option<(LinearLayer, RmsNorm)>,
    query_b: LinearLayer,
    kv_a: LinearLayer,
    kv_norm: RmsNorm,
    kv_b: Linear,
    key_weight: Tensor,
    value_weight: Tensor,
    output: LinearLayer,
    cfg: TextConfig,
    cache: RefCell<TrimmableKvCache>,
}

impl Attention {
    fn load(cfg: &TextConfig, vb: VarBuilder<'_>, quant: Quantization) -> Result<Self> {
        let query_a = cfg
            .q_lora_rank
            .map(|rank| {
                Ok::<_, candle_core::Error>((
                    LinearLayer::load_no_bias(cfg.hidden_size, rank, quant, vb.pp("q_a_proj"))?,
                    rms_norm(rank, 1e-6, vb.pp("q_a_layernorm"))?,
                ))
            })
            .transpose()?;
        let query_b = LinearLayer::load_no_bias(
            cfg.q_lora_rank.unwrap_or(cfg.hidden_size),
            cfg.num_attention_heads * cfg.qk_head_dim,
            quant,
            vb.pp(if query_a.is_some() {
                "q_b_proj"
            } else {
                "q_proj"
            }),
        )?;
        // Prefill and absorbed decode use two views of this same KV up-projection.
        let kv_b = linear_no_bias(
            cfg.kv_lora_rank,
            cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            vb.pp("kv_b_proj"),
        )?;
        let weights = kv_b.weight().reshape((
            cfg.num_attention_heads,
            cfg.qk_nope_head_dim + cfg.v_head_dim,
            cfg.kv_lora_rank,
        ))?;
        Ok(Self {
            query_a,
            query_b,
            kv_a: LinearLayer::load_no_bias(
                cfg.hidden_size,
                cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                quant,
                vb.pp("kv_a_proj_with_mqa"),
            )?,
            kv_norm: rms_norm(cfg.kv_lora_rank, 1e-6, vb.pp("kv_a_layernorm"))?,
            key_weight: weights
                .narrow(1, 0, cfg.qk_nope_head_dim)?
                .to_dtype(DType::F32)?
                .contiguous()?
                .unsqueeze(0)?,
            value_weight: weights
                .narrow(1, cfg.qk_nope_head_dim, cfg.v_head_dim)?
                .transpose(1, 2)?
                .to_dtype(DType::F32)?
                .contiguous()?
                .unsqueeze(0)?,
            kv_b,
            output: LinearLayer::load_no_bias(
                cfg.num_attention_heads * cfg.v_head_dim,
                cfg.hidden_size,
                quant,
                vb.pp("o_proj"),
            )?,
            cfg: cfg.clone(),
            cache: RefCell::new(TrimmableKvCache::new(2, cfg.max_position_embeddings)),
        })
    }

    fn project_qkv(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let c = &self.cfg;
        let (batch, len, _) = xs.dims3()?;
        let queries = match &self.query_a {
            Some((projection, norm)) => norm.forward(&projection.forward(xs)?)?,
            None => xs.clone(),
        };
        let queries = self
            .query_b
            .forward(&queries)?
            .reshape((batch, len, c.num_attention_heads, c.qk_head_dim))?
            .transpose(1, 2)?;
        let q_pass = queries.narrow(3, 0, c.qk_nope_head_dim)?.contiguous()?;
        let q_rot = rotary(
            &queries.narrow(3, c.qk_nope_head_dim, c.qk_rope_head_dim)?,
            cos,
            sin,
            c.rope_interleave,
            false,
        )?;
        let compressed = self.kv_a.forward(xs)?;
        let latent = self
            .kv_norm
            .forward(&compressed.narrow(2, 0, c.kv_lora_rank)?.contiguous()?)?
            .unsqueeze(1)?;
        let k_rot = rotary(
            &compressed
                .narrow(2, c.kv_lora_rank, c.qk_rope_head_dim)?
                .unsqueeze(1)?,
            cos,
            sin,
            c.rope_interleave,
            false,
        )?;
        Ok((q_pass, q_rot, k_rot, latent))
    }

    fn forward(&self, xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let c = &self.cfg;
        let (batch, len, _) = xs.dims3()?;
        let (q_pass, q_rot, k_rot, latent) = self.project_qkv(xs, cos, sin)?;
        let (k_rot, latent) = self.append_cache(&k_rot, &latent)?;
        let out = if len == 1 {
            self.decode(&q_pass, &q_rot, &k_rot, &latent)?
        } else {
            // The expanded prefill projections retain their original dtype.
            self.prefill(
                &q_pass,
                &q_rot,
                &k_rot.to_dtype(xs.dtype())?,
                &latent.to_dtype(xs.dtype())?,
            )?
        };
        self.output.forward(
            &out.transpose(1, 2)?
                .reshape((batch, len, c.num_attention_heads * c.v_head_dim))?
                .contiguous()?,
        )
    }

    #[cfg(feature = "cuda")]
    fn graph_forward(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        kv: &(Tensor, Tensor),
        lengths: &Tensor,
    ) -> Result<Tensor> {
        use crate::runtime::cuda::dynamic_kv::{DynamicKvAppend, MlaMaskedSoftmaxF32};

        let c = &self.cfg;
        let (batch, len, _) = xs.dims3()?;
        let (q_pass, q_rot, k_rot, latent) = self.project_qkv(xs, cos, sin)?;
        let append = DynamicKvAppend {
            query_len: len,
            cache_len: kv.0.dim(2)?,
        };
        kv.0.inplace_op3(&k_rot.contiguous()?.to_dtype(DType::F32)?, lengths, &append)?;
        kv.1.inplace_op3(
            &latent.contiguous()?.to_dtype(DType::F32)?,
            lengths,
            &append,
        )?;

        let q_latent = q_pass
            .to_dtype(DType::F32)?
            .broadcast_matmul(&self.key_weight)?
            .reshape((batch, c.num_attention_heads, c.kv_lora_rank))?;
        let latent_2d = kv.1.squeeze(1)?;
        let k_rot_2d = kv.0.squeeze(1)?;
        let scores_latent = q_latent.matmul(&latent_2d.transpose(1, 2)?)?;
        let scores_rot = q_rot
            .to_dtype(DType::F32)?
            .reshape((batch, c.num_attention_heads, c.qk_rope_head_dim))?
            .matmul(&k_rot_2d.transpose(1, 2)?)?;
        let scale = (c.qk_head_dim as f64).powf(-0.5) as f32;
        let probabilities =
            scores_latent.apply_op3_no_bwd(&scores_rot, lengths, &MlaMaskedSoftmaxF32 { scale })?;
        let out = probabilities
            .matmul(&latent_2d)?
            .unsqueeze(2)?
            .broadcast_matmul(&self.value_weight)?
            .to_dtype(q_pass.dtype())?;
        self.output.forward(
            &out.transpose(1, 2)?
                .reshape((batch, len, c.num_attention_heads * c.v_head_dim))?
                .contiguous()?,
        )
    }

    fn append_cache(&self, k_rot: &Tensor, latent: &Tensor) -> Result<(Tensor, Tensor)> {
        // Decode consumes F32 keys and latents. Convert only newly appended
        // values, after their native-dtype projection/normalization/RoPE.
        self.cache.borrow_mut().append(
            &k_rot.contiguous()?.to_dtype(DType::F32)?,
            &latent.contiguous()?.to_dtype(DType::F32)?,
        )
    }

    fn decode(
        &self,
        q_pass: &Tensor,
        q_rot: &Tensor,
        k_rot: &Tensor,
        latent: &Tensor,
    ) -> Result<Tensor> {
        let (batch, heads, _, _) = q_pass.dims4()?;
        // Absorb the key/value up-projections; cache one latent and one rotary key per token.
        // Keep the reassociated products in F32 to avoid additional half-precision rounding.
        let q_latent = q_pass
            .to_dtype(DType::F32)?
            .broadcast_matmul(&self.key_weight)?
            .reshape((batch, heads, self.cfg.kv_lora_rank))?;
        let latent = latent.squeeze(1)?.contiguous()?;
        let scores = (q_latent.matmul(&latent.transpose(1, 2)?)?
            + q_rot
                .to_dtype(DType::F32)?
                .reshape((batch, heads, self.cfg.qk_rope_head_dim))?
                .matmul(&k_rot.squeeze(1)?.transpose(1, 2)?)?)?;
        let scores = (scores * (self.cfg.qk_head_dim as f64).powf(-0.5))?;
        let probabilities = candle_nn::ops::softmax_last_dim(&scores)?;
        probabilities
            .matmul(&latent)?
            .unsqueeze(2)?
            .broadcast_matmul(&self.value_weight)?
            .to_dtype(q_pass.dtype())
    }

    fn prefill(
        &self,
        q_pass: &Tensor,
        q_rot: &Tensor,
        k_rot: &Tensor,
        latent: &Tensor,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let (batch, _, kv_len, _) = latent.dims4()?;
        let expanded = self
            .kv_b
            .forward(&latent.squeeze(1)?.contiguous()?)?
            .reshape((
                batch,
                kv_len,
                c.num_attention_heads,
                c.qk_nope_head_dim + c.v_head_dim,
            ))?
            .transpose(1, 2)?;
        let keys = Tensor::cat(
            &[
                &expanded.narrow(3, 0, c.qk_nope_head_dim)?,
                &k_rot.broadcast_as((batch, c.num_attention_heads, kv_len, c.qk_rope_head_dim))?,
            ],
            3,
        )?
        .contiguous()?;
        let queries = Tensor::cat(&[q_pass, q_rot], 3)?.contiguous()?;
        let values = expanded
            .narrow(3, c.qk_nope_head_dim, c.v_head_dim)?
            .contiguous()?;
        let scale = (c.qk_head_dim as f64).powf(-0.5);
        let padded_values = if c.v_head_dim != c.qk_head_dim {
            Tensor::cat(
                &[
                    &values,
                    &Tensor::zeros(
                        (
                            batch,
                            c.num_attention_heads,
                            kv_len,
                            c.qk_head_dim - c.v_head_dim,
                        ),
                        values.dtype(),
                        values.device(),
                    )?,
                ],
                3,
            )?
        } else {
            values.clone()
        };
        if let Some(out) = flash_attention(&queries, &keys, &padded_values, scale, true)? {
            return out.narrow(3, 0, c.v_head_dim)?.contiguous();
        }
        let len = queries.dim(2)?;
        let past = kv_len - len;
        let chunk = attention_query_chunk(
            c.num_attention_heads,
            kv_len,
            ATTENTION_CHUNK_SCRATCH_BUDGET,
        )
        .min(256);
        let mut outputs = Vec::new();
        for start in (0..len).step_by(chunk) {
            let count = (len - start).min(chunk);
            let end = past + start + count;
            outputs.push(scaled_dot_product_attention(
                &queries.narrow(2, start, count)?,
                &keys.narrow(2, 0, end)?,
                &values.narrow(2, 0, end)?,
                None,
                scale,
                true,
            )?);
        }
        Tensor::cat(&outputs, 2)
    }
}

struct Layer {
    attention: Attention,
    input_norm: RmsNorm,
    post_norm: RmsNorm,
    mlp: Mlp,
}

impl Layer {
    fn load(cfg: &TextConfig, vb: VarBuilder<'_>, quant: Quantization) -> Result<Self> {
        Ok(Self {
            attention: Attention::load(cfg, vb.pp("self_attn"), quant)?,
            input_norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_norm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: Mlp::load_quantized(cfg.hidden_size, cfg.intermediate_size, quant, vb.pp("mlp"))?,
        })
    }
}

struct RopeTable {
    cos: Tensor,
    sin: Tensor,
    capacity: usize,
}

pub(super) struct TextModel {
    pub embedding: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    cfg: TextConfig,
    inv_freq: Vec<f32>,
    rope_cache: RefCell<Option<RopeTable>>,
    #[cfg(feature = "cuda")]
    quantized: bool,
}

impl TextModel {
    pub fn load(cfg: &TextConfig, vb: VarBuilder<'_>, quant: Quantization) -> Result<Self> {
        let half = cfg.qk_rope_head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| {
                cfg.rope_parameters
                    .rope_theta
                    .powf(-(i as f64) / half as f64) as f32
            })
            .collect();
        Ok(Self {
            embedding: embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))?,
            layers: (0..cfg.num_hidden_layers)
                .map(|i| Layer::load(cfg, vb.pp(format!("layers.{i}")), quant))
                .collect::<Result<_>>()?,
            norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?,
            cfg: cfg.clone(),
            inv_freq,
            rope_cache: RefCell::new(None),
            #[cfg(feature = "cuda")]
            quantized: quant != Quantization::None,
        })
    }

    pub(super) fn rope_at(
        &self,
        offset: usize,
        len: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let end = offset.checked_add(len).ok_or_else(|| {
            candle_core::Error::Msg("Youtu-Parsing-Omni RoPE offset overflow".into())
        })?;
        let mut cache = self.rope_cache.borrow_mut();
        let needs_build = cache.as_ref().is_none_or(|table| {
            table.capacity < end
                || table.cos.dtype() != dtype
                || !table.cos.device().same_device(device)
        });
        if needs_build {
            let half = self.inv_freq.len();
            let new_cap = end
                .max(1)
                .next_power_of_two()
                .min(self.cfg.max_position_embeddings)
                .max(end);
            let new_cap_u32 = u32::try_from(new_cap).map_err(|_| {
                candle_core::Error::Msg("Youtu-Parsing-Omni RoPE capacity exceeds u32".into())
            })?;
            let positions = Tensor::arange(0u32, new_cap_u32, device)?
                .to_dtype(DType::F32)?
                .unsqueeze(1)?;
            let freqs = Tensor::from_slice(&self.inv_freq, (1, half), device)?;
            let angles = positions.broadcast_mul(&freqs)?;
            let angles = Tensor::cat(&[&angles, &angles], 1)?.reshape((1, 1, new_cap, half * 2))?;
            *cache = Some(RopeTable {
                cos: angles.cos()?.to_dtype(dtype)?,
                sin: angles.sin()?.to_dtype(dtype)?,
                capacity: new_cap,
            });
        }
        let table = cache.as_ref().expect("RoPE table initialized");
        Ok((
            table.cos.narrow(2, offset, len)?,
            table.sin.narrow(2, offset, len)?,
        ))
    }

    pub fn forward(&self, xs: &Tensor, offset: usize) -> Result<Tensor> {
        let len = xs.dim(1)?;
        let (cos, sin) = self.rope_at(offset, len, xs.dtype(), xs.device())?;
        let mut residual = xs.clone();
        let Some(first) = self.layers.first() else {
            return self.norm.forward(&residual);
        };
        let mut normed = first.input_norm.forward(&residual)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let attn = layer.attention.forward(&normed, &cos, &sin)?;
            let (sum, post_normed) = residual_rms_norm(&residual, &attn, &layer.post_norm)?;
            let mlp = layer.mlp.forward(&post_normed)?;
            let next_norm = self
                .layers
                .get(i + 1)
                .map_or(&self.norm, |next| &next.input_norm);
            (residual, normed) = residual_rms_norm(&sum, &mlp, next_norm)?;
        }
        Ok(normed)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn is_quantized(&self) -> bool {
        self.quantized
    }

    #[cfg(feature = "cuda")]
    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn layer_cache(&self, idx: usize) -> std::cell::RefMut<'_, TrimmableKvCache> {
        self.layers[idx].attention.cache.borrow_mut()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn graph_forward(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        kv: &[(Tensor, Tensor)],
        lengths: &Tensor,
    ) -> Result<Tensor> {
        let mut residual = xs.clone();
        let Some(first) = self.layers.first() else {
            return self.norm.forward(&residual);
        };
        let mut normed = first.input_norm.forward(&residual)?;
        for (i, (layer, layer_kv)) in self.layers.iter().zip(kv).enumerate() {
            let attn = layer
                .attention
                .graph_forward(&normed, cos, sin, layer_kv, lengths)?;
            let (sum, post_normed) = residual_rms_norm(&residual, &attn, &layer.post_norm)?;
            let mlp = layer.mlp.forward(&post_normed)?;
            let next_norm = self
                .layers
                .get(i + 1)
                .map_or(&self.norm, |next| &next.input_norm);
            (residual, normed) = residual_rms_norm(&sum, &mlp, next_norm)?;
        }
        Ok(normed)
    }

    pub fn clear_cache(&self) {
        for layer in &self.layers {
            let mut cache = layer.attention.cache.borrow_mut();
            #[cfg(feature = "cuda")]
            if let Some((k, v)) = cache.storage()
                && k.device().is_cuda()
            {
                let device = k.device().clone();
                drop((k, v));
                if let Some((old_k, old_v)) = cache.take_fixed_storage() {
                    crate::runtime::decoder_graph::drop_and_drain(old_k, &device);
                    crate::runtime::decoder_graph::drop_and_drain(old_v, &device);
                }
                continue;
            }
            cache.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn quantized_latent_attention_supports_prefill_and_cached_decode() -> Result<()> {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("fixtures/reference.json")).unwrap();
        let mut cfg: TextConfig =
            serde_json::from_value(fixture["config"]["text_config"].clone()).unwrap();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 96;
        cfg.q_lora_rank = Some(32);
        cfg.kv_lora_rank = 32;
        cfg.num_attention_heads = 8;
        let device = &Device::Cpu;
        for quant in [Quantization::Q8, Quantization::Q4] {
            let text = TextModel::load(&cfg, VarBuilder::zeros(DType::F32, device), quant)?;
            let attn = &text.layers[0].attention;
            assert!(attn.query_a.as_ref().unwrap().0.is_quantized());
            assert!(
                attn.query_b.is_quantized()
                    && attn.kv_a.is_quantized()
                    && attn.output.is_quantized()
            );
            for (offset, len) in [(0, 3), (3, 1)] {
                let x = Tensor::ones((1, len, cfg.hidden_size), DType::F32, device)?;
                let y = text.forward(&x, offset)?;
                assert_eq!(y.dims(), x.dims());
                assert_eq!(y.abs()?.sum_all()?.to_scalar::<f32>()?, 0.);
            }
        }
        Ok(())
    }

    #[test]
    fn incremental_f32_cache_matches_full_cache_cast() -> Result<()> {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("fixtures/reference.json")).unwrap();
        let cfg: TextConfig =
            serde_json::from_value(reference["config"]["text_config"].clone()).unwrap();
        let device = Device::Cpu;
        let vb = VarBuilder::from_slice_safetensors(
            include_bytes!("fixtures/tiny.safetensors"),
            DType::F32,
            &device,
        )?;
        let attention = Attention::load(
            &cfg,
            vb.pp("model.language_model.layers.0.self_attn"),
            Quantization::None,
        )?;
        for dtype in [DType::F32, DType::BF16] {
            for batch in [1, 2] {
                attention.cache.borrow_mut().reset();
                let mut native = TrimmableKvCache::new(2, 32);
                let tensor = |shape: (usize, usize, usize, usize), offset: usize| {
                    let count = shape.0 * shape.1 * shape.2 * shape.3;
                    Tensor::from_vec(
                        (offset..offset + count)
                            .map(|i| (i as f32 * 0.17).sin())
                            .collect(),
                        shape,
                        &device,
                    )?
                    .to_dtype(dtype)
                };
                for len in [3, 1, 1, 2] {
                    let k = tensor((batch, 1, len, cfg.qk_rope_head_dim), len)?;
                    let v = tensor((batch, 1, len, cfg.kv_lora_rank), len + 7)?;
                    let (old_k, old_v) = native.append(&k, &v)?;
                    let (new_k, new_v) = attention.append_cache(&k, &v)?;
                    let q = tensor(
                        (batch, cfg.num_attention_heads, 1, cfg.qk_nope_head_dim),
                        11,
                    )?;
                    let qr = tensor(
                        (batch, cfg.num_attention_heads, 1, cfg.qk_rope_head_dim),
                        19,
                    )?;
                    // Old decode widens the entire native cache on every step.
                    let old = attention.decode(
                        &q,
                        &qr,
                        &old_k.to_dtype(DType::F32)?,
                        &old_v.to_dtype(DType::F32)?,
                    )?;
                    let new = attention.decode(&q, &qr, &new_k, &new_v)?;
                    let bits = |t: Tensor| -> Result<Vec<u32>> {
                        Ok(t.to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?
                            .into_iter()
                            .map(f32::to_bits)
                            .collect())
                    };
                    assert_eq!(bits(new)?, bits(old)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn precomputed_rope_table_matches_direct_angles_and_grows() -> Result<()> {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("fixtures/reference.json")).unwrap();
        let cfg: TextConfig =
            serde_json::from_value(reference["config"]["text_config"].clone()).unwrap();
        let device = Device::Cpu;
        let text = TextModel::load(
            &cfg,
            VarBuilder::zeros(DType::F32, &device),
            Quantization::None,
        )?;
        let half = cfg.qk_rope_head_dim / 2;

        for (offset, len) in [(0usize, 3usize), (3, 1), (7, 5), (0, 2)] {
            let mut angles = Vec::with_capacity(len * half);
            for pos in offset..offset + len {
                for i in 0..half {
                    angles.push(
                        pos as f32
                            * (cfg
                                .rope_parameters
                                .rope_theta
                                .powf(-(i as f64) / half as f64)
                                as f32),
                    );
                }
            }
            let (exp_cos, exp_sin) =
                super::super::layers::cos_sin(angles, len, half, DType::F32, &device)?;
            let (act_cos, act_sin) = text.rope_at(offset, len, DType::F32, &device)?;
            assert_eq!(
                act_cos.flatten_all()?.to_vec1::<f32>()?,
                exp_cos.flatten_all()?.to_vec1::<f32>()?
            );
            assert_eq!(
                act_sin.flatten_all()?.to_vec1::<f32>()?,
                exp_sin.flatten_all()?.to_vec1::<f32>()?
            );
        }
        Ok(())
    }
}
