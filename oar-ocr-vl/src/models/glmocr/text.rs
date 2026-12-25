use super::config::GlmOcrTextConfig;
use crate::error::Error;
use crate::runtime::attention::{flash_attention, speculative_decode_attention};
use crate::runtime::cache::TrimmableKvCache;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::dynamic_kv::DynamicKvAppend;
#[cfg(any(feature = "cuda", test))]
use crate::runtime::decoder_graph::decoder_cache_capacity;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::{
    CudaGraphDrainGuard, CudaGraphInputs, DecoderCudaGraph, GraphSlot, try_capture_decoder_graph,
};
use crate::runtime::layers::{LinearLayer, ParallelLinear, SwiGluMlp, residual_rms_norm};
use crate::utils::{candle_to_ocr_inference, candle_to_ocr_processing};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module, RmsNorm, VarBuilder, embedding, rms_norm};
use std::cell::RefCell;

#[cfg(any(feature = "cuda", test))]
const GLM_DECODE_CACHE_LEN: usize = 16_384;

#[cfg(any(feature = "cuda", test))]
fn ar_cuda_graph_capacity(prompt_len: usize, max_new_tokens: usize) -> Option<usize> {
    decoder_cache_capacity(prompt_len, max_new_tokens, GLM_DECODE_CACHE_LEN)
}

fn rotate_half_interleaved(x: &Tensor) -> Result<Tensor, Error> {
    let (b, h, s, d) = x.dims4().map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: rotate_half dims4",
            e,
        )
    })?;
    if d % 2 != 0 {
        return Err(Error::Config {
            message: format!("GLM-OCR: head_dim must be even, got {d}"),
        });
    }
    let rotate = || -> candle_core::Result<Tensor> {
        let pairs = x.reshape((x.elem_count() / 2, 2))?;
        let even = pairs.narrow(1, 0, 1)?;
        let odd = pairs.narrow(1, 1, 1)?;
        // Metal's strided unary kernel requires a four-byte aligned input.
        // A two-column row copy accepts the half-element offset of the odd lane.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let odd = if x.device().is_metal() && matches!(x.dtype(), DType::F16 | DType::BF16) {
            odd.contiguous()?
        } else {
            odd
        };
        Tensor::cat(&[&odd.neg()?, &even], 1)?.reshape((b, h, s, d))
    };
    rotate().map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: interleaved rotation",
            e,
        )
    })
}

// Position-dependent interleaving is shared by all target layers and MTP.
fn interleave_rotary(cos: &Tensor, sin: &Tensor) -> Result<(Tensor, Tensor), Error> {
    let cos = cos.unsqueeze(1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: cos unsqueeze",
            e,
        )
    })?;
    let sin = sin.unsqueeze(1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: sin unsqueeze",
            e,
        )
    })?;

    let (b, h, s, rot_dim) = cos.dims4().map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: cos dims4",
            e,
        )
    })?;
    let half = rot_dim / 2;
    let cos_half = cos.narrow(D::Minus1, 0, half).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: cos narrow",
            e,
        )
    })?;
    let sin_half = sin.narrow(D::Minus1, 0, half).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: sin narrow",
            e,
        )
    })?;
    let cos = Tensor::stack(&[&cos_half, &cos_half], D::Minus1)
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: cos stack",
                e,
            )
        })?
        .reshape((b, h, s, rot_dim))
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: cos reshape",
                e,
            )
        })?;
    let sin = Tensor::stack(&[&sin_half, &sin_half], D::Minus1)
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: sin stack",
                e,
            )
        })?
        .reshape((b, h, s, rot_dim))
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: sin reshape",
                e,
            )
        })?;

    Ok((cos, sin))
}

pub(super) fn apply_rotary_pos_emb(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor), Error> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        use crate::runtime::metal::ops::try_rotary_interleaved;
        if let (Some(q), Some(k)) = (
            try_rotary_interleaved(q, cos, sin),
            try_rotary_interleaved(k, cos, sin),
        ) {
            return Ok((q?, k?));
        }
    }
    eager_rotary_pos_emb(&q.contiguous()?, &k.contiguous()?, cos, sin)
}

fn eager_rotary_pos_emb(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor), Error> {
    let rot_dim = cos.dim(D::Minus1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: prepared rotary dimension",
            e,
        )
    })?;

    let head_dim = q.dim(D::Minus1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: q head_dim",
            e,
        )
    })?;

    let q_rot = q.narrow(D::Minus1, 0, rot_dim).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: q narrow",
            e,
        )
    })?;
    let k_rot = k.narrow(D::Minus1, 0, rot_dim).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: k narrow",
            e,
        )
    })?;

    let q_rotated = rotate_half_interleaved(&q_rot)?;
    let k_rotated = rotate_half_interleaved(&k_rot)?;

    let q_mul = q_rot.broadcast_mul(cos).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: q*cos",
            e,
        )
    })?;
    let q_rot_mul = q_rotated.broadcast_mul(sin).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: rotate_half(q)*sin",
            e,
        )
    })?;
    let mut q_out = (&q_mul + &q_rot_mul).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: q apply rope",
            e,
        )
    })?;

    let k_mul = k_rot.broadcast_mul(cos).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: k*cos",
            e,
        )
    })?;
    let k_rot_mul = k_rotated.broadcast_mul(sin).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: rotate_half(k)*sin",
            e,
        )
    })?;
    let mut k_out = (&k_mul + &k_rot_mul).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: k apply rope",
            e,
        )
    })?;

    if rot_dim < head_dim {
        let q_pass = q
            .narrow(D::Minus1, rot_dim, head_dim - rot_dim)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: q pass narrow",
                    e,
                )
            })?;
        let k_pass = k
            .narrow(D::Minus1, rot_dim, head_dim - rot_dim)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: k pass narrow",
                    e,
                )
            })?;
        q_out = Tensor::cat(&[&q_out, &q_pass], D::Minus1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: q cat pass",
                e,
            )
        })?;
        k_out = Tensor::cat(&[&k_out, &k_pass], D::Minus1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: k cat pass",
                e,
            )
        })?;
    }

    Ok((q_out, k_out))
}

fn apply_mrope(freqs: &Tensor, mrope_section: &[usize]) -> Result<Tensor, Error> {
    if mrope_section.is_empty() {
        return Err(Error::Config {
            message: "GLM-OCR: mrope_section is empty".to_string(),
        });
    }
    let dims = freqs.dims();
    if dims.len() != 4 || dims[0] != 3 {
        return Err(Error::InvalidInput {
            message: format!("GLM-OCR: freqs dims mismatch, got {:?}", dims),
        });
    }
    let mut offset = 0usize;
    let mut chunks = Vec::with_capacity(mrope_section.len());
    for (i, &sec) in mrope_section.iter().enumerate() {
        let seg = freqs.narrow(D::Minus1, offset, sec).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: mrope narrow",
                e,
            )
        })?;
        let picked = seg.i((i % 3, .., .., ..)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: mrope pick",
                e,
            )
        })?;
        chunks.push(picked);
        offset += sec;
    }
    let refs: Vec<&Tensor> = chunks.iter().collect();
    Tensor::cat(&refs, D::Minus1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "GLM-OCR: mrope cat",
            e,
        )
    })
}

#[derive(Debug, Clone)]
pub(super) struct GlmOcrTextRotaryEmbedding {
    inv_freq: Tensor,
    mrope_section: Vec<usize>,
}

impl GlmOcrTextRotaryEmbedding {
    pub(super) fn new(cfg: &GlmOcrTextConfig, device: &Device) -> Result<Self, Error> {
        if cfg.rope_parameters.rope_type != "default" {
            return Err(Error::Config {
                message: format!(
                    "GLM-OCR: unsupported rope_type '{}'",
                    cfg.rope_parameters.rope_type
                ),
            });
        }
        let head_dim = if cfg.head_dim > 0 {
            cfg.head_dim
        } else {
            cfg.hidden_size / cfg.num_attention_heads
        };
        let dim = (head_dim as f64 * cfg.rope_parameters.partial_rotary_factor).floor() as usize;
        if !dim.is_multiple_of(2) {
            return Err(Error::Config {
                message: format!("GLM-OCR: rotary dim must be even, got {dim}"),
            });
        }
        let rope_theta = cfg.rope_parameters.rope_theta;
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| (1.0f64 / rope_theta.powf(i as f64 / dim as f64)) as f32)
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (dim / 2,), device).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: create inv_freq",
                e,
            )
        })?;

        let section_sum: usize = cfg.rope_parameters.mrope_section.iter().sum();
        if section_sum != dim / 2 {
            return Err(Error::Config {
                message: format!(
                    "GLM-OCR: mrope_section sum ({section_sum}) != dim/2 ({})",
                    dim / 2
                ),
            });
        }

        Ok(Self {
            inv_freq,
            mrope_section: cfg.rope_parameters.mrope_section.clone(),
        })
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        position_ids: &Tensor,
    ) -> Result<(Tensor, Tensor), Error> {
        let dtype = x.dtype();
        let dims = position_ids.dims();
        if dims.len() != 3 || dims[0] != 3 {
            return Err(Error::InvalidInput {
                message: format!("GLM-OCR: position_ids must be (3, B, S), got {:?}", dims),
            });
        }

        let position_ids = position_ids.to_dtype(DType::F32).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: position_ids cast",
                e,
            )
        })?;

        let inv_len = self.inv_freq.dims1().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: inv_freq dims1",
                e,
            )
        })?;
        let inv = self.inv_freq.reshape((1, 1, 1, inv_len)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: inv_freq reshape",
                e,
            )
        })?;
        let freqs = position_ids
            .unsqueeze(3)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: position_ids unsqueeze",
                    e,
                )
            })?
            .broadcast_mul(&inv)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: freqs multiply",
                    e,
                )
            })?;

        let freqs = apply_mrope(&freqs, &self.mrope_section)?;
        let emb = Tensor::cat(&[&freqs, &freqs], D::Minus1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: freqs cat",
                e,
            )
        })?;
        let cos = emb.cos().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: cos",
                e,
            )
        })?;
        let sin = emb.sin().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: sin",
                e,
            )
        })?;

        let cos = cos.to_dtype(dtype).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: cos cast",
                e,
            )
        })?;
        let sin = sin.to_dtype(dtype).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: sin cast",
                e,
            )
        })?;
        interleave_rotary(&cos, &sin)
    }
}

#[derive(Debug, Clone)]
struct GlmOcrTextAttention {
    qkv: ParallelLinear<3>,
    o_proj: LinearLayer,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    kv_cache: RefCell<TrimmableKvCache>,
}

impl GlmOcrTextAttention {
    fn load(
        cfg: &GlmOcrTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(Error::Config {
                message: format!(
                    "GLM-OCR: num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                ),
            });
        }

        let q_width = cfg.num_attention_heads * cfg.head_dim;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let qkv = ParallelLinear::load_with_bias_quantized(
            cfg.hidden_size,
            [
                ("q_proj", q_width),
                ("k_proj", kv_width),
                ("v_proj", kv_width),
            ],
            false,
            quant,
            vb.pp("self_attn"),
        )?;
        let o_proj = LinearLayer::load_no_bias(
            cfg.num_attention_heads * cfg.head_dim,
            cfg.hidden_size,
            quant,
            vb.pp("self_attn").pp("o_proj"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text o_proj", e))?;

        let cache_cap = cfg.max_position_embeddings.min(16384);
        // Trim/gather-capable KV cache.
        let kv_cache = TrimmableKvCache::new(2, cache_cap);

        Ok(Self {
            qkv,
            o_proj,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scaling: 1.0 / (cfg.head_dim as f64).sqrt(),
            kv_cache: RefCell::new(kv_cache),
        })
    }

    fn project_and_append(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(hidden_states)
            && let Some(qkv) = self.packed_rotary(cos, sin).eager(
                &mut self.kv_cache.borrow_mut(),
                &self.qkv,
                hidden_states,
            )?
        {
            return Ok(qkv);
        }
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;

        let (k, v) = self.kv_cache.borrow_mut().append(&k, &v).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: kv_cache append",
                e,
            )
        })?;
        Ok((q, k, v))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn packed_rotary<'a>(
        &'a self,
        cos: &'a Tensor,
        sin: &'a Tensor,
    ) -> crate::runtime::metal::packed_qkv::PackedRotary<'a> {
        crate::runtime::metal::packed_qkv::PackedRotary {
            heads: self.num_heads,
            kv_heads: self.num_kv_heads,
            dim: self.head_dim,
            cos,
            sin,
            norms: None,
            interleaved: true,
        }
    }

    fn project_qkv(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if hidden_states.device().is_metal() {
            let [q, k, v] = self.qkv.forward_metal_heads(hidden_states, self.head_dim)?;
            let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;
            // KV slice_set requires a contiguous source for a multi-token span.
            return Ok((q.contiguous()?, k.contiguous()?, v.contiguous()?));
        }
        let (b, seq_len, _) = hidden_states.dims3().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: attn hidden dims3",
                e,
            )
        })?;

        let [mut q, mut k, mut v] = self.qkv.forward(hidden_states)?;
        q = q
            .reshape((b, seq_len, self.num_heads, self.head_dim))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: q reshape",
                    e,
                )
            })?
            .transpose(1, 2)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: q transpose",
                    e,
                )
            })?
            .contiguous()
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: q contiguous",
                    e,
                )
            })?;
        k = k
            .reshape((b, seq_len, self.num_kv_heads, self.head_dim))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: k reshape",
                    e,
                )
            })?
            .transpose(1, 2)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: k transpose",
                    e,
                )
            })?
            .contiguous()
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: k contiguous",
                    e,
                )
            })?;
        v = v
            .reshape((b, seq_len, self.num_kv_heads, self.head_dim))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: v reshape",
                    e,
                )
            })?
            .transpose(1, 2)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: v transpose",
                    e,
                )
            })?
            .contiguous()
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: v contiguous",
                    e,
                )
            })?;

        (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;
        q = q.contiguous().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: q contiguous post-rope",
                e,
            )
        })?;
        k = k.contiguous().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: k contiguous post-rope",
                e,
            )
        })?;

        Ok((q, k, v))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (b, seq_len, _) = hidden_states.dims3().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: attn hidden dims3",
                e,
            )
        })?;
        let (q, k, v) = self.project_and_append(hidden_states, cos, sin)?;
        let flash = if b == 1 {
            flash_attention(&q, &k, &v, self.scaling, seq_len > 1)
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text flash attention", e))?
        } else {
            None
        };
        let attn = match flash {
            Some(attn) => attn,
            None => speculative_decode_attention(
                &q,
                &k,
                &v,
                attention_mask,
                self.scaling,
                true,
                self.num_kv_groups,
            )
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text grouped-query attention", e))?,
        };

        self.project_attention_output(&attn, b, seq_len)
    }

    fn project_attention_output(
        &self,
        attn: &Tensor,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor, Error> {
        let attn = attn
            .transpose(1, 2)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: attn transpose",
                    e,
                )
            })?
            .reshape((batch, seq_len, self.num_heads * self.head_dim))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: attn reshape",
                    e,
                )
            })?;

        self.o_proj
            .forward(&attn)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text o_proj forward", e))
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        let (dtype, device) = self.qkv.graph_context()?;
        let template = Tensor::zeros(
            (1, self.num_kv_heads, query_len, self.head_dim),
            dtype,
            &device,
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "dynamic KV template", e))?;
        self.kv_cache
            .borrow_mut()
            .initialize_storage_with_capacity(&template, cache_len)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "initialize dynamic KV", e))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (batch, query_len, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "dynamic attention hidden shape", e))?;
        if batch != 1 {
            return Err(Error::Config {
                message: "GLM-OCR CUDA-graph attention requires batch size 1".to_string(),
            });
        }
        let (q, k, v) = self.project_qkv(hidden_states, cos, sin)?;
        let cache = self.kv_cache.borrow();
        let cache_len = cache.storage_capacity();
        let (cache_k, cache_v) = cache.storage().ok_or_else(|| Error::Config {
            message: "GLM-OCR dynamic KV storage is not initialized".to_string(),
        })?;
        drop(cache);
        let append = DynamicKvAppend {
            query_len,
            cache_len,
        };
        cache_k
            .inplace_op3(&k, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "dynamic key cache append", e))?;
        cache_v
            .inplace_op3(&v, kv_lengths, &append)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "dynamic value cache append", e))?;

        let attn = crate::runtime::attention::dynamic_decode_attention(
            &q,
            &cache_k,
            &cache_v,
            query_lengths,
            kv_lengths,
            None,
            self.scaling,
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "dynamic attention", e))?;
        self.project_attention_output(&attn, batch, query_len)
    }

    fn clear_kv_cache(&self) {
        self.kv_cache.borrow_mut().reset();
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.kv_cache.borrow().current_seq_len()
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.kv_cache
            .borrow_mut()
            .set_current_len(len)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "set dynamic KV length", e))
    }
}

#[derive(Debug, Clone)]
pub(super) struct GlmOcrTextDecoderLayer {
    self_attn: GlmOcrTextAttention,
    mlp: SwiGluMlp,
    mlp_act: candle_nn::Activation,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    post_self_attn_layernorm: RmsNorm,
    post_mlp_layernorm: RmsNorm,
}

impl GlmOcrTextDecoderLayer {
    pub(super) fn load(
        cfg: &GlmOcrTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let self_attn = GlmOcrTextAttention::load(cfg, vb.clone(), quant)?;
        let mlp = SwiGluMlp::load_fused_quantized(
            cfg.hidden_size,
            cfg.intermediate_size,
            quant,
            vb.pp("mlp"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text mlp", e))?;
        let input_layernorm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text input_layernorm", e))?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text post_attention_layernorm", e))?;
        let post_self_attn_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_self_attn_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text post_self_attn_layernorm", e))?;
        let post_mlp_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_mlp_layernorm"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text post_mlp_layernorm", e))?;
        Ok(Self {
            self_attn,
            mlp,
            mlp_act: cfg.hidden_act,
            input_layernorm,
            post_attention_layernorm,
            post_self_attn_layernorm,
            post_mlp_layernorm,
        })
    }

    fn finish(&self, residual: &Tensor, attention: &Tensor) -> Result<Tensor, Error> {
        let delta = self.post_self_attn_layernorm.forward(attention)?;
        let (sum, normed) = residual_rms_norm(residual, &delta, &self.post_attention_layernorm)?;
        let mlp = self.mlp.forward_with_activation(&normed, self.mlp_act)?;
        Ok((sum + self.post_mlp_layernorm.forward(&mlp)?)?)
    }

    pub(super) fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text input_layernorm forward", e))?;
        let hidden = self.self_attn.forward(&hidden, cos, sin, attention_mask)?;
        self.finish(&residual, &hidden)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden = self
            .input_layernorm
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text input_layernorm forward", e))?;
        let hidden =
            self.self_attn
                .forward_dynamic(&hidden, cos, sin, query_lengths, kv_lengths)?;
        self.finish(&residual, &hidden)
    }

    pub(super) fn clear_kv_cache(&self) {
        self.self_attn.clear_kv_cache();
    }

    pub(super) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.self_attn
            .kv_cache
            .borrow_mut()
            .trim_to(len)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "trim dynamic KV cache", e))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn prepare_dynamic_cache(
        &self,
        query_len: usize,
        cache_len: usize,
    ) -> Result<(), Error> {
        self.self_attn.prepare_dynamic_cache(query_len, cache_len)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn kv_cache_len(&self) -> usize {
        self.self_attn.kv_cache_len()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.self_attn.set_kv_cache_len(len)
    }
}

#[derive(Debug)]
pub struct GlmOcrTextModel {
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    #[cfg(feature = "cuda")]
    quantization: crate::Quantization,
    #[cfg(feature = "cuda")]
    decode_graph: GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
    #[cfg(feature = "cuda")]
    verification_graph: GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
    embed_tokens: Embedding,
    layers: Vec<GlmOcrTextDecoderLayer>,
    norm: RmsNorm,
    rotary_emb: GlmOcrTextRotaryEmbedding,
    // Must stay the last field: it drops last and drains CUDA errors the
    // other fields' frees may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl crate::runtime::metal::regions::RegionDecoder for GlmOcrTextModel {
    fn embedding(&self) -> &candle_nn::Embedding {
        &self.embed_tokens
    }
    fn kv_shape(&self) -> (usize, usize, usize) {
        self.layers.first().map_or((0, 0, 0), |layer| {
            (
                self.layers.len(),
                layer.self_attn.num_kv_heads,
                layer.self_attn.head_dim,
            )
        })
    }
    fn forward_regions(
        &self,
        embeds: &Tensor,
        positions: &Tensor,
        pass: &mut crate::runtime::metal::regions::RegionAttention<'_>,
    ) -> Result<Tensor, Error> {
        let (batch, seq, _) = embeds.dims3()?;
        let (cos, sin) = self.rotary_emb.forward(embeds, positions)?;
        self.forward_metal_layers(embeds, |i, layer, normed| {
            let attn = &layer.self_attn;
            let output = if let Some(output) = pass.packed_decode(
                i,
                normed,
                &attn.qkv,
                &attn.packed_rotary(&cos, &sin),
                attn.scaling,
            )? {
                output
            } else {
                let [q, k, v] = attn.qkv.forward_metal_heads(normed, attn.head_dim)?;
                let q = crate::runtime::metal::ops::rotary_interleaved(&q, &cos, &sin)?;
                let k = crate::runtime::metal::ops::rotary_interleaved(&k, &cos, &sin)?;
                pass.attend(i, &q, &k, &v, attn.scaling)?
            };
            attn.project_attention_output(&output, batch, seq)
        })
    }
}

impl GlmOcrTextModel {
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
            self.cuda_graphs = enabled;
            if !enabled {
                self.invalidate_cuda_graph();
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
    }

    pub fn load(
        cfg: &GlmOcrTextConfig,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text embed_tokens", e))?;
        let rotary_emb = GlmOcrTextRotaryEmbedding::new(cfg, vb.device())?;

        let vb_layers = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            layers.push(GlmOcrTextDecoderLayer::load(cfg, vb_layers.pp(idx), quant)?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text norm", e))?;

        #[cfg(feature = "cuda")]
        let _drain_guard = CudaGraphDrainGuard::new(vb.device());
        Ok(Self {
            #[cfg(feature = "cuda")]
            cuda_graphs: true,
            #[cfg(feature = "cuda")]
            quantization: quant,
            #[cfg(feature = "cuda")]
            decode_graph: GraphSlot::default(),
            #[cfg(feature = "cuda")]
            verification_graph: GraphSlot::default(),
            embed_tokens,
            layers,
            norm,
            rotary_emb,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor, Error> {
        self.embed_tokens
            .forward(input_ids)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text embed forward", e))
    }

    pub fn token_embedding_weight(&self) -> Tensor {
        self.embed_tokens.embeddings().clone()
    }

    pub fn forward(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self.rotary_emb.forward(inputs_embeds, position_ids)?;
        self.forward_prepared(inputs_embeds, &cos, &sin, attention_mask)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn forward_metal_layers(
        &self,
        inputs: &Tensor,
        mut attention: impl FnMut(usize, &GlmOcrTextDecoderLayer, &Tensor) -> Result<Tensor, Error>,
    ) -> Result<Tensor, Error> {
        use crate::runtime::metal::norm_add::{NextNorm, norm_add_rms};

        let first = self
            .layers
            .first()
            .map_or(&self.norm, |l| &l.input_layernorm);
        let mut residual = inputs.clone();
        let mut normed = first.forward(&residual)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let delta = attention(i, layer, &normed)?;
            let (sum, post) = norm_add_rms(
                &residual,
                &delta,
                Some(&layer.post_self_attn_layernorm),
                &layer.post_attention_layernorm,
                NextNorm::FusedResidual,
            )?;
            let mlp = layer.mlp.forward_with_activation(&post, layer.mlp_act)?;
            let next = self
                .layers
                .get(i + 1)
                .map_or(&self.norm, |l| &l.input_layernorm);
            (residual, normed) = norm_add_rms(
                &sum,
                &mlp,
                Some(&layer.post_mlp_layernorm),
                next,
                NextNorm::Standalone,
            )?;
        }
        Ok(normed)
    }

    fn forward_prepared(
        &self,
        inputs_embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::runtime::metal::compact_half_rows(inputs_embeds) {
            return self.forward_metal_layers(inputs_embeds, |_, layer, normed| {
                layer.self_attn.forward(normed, cos, sin, attention_mask)
            });
        }
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, cos, sin, attention_mask)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "text norm forward", e))
    }

    fn project_logits(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.i((0, 0, ..)))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "decode LM head", e))
    }

    fn project_all_logits(
        &self,
        hidden_states: &Tensor,
        lm_head: &impl Module,
    ) -> Result<Tensor, Error> {
        lm_head
            .forward(hidden_states)
            .and_then(|logits| logits.squeeze(0))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "verification LM head", e))
    }

    pub(crate) fn forward_decode_logits(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        lm_head: &LinearLayer,
    ) -> Result<Tensor, Error> {
        #[cfg(feature = "cuda")]
        {
            let kv_len = self.kv_cache_len().saturating_add(1);
            if let Some(logits) = self.replay_cuda_graph(inputs_embeds, position_ids, kv_len)? {
                return Ok(logits);
            }
        }
        let hidden = self.forward(inputs_embeds, position_ids, None)?;
        self.project_logits(&hidden, lm_head)
    }

    /// Verify a fixed block of speculative tokens in one causal target pass.
    ///
    /// Returned hidden states are the target model's post-final-norm states;
    /// GLM-OCR's MTP layer consumes exactly these states on its next sync pass.
    pub(crate) fn forward_verification_logits(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        lm_head: &LinearLayer,
    ) -> Result<(Tensor, Tensor), Error> {
        #[cfg(feature = "cuda")]
        {
            let query_len = inputs_embeds
                .dim(1)
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "verification query length", e))?;
            let kv_len = self.kv_cache_len().saturating_add(query_len);
            if let Some(output) =
                self.replay_verification_cuda_graph(inputs_embeds, position_ids, kv_len)?
            {
                return Ok(output);
            }
        }

        let hidden = self.forward(inputs_embeds, position_ids, None)?;
        let logits = self.project_all_logits(&hidden, lm_head)?;
        Ok((hidden, logits))
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self.rotary_emb.forward(inputs_embeds, position_ids)?;
        let mut hidden_states = inputs_embeds.clone();
        for layer in &self.layers {
            hidden_states =
                layer.forward_dynamic(&hidden_states, &cos, &sin, query_lengths, kv_lengths)?;
        }
        self.norm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "dynamic text norm", e))
    }

    pub(crate) fn prepare_ar_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
        lm_head: &LinearLayer,
    ) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        if !self.cuda_graphs {
            #[cfg(feature = "cuda")]
            self.invalidate_cuda_graph();
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if self.embed_tokens.embeddings().device().is_cuda()
            && matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            let Some(cache_len) = ar_cuda_graph_capacity(prompt_len, max_new_tokens) else {
                self.invalidate_cuda_graph();
                return Ok(());
            };
            let required = prompt_len
                .saturating_add(max_new_tokens)
                .min(GLM_DECODE_CACHE_LEN);
            let reusable = self
                .decode_graph
                .borrow()
                .as_ref()
                .is_some_and(|graph| graph.cache_len >= required);
            if reusable {
                return Ok(());
            }
            self.invalidate_cuda_graph();
            self.capture_cuda_graph(cache_len, lm_head)?;
        }
        let _ = prompt_len;
        let _ = max_new_tokens;
        let _ = lm_head;
        Ok(())
    }

    /// Capture the target-model verification block used by greedy MTP.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_verification_cuda_graph(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
        query_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<Option<usize>, Error> {
        if query_len == 0
            || !self.cuda_graphs
            || !crate::runtime::decoder_graph::supports_graph_rows(self.quantization, query_len)
            || !lm_head.supports_cuda_graph(query_len)
        {
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        if !self.embed_tokens.embeddings().device().is_cuda()
            || !matches!(
                self.embed_tokens.embeddings().dtype(),
                DType::BF16 | DType::F16
            )
        {
            self.invalidate_cuda_graph();
            return Ok(None);
        }

        // Verification can temporarily place a complete query block in KV
        // beyond the user-visible output limit, so reserve one extra block.
        let Some(cache_len) =
            ar_cuda_graph_capacity(prompt_len, max_new_tokens.saturating_add(query_len))
        else {
            self.invalidate_cuda_graph();
            return Ok(None);
        };
        let required = prompt_len
            .saturating_add(max_new_tokens)
            .saturating_add(query_len)
            .min(GLM_DECODE_CACHE_LEN);
        let retained_cache_len = self
            .verification_graph
            .borrow()
            .as_ref()
            .filter(|graph| {
                graph.inputs.hidden.dims()[1] == query_len && graph.cache_len >= required
            })
            .map(|graph| graph.cache_len);
        if let Some(retained_cache_len) = retained_cache_len {
            // The MTP graph shares this capacity contract. Returning the newly
            // computed (possibly smaller) bucket would force it to recapture
            // even though the retained target graph is still reusable.
            return Ok(Some(retained_cache_len));
        }

        self.invalidate_cuda_graph();
        self.capture_verification_cuda_graph(cache_len, query_len, lm_head)?;
        Ok(self.verification_graph.is_some().then_some(cache_len))
    }

    #[cfg(feature = "cuda")]
    fn capture_graph(
        &self,
        slot: &GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
        query_len: usize,
        cache_len: usize,
        lm_head: &LinearLayer,
        body: fn(&Self, &CudaGraphInputs) -> Result<Vec<Tensor>, Error>,
    ) -> Result<(), Error> {
        let embeddings = self.embed_tokens.embeddings();
        let device = embeddings.device();
        if !device.is_cuda() {
            return Ok(());
        }
        for layer in &self.layers {
            layer.prepare_dynamic_cache(query_len, cache_len)?;
        }
        let hidden_size = embeddings
            .dim(1)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "graph hidden size", e))?;
        let inputs = CudaGraphInputs::new(
            "GLM-OCR",
            hidden_size,
            query_len,
            3,
            DType::I64,
            embeddings.dtype(),
            query_len,
            None,
            lm_head.clone(),
            device,
        )?;
        let graph = try_capture_decoder_graph(device, "GLM-OCR", self, inputs, body, cache_len);
        self.clear_kv_cache();
        if let Some(graph) = graph {
            slot.replace(graph);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_graph(&self, cache_len: usize, lm_head: &LinearLayer) -> Result<(), Error> {
        if self.decode_graph.is_some() {
            return Ok(());
        }
        self.capture_graph(
            &self.decode_graph,
            1,
            cache_len,
            lm_head,
            Self::decode_graph_body,
        )
    }

    /// The captured decode step: a bare `fn` so the captured region can
    /// only read model-owned weights and the registered inputs.
    #[cfg(feature = "cuda")]
    fn decode_graph_body(this: &Self, inputs: &CudaGraphInputs) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic(
            &inputs.hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
        )?;
        let logits = this.project_logits(&hidden, &inputs.lm_head)?;
        Ok(vec![logits])
    }

    #[cfg(feature = "cuda")]
    fn capture_verification_cuda_graph(
        &self,
        cache_len: usize,
        query_len: usize,
        lm_head: &LinearLayer,
    ) -> Result<(), Error> {
        self.capture_graph(
            &self.verification_graph,
            query_len,
            cache_len,
            lm_head,
            Self::verification_graph_body,
        )
    }

    /// Capture the target hidden states and their logits for all proposal rows.
    #[cfg(feature = "cuda")]
    fn verification_graph_body(
        this: &Self,
        inputs: &CudaGraphInputs,
    ) -> Result<Vec<Tensor>, Error> {
        let hidden = this.forward_dynamic(
            &inputs.hidden,
            &inputs.positions,
            &inputs.query_lengths,
            inputs.kv_lengths.tensor(),
        )?;
        let logits = this.project_all_logits(&hidden, &inputs.lm_head)?;
        Ok(vec![hidden, logits])
    }

    #[cfg(feature = "cuda")]
    fn replay_graph(
        &self,
        slot: &GraphSlot<DecoderCudaGraph<CudaGraphInputs>>,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<Vec<Tensor>>, Error> {
        let captured_ref = slot.borrow();
        let Some(captured) = captured_ref.as_ref() else {
            return Ok(None);
        };
        if kv_len > captured.cache_len {
            drop(captured_ref);
            self.invalidate_cuda_graph();
            return Ok(None);
        }
        if !captured.replay("GLM-OCR", inputs_embeds, position_ids, kv_len)? {
            return Ok(None);
        }
        for layer in &self.layers {
            layer.set_kv_cache_len(kv_len)?;
        }
        Ok(Some(captured.outputs.clone()))
    }

    #[cfg(feature = "cuda")]
    fn replay_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<Tensor>, Error> {
        Ok(self
            .replay_graph(&self.decode_graph, inputs_embeds, position_ids, kv_len)?
            .map(|mut out| out.swap_remove(0)))
    }

    #[cfg(feature = "cuda")]
    fn replay_verification_cuda_graph(
        &self,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<Option<(Tensor, Tensor)>, Error> {
        Ok(self
            .replay_graph(
                &self.verification_graph,
                inputs_embeds,
                position_ids,
                kv_len,
            )?
            .map(|out| (out[0].clone(), out[1].clone())))
    }

    #[cfg(feature = "cuda")]
    fn invalidate_cuda_graph(&self) {
        self.decode_graph.clear();
        self.verification_graph.clear();
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        let len = self.layers.first().map_or(0, |layer| layer.kv_cache_len());
        debug_assert!(self.layers.iter().all(|layer| layer.kv_cache_len() == len));
        len
    }

    pub fn clear_kv_cache(&self) {
        for layer in &self.layers {
            layer.clear_kv_cache();
        }
    }

    pub(crate) fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        for layer in &self.layers {
            layer.trim_kv_cache(len)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{GLM_DECODE_CACHE_LEN, ar_cuda_graph_capacity};

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_interleaved_rope_negates_odd_half_elements() -> candle_core::Result<()> {
        use candle_core::{DType, Device, Tensor};
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let x = Tensor::arange(0f32, 48., &Device::Cpu)?.reshape((1, 2, 4, 6))?;
        let expected = (0..24)
            .flat_map(|i| [-((2 * i + 1) as f32), (2 * i) as f32])
            .collect::<Vec<_>>();
        for dtype in [DType::BF16, DType::F16] {
            let heads = x
                .to_dtype(dtype)?
                .to_device(&dev)?
                .transpose(1, 2)?
                .contiguous()?
                .transpose(1, 2)?;
            assert!(!heads.is_contiguous());
            let cos = Tensor::zeros(6, dtype, &dev)?;
            // A scalar sine broadcasts in eager RoPE and bypasses the fused kernel.
            let sin = Tensor::ones((), dtype, &dev)?;
            let (q, k) = super::apply_rotary_pos_emb(&heads, &heads, &cos, &sin)
                .map_err(candle_core::Error::wrap)?;
            for rotated in [q, k] {
                assert_eq!(
                    rotated
                        .flatten_all()?
                        .to_dtype(DType::F32)?
                        .to_vec1::<f32>()?,
                    expected
                );
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn compact_interleaved_rotary_matches_glm_on_strided_heads() -> Result<(), crate::Error> {
        use crate::runtime::metal::offset_fixture;
        use candle_core::{DType, Device};
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        for (b, seq) in [(1, 4), (1, 17), (3, 1), (8, 1)] {
            for dt in [DType::BF16, DType::F16, DType::F32] {
                let x = offset_fixture((b, seq, 8, 128), dt, |i| {
                    ((i * 17 % 103) as f32 - 51.) / 19.
                })?
                .to_device(&device)?
                .narrow(2, 2, 4)?
                .transpose(1, 2)?;
                // Reference Candle strided copies require four-byte alignment.
                // Materialize the same logical input on the CPU for the eager oracle.
                let aligned = x
                    .to_device(&Device::Cpu)?
                    .contiguous()?
                    .to_device(&device)?;
                for rot_dim in [64, 128] {
                    let angle =
                        offset_fixture((b, 1, seq, rot_dim), DType::F32, |i| (i / 2) as f32 / 17.)?
                            .to_device(&device)?;
                    let (cos, sin) = (angle.cos()?.to_dtype(dt)?, angle.sin()?.to_dtype(dt)?);
                    let (expected, _) =
                        super::eager_rotary_pos_emb(&aligned, &aligned, &cos, &sin)?;
                    let (actual, _) = super::apply_rotary_pos_emb(&x, &x, &cos, &sin)?;
                    assert_eq!(
                        actual
                            .flatten_all()?
                            .to_dtype(DType::F32)?
                            .to_vec1::<f32>()?,
                        expected
                            .flatten_all()?
                            .to_dtype(DType::F32)?
                            .to_vec1::<f32>()?
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ar_graph_capacity_uses_bounded_power_of_two_buckets() {
        assert_eq!(ar_cuda_graph_capacity(1500, 256), Some(2048));
        assert_eq!(ar_cuda_graph_capacity(2000, 4096), Some(8192));
        assert_eq!(
            ar_cuda_graph_capacity(10_000, 20_000),
            Some(GLM_DECODE_CACHE_LEN)
        );
        assert_eq!(ar_cuda_graph_capacity(100, 0), None);
        assert_eq!(ar_cuda_graph_capacity(GLM_DECODE_CACHE_LEN, 1), None);
    }
}
