use super::SiglipNavitConfig;
use crate::backbones::vision_batch::{REGION_PATCH_BUDGET, segmented_attention, vision_chunks};
use crate::error::Error;
use crate::runtime::errors::{candle_to_ocr_inference, candle_to_ocr_processing};
use crate::runtime::layers::ParallelLinear;
use crate::runtime::layers::{add_channel_bias, linear_forward};
use crate::runtime::tensor::{apply_rotary_f32, gelu_tanh};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::Module;
use rayon::prelude::*;
use std::sync::Arc;

/// Above this seq length vision attention runs chunked along the query dim
/// instead of materializing the full `[seq, seq]` buffer. Kept above v1.5's
/// worst-case seq (≈5040) because chunking shifts cuBLAS tiling and a few
/// low-confidence argmax tokens; the full path keeps v1.5 byte-stable.
const ATTN_FULL_SEQ_THRESHOLD: usize = 8192;
/// Query chunk size for chunked attention (~110 MB F32 softmax scratch at
/// seq_k = 3600, heads = 16).
const ATTN_CHUNK_SIZE: usize = 512;
/// Free-memory headroom for allocations after the softmax scratch peak.
const ATTN_FREE_MEM_HEADROOM: usize = 256 * 1024 * 1024;

/// Peak transient bytes of the full-matrix path: the `[b, heads, seq, seq]`
/// scores in the compute dtype, their F32 copy, the F32 softmax output, and
/// the cast back are all live at once. `None` on `usize` overflow.
fn eager_attn_scratch_bytes(b: usize, heads: usize, seq: usize, dtype: DType) -> Option<usize> {
    let per_element = 2 * dtype.size_in_bytes() + 2 * DType::F32.size_in_bytes();
    b.checked_mul(heads)?
        .checked_mul(seq)?
        .checked_mul(seq)?
        .checked_mul(per_element)
}

/// Whether the full-matrix path fits in free device memory. Unknown free
/// memory (CPU, query failure) keeps the full path; an overflowed scratch
/// estimate (`None`) never fits.
fn eager_attn_fits(device: &Device, scratch_bytes: Option<usize>) -> bool {
    let Some(scratch_bytes) = scratch_bytes else {
        return false;
    };
    match crate::runtime::device::free_device_memory(device) {
        Some(free) => match scratch_bytes.checked_add(ATTN_FREE_MEM_HEADROOM) {
            Some(needed) if needed <= free => true,
            _ => {
                tracing::debug!(
                    "vision attention falling back to chunked path: needs ~{} MiB scratch \
                     but only {} MiB device memory is free",
                    scratch_bytes / (1024 * 1024),
                    free / (1024 * 1024),
                );
                false
            }
        },
        None => true,
    }
}

/// SigLIP-style 2D rotary embedding for vision encoder
#[derive(Debug, Clone)]
struct SigLIPRotaryEmbedding {
    inv_freq: Tensor,
    model_name: &'static str,
}

impl SigLIPRotaryEmbedding {
    fn new(
        dim: usize,
        theta: f64,
        model_name: &'static str,
        device: &Device,
    ) -> Result<Self, Error> {
        let inv_freq = crate::runtime::tensor::vision_inv_freq(dim, theta, model_name, device)?;
        Ok(Self {
            inv_freq,
            model_name,
        })
    }

    /// Compute freqs for positions 0..seqlen
    fn forward(&self, seqlen: usize, device: &Device) -> Result<Tensor, Error> {
        let seq: Vec<f32> = (0..seqlen).map(|i| i as f32).collect();
        let seq = Tensor::from_vec(seq, (seqlen,), device).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{}: vision rope seq tensor failed", self.model_name),
                e,
            )
        })?;
        // outer product: (seqlen, dim/2)
        let inv_freq = self.inv_freq.to_dtype(DType::F32).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{}: vision inv_freq cast failed", self.model_name),
                e,
            )
        })?;
        // seq: (seqlen,), inv_freq: (dim/2,) -> freqs: (seqlen, dim/2)
        let freqs = seq
            .unsqueeze(1)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!("{}: vision seq unsqueeze failed", self.model_name),
                    e,
                )
            })?
            .broadcast_mul(&inv_freq.unsqueeze(0).map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!("{}: vision inv_freq unsqueeze failed", self.model_name),
                    e,
                )
            })?)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!("{}: vision rope outer product failed", self.model_name),
                    e,
                )
            })?;
        Ok(freqs)
    }
}

#[derive(Debug, Clone)]
struct VisionAttention {
    qkv: ParallelLinear<3>,
    out_proj: candle_nn::Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
    model_name: &'static str,
}

impl VisionAttention {
    fn load(cfg: &SiglipNavitConfig, vb: candle_nn::VarBuilder) -> Result<Self, Error> {
        let qkv = ParallelLinear::load_with_bias(
            cfg.hidden_size,
            ["q_proj", "k_proj", "v_proj"].map(|name| (name, cfg.hidden_size)),
            true,
            vb.clone(),
        )
        .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision QKV", e))?;
        let out_proj = candle_nn::linear(cfg.hidden_size, cfg.hidden_size, vb.pp("out_proj"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision out_proj", e))?;
        if !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads) {
            return Err(Error::Config {
                message: format!(
                    "{} vision: hidden_size ({}) must be divisible by num_attention_heads ({})",
                    cfg.model_name, cfg.hidden_size, cfg.num_attention_heads
                ),
            });
        }
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        Ok(Self {
            qkv,
            out_proj,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
            model_name: cfg.model_name,
        })
    }

    fn project_heads(
        &self,
        hidden_states: &Tensor,
        rope_emb: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        let (b, seq, _) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision projection shape", e))?;
        let shape = (b, seq, self.num_heads, self.head_dim);
        let project = || -> candle_core::Result<[Tensor; 3]> {
            let [q, k, v] = self.qkv.forward(hidden_states)?;
            Ok([q.reshape(shape)?, k.reshape(shape)?, v.reshape(shape)?])
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let (q, k, v) = if hidden_states.device().is_metal() {
            let packed = self
                .qkv
                .forward_packed(hidden_states)
                .and_then(|t| t.reshape((b, seq, 3, self.num_heads, self.head_dim)))
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision packed QKV", e))?;
            if let Some(result) = crate::runtime::metal::ops::try_pack_qkv(&packed, rope_emb, None)
            {
                return result
                    .and_then(crate::runtime::tensor::unpack_vision_heads)
                    .map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "vision packed heads", e)
                    });
            }
            let part = |i| {
                packed
                    .i((.., .., i, .., ..))
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "vision QKV slice", e))
            };
            (part(0usize)?, part(1usize)?, part(2usize)?)
        } else {
            let [q, k, v] =
                project().map_err(|e| candle_to_ocr_inference(self.model_name, "vision QKV", e))?;
            (q, k, v)
        };
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let [q, k, v] =
            project().map_err(|e| candle_to_ocr_inference(self.model_name, "vision QKV", e))?;
        let (q, k) = if let Some((cos, sin)) = rope_emb {
            // (seq, head_dim) -> (1, seq, 1, head_dim)
            let layout = |table: &Tensor| {
                table
                    .unsqueeze(0)
                    .and_then(|table| table.unsqueeze(2))
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "vision rope layout", e))
            };
            apply_rotary_f32(&q, &k, &layout(cos)?, &layout(sin)?, self.model_name)?
        } else {
            (q, k)
        };
        let heads = |x: Tensor| {
            x.transpose(1, 2)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision attention heads", e))
        };
        Ok((heads(q)?, heads(k)?, heads(v)?))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        rope_emb: Option<(&Tensor, &Tensor)>,
        segments: &[(usize, usize)],
    ) -> Result<Tensor, Error> {
        let (b, seq, embed_dim) = hidden_states
            .dims3()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision attn dims3", e))?;

        let (q, k, v) = self.project_heads(hidden_states, rope_emb)?;
        if segments.len() > 1 {
            let context = segmented_attention(&q, &k, &v, segments)?;
            let rows = crate::runtime::tensor::merge_heads(&context, (b, seq, embed_dim))?;
            return Ok(linear_forward(&self.out_proj, &rows)?);
        }
        // Tiled Metal SDPA consumes the transposed views directly. Above the
        // threshold the released eager path rounds scores and probabilities
        // in the model dtype; substituting full SDPA changes those outputs.
        if seq <= ATTN_FULL_SEQ_THRESHOLD
            && let Some(fused) =
                crate::runtime::attention::try_fused_sdpa(&q, &k, &v, None, self.scale, false)
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "vision fused sdpa", e))?
        {
            let attn_output = crate::runtime::tensor::merge_heads(&fused, (b, seq, embed_dim))
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision out reshape", e))?;
            return linear_forward(&self.out_proj, &attn_output)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision out_proj", e));
        }
        let contiguous = |x: Tensor| {
            crate::runtime::attention::contiguous_vision_heads(&x)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision contiguous heads", e))
        };
        let (q, k, v) = (contiguous(q)?, contiguous(k)?, contiguous(v)?);
        let kt = k
            .transpose(2, 3)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision k t23", e))?
            .contiguous()
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision k t23 contiguous", e))?;

        // Full-matrix path only when seq is below the threshold AND its softmax
        // scratch fits in free device memory — large images otherwise OOM on
        // small-VRAM GPUs (issue #147) and thrash the unified-memory working set
        // on small Macs (issue #177). The chunked fallback is numerically
        // equivalent (mirrors PyTorch SDPA's memory profile).
        let attn_output = if seq <= ATTN_FULL_SEQ_THRESHOLD
            && eager_attn_fits(
                hidden_states.device(),
                eager_attn_scratch_bytes(b, self.num_heads, seq, q.dtype()),
            ) {
            // Kept byte-identical to the original implementation: removing the
            // final `.contiguous()` changes cuBLAS' matmul-shape selection and
            // shifts low-confidence argmax tokens.
            let scores = q
                .matmul(&kt)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision qk matmul", e))?
                .affine(self.scale, 0.0)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision scaling", e))?;
            let probs =
                candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32).map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "vision attn cast f32", e)
                })?)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision attn softmax", e))?
                .to_dtype(v.dtype())
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision attn cast back", e))?
                .contiguous()
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "vision attn contiguous", e)
                })?;
            probs
                .matmul(&v)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision av matmul", e))?
        } else {
            let mut chunks: Vec<Tensor> = Vec::with_capacity(seq.div_ceil(ATTN_CHUNK_SIZE));
            let mut start = 0;
            while start < seq {
                let len = ATTN_CHUNK_SIZE.min(seq - start);
                let q_chunk = q
                    .narrow(2, start, len)
                    .map_err(|e| candle_to_ocr_inference(self.model_name, "vision q narrow", e))?;
                let scores = q_chunk
                    .matmul(&kt)
                    .map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "vision qk matmul (chunk)", e)
                    })?
                    .affine(self.scale, 0.0)
                    .map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "vision scaling (chunk)", e)
                    })?;
                let probs = candle_nn::ops::softmax_last_dim(
                    &scores.to_dtype(DType::F32).map_err(|e| {
                        candle_to_ocr_inference(self.model_name, "vision attn cast f32 (chunk)", e)
                    })?,
                )
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "vision attn softmax (chunk)", e)
                })?
                .to_dtype(v.dtype())
                .map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "vision attn cast back (chunk)", e)
                })?;
                let out_chunk = probs.matmul(&v).map_err(|e| {
                    candle_to_ocr_inference(self.model_name, "vision av matmul (chunk)", e)
                })?;
                chunks.push(out_chunk);
                start += len;
            }
            Tensor::cat(&chunks, 2)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision av concat", e))?
        };

        let attn_output = crate::runtime::tensor::merge_heads(&attn_output, (b, seq, embed_dim))
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision out reshape", e))?;

        linear_forward(&self.out_proj, &attn_output)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision out_proj", e))
    }
}

#[derive(Debug, Clone)]
struct VisionMlp {
    fc1: candle_nn::Linear,
    fc2: candle_nn::Linear,
    act: candle_nn::Activation,
    model_name: &'static str,
}

impl VisionMlp {
    fn load(cfg: &SiglipNavitConfig, vb: candle_nn::VarBuilder) -> Result<Self, Error> {
        let fc1 = candle_nn::linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("fc1"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision fc1", e))?;
        let fc2 = candle_nn::linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("fc2"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision fc2", e))?;
        let act = serde_json::from_str::<candle_nn::Activation>(&format!("\"{}\"", cfg.hidden_act))
            .unwrap_or(candle_nn::Activation::GeluPytorchTanh);
        Ok(Self {
            fc1,
            fc2,
            act,
            model_name: cfg.model_name,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if matches!(self.act, candle_nn::Activation::GeluPytorchTanh)
            && let Some(activated) = crate::runtime::metal::ops::try_linear_gelu(
                &self.fc1,
                xs,
                crate::runtime::metal::ops::GeluMetal::Tanh,
            )
        {
            return linear_forward(&self.fc2, &activated?)
                .map_err(|e| candle_to_ocr_inference(self.model_name, "vision mlp fc2", e));
        }
        let xs = linear_forward(&self.fc1, xs)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision mlp fc1", e))?;
        let xs = match self.act {
            candle_nn::Activation::GeluPytorchTanh => gelu_tanh(&xs),
            act => act.forward(&xs),
        }
        .map_err(|e| candle_to_ocr_inference(self.model_name, "vision mlp act", e))?;
        linear_forward(&self.fc2, &xs)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision mlp fc2", e))
    }
}

#[derive(Debug, Clone)]
struct VisionEncoderLayer {
    layer_norm1: candle_nn::LayerNorm,
    self_attn: VisionAttention,
    layer_norm2: candle_nn::LayerNorm,
    mlp: VisionMlp,
    model_name: &'static str,
}

impl VisionEncoderLayer {
    fn load(cfg: &SiglipNavitConfig, vb: candle_nn::VarBuilder) -> Result<Self, Error> {
        let ln_cfg = candle_nn::LayerNormConfig {
            eps: cfg.layer_norm_eps,
            remove_mean: true,
            affine: true,
        };
        let layer_norm1 = candle_nn::layer_norm(cfg.hidden_size, ln_cfg, vb.pp("layer_norm1"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision layer_norm1", e))?;
        let self_attn = VisionAttention::load(cfg, vb.pp("self_attn"))?;
        let layer_norm2 = candle_nn::layer_norm(cfg.hidden_size, ln_cfg, vb.pp("layer_norm2"))
            .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision layer_norm2", e))?;
        let mlp = VisionMlp::load(cfg, vb.pp("mlp"))?;
        Ok(Self {
            layer_norm1,
            self_attn,
            layer_norm2,
            mlp,
            model_name: cfg.model_name,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        rope_emb: Option<(&Tensor, &Tensor)>,
        segments: &[(usize, usize)],
    ) -> Result<Tensor, Error> {
        let residual = hidden_states.clone();
        let hidden_states = self
            .layer_norm1
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision ln1", e))?;
        let attn = self.self_attn.forward(&hidden_states, rope_emb, segments)?;
        let hidden_states = (&residual + &attn)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision attn residual add", e))?;

        let residual = hidden_states.clone();
        let hidden_states = self
            .layer_norm2
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision ln2", e))?;
        let mlp = self.mlp.forward(&hidden_states)?;
        (&residual + &mlp)
            .map_err(|e| candle_to_ocr_inference(self.model_name, "vision mlp residual add", e))
    }
}

/// One complete NCHW patch per sample makes the convolution a single GEMM.
fn project_patches(conv: &candle_nn::Conv2d, pixels: &Tensor) -> candle_core::Result<Tensor> {
    let (_, channels, h, w) = pixels.dims4()?;
    let (_, weight_channels, kh, kw) = conv.weight().dims4()?;
    let cfg = conv.config();
    if (channels, h, w) == (weight_channels, kh, kw)
        && kh == kw
        && cfg.stride == kh
        && cfg.padding == 0
        && cfg.dilation == 1
        && cfg.groups == 1
    {
        let projected = pixels
            .flatten_from(1)?
            .matmul(&conv.weight().flatten_from(1)?.t()?)?;
        match conv.bias() {
            Some(bias) => add_channel_bias(&projected, bias),
            None => Ok(projected),
        }
    } else {
        conv.forward(pixels)?.flatten_from(2)?.squeeze(2)
    }
}

#[derive(Debug, Clone)]
struct VisionEmbeddings {
    patch_embedding: candle_nn::Conv2d,
    position_embedding: Arc<[f32]>,
    position_grid: usize,
    hidden_size: usize,
    model_name: &'static str,
}

impl VisionEmbeddings {
    fn load(cfg: &SiglipNavitConfig, vb: candle_nn::VarBuilder) -> Result<Self, Error> {
        let conv_cfg = candle_nn::Conv2dConfig {
            padding: 0,
            stride: cfg.patch_size,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let patch_embedding = candle_nn::conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            conv_cfg,
            vb.pp("patch_embedding"),
        )
        .map_err(|e| candle_to_ocr_inference(cfg.model_name, "load vision patch_embedding", e))?;
        let grid = cfg.image_size / cfg.patch_size;
        let num_positions = grid * grid;
        let position_embedding =
            candle_nn::embedding(num_positions, cfg.hidden_size, vb.pp("position_embedding"))
                .map_err(|e| {
                    candle_to_ocr_inference(cfg.model_name, "load vision position_embedding", e)
                })?;
        let position_embedding = position_embedding
            .embeddings()
            .to_dtype(DType::F32)
            .and_then(|w| w.flatten_all())
            .and_then(|w| w.to_vec1::<f32>())
            .map_err(|e| {
                candle_to_ocr_inference(cfg.model_name, "cache vision position embedding", e)
            })?;
        Ok(Self {
            patch_embedding,
            position_embedding: position_embedding.into(),
            position_grid: grid,
            hidden_size: cfg.hidden_size,
            model_name: cfg.model_name,
        })
    }

    fn interpolate_pos_encoding(
        &self,
        height: usize,
        width: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor, Error> {
        if height == 0 || width == 0 {
            return Err(Error::InvalidInput {
                message: format!(
                    "{}: vision interpolate_pos_encoding requires height/width > 0, got {height}x{width}",
                    self.model_name
                ),
            });
        }

        // PyTorch bilinear interpolation with align_corners=false.
        let dim = self.hidden_size;
        let out = interpolate_bilinear_align_corners_false(
            &self.position_embedding,
            self.position_grid,
            self.position_grid,
            height,
            width,
            dim,
        );
        Tensor::from_vec(out, (height * width, dim), device)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!(
                        "{}: vision interpolated pos embedding tensor failed",
                        self.model_name
                    ),
                    e,
                )
            })?
            .to_dtype(dtype)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!(
                        "{}: vision interpolated pos embedding cast failed",
                        self.model_name
                    ),
                    e,
                )
            })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SiglipNavitVision {
    embeddings: VisionEmbeddings,
    layers: Vec<VisionEncoderLayer>,
    post_layernorm: candle_nn::LayerNorm,
    rotary_pos_emb: SigLIPRotaryEmbedding,
    model_name: &'static str,
}

impl SiglipNavitVision {
    pub(crate) fn load(cfg: &SiglipNavitConfig, vb: candle_nn::VarBuilder) -> Result<Self, Error> {
        let embeddings = VisionEmbeddings::load(cfg, vb.pp("embeddings"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(VisionEncoderLayer::load(
                cfg,
                vb.pp(format!("encoder.layers.{i}")),
            )?);
        }
        let ln_cfg = candle_nn::LayerNormConfig {
            eps: cfg.layer_norm_eps,
            remove_mean: true,
            affine: true,
        };
        let post_layernorm =
            candle_nn::layer_norm(cfg.hidden_size, ln_cfg, vb.pp("post_layernorm")).map_err(
                |e| candle_to_ocr_inference(cfg.model_name, "load vision post_layernorm", e),
            )?;

        // Create rotary embedding for vision
        // Python: SigLIPRotaryEmbedding(head_dim // 2)
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let rotary_pos_emb =
            SigLIPRotaryEmbedding::new(head_dim / 2, 10000.0, cfg.model_name, vb.device())?;

        Ok(Self {
            embeddings,
            layers,
            post_layernorm,
            rotary_pos_emb,
            model_name: cfg.model_name,
        })
    }

    pub(crate) fn forward(
        &self,
        pixel_values: &Tensor,
        image_grid_thw: &[(usize, usize, usize)],
    ) -> Result<Vec<Tensor>, Error> {
        if image_grid_thw.len() <= 1 {
            return self.encode_chunk(pixel_values, image_grid_thw, &[]);
        }
        let mut outputs = Vec::with_capacity(image_grid_thw.len());
        for chunk in vision_chunks(image_grid_thw, pixel_values.device(), REGION_PATCH_BUDGET)? {
            let pixels = pixel_values.narrow(0, chunk.start, chunk.len)?;
            outputs.extend(self.encode_chunk(&pixels, chunk.grids, &chunk.segments)?);
        }
        Ok(outputs)
    }

    fn encode_chunk(
        &self,
        pixel_values: &Tensor,
        image_grid_thw: &[(usize, usize, usize)],
        segments: &[(usize, usize)],
    ) -> Result<Vec<Tensor>, Error> {
        let device = pixel_values.device();

        // Compute height/width position IDs for 2D rope
        let mut height_position_ids: Vec<u32> = Vec::new();
        let mut width_position_ids: Vec<u32> = Vec::new();

        for &(t, h, w) in image_grid_thw {
            let hw = (h * w) as u32;
            let numel = t * h * w;
            for idx in 0..numel as u32 {
                // height_id = patch_idx // w, width_id = patch_idx % w
                let patch_idx = idx % hw;
                height_position_ids.push(patch_idx / w as u32);
                width_position_ids.push(patch_idx % w as u32);
            }
        }

        // Build rope embeddings
        // pids = stack([height_ids, width_ids], dim=-1)  -> (num_patches, 2)
        // rope_emb_max_grid = rotary_pos_emb(max_grid_size) -> (max_grid_size, dim/2)
        // rope_emb = rope_emb_max_grid[pids].flatten(1).repeat(1, 2) -> (num_patches, head_dim)
        let max_h = height_position_ids.iter().copied().max().unwrap_or(0) as usize + 1;
        let max_w = width_position_ids.iter().copied().max().unwrap_or(0) as usize + 1;
        let max_grid_size = max_h.max(max_w);

        // Compute freqs for all positions 0..max_grid_size
        let freqs = self.rotary_pos_emb.forward(max_grid_size, device)?;

        let (cos, sin) = crate::runtime::tensor::vision_rotary_cos_sin(
            &freqs,
            &height_position_ids,
            &width_position_ids,
            self.model_name,
            device,
        )?;

        let patch =
            project_patches(&self.embeddings.patch_embedding, pixel_values).map_err(|e| {
                candle_to_ocr_inference(self.model_name, "vision patch_embedding forward", e)
            })?;

        // Upstream adds *interpolated* 2D position embeddings (not `packing_position_embedding`)
        // when `interpolate_pos_encoding=True`.
        let mut positions = Vec::with_capacity(image_grid_thw.len());
        for &(t, h, w) in image_grid_thw {
            if t != 1 {
                return Err(Error::InvalidInput {
                    message: format!(
                        "{}: vision temporal inputs are not supported (t != 1)",
                        self.model_name
                    ),
                });
            }
            positions.push(self.embeddings.interpolate_pos_encoding(
                h,
                w,
                device,
                patch.dtype(),
            )?);
        }
        let positions = Tensor::cat(&positions, 0)?;
        let patch = patch
            .narrow(0, 0, positions.dim(0)?)?
            .broadcast_add(&positions)
            .map_err(|e| {
                candle_to_ocr_inference(self.model_name, "vision add interpolated pos", e)
            })?;

        let mut hidden = patch.unsqueeze(0).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{}: vision add batch dim failed", self.model_name),
                e,
            )
        })?;

        // Pass rope embeddings to each layer
        let rope_emb = Some((&cos, &sin));
        for layer in self.layers.iter() {
            hidden = layer.forward(&hidden, rope_emb, segments)?;
        }

        hidden = self.post_layernorm.forward(&hidden).map_err(|e| {
            candle_to_ocr_inference(self.model_name, "vision post_layernorm forward", e)
        })?;

        let hidden = hidden.squeeze(0).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{}: vision squeeze batch failed", self.model_name),
                e,
            )
        })?;

        let mut out = Vec::with_capacity(image_grid_thw.len());
        let mut start = 0usize;
        for &(t, h, w) in image_grid_thw {
            let len = t * h * w;
            let end = start + len;
            let slice = hidden.i((start..end, ..)).map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    format!("{}: vision slice failed", self.model_name),
                    e,
                )
            })?;
            out.push(slice);
            start = end;
        }
        Ok(out)
    }
}

fn interpolate_bilinear_align_corners_false(
    base: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    dim: usize,
) -> Vec<f32> {
    debug_assert_eq!(base.len(), in_h * in_w * dim);

    let mut y_lut = Vec::with_capacity(out_h);
    for oy in 0..out_h {
        let in_y = ((oy as f32) + 0.5) * (in_h as f32) / (out_h as f32) - 0.5;
        let in_y = in_y.clamp(0.0, (in_h - 1) as f32);
        let y0 = in_y.floor() as usize;
        let y1 = (y0 + 1).min(in_h - 1);
        let wy1 = in_y - (y0 as f32);
        let wy0 = 1.0 - wy1;
        y_lut.push((y0, y1, wy0, wy1));
    }

    let mut x_lut = Vec::with_capacity(out_w);
    for ox in 0..out_w {
        let in_x = ((ox as f32) + 0.5) * (in_w as f32) / (out_w as f32) - 0.5;
        let in_x = in_x.clamp(0.0, (in_w - 1) as f32);
        let x0 = in_x.floor() as usize;
        let x1 = (x0 + 1).min(in_w - 1);
        let wx1 = in_x - (x0 as f32);
        let wx0 = 1.0 - wx1;
        x_lut.push((x0, x1, wx0, wx1));
    }

    let mut out = vec![0f32; out_h * out_w * dim];
    out.par_chunks_mut(dim)
        .enumerate()
        .for_each(|(idx, chunk)| {
            let oy = idx / out_w;
            let ox = idx % out_w;

            let (y0, y1, wy0, wy1) = y_lut[oy];
            let (x0, x1, wx0, wx1) = x_lut[ox];
            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;

            let base00 = (y0 * in_w + x0) * dim;
            let base01 = (y0 * in_w + x1) * dim;
            let base10 = (y1 * in_w + x0) * dim;
            let base11 = (y1 * in_w + x1) * dim;

            for d in 0..dim {
                chunk[d] = base[base00 + d] * w00
                    + base[base01 + d] * w01
                    + base[base10 + d] * w10
                    + base[base11 + d] * w11;
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::interpolate_bilinear_align_corners_false;

    fn check_patch_projection(
        device: &candle_core::Device,
        dtype: candle_core::DType,
    ) -> candle_core::Result<()> {
        use candle_core::Tensor;
        use candle_nn::{Conv2d, Conv2dConfig, Module};
        let values = |n: usize| -> candle_core::Result<Tensor> {
            Tensor::from_vec(
                (0..n).map(|i| ((i * 23 % 19) as f32 - 9.) / 16.).collect(),
                n,
                device,
            )?
            .to_dtype(dtype)
        };
        let (patch, channels, hidden) = (14, 3, 32);
        let weight =
            values(hidden * channels * patch * patch)?.reshape((hidden, channels, patch, patch))?;
        for bias in [None, Some(values(hidden)?)] {
            let conv = Conv2d::new(
                weight.clone(),
                bias,
                Conv2dConfig {
                    stride: patch,
                    ..Default::default()
                },
            );
            // A larger input can still have a single convolution window.
            for edge in [patch, patch + 1] {
                let n = 5 * channels * edge * edge;
                let input = values(n + 1)?
                    .narrow(0, 1, n)?
                    .reshape((5, channels, edge, edge))?;
                let direct = super::project_patches(&conv, &input)?;
                let reference = conv.forward(&input)?.reshape((5, hidden))?;
                assert_eq!(direct.dims(), reference.dims());
                let error = (direct - reference)?
                    .to_dtype(candle_core::DType::F32)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    error <= 1e-3,
                    "patch matmul vs convolution: {error} ({dtype:?})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn patch_projection_matches_conv2d() -> candle_core::Result<()> {
        check_patch_projection(&candle_core::Device::Cpu, candle_core::DType::F32)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_patch_projection_matches_conv2d() -> candle_core::Result<()> {
        let Ok(dev) = candle_core::Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [
            candle_core::DType::BF16,
            candle_core::DType::F16,
            candle_core::DType::F32,
        ] {
            check_patch_projection(&dev, dtype)?;
        }
        Ok(())
    }

    #[test]
    fn eager_attn_scratch_bytes_estimate_and_overflow() {
        use candle_core::DType;
        // f16 scores + f32 copy + f32 softmax output + f16 cast back = 12 B/elem.
        assert_eq!(
            super::eager_attn_scratch_bytes(1, 16, 5000, DType::F16),
            Some(16 * 5000 * 5000 * 12)
        );
        // An overflowing product must report "doesn't fit", not wrap around.
        assert_eq!(
            super::eager_attn_scratch_bytes(1, 16, usize::MAX / 2, DType::F16),
            None
        );
    }

    #[test]
    fn interpolate_same_size_is_identity() {
        // 2x2 grid, dim=1:
        // [[0, 1],
        //  [2, 3]]
        let base = vec![0f32, 1f32, 2f32, 3f32];
        let out = interpolate_bilinear_align_corners_false(&base, 2, 2, 2, 2, 1);
        assert_eq!(out, base);
    }

    #[test]
    fn interpolate_to_1x1_matches_pytorch_align_corners_false_center() {
        // With align_corners=False, a 1x1 output samples the center of the input grid.
        // For a 2x2 grid, that's the bilinear average of all 4 corners.
        let base = vec![0f32, 1f32, 2f32, 3f32];
        let out = interpolate_bilinear_align_corners_false(&base, 2, 2, 1, 1, 1);
        assert_eq!(out.len(), 1);
        assert!((out[0] - 1.5).abs() < 1e-6, "got {}", out[0]);
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[test]
fn packed_crops_match_separate_images_and_isolate_pixels() -> Result<(), crate::Error> {
    use crate::runtime::metal::vision_fixture::{check_crops, weights};
    use candle_core::{DType, Device};
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let config = SiglipNavitConfig {
        model_name: "test",
        hidden_size: 64,
        intermediate_size: 128,
        num_attention_heads: 1,
        num_hidden_layers: 2,
        num_channels: 3,
        image_size: 8,
        patch_size: 2,
        spatial_merge_size: 1,
        layer_norm_eps: 1e-5,
        hidden_act: "gelu_pytorch_tanh".into(),
    };
    for dtype in [DType::F16, DType::BF16] {
        let model = SiglipNavitVision::load(&config, weights(dtype, &device))?;
        check_crops(&device, dtype, &[3, 2, 2], 1, |x, grids| {
            Ok(vec![Tensor::cat(&model.forward(x, grids)?, 0)?])
        })?;
    }
    Ok(())
}
