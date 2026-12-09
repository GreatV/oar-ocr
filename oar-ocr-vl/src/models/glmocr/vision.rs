use super::config::GlmOcrVisionConfig;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::backbones::vision_batch::vision_chunks;
use crate::error::Error;
use crate::runtime::attention::on_compute_device;
use crate::runtime::layers::SwiGluMlp;
use crate::runtime::layers::{add_channel_bias, linear_forward};
use crate::runtime::tensor::{VisionRotaryEmbedding, rope_native};
use crate::utils::{candle_to_ocr_inference, candle_to_ocr_processing};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, Linear, Module, RmsNorm, VarBuilder, linear_no_bias, rms_norm,
};

#[derive(Debug, Clone)]
struct GlmOcrVisionPatchEmbed {
    weight: Tensor,
    bias: Tensor,
}

impl GlmOcrVisionPatchEmbed {
    fn load(cfg: &GlmOcrVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let vb = vb.pp("patch_embed").pp("proj");
        let weight = vb
            .get(
                (
                    cfg.hidden_size,
                    cfg.in_channels,
                    cfg.temporal_patch_size,
                    cfg.patch_size,
                    cfg.patch_size,
                ),
                "weight",
            )
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load patch_embed.weight", e))?;
        let bias = vb
            .get(cfg.hidden_size, "bias")
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load patch_embed.bias", e))?;

        let in_features =
            cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let weight = weight
            .reshape((cfg.hidden_size, in_features))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: reshape patch_embed weight",
                    e,
                )
            })?;

        Ok(Self { weight, bias })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor, Error> {
        let w_t = self.weight.transpose(0, 1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: patch_embed weight transpose",
                e,
            )
        })?;
        let out = hidden_states.matmul(&w_t).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: patch_embed matmul",
                e,
            )
        })?;
        add_channel_bias(&out, &self.bias).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: patch_embed bias add",
                e,
            )
        })
    }
}

#[derive(Debug, Clone)]
struct GlmOcrVisionRotaryEmbedding {
    frequencies: VisionRotaryEmbedding,
    dtype: DType,
}

impl GlmOcrVisionRotaryEmbedding {
    fn new(dim: usize, device: &Device, dtype: DType) -> Result<Self, Error> {
        Ok(Self {
            frequencies: VisionRotaryEmbedding::new(dim, 10_000.0, "GLM-OCR", device)?,
            dtype,
        })
    }

    fn forward(&self, seqlen: usize, device: &Device) -> Result<Tensor, Error> {
        // Round only the completed F32 outer product to the vision model's dtype.
        Ok(self
            .frequencies
            .forward(seqlen, device)?
            .to_dtype(self.dtype)?)
    }
}

#[derive(Debug, Clone)]
struct GlmOcrVisionAttention {
    qkv: Linear,
    proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    head_dim: usize,
    scaling: f64,
}

impl GlmOcrVisionAttention {
    fn load(cfg: &GlmOcrVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let qkv = candle_nn::linear_b(
            cfg.hidden_size,
            cfg.hidden_size * 3,
            cfg.attention_bias,
            vb.pp("attn").pp("qkv"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load vision qkv", e))?;
        let proj = candle_nn::linear_b(
            cfg.hidden_size,
            cfg.hidden_size,
            cfg.attention_bias,
            vb.pp("attn").pp("proj"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load vision proj", e))?;

        let head_dim = cfg.hidden_size / cfg.num_heads;
        let q_norm = rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("attn").pp("q_norm"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load vision q_norm", e))?;
        let k_norm = rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("attn").pp("k_norm"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load vision k_norm", e))?;

        Ok(Self {
            qkv,
            proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_heads,
            head_dim,
            scaling: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn project_heads(
        &self,
        qkv: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(result) = crate::runtime::metal::ops::try_pack_qkv(
            qkv,
            Some((cos, sin)),
            Some((&self.q_norm, &self.k_norm)),
        ) {
            return result
                .and_then(crate::runtime::tensor::unpack_vision_heads)
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision normalized QKV", e));
        }
        let q = qkv.i((.., 0, .., ..)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision q slice",
                e,
            )
        })?;
        let k = qkv.i((.., 1, .., ..)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision k slice",
                e,
            )
        })?;
        let v = qkv.i((.., 2, .., ..)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision v slice",
                e,
            )
        })?;

        let q = self
            .q_norm
            .forward(&q)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision q_norm forward", e))?;
        let k = self
            .k_norm
            .forward(&k)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision k_norm forward", e))?;

        // GLM-OCR rotates in the model dtype (no F32 upcast).
        let cos = cos
            .unsqueeze(D::Minus2)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision cos layout", e))?;
        let sin = sin
            .unsqueeze(D::Minus2)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision sin layout", e))?;
        let q = rope_native(&q, &cos, &sin, "GLM-OCR")?;
        let k = rope_native(&k, &cos, &sin, "GLM-OCR")?;

        let heads = |x: Tensor| {
            x.transpose(0, 1)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision heads", e))
        };
        Ok((heads(q)?, heads(k)?, heads(v)?))
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        segments: &[(usize, usize)],
    ) -> Result<Tensor, Error> {
        let seq_len = hidden_states.dim(0).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision attention seq_len",
                e,
            )
        })?;
        let qkv = linear_forward(&self.qkv, hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision qkv forward", e))?;
        let qkv = qkv
            .reshape((seq_len, 3, self.num_heads, self.head_dim))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision qkv reshape",
                    e,
                )
            })?;

        let (q, k, v) = self.project_heads(&qkv, cos, sin)?;
        let attend = || -> candle_core::Result<Tensor> {
            use crate::runtime::attention::{
                VISION_CHUNKED_ATTN_CHUNK_SIZE, VISION_CHUNKED_ATTN_SEQ_THRESHOLD,
                chunked_vision_attention, flash_attention, scaled_dot_product_attention,
                vision_attention,
            };
            if segments.len() > 1 {
                return crate::backbones::vision_batch::segmented_attention(&q, &k, &v, segments);
            }
            if q.device().is_metal() {
                let chunk = if seq_len <= VISION_CHUNKED_ATTN_SEQ_THRESHOLD {
                    seq_len.max(1)
                } else {
                    VISION_CHUNKED_ATTN_CHUNK_SIZE
                };
                return vision_attention(&q, &k, &v, self.scaling, chunk);
            }
            let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
            // Small CUDA region crops retain the released eager GEMM shapes.
            if seq_len <= VISION_CHUNKED_ATTN_SEQ_THRESHOLD {
                return scaled_dot_product_attention(&q, &k, &v, None, self.scaling, false);
            }
            if let Some(output) = flash_attention(&q, &k, &v, self.scaling, false)? {
                return Ok(output);
            }
            chunked_vision_attention(&q, &k, &v, self.scaling, VISION_CHUNKED_ATTN_CHUNK_SIZE)
        };
        let attn =
            attend().map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision attention", e))?;
        let attn =
            crate::runtime::tensor::merge_heads(&attn, (seq_len, self.num_heads * self.head_dim))
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merge heads", e))?;

        linear_forward(&self.proj, &attn)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision proj forward", e))
    }
}

#[derive(Debug, Clone)]
struct GlmOcrVisionBlock {
    norm1: RmsNorm,
    norm2: RmsNorm,
    attn: GlmOcrVisionAttention,
    mlp: SwiGluMlp,
    mlp_act: candle_nn::Activation,
}

impl GlmOcrVisionBlock {
    fn load_block(cfg: &GlmOcrVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let norm1 = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm1"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision norm1", e))?;
        let norm2 = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm2"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision norm2", e))?;
        let attn = GlmOcrVisionAttention::load(cfg, vb.clone())?;
        let mlp =
            SwiGluMlp::load_with_bias(cfg.hidden_size, cfg.intermediate_size, true, vb.pp("mlp"))
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision mlp", e))?;
        Ok(Self {
            norm1,
            norm2,
            attn,
            mlp,
            mlp_act: cfg.hidden_act,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        segments: &[(usize, usize)],
    ) -> Result<Tensor, Error> {
        let normed = self
            .norm1
            .forward(hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision norm1 forward", e))?;
        let attn_out = self.attn.forward(&normed, cos, sin, segments)?;
        let (hidden_states, normed) =
            crate::runtime::layers::add_rms_norm(hidden_states, &attn_out, &self.norm2)
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision residual and norm2", e))?;
        let mlp_out = self
            .mlp
            .forward_with_activation(&normed, self.mlp_act)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision mlp forward", e))?;
        (hidden_states + mlp_out).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision residual add mlp",
                e,
            )
        })
    }
}

#[derive(Debug, Clone)]
struct GlmOcrVisionPatchMerger {
    proj: Linear,
    post_projection_norm: candle_nn::LayerNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: candle_nn::Activation,
}

impl GlmOcrVisionPatchMerger {
    fn load(cfg: &GlmOcrVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let proj = linear_no_bias(cfg.out_hidden_size, cfg.out_hidden_size, vb.pp("proj"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger proj", e))?;
        let ln_cfg = candle_nn::LayerNormConfig {
            eps: cfg.rms_norm_eps,
            remove_mean: true,
            affine: true,
        };
        let post_projection_norm =
            candle_nn::layer_norm(cfg.out_hidden_size, ln_cfg, vb.pp("post_projection_norm"))
                .map_err(|e| {
                    candle_to_ocr_inference("GLM-OCR", "vision merger post_projection_norm", e)
                })?;

        let context_dim = cfg.out_hidden_size * cfg.in_channels;
        let gate_proj = linear_no_bias(cfg.out_hidden_size, context_dim, vb.pp("gate_proj"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger gate_proj", e))?;
        let up_proj = linear_no_bias(cfg.out_hidden_size, context_dim, vb.pp("up_proj"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger up_proj", e))?;
        let down_proj = linear_no_bias(context_dim, cfg.out_hidden_size, vb.pp("down_proj"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger down_proj", e))?;

        Ok(Self {
            proj,
            post_projection_norm,
            gate_proj,
            up_proj,
            down_proj,
            act_fn: cfg.hidden_act,
        })
    }

    fn forward(&self, hidden_state: &Tensor) -> Result<Tensor, Error> {
        let hidden_state = linear_forward(&self.proj, hidden_state)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger proj forward", e))?;
        let hidden_state = self
            .post_projection_norm
            .forward(&hidden_state)
            .map_err(|e| {
                candle_to_ocr_inference("GLM-OCR", "vision merger post_projection_norm forward", e)
            })?;
        let hidden_state = hidden_state
            .gelu()
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger gelu", e))?;

        let gate = self.gate_proj.forward(&hidden_state).map_err(|e| {
            candle_to_ocr_inference("GLM-OCR", "vision merger gate_proj forward", e)
        })?;
        let gate = gate
            .apply(&self.act_fn)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger act", e))?;
        let up = self
            .up_proj
            .forward(&hidden_state)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger up_proj forward", e))?;
        let prod = (&gate * &up)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger gate*up", e))?;
        self.down_proj
            .forward(&prod)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision merger down_proj forward", e))
    }
}

#[derive(Debug, Clone)]
pub struct GlmOcrVisionModel {
    cfg: GlmOcrVisionConfig,
    patch_embed: GlmOcrVisionPatchEmbed,
    rotary_pos_emb: GlmOcrVisionRotaryEmbedding,
    blocks: Vec<GlmOcrVisionBlock>,
    merger: GlmOcrVisionPatchMerger,
    downsample: Conv2d,
    post_layernorm: RmsNorm,
}

impl GlmOcrVisionModel {
    pub fn load(cfg: &GlmOcrVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let patch_embed = GlmOcrVisionPatchEmbed::load(cfg, vb.clone())?;

        let head_dim = cfg.hidden_size / cfg.num_heads;
        let rotary_pos_emb =
            GlmOcrVisionRotaryEmbedding::new(head_dim / 2, vb.device(), vb.dtype())?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        let vb_blocks = vb.pp("blocks");
        for i in 0..cfg.depth {
            let block = GlmOcrVisionBlock::load_block(cfg, vb_blocks.pp(i))?;
            blocks.push(block);
        }

        let merger = GlmOcrVisionPatchMerger::load(cfg, vb.pp("merger"))?;

        let conv_cfg = Conv2dConfig {
            stride: cfg.spatial_merge_size,
            padding: 0,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let downsample = candle_nn::conv2d(
            cfg.hidden_size,
            cfg.out_hidden_size,
            cfg.spatial_merge_size,
            conv_cfg,
            vb.pp("downsample"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision downsample", e))?;

        let post_layernorm =
            rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("post_layernorm"))
                .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision post_layernorm", e))?;

        Ok(Self {
            cfg: cfg.clone(),
            patch_embed,
            rotary_pos_emb,
            blocks,
            merger,
            downsample,
            post_layernorm,
        })
    }

    fn rot_pos_emb(&self, grid_thw: (usize, usize, usize)) -> Result<Tensor, Error> {
        let (_t, h, w) = grid_thw;
        let merge = self.cfg.spatial_merge_size;
        let device = self.patch_embed.weight.device();

        // Use on_compute_device to handle Metal's lack of support for arange and broadcast_as
        let hpos = on_compute_device(device, |compute_device| {
            let hpos = Tensor::arange(0u32, h as u32, compute_device)?
                .reshape((h, 1))?
                .broadcast_as((h, w))?;
            hpos.reshape((h / merge, merge, w / merge, merge))?
                .permute((0, 2, 1, 3))?
                .flatten(0, 3)
        })
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision hpos computation failed",
                e,
            )
        })?;

        let wpos = on_compute_device(device, |compute_device| {
            let wpos = Tensor::arange(0u32, w as u32, compute_device)?
                .reshape((1, w))?
                .broadcast_as((h, w))?;
            wpos.reshape((h / merge, merge, w / merge, merge))?
                .permute((0, 2, 1, 3))?
                .flatten(0, 3)
        })
        .map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision wpos computation failed",
                e,
            )
        })?;

        let pos_ids = Tensor::stack(&[&hpos, &wpos], D::Minus1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision pos_ids stack",
                e,
            )
        })?;

        let max_grid = h.max(w);
        let rotary_full = self.rotary_pos_emb.forward(max_grid, device)?;
        let pos_ids_flat = pos_ids.flatten(0, 1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision pos_ids flatten",
                e,
            )
        })?;
        let rotary = rotary_full
            .index_select(&pos_ids_flat, 0)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision rotary index_select",
                    e,
                )
            })?
            .reshape((
                pos_ids.dim(0).map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        "GLM-OCR: vision pos_ids dim0",
                        e,
                    )
                })?,
                pos_ids.dim(1).map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        "GLM-OCR: vision pos_ids dim1",
                        e,
                    )
                })?,
                rotary_full.dim(1).map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        "GLM-OCR: vision rotary dim1",
                        e,
                    )
                })?,
            ))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision rotary reshape",
                    e,
                )
            })?
            .flatten(1, 2)
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision rotary flatten",
                    e,
                )
            })?;

        Ok(rotary)
    }

    pub fn forward(
        &self,
        pixel_values: &Tensor,
        grid_thw: (usize, usize, usize),
    ) -> Result<Tensor, Error> {
        self.encode_chunk(pixel_values, &[grid_thw], &[])
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn forward_packed(
        &self,
        pixel_values: &Tensor,
        grids: &[(usize, usize, usize)],
    ) -> Result<Vec<Tensor>, Error> {
        let mut outputs = Vec::with_capacity(grids.len());
        let unit = self.cfg.spatial_merge_size.pow(2);
        // Larger combined GEMMs changed a greedy token on the dense F16 page fixture.
        const PATCH_BUDGET: usize = 1024;
        for chunk in vision_chunks(grids, pixel_values.device(), PATCH_BUDGET)? {
            let pixels = pixel_values.narrow(0, chunk.start, chunk.len)?;
            let merged = self.encode_chunk(&pixels, chunk.grids, &chunk.segments)?;
            for (start, len) in chunk.segments {
                outputs.push(merged.narrow(0, start / unit, len / unit)?);
            }
        }
        Ok(outputs)
    }

    fn encode_chunk(
        &self,
        pixel_values: &Tensor,
        grids: &[(usize, usize, usize)],
        segments: &[(usize, usize)],
    ) -> Result<Tensor, Error> {
        let mut hidden_states = self.patch_embed.forward(pixel_values)?;

        let tables = grids
            .iter()
            .map(|&g| self.rot_pos_emb(g))
            .collect::<Result<Vec<_>, _>>()?;
        let rotary_pos_emb = Tensor::cat(&tables, 0)?;
        let emb = Tensor::cat(&[&rotary_pos_emb, &rotary_pos_emb], D::Minus1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision rotary cat",
                e,
            )
        })?;
        let cos = emb.cos().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision cos",
                e,
            )
        })?;
        let sin = emb.sin().map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision sin",
                e,
            )
        })?;

        for block in &self.blocks {
            hidden_states = block.forward(&hidden_states, &cos, &sin, segments)?;
        }

        hidden_states = self
            .post_layernorm
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision post_layernorm", e))?;

        let merge = self.cfg.spatial_merge_size;
        let seq_len = hidden_states.dim(0).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "GLM-OCR: vision seq_len",
                e,
            )
        })?;
        let hidden = hidden_states
            .reshape((
                seq_len / (merge * merge),
                merge,
                merge,
                self.cfg.hidden_size,
            ))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision merge reshape",
                    e,
                )
            })?
            .permute((0, 3, 1, 2))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision merge permute",
                    e,
                )
            })?;

        let hidden = self
            .downsample
            .forward(&hidden)
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "vision downsample forward", e))?;
        let hidden = hidden
            .reshape((
                hidden.dim(0).map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        "GLM-OCR: vision downsample dim0",
                        e,
                    )
                })?,
                self.cfg.out_hidden_size,
            ))
            .map_err(|e| {
                candle_to_ocr_processing(
                    crate::error::ProcessingStage::TensorOperation,
                    "GLM-OCR: vision downsample reshape",
                    e,
                )
            })?;

        self.merger.forward(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_vision_rotary(device: &Device, dtype: DType) -> Result<(), Error> {
        let (dim, len) = (12, 301);
        let table = GlmOcrVisionRotaryEmbedding::new(dim, device, dtype)?.forward(len, device)?;
        assert!(table.device().same_device(device));
        assert_eq!(table.dtype(), dtype);
        assert_eq!(table.dims(), [len, dim / 2]);
        let actual = table.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (pos, row) in actual.iter().enumerate() {
            for (pair, &angle) in row.iter().enumerate() {
                let inv = 10_000f64.powf(-((2 * pair) as f64) / dim as f64) as f32;
                let expected = pos as f32 * inv;
                let expected = match dtype {
                    DType::BF16 => half::bf16::from_f32(expected).to_f32(),
                    DType::F16 => half::f16::from_f32(expected).to_f32(),
                    _ => expected,
                };
                assert_eq!(angle, expected, "position {pos}, frequency {pair}");
            }
        }
        Ok(())
    }

    #[test]
    fn vision_rotary_rounds_after_the_outer_product() -> Result<(), Error> {
        check_vision_rotary(&Device::Cpu, DType::F32)?;
        check_vision_rotary(&Device::Cpu, DType::F16)?;
        check_vision_rotary(&Device::Cpu, DType::BF16)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_bf16_vision_rotary_matches_cpu_frequencies() -> Result<(), Error> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        check_vision_rotary(&device, DType::BF16)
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
    let config = GlmOcrVisionConfig {
        model_type: "glm_ocr".into(),
        hidden_size: 64,
        depth: 2,
        num_heads: 1,
        attention_bias: true,
        attention_dropout: 0.,
        in_channels: 3,
        intermediate_size: 96,
        hidden_act: candle_nn::Activation::Silu,
        image_size: 8,
        patch_size: 2,
        out_hidden_size: 64,
        rms_norm_eps: 1e-5,
        spatial_merge_size: 2,
        temporal_patch_size: 1,
    };
    for dtype in [DType::F16, DType::BF16] {
        let model = GlmOcrVisionModel::load(&config, weights(dtype, &device))?;
        check_crops(&device, dtype, &[12], 2, |x, grids| {
            Ok(vec![if grids.len() == 1 {
                model.forward(x, grids[0])?
            } else {
                Tensor::cat(&model.forward_packed(x, grids)?, 0)?
            }])
        })?;
    }
    Ok(())
}
