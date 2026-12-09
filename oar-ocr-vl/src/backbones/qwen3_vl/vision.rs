//! Qwen3-VL vision tower.
//!
//! Ported from `modeling_qwen3_vl.py` (transformers 4.57). Differences from
//! the in-repo Qwen2-VL/2.5-VL towers: full attention in every block (no
//! windowing), LayerNorm block norms, a learnable `pos_embed` bilinearly
//! interpolated to the patch grid, and **DeepStack** — the block outputs at
//! `deepstack_visual_indexes` each pass through an extra post-shuffle merger
//! and are returned alongside the merged embeddings for the text model to
//! inject into its first decoder layers.

use crate::backbones::patch_merger::{MergerKeys, SpatialPatchMerger};
use crate::backbones::vision_batch::{QWEN3_PATCH_BUDGET, segmented_attention, vision_chunks};
use crate::error::Error;
use crate::runtime::errors::{candle_to_ocr_inference, candle_to_ocr_processing};
use crate::runtime::layers::{add_channel_bias, linear_forward};
use crate::runtime::tensor::{
    VisionRotaryEmbedding, gelu_tanh, merge_grouped_positions, vision_qkv_rotary,
    vision_rotary_cos_sin,
};
use candle_core::Tensor;
use candle_nn::{
    Activation, LayerNorm, LayerNormConfig, Linear, Module, VarBuilder, layer_norm, linear,
};

const MODEL_NAME: &str = "Qwen3-VL";

fn default_in_channels() -> usize {
    3
}

/// Vision-tower configuration shared by Qwen3-VL checkpoints.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen3VlVisionConfig {
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub hidden_act: Activation,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

impl Qwen3VlVisionConfig {
    pub fn head_dim(&self) -> Result<usize, Error> {
        if self.num_heads == 0 || !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} vision hidden_size {} must be divisible by num_heads {}",
                    self.hidden_size, self.num_heads
                ),
            });
        }
        Ok(self.hidden_size / self.num_heads)
    }

    /// Side length of the square learned-position grid
    /// (`sqrt(num_position_embeddings)`).
    pub fn position_grid_size(&self) -> Result<usize, Error> {
        let side = (self.num_position_embeddings as f64).sqrt() as usize;
        if side == 0 || side * side != self.num_position_embeddings {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} num_position_embeddings must be a non-zero square, got {}",
                    self.num_position_embeddings
                ),
            });
        }
        Ok(side)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.model_type != "qwen3_vl" {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} expected vision model_type 'qwen3_vl', got '{}'",
                    self.model_type
                ),
            });
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.in_channels == 0
            || self.patch_size == 0
            || self.spatial_merge_size == 0
            || self.temporal_patch_size == 0
            || self.out_hidden_size == 0
            || self.num_position_embeddings == 0
        {
            return Err(Error::Config {
                message: format!("{MODEL_NAME} vision dimensions must be non-zero"),
            });
        }
        let head_dim = self.head_dim()?;
        if !head_dim.is_multiple_of(4) {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME} vision head_dim must be divisible by 4 for 2D RoPE, got {head_dim}"
                ),
            });
        }
        self.position_grid_size()?;
        for &index in &self.deepstack_visual_indexes {
            if index >= self.depth {
                return Err(Error::Config {
                    message: format!(
                        "{MODEL_NAME} deepstack_visual_indexes entry {index} exceeds tower depth {}",
                        self.depth
                    ),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PatchEmbed {
    weight: Tensor,
    bias: Tensor,
}

impl PatchEmbed {
    fn load(cfg: &Qwen3VlVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let vb = vb.pp("patch_embed").pp("proj");
        let patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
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
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load patch_embed weight", e))?
            .reshape((cfg.hidden_size, patch_dim))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "reshape patch_embed weight", e))?;
        let bias = vb
            .get(cfg.hidden_size, "bias")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load patch_embed bias", e))?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, patches: &Tensor) -> Result<Tensor, Error> {
        let patches = patches
            .to_dtype(self.weight.dtype())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "cast patch input", e))?;
        let weight_t = self
            .weight
            .transpose(0, 1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "transpose patch weight", e))?;
        patches
            .matmul(&weight_t)
            .and_then(|output| add_channel_bias(&output, &self.bias))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "patch embedding", e))
    }
}

/// Largest query chunk whose F32 score matrix stays within the scratch
/// budget. Sequences short enough for the shared default keep it, so
/// behavior is unchanged until a page grows past ~6.9K patches.
fn vision_chunk_size(num_heads: usize, seq_len: usize) -> usize {
    let shared = crate::runtime::attention::attention_query_chunk(
        num_heads,
        seq_len,
        crate::runtime::attention::ATTENTION_CHUNK_SCRATCH_BUDGET,
    );
    shared.min(crate::runtime::attention::VISION_CHUNKED_ATTN_CHUNK_SIZE)
}

#[derive(Debug, Clone)]
struct VisionAttention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl VisionAttention {
    fn load(cfg: &Qwen3VlVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let head_dim = cfg.head_dim()?;
        let qkv = linear(
            cfg.hidden_size,
            cfg.hidden_size * 3,
            vb.pp("attn").pp("qkv"),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load vision qkv", e))?;
        let proj = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("attn").pp("proj"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load vision proj", e))?;
        Ok(Self {
            qkv,
            proj,
            num_heads: cfg.num_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    /// Bidirectional attention within each image's patch range.
    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        segments: &[(usize, usize)],
    ) -> Result<Tensor, Error> {
        use crate::runtime::attention::{
            VISION_CHUNKED_ATTN_SEQ_THRESHOLD, flash_attention, scaled_dot_product_attention,
            vision_attention,
        };
        let sequence_length = hidden_states
            .dim(0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision sequence length", e))?;
        let qkv = linear_forward(&self.qkv, hidden_states)
            .and_then(|qkv| qkv.reshape((sequence_length, 3, self.num_heads, self.head_dim)))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision qkv projection", e))?;
        let (q, k, v) = vision_qkv_rotary(&qkv, cos, sin, MODEL_NAME)?;

        let attention = if segments.len() > 1 {
            segmented_attention(&q, &k, &v, segments)?
        } else if q.device().is_metal()
            && sequence_length > VISION_CHUNKED_ATTN_SEQ_THRESHOLD
            && let Some(output) =
                crate::runtime::attention::try_fused_sdpa(&q, &k, &v, None, self.scale, false)?
        {
            output
        } else {
            match flash_attention(&q, &k, &v, self.scale, false)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision flash attention", e))?
            {
                Some(output) => output,
                None if sequence_length > VISION_CHUNKED_ATTN_SEQ_THRESHOLD => {
                    let chunk_size = vision_chunk_size(self.num_heads, sequence_length);
                    vision_attention(&q, &k, &v, self.scale, chunk_size).map_err(|e| {
                        candle_to_ocr_inference(MODEL_NAME, "chunked vision attention", e)
                    })?
                }
                None => scaled_dot_product_attention(&q, &k, &v, None, self.scale, false)
                    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision attention", e))?,
            }
        };
        let attention = crate::runtime::tensor::merge_heads(
            &attention,
            (sequence_length, self.num_heads * self.head_dim),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision merge heads", e))?;
        linear_forward(&self.proj, &attention)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision output projection", e))
    }
}

#[derive(Debug, Clone)]
struct VisionMlp {
    linear_fc1: Linear,
    linear_fc2: Linear,
    activation: Activation,
    intermediate_size: usize,
}

impl VisionMlp {
    fn load(cfg: &Qwen3VlVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let linear_fc1 = linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            vb.pp("mlp").pp("linear_fc1"),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load vision MLP fc1", e))?;
        let linear_fc2 = linear(
            cfg.intermediate_size,
            cfg.hidden_size,
            vb.pp("mlp").pp("linear_fc2"),
        )
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load vision MLP fc2", e))?;
        Ok(Self {
            linear_fc1,
            linear_fc2,
            activation: cfg.hidden_act,
            intermediate_size: cfg.intermediate_size,
        })
    }

    /// The tanh GELU runs with F32 intermediates, as in PyTorch.
    fn activate(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        match self.activation {
            Activation::GeluPytorchTanh => gelu_tanh(xs),
            activation => activation.forward(xs),
        }
    }

    fn project_activated(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if matches!(self.activation, Activation::GeluPytorchTanh)
            && let Some(result) = crate::runtime::metal::ops::try_linear_gelu(
                &self.linear_fc1,
                x,
                crate::runtime::metal::ops::GeluMetal::Tanh,
            )
        {
            return result;
        }
        self.activate(&linear_forward(&self.linear_fc1, x)?)
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor, Error> {
        // The tower layout is (seq, hidden). The intermediate is
        // (seq, intermediate): at 65536 patches in F32 that is 1 GiB, so
        // rows are processed in chunks — every row is independent, making
        // the chunked output bit-identical. CUDA keeps the single-pass
        // path: bf16 intermediates are only ~512 MiB there, and chunking
        // would change GEMM shapes and potentially bf16 accumulation.
        const BUDGET: usize = 256 * 1024 * 1024;
        self.forward_with_budget(hidden_states, BUDGET)
    }

    /// `budget` bounds the intermediate bytes per pass (tests pass a
    /// small value so the chunk path is reachable with tiny tensors).
    fn forward_with_budget(&self, hidden_states: &Tensor, budget: usize) -> Result<Tensor, Error> {
        let rows = hidden_states.dim(0)?;
        let element_size = hidden_states.dtype().size_in_bytes();
        let on_cuda = hidden_states.device().is_cuda();
        let intermediate_bytes = rows
            .saturating_mul(self.intermediate_size)
            .saturating_mul(element_size);
        if on_cuda || intermediate_bytes <= budget {
            let hidden_states = self
                .project_activated(hidden_states)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision MLP fc1", e))?;
            return linear_forward(&self.linear_fc2, &hidden_states)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision MLP fc2", e));
        }
        const CHUNK: usize = 8192;
        let mut chunks = Vec::with_capacity(rows.div_ceil(CHUNK));
        let mut start = 0usize;
        while start < rows {
            let len = (rows - start).min(CHUNK);
            let chunk = hidden_states.narrow(0, start, len)?;
            let activated = self
                .project_activated(&chunk)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision MLP fc1", e))?;
            chunks.push(
                linear_forward(&self.linear_fc2, &activated)
                    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision MLP fc2", e))?,
            );
            start += len;
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision MLP chunks", e))
    }
}

#[derive(Debug, Clone)]
struct VisionBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attention: VisionAttention,
    mlp: VisionMlp,
}

impl VisionBlock {
    fn load(cfg: &Qwen3VlVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        let norm_cfg = LayerNormConfig {
            eps: 1e-6,
            ..Default::default()
        };
        let norm1 = layer_norm(cfg.hidden_size, norm_cfg, vb.pp("norm1"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load vision norm1", e))?;
        let norm2 = layer_norm(cfg.hidden_size, norm_cfg, vb.pp("norm2"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load vision norm2", e))?;
        let attention = VisionAttention::load(cfg, vb.clone())?;
        let mlp = VisionMlp::load(cfg, vb)?;
        Ok(Self {
            norm1,
            norm2,
            attention,
            mlp,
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
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision norm1", e))?;
        let attention = self.attention.forward(&normed, cos, sin, segments)?;
        let hidden_states = (hidden_states + attention).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{MODEL_NAME}: vision attention residual"),
                e,
            )
        })?;
        let normed = self
            .norm2
            .forward(&hidden_states)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision norm2", e))?;
        let mlp = self.mlp.forward(&normed)?;
        (hidden_states + mlp).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{MODEL_NAME}: vision MLP residual"),
                e,
            )
        })
    }
}

pub struct Qwen3VlVisionModel {
    patch_embed: PatchEmbed,
    position_embedding: Tensor,
    position_grid_size: usize,
    blocks: Vec<VisionBlock>,
    merger: SpatialPatchMerger,
    deepstack_mergers: Vec<SpatialPatchMerger>,
    deepstack_visual_indexes: Vec<usize>,
    rotary_embedding: VisionRotaryEmbedding,
    spatial_merge_size: usize,
}

impl Qwen3VlVisionModel {
    pub fn load(cfg: &Qwen3VlVisionConfig, vb: VarBuilder) -> Result<Self, Error> {
        cfg.validate()?;
        let patch_embed = PatchEmbed::load(cfg, vb.clone())?;
        let position_embedding = vb
            .get(
                (cfg.num_position_embeddings, cfg.hidden_size),
                "pos_embed.weight",
            )
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load position embedding", e))?;
        let position_grid_size = cfg.position_grid_size()?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for index in 0..cfg.depth {
            blocks.push(VisionBlock::load(cfg, vb.pp("blocks").pp(index))?);
        }
        let load_merger = |vb: VarBuilder, postshuffle_norm: bool| {
            SpatialPatchMerger::load(
                vb,
                MergerKeys::QWEN3_VL,
                cfg.hidden_size,
                cfg.spatial_merge_size,
                cfg.out_hidden_size,
                postshuffle_norm,
                MODEL_NAME,
            )
        };
        let merger = load_merger(vb.pp("merger"), false)?;
        let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
        for index in 0..cfg.deepstack_visual_indexes.len() {
            deepstack_mergers.push(load_merger(vb.pp("deepstack_merger_list").pp(index), true)?);
        }
        let rotary_embedding =
            VisionRotaryEmbedding::new(cfg.head_dim()? / 2, 10_000.0, MODEL_NAME, vb.device())?;
        Ok(Self {
            patch_embed,
            position_embedding,
            position_grid_size,
            blocks,
            merger,
            deepstack_mergers,
            deepstack_visual_indexes: cfg.deepstack_visual_indexes.clone(),
            rotary_embedding,
            spatial_merge_size: cfg.spatial_merge_size,
        })
    }

    /// Run the tower over one batch of images.
    ///
    /// Returns `(merged_embeddings, deepstack_features)`: one row per merged
    /// token in raster order, plus one tensor per configured deepstack index
    /// (empty when `deepstack_visual_indexes` is empty).
    pub fn forward(
        &self,
        pixel_values: &Tensor,
        grid_thw: &[(usize, usize, usize)],
    ) -> Result<(Tensor, Vec<Tensor>), Error> {
        let device = pixel_values.device();
        let max_grid = grid_thw
            .iter()
            .map(|(_, h, w)| (*h).max(*w))
            .max()
            .unwrap_or(0);
        let frequency_table = self.rotary_embedding.forward(max_grid, device)?;

        let mut outputs: Vec<Tensor> = Vec::with_capacity(grid_thw.len());
        let mut deepstack_outputs: Vec<Vec<Tensor>> = (0..self.deepstack_mergers.len())
            .map(|_| Vec::new())
            .collect();
        for chunk in vision_chunks(grid_thw, pixel_values.device(), QWEN3_PATCH_BUDGET)? {
            let patches = pixel_values
                .narrow(0, chunk.start, chunk.len)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "narrow patches", e))?;

            let mut hidden_states = self.patch_embed.forward(&patches)?;
            let positions = chunk
                .grids
                .iter()
                .map(|&grid| {
                    interpolate_position_embedding(
                        &self.position_embedding,
                        self.position_grid_size,
                        grid,
                        self.spatial_merge_size,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let pos_embeds = Tensor::cat(&positions, 0)?;
            hidden_states = hidden_states
                .broadcast_add(&pos_embeds)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "add position embedding", e))?;
            let (height_ids, width_ids) = chunk.positions(self.spatial_merge_size, MODEL_NAME)?;
            let (cos, sin) = vision_rotary_cos_sin(
                &frequency_table,
                &height_ids,
                &width_ids,
                MODEL_NAME,
                device,
            )?;

            for (layer_index, block) in self.blocks.iter().enumerate() {
                hidden_states = block.forward(&hidden_states, &cos, &sin, &chunk.segments)?;
                if let Some(tap) = self
                    .deepstack_visual_indexes
                    .iter()
                    .position(|&index| index == layer_index)
                {
                    let feature = self.deepstack_mergers[tap].forward(&hidden_states)?;
                    deepstack_outputs[tap].push(feature);
                }
            }
            outputs.push(self.merger.forward(&hidden_states)?);
        }

        let refs: Vec<&Tensor> = outputs.iter().collect();
        let merged = Tensor::cat(&refs, 0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "cat merged outputs", e))?;
        let deepstack = deepstack_outputs
            .into_iter()
            .map(|features| {
                let refs: Vec<&Tensor> = features.iter().collect();
                Tensor::cat(&refs, 0)
                    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "cat deepstack features", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((merged, deepstack))
    }
}

/// Bilinearly interpolate the learned `(side², hidden)` position grid to the
/// patch grid, mirroring `fast_pos_embed_interpolate`: per-axis indices are
/// `linspace(0, side - 1, grid)` floored, with the fractional part as weight.
fn interpolate_position_embedding(
    position_embedding: &Tensor,
    base_grid_size: usize,
    grid_thw: (usize, usize, usize),
    merge_size: usize,
) -> Result<Tensor, Error> {
    let (_, grid_h, grid_w) = grid_thw;
    if base_grid_size == 0 {
        return Err(Error::InvalidInput {
            message: format!(
                "{MODEL_NAME} invalid learned-position grid: base={base_grid_size}, grid={grid_thw:?}"
            ),
        });
    }
    let (num_positions, hidden_size) = position_embedding
        .dims2()
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "position embedding shape", e))?;
    if num_positions != base_grid_size * base_grid_size {
        return Err(Error::Config {
            message: format!(
                "{MODEL_NAME} position embedding rows ({num_positions}) do not match base grid {base_grid_size}x{base_grid_size}"
            ),
        });
    }

    let (height_ids, width_ids) = merge_grouped_positions(grid_thw, merge_size, MODEL_NAME)?;
    let num_patches = height_ids.len();
    let mut index00 = Vec::with_capacity(num_patches);
    let mut index01 = Vec::with_capacity(num_patches);
    let mut index10 = Vec::with_capacity(num_patches);
    let mut index11 = Vec::with_capacity(num_patches);
    let mut weight00 = Vec::with_capacity(num_patches);
    let mut weight01 = Vec::with_capacity(num_patches);
    let mut weight10 = Vec::with_capacity(num_patches);
    let mut weight11 = Vec::with_capacity(num_patches);

    // torch.linspace(0, side - 1, steps) computes `start + i * step` in the
    // output dtype; with start = 0 this is `i * step`.
    let h_step = if grid_h == 1 {
        0.0f32
    } else {
        (base_grid_size - 1) as f32 / (grid_h - 1) as f32
    };
    let w_step = if grid_w == 1 {
        0.0f32
    } else {
        (base_grid_size - 1) as f32 / (grid_w - 1) as f32
    };
    let last = base_grid_size - 1;
    for (height, width) in height_ids.into_iter().zip(width_ids) {
        let source_h = height as f32 * h_step;
        let source_w = width as f32 * w_step;
        let h0 = (source_h as usize).min(last);
        let w0 = (source_w as usize).min(last);
        let h1 = (h0 + 1).min(last);
        let w1 = (w0 + 1).min(last);
        let dh = source_h - h0 as f32;
        let dw = source_w - w0 as f32;

        index00.push((h0 * base_grid_size + w0) as u32);
        index01.push((h0 * base_grid_size + w1) as u32);
        index10.push((h1 * base_grid_size + w0) as u32);
        index11.push((h1 * base_grid_size + w1) as u32);
        weight00.push((1.0 - dh) * (1.0 - dw));
        weight01.push((1.0 - dh) * dw);
        weight10.push(dh * (1.0 - dw));
        weight11.push(dh * dw);
    }

    // Every output row depends only on its own four corners, so the
    // interpolation is computed in patch chunks: a full 4096x4096 page
    // (65536 patches x 1024 hidden) would otherwise materialize four
    // 256 MiB corner tensors plus the summation chain (~1.5 GiB peak).
    // Rows are independent, so chunked output is bit-identical to the
    // one-shot form.
    const INTERP_CHUNK: usize = 8192;
    let device = position_embedding.device();
    let weighted_rows = |indices: &[u32], weights: &[f32]| -> Result<Tensor, Error> {
        let rows = indices.len();
        let indices = Tensor::from_vec(indices.to_vec(), rows, device).map_err(|e| {
            candle_to_ocr_inference(MODEL_NAME, "position interpolation indices", e)
        })?;
        let weights = Tensor::from_vec(weights.to_vec(), (rows, 1), device)
            .and_then(|weights| weights.to_dtype(position_embedding.dtype()))
            .and_then(|weights| weights.broadcast_as((rows, hidden_size)))
            .map_err(|e| {
                candle_to_ocr_inference(MODEL_NAME, "position interpolation weights", e)
            })?;
        position_embedding
            .index_select(&indices, 0)
            .and_then(|selected| selected.broadcast_mul(&weights))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "interpolate position embedding", e))
    };

    let mut chunks = Vec::with_capacity(num_patches.div_ceil(INTERP_CHUNK));
    let mut start = 0usize;
    while start < num_patches {
        let len = (num_patches - start).min(INTERP_CHUNK);
        let sum00 = weighted_rows(&index00[start..start + len], &weight00[start..start + len])?;
        let sum01 = weighted_rows(&index01[start..start + len], &weight01[start..start + len])?;
        let sum10 = weighted_rows(&index10[start..start + len], &weight10[start..start + len])?;
        let sum11 = weighted_rows(&index11[start..start + len], &weight11[start..start + len])?;
        chunks.push(
            (&sum00 + &sum01)
                .and_then(|output| &output + &sum10)
                .and_then(|output| &output + &sum11)
                .map_err(|e| {
                    candle_to_ocr_inference(MODEL_NAME, "sum interpolated position embedding", e)
                })?,
        );
        start += len;
    }
    if chunks.len() == 1 {
        return Ok(chunks.remove(0));
    }
    let refs: Vec<&Tensor> = chunks.iter().collect();
    Tensor::cat(&refs, 0).map_err(|e| {
        candle_to_ocr_inference(MODEL_NAME, "concatenate interpolated position embedding", e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use std::collections::HashMap;

    pub(super) fn tiny_config() -> Qwen3VlVisionConfig {
        Qwen3VlVisionConfig {
            model_type: "qwen3_vl".into(),
            depth: 2,
            hidden_size: 4,
            intermediate_size: 8,
            num_heads: 1,
            in_channels: 3,
            patch_size: 1,
            spatial_merge_size: 1,
            temporal_patch_size: 1,
            out_hidden_size: 4,
            num_position_embeddings: 4,
            hidden_act: Activation::GeluPytorchTanh,
            deepstack_visual_indexes: vec![0],
        }
    }

    fn test_tensors(cfg: &Qwen3VlVisionConfig, device: &Device) -> HashMap<String, Tensor> {
        let mut t = HashMap::new();
        let z2 = |r: usize, c: usize| Tensor::zeros((r, c), DType::F32, device).unwrap();
        let o1 = |n: usize| Tensor::ones(n, DType::F32, device).unwrap();
        let z1 = |n: usize| Tensor::zeros(n, DType::F32, device).unwrap();
        t.insert(
            "patch_embed.proj.weight".into(),
            Tensor::zeros((cfg.hidden_size, 3, 1, 1, 1), DType::F32, device).unwrap(),
        );
        t.insert("patch_embed.proj.bias".into(), z1(cfg.hidden_size));
        t.insert(
            "pos_embed.weight".into(),
            z2(cfg.num_position_embeddings, cfg.hidden_size),
        );
        for p in [
            "merger",
            "deepstack_merger_list.0",
            "deepstack_merger_list.1",
        ] {
            t.insert(format!("{p}.norm.weight"), o1(cfg.hidden_size));
            t.insert(format!("{p}.norm.bias"), z1(cfg.hidden_size));
            for fc in ["linear_fc1", "linear_fc2"] {
                t.insert(format!("{p}.{fc}.weight"), z2(4, 4));
                t.insert(format!("{p}.{fc}.bias"), z1(4));
            }
        }
        for layer in 0..cfg.depth {
            let p = format!("blocks.{layer}");
            for n in ["norm1", "norm2"] {
                t.insert(format!("{p}.{n}.weight"), o1(4));
                t.insert(format!("{p}.{n}.bias"), z1(4));
            }
            for (k, r, c) in [
                ("attn.qkv", 12, 4),
                ("attn.proj", 4, 4),
                ("mlp.linear_fc1", 8, 4),
                ("mlp.linear_fc2", 4, 8),
            ] {
                t.insert(format!("{p}.{k}.weight"), z2(r, c));
                t.insert(format!("{p}.{k}.bias"), z1(r));
            }
        }
        t
    }

    #[test]
    fn forward_deepstack_validation_and_chunk_size() -> Result<(), Error> {
        let mut cfg = tiny_config();
        let device = Device::Cpu;
        let vb = VarBuilder::from_tensors(test_tensors(&cfg, &device), DType::F32, &device);
        let model = Qwen3VlVisionModel::load(&cfg, vb)?;
        let (merged, deepstack) =
            model.forward(&Tensor::zeros((4, 3), DType::F32, &device)?, &[(1, 2, 2)])?;
        assert_eq!(
            (merged.dims(), deepstack.len(), deepstack[0].dims()),
            (&[4, 4][..], 1, &[4, 4][..])
        );

        cfg.deepstack_visual_indexes = vec![5];
        assert!(cfg.validate().is_err());

        assert_eq!(vision_chunk_size(16, 1025), 256);
        assert_eq!(vision_chunk_size(16, 6912), 256);
        assert_eq!(vision_chunk_size(16, 65536), 27);
        Ok(())
    }

    #[test]
    fn position_interpolation_matches_bilinear_merge_order_and_chunking() -> Result<(), Error> {
        let dev = &Device::Cpu;
        let out = interpolate_position_embedding(
            &Tensor::from_vec(vec![0.0f32, 1., 2., 3.], (4, 1), dev)?,
            2,
            (1, 3, 3),
            1,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        for (a, e) in out
            .iter()
            .zip([0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0])
        {
            assert!((a - e).abs() < 1e-6);
        }
        let merge = interpolate_position_embedding(
            &Tensor::from_vec((0..16).map(|v| v as f32).collect(), (16, 1), dev)?,
            4,
            (1, 4, 4),
            2,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_eq!(
            merge,
            [
                0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13., 10., 11., 14., 15.
            ]
        );

        let rows: Vec<f32> = (0..64)
            .flat_map(|r| (0..64).map(move |c| ((r * 31 + c * 7) % 13) as f32 - 6.0))
            .collect();
        let pos = Tensor::from_vec(rows.clone(), (64, 64), dev)?;
        let full = interpolate_position_embedding(&pos, 8, (1, 40, 60), 2)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let chunked = interpolate_position_embedding(&pos, 8, (1, 128, 192), 2)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(&full[..64], &rows[..64]);
        assert_eq!(&chunked[..64], &rows[..64]);
        Ok(())
    }

    #[test]
    fn vision_mlp_chunks_match_single_pass() {
        let device = Device::Cpu;
        let mut cfg = tiny_config();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        let mut t = HashMap::new();
        t.insert(
            "mlp.linear_fc1.weight".into(),
            Tensor::randn(0f32, 1., (128, 64), &device).unwrap(),
        );
        t.insert(
            "mlp.linear_fc1.bias".into(),
            Tensor::zeros(128, DType::F32, &device).unwrap(),
        );
        t.insert(
            "mlp.linear_fc2.weight".into(),
            Tensor::randn(0f32, 1., (64, 128), &device).unwrap(),
        );
        t.insert(
            "mlp.linear_fc2.bias".into(),
            Tensor::zeros(64, DType::F32, &device).unwrap(),
        );
        let mlp = VisionMlp::load(&cfg, VarBuilder::from_tensors(t, DType::F32, &device)).unwrap();
        let xs = Tensor::randn(0f32, 1., (100, 64), &device).unwrap();
        let chunked = mlp.forward_with_budget(&xs, 8192).unwrap();
        let single = mlp.forward_with_budget(&xs, usize::MAX).unwrap();
        let max_diff = (chunked - single)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max_diff < 1e-4, "chunked vision MLP diverged: {max_diff}");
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
    let config = Qwen3VlVisionConfig {
        model_type: "qwen3_vl".into(),
        depth: 2,
        hidden_size: 64,
        intermediate_size: 96,
        num_heads: 1,
        in_channels: 3,
        patch_size: 2,
        spatial_merge_size: 2,
        temporal_patch_size: 1,
        out_hidden_size: 64,
        num_position_embeddings: 16,
        hidden_act: Activation::GeluPytorchTanh,
        deepstack_visual_indexes: vec![0],
    };
    for dtype in [DType::F16, DType::BF16] {
        let model = Qwen3VlVisionModel::load(&config, weights(dtype, &device))?;
        check_crops(&device, dtype, &[12], 2, |x, grids| {
            let (last, mut taps) = model.forward(x, grids)?;
            taps.push(last);
            Ok(taps)
        })?;
    }
    Ok(())
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[test]
fn long_metal_vision_attention_matches_chunked_eager() -> Result<(), Error> {
    use crate::runtime::metal::vision_fixture::weights;
    use candle_core::{DType, Device};
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let mut cfg = tests::tiny_config();
    cfg.hidden_size = 64;
    let model = VisionAttention::load(&cfg, weights(DType::F16, &device))?;
    let len = 1025;
    let rows = (weights(DType::F16, &device).get((len, 64), "fixture")? * 16.)?;
    let angles = weights(DType::F32, &device).get((len, 64), "angles")?;
    let (cos, sin) = (angles.cos()?, angles.sin()?);
    let actual = model.forward(&rows, &cos, &sin, &[(0, len)])?;
    // CPU RoPE and bounded F32 attention provide an independent eager reference.
    let qkv = linear_forward(&model.qkv, &rows)?
        .reshape((len, 3, 1, 64))?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?;
    let (q, k, v) = vision_qkv_rotary(
        &qkv,
        &cos.to_device(&Device::Cpu)?,
        &sin.to_device(&Device::Cpu)?,
        MODEL_NAME,
    )?;
    let context =
        crate::runtime::attention::chunked_vision_attention(&q, &k, &v, model.scale, 128)?;
    let merged = crate::runtime::tensor::merge_heads(&context, (len, 64))?
        .to_device(&device)?
        .to_dtype(DType::F16)?;
    let reference = linear_forward(&model.proj, &merged)?;
    let err = (actual.to_dtype(DType::F32)? - reference.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(err < 2e-3, "maximum attention error {err}");
    Ok(())
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[test]
fn metal_tanh_mlp_matches_separate_projection_and_activation() -> Result<(), Error> {
    use crate::runtime::metal::{float_bits, vision_fixture::weights};
    use candle_core::{DType, Device};
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let mut cfg = tests::tiny_config();
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    for dtype in [DType::F16, DType::BF16] {
        let vb = weights(dtype, &device);
        let mlp = VisionMlp::load(&cfg, vb.clone())?;
        let rows = (vb.get((113, 64), "fixture")? * 16.)?;
        let activated = mlp.activate(&linear_forward(&mlp.linear_fc1, &rows)?)?;
        let reference = linear_forward(&mlp.linear_fc2, &activated)?;
        for budget in [1024, usize::MAX] {
            assert_eq!(
                float_bits(&mlp.forward_with_budget(&rows, budget)?)?,
                float_bits(&reference)?
            );
        }
    }
    Ok(())
}
