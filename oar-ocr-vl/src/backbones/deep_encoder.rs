//! DeepEncoder dual vision tower shared by DeepSeek-OCR-style checkpoints.
//!
//! Ported from `deepencoder.py`: SAM ViT-B and CLIP-L share one spatial grid —
//! SAM processes the image (patch 16, windowed attention with decomposed
//! relative position embeddings, neck plus two stride-2 convolutions down to
//! `grid/4 × grid/4` at 1024 channels) and its output *is* CLIP's patch
//! embedding: CLIP adds its class token and (interpolated) position embedding
//! on top, runs 24 quick-GELU blocks, and the class token is dropped.
//! `[CLIP features | SAM features]` then pass through a single linear
//! projector to the decoder width.

use crate::error::Error;
use crate::runtime::attention::scaled_dot_product_attention;
use crate::runtime::errors::{candle_to_ocr_inference, candle_to_ocr_processing};
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::runtime::metal::deep_encoder as metal_sam;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, LayerNorm, LayerNormConfig, Linear, Module, VarBuilder, layer_norm,
    linear,
};
use std::sync::Mutex;

const MODEL_NAME: &str = "DeepEncoder";

// Two grids cover the global view and local tiles without retaining an
// unbounded set of tables for callers using different image dimensions.
struct PositionTableCache<T> {
    entries: Mutex<Vec<PositionTableEntry<T>>>,
}

struct PositionTableEntry<T> {
    grid: (usize, usize),
    dtype: DType,
    device: Device,
    value: T,
}

impl<T> Default for PositionTableCache<T> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }
}

impl<T: Clone> PositionTableCache<T> {
    fn get_or_create(
        &self,
        grid: (usize, usize),
        dtype: DType,
        device: &Device,
        create: impl FnOnce() -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut entries = self.entries.lock().map_err(|_| Error::Config {
            message: "DeepEncoder position table cache lock poisoned".into(),
        })?;
        if let Some(entry) = entries.iter().find(|entry| {
            entry.grid == grid && entry.dtype == dtype && entry.device.same_device(device)
        }) {
            return Ok(entry.value.clone());
        }
        let value = create()?;
        if entries.len() == 2 {
            entries.remove(0);
        }
        entries.push(PositionTableEntry {
            grid,
            dtype,
            device: device.clone(),
            value: value.clone(),
        });
        Ok(value)
    }
}

// Candle's general strided broadcast is expensive for a channel bias over a
// large spatial grid. Keep the same GEMM and its model-dtype rounding point.
fn add_channel_bias(x: &Tensor, bias: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if metal_sam::supported(x)
        && u32::try_from(x.elem_count()).is_ok()
        && bias.is_contiguous()
        && bias.dtype() == x.dtype()
        && bias.dims() == [x.dim(candle_core::D::Minus1)?]
        && u32::try_from(bias.elem_count()).is_ok()
    {
        return x.apply_op2_no_bwd(bias, &metal_sam::ChannelBias);
    }
    x.broadcast_add(bias)
}

fn vision_linear(layer: &Linear, x: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if metal_sam::supported(x)
        && let Some(bias) = layer.bias()
    {
        let product = Linear::new(layer.weight().clone(), None).forward(x)?;
        return add_channel_bias(&product, bias);
    }
    layer.forward(x)
}

fn quick_gelu(xs: &Tensor) -> Result<Tensor, Error> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if xs.device().is_metal()
        && matches!(xs.dtype(), DType::F16 | DType::BF16)
        && xs.is_contiguous()
        && u32::try_from(xs.elem_count()).is_ok()
    {
        return Ok(xs.apply_op1_no_bwd(&crate::runtime::metal::ops::GeluMetal::Quick)?);
    }
    let scaled =
        (xs * 1.702f64).map_err(|e| candle_to_ocr_inference(MODEL_NAME, "quick_gelu scale", e))?;
    let sig = candle_nn::ops::sigmoid(&scaled)
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "quick_gelu sigmoid", e))?;
    (xs * sig).map_err(|e| candle_to_ocr_inference(MODEL_NAME, "quick_gelu multiply", e))
}

#[derive(Debug, Clone)]
pub struct SamConfig {
    pub depth: usize,
    pub width: usize,
    pub heads: usize,
    pub patch_size: usize,
    /// Blocks using global attention; the rest attend within windows.
    pub global_attn_indexes: Vec<usize>,
    /// Window side for the windowed blocks (`window_size` in the reference).
    pub window_size: usize,
    /// Side of the patch grid the rel-pos tables were pretrained for.
    pub pretrained_grid_side: usize,
    /// Output channels of the final stride-2 downsampling convolution.
    pub out_channels: usize,
}

impl SamConfig {
    fn mlp_hidden(&self) -> usize {
        (self.width as f64 * 4.0).round() as usize
    }
}

#[derive(Debug, Clone)]
pub struct ClipConfig {
    pub depth: usize,
    pub width: usize,
    pub heads: usize,
    pub ffn_hidden_size: usize,
    pub layer_norm_eps: f64,
    /// Side of the position-embedding grid at pretraining (224/14 = 16).
    pub pretrained_grid_side: usize,
}

/// Torch-compatible antialias bicubic resize of a `(1, C, H, W)` tensor to
/// `(out_h, out_w)`, following `F.interpolate(..., mode="bicubic",
/// antialias=True, align_corners=False)`: a normalized cubic-convolution
/// kernel (a = -0.5) whose support widens with the downscale factor. Runs in
/// f32 on the CPU (the inputs are tiny position-embedding grids).
pub(crate) fn bicubic_antialias_resize(
    input: &Tensor,
    out_h: usize,
    out_w: usize,
) -> Result<Tensor, Error> {
    let (dims, data) = input
        .to_dtype(DType::F32)
        .and_then(|input| {
            let dims = input.dims().to_vec();
            let data = input.flatten_all()?.to_vec1::<f32>()?;
            Ok((dims, data))
        })
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "read bicubic input", e))?;
    let [_, channels, in_h, in_w] = dims[..] else {
        return Err(Error::InvalidInput {
            message: format!("{MODEL_NAME} bicubic resize expects NCHW, got {dims:?}"),
        });
    };
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::InvalidInput {
            message: format!(
                "{MODEL_NAME} bicubic resize needs non-empty sizes, got {dims:?} -> {out_h}x{out_w}"
            ),
        });
    }
    let scale_h = in_h as f64 / out_h as f64;
    let scale_w = in_w as f64 / out_w as f64;

    // Horizontal pass: (C, in_h, in_w) -> (C, in_h, out_w).
    let mut tmp = vec![0f32; channels * in_h * out_w];
    for c in 0..channels {
        for y in 0..in_h {
            let row = &data[c * in_h * in_w + y * in_w..(c * in_h + y + 1) * in_w];
            for x in 0..out_w {
                let center = scale_w * (x as f64 + 0.5) - 0.5;
                let (value, total) = bicubic_sample_1d(row, center, scale_w);
                tmp[c * in_h * out_w + y * out_w + x] = (value / total) as f32;
            }
        }
    }
    // Vertical pass: (C, in_h, out_w) -> (C, out_h, out_w).
    let mut out = vec![0f32; channels * out_h * out_w];
    for c in 0..channels {
        for x in 0..out_w {
            let column: Vec<f32> = (0..in_h)
                .map(|src| tmp[c * in_h * out_w + src * out_w + x])
                .collect();
            for y in 0..out_h {
                let center = scale_h * (y as f64 + 0.5) - 0.5;
                let (value, total) = bicubic_sample_1d(&column, center, scale_h);
                out[c * out_h * out_w + y * out_w + x] = (value / total) as f32;
            }
        }
    }
    Tensor::from_vec(out, (1, channels, out_h, out_w), input.device())
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "build bicubic output", e))
}

/// One-dimensional normalized antialias cubic sampling: returns
/// `(weighted_sum, weight_sum)` over the source window, clamped at the
/// borders (replicate padding, like torch's `get_value_bounded`).
fn bicubic_sample_1d(samples: &[f32], center: f64, scale: f64) -> (f64, f64) {
    const RADIUS: f64 = 2.0;
    let support = if scale > 1.0 { RADIUS * scale } else { RADIUS };
    let low = ((center - support).floor() as isize).max(0) as usize;
    let high = ((center + support).ceil() as isize).min(samples.len() as isize - 1) as usize;
    let (mut acc, mut total) = (0f64, 0f64);
    for (offset, &sample) in samples[low..=high].iter().enumerate() {
        let distance = (low + offset) as f64 - center;
        let weight = cubic_convolution(distance / scale);
        acc += weight * sample as f64;
        total += weight;
    }
    (acc, total.max(f64::MIN_POSITIVE))
}

/// Cubic convolution kernel with `a = -0.5` (Keys), as used by torch.
fn cubic_convolution(x: f64) -> f64 {
    const A: f64 = -0.5;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((A * ax - 5.0 * A) * ax + 8.0 * A) * ax - 4.0 * A
    } else {
        0.0
    }
}

/// `F.interpolate(..., mode="linear")` along the row axis of a `(rows, dim)`
/// table (`align_corners=False`), used by `get_rel_pos` when the attention
/// grid differs from SAM pretraining.
fn linear_interp_rows(table: &Tensor, target_rows: usize) -> Result<Tensor, Error> {
    let (rows, dim) = table
        .dims2()
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "rel pos table shape", e))?;
    if rows == target_rows || rows == 1 {
        return Ok(table.clone());
    }
    let data = table
        .to_dtype(DType::F32)
        .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "rel pos table read", e))?;
    let scale = rows as f64 / target_rows as f64;
    let mut out = vec![0f32; target_rows * dim];
    for i in 0..target_rows {
        let src_index = (scale * (i as f64 + 0.5) - 0.5).clamp(0.0, (rows - 1) as f64);
        let i0 = src_index.floor() as usize;
        let i1 = (i0 + 1).min(rows - 1);
        let frac = src_index - i0 as f64;
        for d in 0..dim {
            let a = data[i0 * dim + d] as f64;
            let b = data[i1 * dim + d] as f64;
            out[i * dim + d] = (a + (b - a) * frac) as f32;
        }
    }
    Tensor::from_vec(out, (target_rows, dim), table.device())
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "rel pos table interp", e))
}

/// Build the per-query-row relative table `Rh[ri, rj] = full[ri - rj + kh - 1]`
/// (`get_rel_pos`'s index arithmetic), shape `(query_side, key_side, dim)`.
fn gather_rel_table(
    full: &Tensor,
    (query_side, key_side): (usize, usize),
) -> Result<Tensor, Error> {
    let device = full.device();
    let mut indices = Vec::with_capacity(query_side * key_side);
    for ri in 0..query_side {
        for rj in 0..key_side {
            indices.push((ri + key_side - rj - 1) as u32);
        }
    }
    full.index_select(
        &Tensor::from_vec(indices, query_side * key_side, device)?,
        0,
    )
    .and_then(|t| t.reshape((query_side, key_side, t.dim(1)?)))
    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "gather rel pos table", e))
}

// ---------------------------------------------------------------------------
// SAM ViT-B
// ---------------------------------------------------------------------------

struct SamAttention {
    qkv: Linear,
    proj: Linear,
    rel_pos_h: Tensor,
    rel_pos_w: Tensor,
    relative_tables: PositionTableCache<(Tensor, Tensor)>,
    heads: usize,
    head_dim: usize,
}

impl SamAttention {
    fn load(cfg: &SamConfig, global_attention: bool, vb: VarBuilder) -> Result<Self, Error> {
        let qkv = linear(cfg.width, cfg.width * 3, vb.pp("attn").pp("qkv"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM qkv", e))?;
        let proj = linear(cfg.width, cfg.width, vb.pp("attn").pp("proj"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM proj", e))?;
        // Global blocks pretrained on the full 64×64 grid, windowed blocks on
        // 14×14 windows — the rel-pos table rows differ accordingly.
        let rel_side = if global_attention {
            cfg.pretrained_grid_side
        } else {
            cfg.window_size
        };
        let rel_rows = 2 * rel_side - 1;
        let rel_pos_h = vb
            .get((rel_rows, cfg.width / cfg.heads), "attn.rel_pos_h")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM rel_pos_h", e))?;
        let rel_pos_w = vb
            .get((rel_rows, cfg.width / cfg.heads), "attn.rel_pos_w")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM rel_pos_w", e))?;
        Ok(Self {
            qkv,
            proj,
            rel_pos_h,
            rel_pos_w,
            relative_tables: PositionTableCache::default(),
            heads: cfg.heads,
            head_dim: cfg.width / cfg.heads,
        })
    }

    /// Batched global grids or windows, in raster order.
    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        self.attend(x, 64 * 1024 * 1024 / size_of::<f32>())
    }

    fn attend(&self, x: &Tensor, score_budget: usize) -> Result<Tensor, Error> {
        let (batch, h, w, width) = x.dims4()?;
        let seq = h * w;
        let nh = batch * self.heads;
        let d = self.head_dim;
        let qkv = vision_linear(&self.qkv, &x.reshape((batch * seq, width))?)?
            .reshape((batch, seq, 3, self.heads, d))?;
        let tables = || {
            self.relative_tables
                .get_or_create((h, w), DType::F32, x.device(), || {
                    self.prepare_relative_tables((h, w))
                })
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if d == 64 && (1..=4096).contains(&seq) && nh > 0 && metal_sam::supported(&qkv) {
            let (rh, rw) = tables()?;
            let output = metal_sam::sam_attention(&qkv, &rh, &rw, h, w)?;
            return Ok(vision_linear(&self.proj, &output)?);
        }
        let project = |part| {
            qkv.narrow(2, part, 1)?
                .squeeze(2)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((nh, seq, d))
        };
        let q = project(0)?;
        let kt = project(1)?.transpose(1, 2)?;
        let v = project(2)?;
        let (rh, rw) = tables()?;
        // Each row (column) shares its relative table across all heads and columns (rows).
        let q32 = q.to_dtype(DType::F32)?.reshape((nh, h, w, d))?;
        let height_bias = q32
            .permute((1, 0, 2, 3))?
            .reshape((h, nh * w, d))?
            .matmul(&rh.transpose(1, 2)?)?
            .reshape((h, nh, w, h))?
            .transpose(0, 1)?
            .reshape((nh, seq, h, 1))?;
        let width_bias = q32
            .permute((2, 0, 1, 3))?
            .reshape((w, nh * h, d))?
            .matmul(&rw.transpose(1, 2)?)?
            .reshape((w, nh, h, w))?
            .permute((1, 2, 0, 3))?
            .reshape((nh, seq, 1, w))?;

        // Limit each F32 score/bias tensor to 64 MiB. Short windows share whole
        // GEMMs; long grids share a strip of query rows across multiple heads.
        let min_queries = if seq <= 256 { seq } else { w };
        let head_chunk = (score_budget / seq / min_queries).clamp(1, 256);
        let mut groups = Vec::new();
        for first in (0..nh).step_by(head_chunk) {
            let count = head_chunk.min(nh - first);
            let queries = (score_budget / seq / count / w).max(1) * w;
            let k = kt.narrow(0, first, count)?;
            let v = v.narrow(0, first, count)?;
            let q = q.narrow(0, first, count)?;
            let bh = height_bias.narrow(0, first, count)?;
            let bw = width_bias.narrow(0, first, count)?;
            let mut chunks = Vec::new();
            for start in (0..seq).step_by(queries) {
                let len = queries.min(seq - start);
                let bias = bh
                    .narrow(1, start, len)?
                    .broadcast_add(&bw.narrow(1, start, len)?)?
                    .reshape((count, len, seq))?;
                let scores = q
                    .narrow(1, start, len)?
                    .matmul(&k)?
                    .affine(1.0 / (d as f64).sqrt(), 0.)?
                    .to_dtype(DType::F32)?;
                let weights =
                    candle_nn::ops::softmax_last_dim(&(scores + bias)?)?.to_dtype(q.dtype())?;
                chunks.push(weights.matmul(&v)?);
            }
            groups.push(Tensor::cat(&chunks, 1)?);
        }
        let output = Tensor::cat(&groups, 0)?
            .reshape((batch, self.heads, seq, d))?
            .transpose(1, 2)?
            .reshape((batch, h, w, width))?;
        Ok(self.proj.forward(&output)?)
    }

    fn prepare_relative_tables(&self, grid: (usize, usize)) -> Result<(Tensor, Tensor), Error> {
        let (query_h, query_w) = grid;
        let key_side = query_h.max(query_w);
        // `get_rel_pos`: interpolate the (2N-1, dim) table only when the grid
        // differs from SAM pretraining, then gather the per-query-row table.
        let target_rows = 2 * key_side - 1;
        let rel_h = if self.rel_pos_h.dim(0)? != target_rows {
            linear_interp_rows(&self.rel_pos_h, target_rows)?
        } else {
            self.rel_pos_h.clone()
        };
        let rel_w = if self.rel_pos_w.dim(0)? != target_rows {
            linear_interp_rows(&self.rel_pos_w, target_rows)?
        } else {
            self.rel_pos_w.clone()
        };
        let table_h = gather_rel_table(&rel_h.to_dtype(DType::F32)?, (query_h, query_h))?;
        let table_w = gather_rel_table(&rel_w.to_dtype(DType::F32)?, (query_w, query_w))?;
        Ok((table_h, table_w))
    }
}

struct SamBlock {
    norm1: LayerNorm,
    attention: SamAttention,
    norm2: LayerNorm,
    mlp_lin1: Linear,
    mlp_lin2: Linear,
    window_size: usize,
}

impl SamBlock {
    fn load(cfg: &SamConfig, global_attention: bool, vb: VarBuilder) -> Result<Self, Error> {
        let norm_cfg = LayerNormConfig {
            eps: 1e-6,
            ..Default::default()
        };
        let window_size = if global_attention { 0 } else { cfg.window_size };
        Ok(Self {
            norm1: layer_norm(cfg.width, norm_cfg, vb.pp("norm1"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM norm1", e))?,
            attention: SamAttention::load(cfg, global_attention, vb.clone())?,
            norm2: layer_norm(cfg.width, norm_cfg, vb.pp("norm2"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM norm2", e))?,
            mlp_lin1: linear(cfg.width, cfg.mlp_hidden(), vb.pp("mlp").pp("lin1"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM mlp lin1", e))?,
            mlp_lin2: linear(cfg.mlp_hidden(), cfg.width, vb.pp("mlp").pp("lin2"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM mlp lin2", e))?,
            window_size,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let (_, side_h, side_w, _) = x.dims4()?;
        let normed = self.norm1.forward(x)?;
        let attended = if self.window_size > 0 {
            let (windows, (ph, pw)) = window_partition(&normed, side_h, side_w, self.window_size)?;
            window_unpartition(
                &self.attention.forward(&windows)?,
                self.window_size,
                ph,
                pw,
                side_h,
                side_w,
            )?
        } else {
            self.attention.forward(&normed)?
        };
        let x = (x + attended).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{MODEL_NAME}: SAM attention residual"),
                e,
            )
        })?;
        let normed = self
            .norm2
            .forward(&x)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM norm2", e))?;
        let hidden = vision_linear(&self.mlp_lin1, &normed)
            .and_then(|h| h.gelu_erf())
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM mlp", e))?;
        let out = vision_linear(&self.mlp_lin2, &hidden)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM mlp out", e))?;
        (x + out).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{MODEL_NAME}: SAM MLP residual"),
                e,
            )
        })
    }
}

/// Partition `(B, H, W, C)` into windows of `size`, zero-padding as needed.
/// Returns the windows plus the padded side lengths.
fn window_partition(
    x: &Tensor,
    side_h: usize,
    side_w: usize,
    size: usize,
) -> Result<(Tensor, (usize, usize)), Error> {
    let pad_h = (size - side_h % size) % size;
    let pad_w = (size - side_w % size) % size;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if metal_sam::supported(x) {
        return Ok((
            metal_sam::partition(x, size)?,
            (side_h + pad_h, side_w + pad_w),
        ));
    }
    let x = if pad_h > 0 {
        x.pad_with_zeros(1, 0, pad_h)
    } else {
        Ok(x.clone())
    }
    .and_then(|x| {
        if pad_w > 0 {
            x.pad_with_zeros(2, 0, pad_w)
        } else {
            Ok(x)
        }
    })
    .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM window pad", e))?;
    let padded_h = side_h + pad_h;
    let padded_w = side_w + pad_w;
    let (batch, _, _, channels) = x.dims4()?;
    let windows = x
        .reshape((
            batch * (padded_h / size),
            size,
            padded_w / size,
            size,
            channels,
        ))
        .and_then(|x| x.permute((0, 2, 1, 3, 4)))
        .and_then(|x| {
            x.reshape((
                batch * (padded_h / size) * (padded_w / size),
                size,
                size,
                channels,
            ))
        })
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM window partition", e))?;
    Ok((windows, (padded_h, padded_w)))
}

#[allow(clippy::too_many_arguments)]
fn window_unpartition(
    windows: &Tensor,
    size: usize,
    padded_h: usize,
    padded_w: usize,
    side_h: usize,
    side_w: usize,
) -> Result<Tensor, Error> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if side_h != 0 && side_w != 0 && metal_sam::supported(windows) {
        return Ok(metal_sam::unpartition(windows, side_h, side_w)?);
    }
    let (n, _, _, channels) = windows.dims4()?;
    let batch = n / ((padded_h / size) * (padded_w / size));
    let x = windows
        .reshape((
            batch * (padded_h / size),
            padded_w / size,
            size,
            size,
            channels,
        ))
        .and_then(|x| x.permute((0, 2, 1, 3, 4)))
        .and_then(|x| x.reshape((batch, padded_h, padded_w, channels)))
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM window unpartition", e))?;
    if padded_h != side_h || padded_w != side_w {
        x.i((.., 0..side_h, 0..side_w))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM window crop", e))
    } else {
        Ok(x)
    }
}

/// Bias-free SAM convolution (`nn.Conv2d(..., bias=False)`).
fn sam_conv(
    kernel: usize,
    in_channels: usize,
    out_channels: usize,
    padding: usize,
    stride: usize,
    vb: VarBuilder,
    context: &str,
) -> Result<Conv2d, Error> {
    let weight = vb
        .get((out_channels, in_channels, kernel, kernel), "weight")
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, context, e))?;
    Ok(Conv2d::new(
        weight,
        None,
        Conv2dConfig {
            padding,
            stride,
            ..Default::default()
        },
    ))
}

/// SAM's channel LayerNorm (`LayerNorm2d`): statistics over dim 1 of
/// `(B, C, H, W)`.
fn layer_norm_2d(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor, Error> {
    let mean = x.mean_keepdim(1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(1)?;
    let normalized = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    normalized
        .broadcast_mul(&weight.reshape((1, weight.elem_count(), 1, 1))?)?
        .broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?)
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM layer norm 2d", e))
}

pub struct SamVisionModel {
    patch_embed_weight: Tensor,
    patch_embed_bias: Tensor,
    pos_embed: Tensor,
    positions: PositionTableCache<Tensor>,
    blocks: Vec<SamBlock>,
    neck_conv1: Conv2d,
    neck_norm1: (Tensor, Tensor),
    neck_conv2: Conv2d,
    neck_norm2: (Tensor, Tensor),
    net_2: Conv2d,
    net_3: Conv2d,
    patch_size: usize,
    pretrained_grid_side: usize,
}

impl SamVisionModel {
    pub fn load(cfg: &SamConfig, vb: VarBuilder) -> Result<Self, Error> {
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let patch_embed_weight = vb
            .pp("patch_embed")
            .pp("proj")
            .get((cfg.width, 3, cfg.patch_size, cfg.patch_size), "weight")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM patch weight", e))?
            .reshape((cfg.width, patch_dim))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "reshape SAM patch weight", e))?;
        let patch_embed_bias = vb
            .pp("patch_embed")
            .pp("proj")
            .get(cfg.width, "bias")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM patch bias", e))?;
        let pos_embed = vb
            .get(
                (
                    1,
                    cfg.pretrained_grid_side,
                    cfg.pretrained_grid_side,
                    cfg.width,
                ),
                "pos_embed",
            )
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM pos_embed", e))?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(SamBlock::load(
                cfg,
                cfg.global_attn_indexes.contains(&i),
                vb.pp("blocks").pp(i),
            )?);
        }
        let neck_conv1 = sam_conv(
            1,
            cfg.width,
            256,
            0,
            1,
            vb.pp("neck").pp(0),
            "SAM neck conv1",
        )?;
        let neck_norm1 = (
            vb.get(256, "neck.1.weight")
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM neck norm1 w", e))?,
            vb.get(256, "neck.1.bias")
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM neck norm1 b", e))?,
        );
        let neck_conv2 = sam_conv(3, 256, 256, 1, 1, vb.pp("neck").pp(2), "SAM neck conv2")?;
        let neck_norm2 = (
            vb.get(256, "neck.3.weight")
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM neck norm2 w", e))?,
            vb.get(256, "neck.3.bias")
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load SAM neck norm2 b", e))?,
        );
        let net_2 = sam_conv(3, 256, 512, 1, 2, vb.pp("net_2"), "SAM net_2")?;
        let net_3 = sam_conv(3, 512, cfg.out_channels, 1, 2, vb.pp("net_3"), "SAM net_3")?;
        Ok(Self {
            patch_embed_weight,
            patch_embed_bias,
            pos_embed,
            positions: PositionTableCache::default(),
            blocks,
            neck_conv1,
            neck_norm1,
            neck_conv2,
            neck_norm2,
            net_2,
            net_3,
            patch_size: cfg.patch_size,
            pretrained_grid_side: cfg.pretrained_grid_side,
        })
    }

    /// Encode a batch of same-size tiles into NCHW features.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor, Error> {
        let (batch, _, height, width) = pixel_values
            .dims4()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM input shape", e))?;
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        if batch == 0 || grid_h == 0 || grid_w == 0 {
            return Err(Error::InvalidInput {
                message: format!(
                    "{MODEL_NAME} requires at least one tile with a nonempty patch grid"
                ),
            });
        }
        let patches = conv_patchify(pixel_values, self.patch_size)?;
        let width_out = self.patch_embed_weight.dim(0)?;
        let x = patches
            .flatten(0, 1)?
            .matmul(&self.patch_embed_weight.t()?.to_dtype(patches.dtype())?)?;
        let x = add_channel_bias(&x, &self.patch_embed_bias)?;
        let x = x.reshape((batch, grid_h, grid_w, width_out))?;

        let pos_embed = self.positions((grid_h, grid_w), x.dtype())?;
        let x = x.broadcast_add(&pos_embed)?;

        let mut x = x;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        // Neck + downsampling convs: (B, C, H, W) layout.
        let x = self.neck_projection(&x)?;
        let x = layer_norm_2d(&x, &self.neck_norm1.0, &self.neck_norm1.1, 1e-6)?;
        let x = self.neck_conv2.forward(&x)?;
        let x = layer_norm_2d(&x, &self.neck_norm2.0, &self.neck_norm2.1, 1e-6)?;
        let x = self.net_2.forward(&x)?;
        self.net_3
            .forward(&x)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "SAM downsampler", e))
    }

    fn neck_projection(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if metal_sam::supported(x) {
            // The bias-free 1×1 convolution has one weight per channel pair.
            // Only transpose the narrower result before the two NCHW norms.
            let (batch, h, w, c) = x.dims4()?;
            let weight = self.neck_conv1.weight().flatten_from(1)?.t()?;
            return x
                .reshape((batch * h * w, c))?
                .matmul(&weight)?
                .reshape((batch, h, w, weight.dim(1)?))?
                .permute((0, 3, 1, 2))?
                .contiguous();
        }
        self.neck_conv1
            .forward(&x.permute((0, 3, 1, 2))?.contiguous()?)
    }

    fn positions(&self, grid: (usize, usize), dtype: DType) -> Result<Tensor, Error> {
        self.positions
            .get_or_create(grid, dtype, self.pos_embed.device(), || {
                self.prepare_positions(grid, dtype)
            })
    }

    fn prepare_positions(
        &self,
        (grid_h, grid_w): (usize, usize),
        dtype: DType,
    ) -> Result<Tensor, Error> {
        // `get_abs_pos_sam`: retain the original f32 CPU interpolation and cast.
        let positions =
            if self.pretrained_grid_side == grid_h && self.pretrained_grid_side == grid_w {
                self.pos_embed.squeeze(0)?
            } else {
                bicubic_antialias_resize(&self.pos_embed.permute((0, 3, 1, 2))?, grid_h, grid_w)?
                    .permute((0, 2, 3, 1))?
                    .squeeze(0)?
            };
        Ok(positions.to_dtype(dtype)?)
    }
}

/// NCHW image -> `(B, (H/p)*(W/p), 3*p*p)` raster-ordered patches (the layout
/// a stride-`p` Conv2d sees before its reshape).
fn conv_patchify(pixel_values: &Tensor, p: usize) -> Result<Tensor, Error> {
    let (batch, channels, height, width) = pixel_values
        .dims4()
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "patchify input shape", e))?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if height.is_multiple_of(p) && width.is_multiple_of(p) && metal_sam::supported(pixel_values) {
        return Ok(metal_sam::patchify(pixel_values, p)?);
    }
    let grid_h = height / p;
    let grid_w = width / p;
    pixel_values
        .reshape((batch, channels, grid_h, p, grid_w, p))
        .and_then(|x| x.permute((0, 2, 4, 1, 3, 5)))
        .and_then(|x| x.reshape((batch, grid_h * grid_w, channels * p * p)))
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "patchify", e))
}

// ---------------------------------------------------------------------------
// CLIP-L
// ---------------------------------------------------------------------------

struct ClipBlock {
    norm1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
    head_dim: usize,
}

impl ClipBlock {
    fn load(cfg: &ClipConfig, vb: VarBuilder) -> Result<Self, Error> {
        let norm_cfg = LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        Ok(Self {
            norm1: layer_norm(cfg.width, norm_cfg, vb.pp("layer_norm1"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP norm1", e))?,
            qkv: linear(cfg.width, cfg.width * 3, vb.pp("self_attn").pp("qkv_proj"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP qkv_proj", e))?,
            out_proj: linear(cfg.width, cfg.width, vb.pp("self_attn").pp("out_proj"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP out_proj", e))?,
            norm2: layer_norm(cfg.width, norm_cfg, vb.pp("layer_norm2"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP norm2", e))?,
            fc1: linear(cfg.width, cfg.ffn_hidden_size, vb.pp("mlp").pp("fc1"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP fc1", e))?,
            fc2: linear(cfg.ffn_hidden_size, cfg.width, vb.pp("mlp").pp("fc2"))
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP fc2", e))?,
            heads: cfg.heads,
            head_dim: cfg.width / cfg.heads,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let (batch, seq, width) = x
            .dims3()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP block input", e))?;
        let normed = self
            .norm1
            .forward(x)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP norm1", e))?;
        let qkv = vision_linear(&self.qkv, &normed)
            .and_then(|qkv| qkv.reshape((batch, seq, 3, self.heads, self.head_dim)))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP qkv", e))?;
        let q = qkv.i((.., .., 0, .., ..))?;
        let k = qkv.i((.., .., 1, .., ..))?;
        let v = qkv.i((.., .., 2, .., ..))?;
        let attn = clip_attention(&q, &k, &v)?;
        let attn = attn
            .reshape((batch, seq, width))
            .and_then(|a| vision_linear(&self.out_proj, &a))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP out_proj", e))?;
        let x = (x + attn).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{MODEL_NAME}: CLIP attention residual"),
                e,
            )
        })?;
        let normed = self
            .norm2
            .forward(&x)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP norm2", e))?;
        let hidden = vision_linear(&self.fc1, &normed)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP fc1", e))?;
        let hidden = quick_gelu(&hidden)?;
        let out = vision_linear(&self.fc2, &hidden)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP fc2", e))?;
        (x + out).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("{MODEL_NAME}: CLIP MLP residual"),
                e,
            )
        })
    }
}

/// Non-causal batched attention over `(B, seq, heads, head_dim)` slices.
fn clip_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor, Error> {
    let (batch, seq, heads, head_dim) = q
        .dims4()
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP attention shape", e))?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (q, k, v) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if q.device().is_metal()
        && let Some(out) =
            crate::runtime::attention::try_fused_sdpa(&q, &k, &v, None, scale, false)?
    {
        return Ok(out
            .transpose(1, 2)?
            .reshape((batch, seq, heads * head_dim))?);
    }
    let out = match crate::runtime::attention::flash_attention(&q, &k, &v, scale, false)? {
        Some(output) => output,
        None => scaled_dot_product_attention(
            &q.contiguous()?,
            &k.contiguous()?,
            &v.contiguous()?,
            None,
            scale,
            false,
        )?,
    };
    out.permute((0, 2, 1, 3))?
        .reshape((batch, seq, heads * head_dim))
        .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP attention", e))
}

pub struct ClipVisionModel {
    class_embedding: Tensor,
    position_embedding: Tensor,
    positions: PositionTableCache<Tensor>,
    pre_layer_norm: LayerNorm,
    blocks: Vec<ClipBlock>,
    pretrained_grid_side: usize,
}

impl ClipVisionModel {
    pub fn load(cfg: &ClipConfig, vb: VarBuilder) -> Result<Self, Error> {
        let class_embedding = vb
            .pp("embeddings")
            .get(cfg.width, "class_embedding")
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP class embedding", e))?;
        let position_embedding = vb
            .pp("embeddings")
            .get(
                (cfg.pretrained_positions(), cfg.width),
                "position_embedding.weight",
            )
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP position embedding", e))?;
        let norm_cfg = LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        let pre_layer_norm = layer_norm(cfg.width, norm_cfg, vb.pp("pre_layrnorm"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load CLIP pre layernorm", e))?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(ClipBlock::load(
                cfg,
                vb.pp("transformer").pp("layers").pp(i),
            )?);
        }
        Ok(Self {
            class_embedding,
            position_embedding,
            positions: PositionTableCache::default(),
            pre_layer_norm,
            blocks,
            pretrained_grid_side: cfg.pretrained_grid_side,
        })
    }

    /// `patch_embeds`: SAM features on the shared grid, `(B, C, g, g)`.
    /// Returns `(B, g² + 1, width)`.
    pub fn forward(&self, patch_embeds: &Tensor) -> Result<Tensor, Error> {
        let (batch, _, grid_h, grid_w) = patch_embeds
            .dims4()
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP input shape", e))?;
        let seq = grid_h * grid_w;
        let patches = patch_embeds
            .reshape((batch, patch_embeds.dim(1)?, seq))?
            .transpose(1, 2)?
            .contiguous()?;
        let class = self
            .class_embedding
            .broadcast_as((batch, 1, self.class_embedding.dim(0)?))?;
        let embeddings = Tensor::cat(&[&class, &patches], 1)?;

        let positions = self.positions((grid_h, grid_w), embeddings.dtype())?;
        let x = embeddings.broadcast_add(&positions)?;
        let mut x = self
            .pre_layer_norm
            .forward(&x)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "CLIP pre layernorm", e))?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        Ok(x)
    }

    fn positions(&self, grid: (usize, usize), dtype: DType) -> Result<Tensor, Error> {
        self.positions
            .get_or_create(grid, dtype, self.position_embedding.device(), || {
                self.prepare_positions(grid, dtype)
            })
    }

    fn prepare_positions(
        &self,
        (grid_h, grid_w): (usize, usize),
        dtype: DType,
    ) -> Result<Tensor, Error> {
        let seq = grid_h * grid_w;
        // `get_abs_pos`: interpolate the grid part, keep the class row.
        let positions =
            if grid_h == self.pretrained_grid_side && grid_w == self.pretrained_grid_side {
                self.position_embedding.unsqueeze(0)?
            } else {
                let (rows, dim) = self.position_embedding.dims2()?;
                let cls = self.position_embedding.i((0..1, ..))?;
                let grid = self.position_embedding.i((1..rows, ..))?;
                let side = (rows - 1).isqrt();
                let resized = bicubic_antialias_resize(
                    &grid.reshape((1, side, side, dim))?.permute((0, 3, 1, 2))?,
                    grid_h,
                    grid_w,
                )?;
                let resized = resized
                    .permute((0, 2, 3, 1))?
                    .reshape((seq, dim))?
                    // The bicubic resampler works in f32; match the class
                    // row before concatenating.
                    .to_dtype(self.position_embedding.dtype())?;
                Tensor::cat(&[&cls, &resized], 0)?
                    .unsqueeze(0)?
                    .contiguous()?
            };
        Ok(positions.to_dtype(dtype)?)
    }
}

impl ClipConfig {
    /// Rows of the shipped position-embedding table: `(224/14)² + 1`.
    fn pretrained_positions(&self) -> usize {
        self.pretrained_grid_side * self.pretrained_grid_side + 1
    }
}

// ---------------------------------------------------------------------------
// Combined encoder
// ---------------------------------------------------------------------------

/// SAM ViT-B + CLIP-L + linear projector (`DeepseekOCRModel`'s vision path).
pub struct DeepEncoder {
    sam: SamVisionModel,
    clip: ClipVisionModel,
    projector: Linear,
}

impl DeepEncoder {
    pub fn load(
        sam_cfg: &SamConfig,
        clip_cfg: &ClipConfig,
        n_embed: usize,
        vb: VarBuilder,
    ) -> Result<Self, Error> {
        let sam = SamVisionModel::load(sam_cfg, vb.pp("sam_model"))?;
        let clip = ClipVisionModel::load(clip_cfg, vb.pp("vision_model"))?;
        let input_dim = clip_cfg.width + sam_cfg.out_channels;
        let projector = linear(input_dim, n_embed, vb.pp("projector").pp("layers"))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load projector", e))?;
        Ok(Self {
            sam,
            clip,
            projector,
        })
    }

    /// `(B, 3, H, W)` -> `(B, (H/4/p) * (W/4/p), n_embed)` visual features.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor, Error> {
        let sam_e = self.sam.forward(pixel_values)?;
        let vision_e = self.clip.forward(&sam_e)?;
        // Drop the class token, flatten SAM channels-last, concat [CLIP | SAM]
        // and project.
        let vision_e = vision_e.i((.., 1.., ..))?;
        let sam_e = sam_e.flatten(2, 3)?.transpose(1, 2)?.contiguous()?;
        let concat = Tensor::cat(&[&vision_e, &sam_e], 2)?.contiguous()?;
        vision_linear(&self.projector, &concat)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "vision projector", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_sam_attention_matches_per_head_reference() -> Result<(), Error> {
        // Original per-head/per-chunk path, including its repeated gathers
        // and f32 casts. Nonzero projections/relative positions exercise both
        // dot products and the final head concatenation/projection.
        fn original(
            attn: &SamAttention,
            x: &Tensor,
            grid: (usize, usize),
        ) -> Result<Tensor, Error> {
            let seq = grid.0 * grid.1;
            let width = attn.heads * attn.head_dim;
            let qkv = attn.qkv.forward(&x.reshape((seq, width))?)?.reshape((
                seq,
                3,
                attn.heads,
                attn.head_dim,
            ))?;
            let tables = attn.prepare_relative_tables(grid)?;
            let mut heads = Vec::new();
            for head in 0..attn.heads {
                let q = qkv.i((.., 0, head, ..))?.contiguous()?;
                let k = qkv.i((.., 1, head, ..))?.contiguous()?.t()?.contiguous()?;
                let v = qkv.i((.., 2, head, ..))?.contiguous()?;
                let mut chunks = Vec::new();
                for start in (0..seq).step_by(256) {
                    let len = (seq - start).min(256);
                    let q = q.narrow(0, start, len)?;
                    let q32 = q.to_dtype(DType::F32)?.unsqueeze(1)?;
                    let gather = |table: &Tensor, coords: Vec<u32>| -> Result<Tensor, Error> {
                        let ids =
                            Tensor::from_vec(coords[start..start + len].to_vec(), len, x.device())?;
                        Ok(q32
                            .matmul(&table.index_select(&ids, 0)?.transpose(1, 2)?)?
                            .squeeze(1)?)
                    };
                    let h = gather(&tables.0, (0..seq).map(|i| (i / grid.1) as u32).collect())?;
                    let w = gather(&tables.1, (0..seq).map(|i| (i % grid.1) as u32).collect())?;
                    let bias = h
                        .unsqueeze(2)?
                        .broadcast_add(&w.unsqueeze(1)?)?
                        .reshape((len, seq))?;
                    let scores = q
                        .matmul(&k)?
                        .affine(1.0 / (attn.head_dim as f64).sqrt(), 0.0)?
                        .to_dtype(DType::F32)?
                        .broadcast_add(&bias)?;
                    chunks.push(
                        candle_nn::ops::softmax_last_dim(&scores)?
                            .to_dtype(q.dtype())?
                            .matmul(&v)?,
                    );
                }
                heads.push(Tensor::cat(&chunks, 0)?);
            }
            Ok(attn
                .proj
                .forward(&Tensor::cat(&heads, 1)?)?
                .reshape((grid.0, grid.1, width))?)
        }
        let tensor = |shape: &[usize], seed: usize| -> candle_core::Result<Tensor> {
            let values = (0..shape.iter().product())
                .map(|i| ((i * 37 + seed) % 101) as f32 / 503.0 - 0.1)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, shape, &Device::Cpu)
        };
        let attention = SamAttention {
            qkv: Linear::new(tensor(&[36, 12], 7)?, Some(tensor(&[36], 11)?)),
            proj: Linear::new(tensor(&[12, 12], 19)?, Some(tensor(&[12], 23)?)),
            rel_pos_h: tensor(&[9, 4], 31)?,
            rel_pos_w: tensor(&[9, 4], 43)?,
            relative_tables: PositionTableCache::default(),
            heads: 3,
            head_dim: 4,
        };
        for grid in [(5, 7), (17, 19)] {
            let input = tensor(&[2, grid.0, grid.1, 12], 59)?;
            let expected = Tensor::stack(
                &[
                    original(&attention, &input.get(0)?, grid)?,
                    original(&attention, &input.get(1)?, grid)?,
                ],
                0,
            )?;
            assert_close(&attention.forward(&input)?, &expected, 1e-7)?;
            // Force multiple head groups and raster strips on the small CPU fixture.
            assert_close(
                &attention.attend(&input, grid.0 * grid.1 * grid.1 * 2)?,
                &expected,
                1e-7,
            )?;
        }
        Ok(())
    }

    fn assert_close(a: &Tensor, b: &Tensor, tolerance: f32) -> candle_core::Result<()> {
        assert_eq!(a.dims(), b.dims());
        let delta = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            delta <= tolerance,
            "maximum absolute error {delta} exceeds {tolerance}"
        );
        Ok(())
    }

    fn fixture_weights(
        sam: &SamConfig,
        clip: &ClipConfig,
        output_dim: usize,
    ) -> Result<std::collections::HashMap<String, Tensor>, Error> {
        let dev = &Device::Cpu;
        // Fill every checkpoint tensor, including the bias-free neck convolutions.
        let vars = candle_nn::VarMap::new();
        let _ = DeepEncoder::load(
            sam,
            clip,
            output_dim,
            VarBuilder::from_varmap(&vars, DType::F32, dev),
        )?;
        let mut weights = std::collections::HashMap::new();
        for (name, var) in vars.data().lock().unwrap().iter() {
            let mut rng = name
                .bytes()
                .fold(7u32, |s, b| s.wrapping_mul(31).wrapping_add(b.into()));
            let scale = if var.rank() == 1 { 0.5 } else { 0.02 };
            let data = (0..var.elem_count())
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as f32 / u32::MAX as f32 - 0.5) * scale
                })
                .collect::<Vec<_>>();
            weights.insert(name.clone(), Tensor::from_vec(data, var.shape(), dev)?);
        }
        Ok(weights)
    }

    #[test]
    fn padded_windows_and_batched_towers_match_individual_tiles() -> Result<(), Error> {
        let dev = &Device::Cpu;
        let sam = SamConfig {
            depth: 2,
            width: 8,
            heads: 2,
            patch_size: 2,
            global_attn_indexes: vec![1],
            window_size: 3,
            pretrained_grid_side: 4,
            out_channels: 8,
        };
        let clip = ClipConfig {
            depth: 1,
            width: 8,
            heads: 2,
            ffn_hidden_size: 12,
            layer_norm_eps: 1e-5,
            pretrained_grid_side: 2,
        };
        let weights = fixture_weights(&sam, &clip, 6)?;
        let encoder = DeepEncoder::load(
            &sam,
            &clip,
            6,
            VarBuilder::from_tensors(weights, DType::F32, dev),
        )?;
        let pixels = Tensor::arange(0f32, 480., dev)?
            .sin()?
            .reshape((2, 3, 8, 10))?;
        let check = |forward: &dyn Fn(&Tensor) -> Result<Tensor, Error>| -> Result<(), Error> {
            let actual = forward(&pixels)?;
            let expected = Tensor::cat(
                &[
                    forward(&pixels.narrow(0, 0, 1)?)?,
                    forward(&pixels.narrow(0, 1, 1)?)?,
                ],
                0,
            )?;
            assert_close(&actual, &expected, 2e-6)?;
            assert!(
                (actual.get(0)? - actual.get(1)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?
                    > 1e-7
            );
            Ok(())
        };
        check(&|x| encoder.sam.forward(x))?;
        check(&|x| encoder.forward(x))
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn metal_patch_windows_match_eager() -> Result<(), Error> {
        use crate::runtime::metal::offset_fixture;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            for (h, w, size, c) in [
                (1, 1, 1, 1),
                (40, 40, 14, 5),
                (64, 64, 14, 64),
                (6, 9, 3, 3),
            ] {
                let x = offset_fixture((2, h, w, c), dtype, |i| ((i * 31) % 503) as f32 / 31.)?;
                let g = x.to_device(&dev)?;
                assert_ne!(g.layout().start_offset(), 0);
                let (actual, padded) = window_partition(&g, h, w, size)?;
                let (expected, cpu_padded) = window_partition(&x, h, w, size)?;
                assert_eq!(padded, cpu_padded);
                assert_close(
                    &actual.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
                    &expected.to_dtype(DType::F32)?,
                    0.,
                )?;
                // Use an independent offset for the input to the inverse copy.
                let off = offset_fixture(actual.shape(), dtype, |i| ((i * 13) % 353) as f32 / 29.)?;
                let restore = |v: &Tensor| window_unpartition(v, size, padded.0, padded.1, h, w);
                assert_close(
                    &restore(&off.to_device(&dev)?)?
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?,
                    &restore(&off)?.to_dtype(DType::F32)?,
                    0.,
                )?;
            }
            for p in [1, 3, 16] {
                let x = offset_fixture((2, 3, 2 * p, 3 * p), dtype, |i| (i % 347) as f32)?;
                assert_close(
                    &conv_patchify(&x.to_device(&dev)?, p)?
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?,
                    &conv_patchify(&x, p)?.to_dtype(DType::F32)?,
                    0.,
                )?;
            }
            let empty = Tensor::zeros((0, 3, 16, 16), dtype, &dev)?;
            assert_eq!(conv_patchify(&empty, 16)?.dims(), [0, 1, 768]);
            let empty = Tensor::zeros((0, 1, 1, 16), dtype, &dev)?;
            let (win, _) = window_partition(&empty, 1, 1, 14)?;
            assert_eq!(
                window_unpartition(&win, 14, 14, 14, 1, 1)?.dims(),
                empty.dims()
            );
            assert!(conv_patchify(&Tensor::zeros((1, 3, 3, 4), dtype, &dev)?, 2).is_err());
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_quick_gelu_matches_eager() -> Result<(), Error> {
        use crate::runtime::metal::offset_fixture;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            // Cover every finite input, including sigmoid underflow and
            // affine products at half-precision rounding boundaries.
            let values = (0..=u16::MAX)
                .map(|bits| match dtype {
                    DType::F16 => half::f16::from_bits(bits).to_f32(),
                    _ => half::bf16::from_bits(bits).to_f32(),
                })
                .filter(|v| v.is_finite())
                .collect::<Vec<_>>();
            let x = offset_fixture(values.len(), dtype, |i| values[i])?.to_device(&dev)?;
            let expected = x.mul(&candle_nn::ops::sigmoid(&x.affine(1.702, 0.)?)?)?;
            assert_close(
                &quick_gelu(&x)?.to_dtype(DType::F32)?,
                &expected.to_dtype(DType::F32)?,
                0.,
            )?;
            let empty = Tensor::zeros((0, 1, 1, 16), dtype, &dev)?;
            assert_eq!(quick_gelu(&empty)?.dims(), empty.dims());
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn half_precision_metal_towers_match_cpu() -> Result<(), Error> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let sam = SamConfig {
            depth: 2,
            width: 64,
            heads: 1,
            patch_size: 2,
            global_attn_indexes: vec![1],
            window_size: 3,
            pretrained_grid_side: 12,
            out_channels: 64,
        };
        let clip = ClipConfig {
            depth: 2,
            width: 64,
            heads: 1,
            ffn_hidden_size: 128,
            layer_norm_eps: 1e-5,
            pretrained_grid_side: 3,
        };
        let weights = fixture_weights(&sam, &clip, 24)?;
        let pixels = Tensor::arange(0f32, 2. * 3. * 12. * 18., &Device::Cpu)?
            .sin()?
            .reshape((2, 3, 12, 18))?;
        for dtype in [DType::BF16, DType::F16] {
            let rounded = weights
                .iter()
                .map(|(k, v)| Ok((k.clone(), v.to_dtype(dtype)?)))
                .collect::<candle_core::Result<std::collections::HashMap<_, _>>>()?;
            let cpu = DeepEncoder::load(
                &sam,
                &clip,
                24,
                VarBuilder::from_tensors(rounded.clone(), DType::F32, &Device::Cpu),
            )?;
            let gpu = DeepEncoder::load(
                &sam,
                &clip,
                24,
                VarBuilder::from_tensors(rounded, dtype, &dev),
            )?;
            let neck_input =
                crate::runtime::metal::offset_fixture((2, 5, 7, sam.width), dtype, |i| {
                    (i % 67) as f32 / 97.
                })?;
            // Form the eager reference's NCHW buffer on the host. The Metal
            // projection itself receives the offset NHWC view.
            let nchw = neck_input
                .permute((0, 3, 1, 2))?
                .contiguous()?
                .to_device(&dev)?;
            let neck_output = gpu.sam.neck_projection(&neck_input.to_device(&dev)?)?;
            assert_close(
                &neck_output.to_dtype(DType::F32)?,
                &gpu.sam.neck_conv1.forward(&nchw)?.to_dtype(DType::F32)?,
                0.,
            )?;
            assert!(
                gpu.sam
                    .forward(&Tensor::zeros((0, 3, 12, 18), dtype, &dev)?)
                    .is_err()
            );
            let p = pixels.to_dtype(dtype)?;
            let expected = cpu.sam.forward(&p.to_dtype(DType::F32)?)?;
            let input = p.to_device(&dev)?;
            let as_cpu = |x: Tensor| x.to_device(&Device::Cpu)?.to_dtype(DType::F32);
            let tol = if dtype == DType::BF16 { 0.006 } else { 0.001 };
            assert_close(&as_cpu(gpu.sam.forward(&input)?)?, &expected, tol)?;
            let clip_input = expected.to_dtype(dtype)?;
            assert_close(
                &as_cpu(gpu.clip.forward(&clip_input.to_device(&dev)?)?)?,
                &cpu.clip.forward(&clip_input.to_dtype(DType::F32)?)?,
                tol,
            )?;
            assert_close(
                &as_cpu(gpu.forward(&input)?)?,
                &cpu.forward(&p.to_dtype(DType::F32)?)?,
                tol,
            )?;
        }
        Ok(())
    }

    #[test]
    fn position_cache_keys_and_capacity() -> Result<(), Error> {
        let cache = PositionTableCache::default();
        let device = Device::Cpu;
        let get = |grid: (usize, usize), dtype| {
            cache.get_or_create(grid, dtype, &device, || {
                Ok(Tensor::zeros(grid, dtype, &device)?)
            })
        };
        let first = get((2, 2), DType::F32)?;
        assert_eq!(first.id(), get((2, 2), DType::F32)?.id());
        let half = get((2, 2), DType::BF16)?;
        assert_eq!(half.dtype(), DType::BF16);
        assert_ne!(first.id(), half.id());
        let resized = get((2, 3), DType::F32)?;
        assert_eq!(resized.dims(), &[2, 3]);
        assert_eq!(resized.id(), get((2, 3), DType::F32)?.id());
        assert_eq!(cache.entries.lock().unwrap().len(), 2);
        assert_ne!(first.id(), get((2, 2), DType::F32)?.id());
        assert_eq!(cache.entries.lock().unwrap().len(), 2);
        Ok(())
    }
}
