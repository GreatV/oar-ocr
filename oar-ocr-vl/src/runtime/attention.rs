//! Unified attention and rotary embedding shared by the VLM backends
//! (PaddleOCR-VL, HunyuanOCR, GLM-OCR, MinerU2.5/Pro, and MinerU-Diffusion),
//! for consistent mask handling, KV-cache logic, and multi-axis RoPE
//! (MRoPE, XDRoPE).
//!
//! ## Usage
//!
//! ```ignore
//! use oar_ocr_vl::attention::{scaled_dot_product_attention, create_causal_mask, RotaryEmbedding};
//!
//! // Standard attention
//! let output = scaled_dot_product_attention(&q, &k, &v, mask, scale, is_causal)?;
//!
//! // Create causal mask for autoregressive decoding
//! let mask = create_causal_mask(seq_len, kv_len, dtype, device)?;
//!
//! // Multi-axis RoPE (for PaddleOCR-VL, HunyuanOCR)
//! let rope = RotaryEmbedding::new_multi_axis(head_dim, rope_theta, num_dims, device)?;
//! let (cos, sin) = rope.forward_multi_axis(&position_ids, dtype)?;
//! ```

use crate::error::Error;
use crate::runtime::errors::candle_to_ocr_processing;
use candle_core::{D, DType, Device, IndexOp, Result, Tensor};
use std::collections::VecDeque;

/// Fused Metal SDPA attempt; `Ok(None)` when unavailable or declined, so
/// callers keep their own eager fallback.
#[allow(dead_code)]
pub(crate) fn try_fused_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
) -> Result<Option<Tensor>> {
    try_metal_sdpa(q, k, v, mask, scale, is_causal, false)
}

fn try_metal_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
    allow_vector_kernel: bool,
) -> Result<Option<Tensor>> {
    if !q.device().is_metal() {
        return Ok(None);
    }
    let Ok((batch, num_heads, query_len, head_dim)) = q.dims4() else {
        return Ok(None);
    };
    let Ok((k_batch, num_kv_heads, kv_len, k_head_dim)) = k.dims4() else {
        return Ok(None);
    };
    let Ok((v_batch, v_heads, v_len, v_head_dim)) = v.dims4() else {
        return Ok(None);
    };
    // Mirror the shape consistency scaled_dot_product_attention_gqa enforces
    // before it ever reaches this function, so the non-GQA caller (which has
    // no equivalent upstream check) can't hand a fused Metal kernel batch,
    // head, length, or head_dim mismatches it isn't guaranteed to validate.
    // `allow_vector_kernel` is only ever `true` for the GQA caller, which has
    // already validated `num_heads == num_kv_heads * num_kv_groups`; the
    // plain (non-GQA) caller documents equal head counts, so require an exact
    // match there instead of merely a multiple, or a head-count mismatch
    // would silently get grouped-query semantics on Metal only.
    let heads_match = if allow_vector_kernel {
        num_heads.is_multiple_of(num_kv_heads)
    } else {
        num_heads == num_kv_heads
    };
    if num_kv_heads == 0
        || batch != k_batch
        || batch != v_batch
        || num_kv_heads != v_heads
        || kv_len != v_len
        || head_dim != k_head_dim
        || head_dim != v_head_dim
        || !heads_match
    {
        return Ok(None);
    }
    // Candle's q_len == 1 vector kernel ignores both explicit masks and their
    // strides. Keep masked decode on the eager path. Standard attention also
    // keeps decode eager by design.
    //
    // Candle's causal kernel derives its diagonal offset as `kv_len - query_len`
    // in unsigned arithmetic, so query_len > kv_len underflows and masks every
    // row. `create_causal_mask` rejects that shape, so staying eager makes Metal
    // report the same error instead of returning NaNs.
    if query_len == 0
        || (query_len == 1 && (!allow_vector_kernel || mask.is_some()))
        || (is_causal && mask.is_none() && query_len > kv_len)
    {
        return Ok(None);
    }

    // Full Metal SDPA takes strides for batch, heads and rows only.
    if [q, k, v].iter().any(|t| t.stride()[3] != 1) || (query_len == 1 && !q.is_contiguous()) {
        return Ok(None);
    }

    let expanded_mask = match mask {
        Some(mask) if mask.dims() == [batch, num_heads, query_len, kv_len] => Some(mask.clone()),
        Some(mask) => Some(mask.broadcast_as((batch, num_heads, query_len, kv_len))?),
        None => None,
    };
    // The eager implementation treats an explicit mask as authoritative and
    // only synthesizes a causal mask when no mask was supplied.
    let do_causal = is_causal && expanded_mask.is_none();
    let fused = candle_nn::ops::sdpa(
        q,
        k,
        v,
        expanded_mask.as_ref(),
        do_causal,
        scale as f32,
        1.0,
    );
    // Candle's Metal support matrix is private and may change between patch
    // releases. An unsupported fused shape is an optimization miss, not an
    // inference failure, so let the caller continue through the eager path.
    // Log it: the eager fallback needs more memory, so a rejection that is
    // really an allocation failure would otherwise vanish.
    if let Err(ref err) = fused {
        tracing::debug!(
            "Metal fused SDPA declined for q {:?}, k {:?}, v {:?}; using eager attention: {err}",
            q.dims(),
            k.dims(),
            v.dims(),
        );
    }
    Ok(fused.ok())
}

/// Whether `flash_attention` will run per-row attention for `dtype` tensors
/// on `device`. Callers use it to skip work the flash path makes redundant
/// — for example materializing a quadratic batch attention mask that the
/// row-split flash path never reads.
pub fn row_flash_attention_available(device: &Device, dtype: DType) -> bool {
    #[cfg(feature = "cuda")]
    {
        device.is_cuda() && flash_attention_dtype_supported(dtype)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (device, dtype);
        false
    }
}

/// Helper function to handle Metal device computation.
///
/// Metal backend doesn't support certain operations (arange, broadcast_*, etc.).
/// This helper executes operations on CPU for Metal devices, then transfers the
/// result back to Metal.
///
/// # Arguments
/// * `device` - Target device
/// * `f` - Closure that creates the tensor on the compute device
///
/// # Returns
/// Tensor on the target device
pub(crate) fn on_compute_device<F>(device: &Device, f: F) -> Result<Tensor>
where
    F: FnOnce(&Device) -> Result<Tensor>,
{
    if device.is_metal() {
        // Operations unsupported on Metal are run on the CPU...
        let cpu_device = Device::Cpu;
        let tensor_on_cpu = f(&cpu_device)?;
        // ...and the result is moved back to the Metal device.
        tensor_on_cpu.to_device(device)
    } else {
        // For other devices, run directly.
        f(device)
    }
}

/// Scaled dot-product attention.
///
/// Computes attention as: softmax(Q @ K^T * scale) @ V
///
/// # Arguments
/// * `q` - Query tensor: (batch, heads, seq_q, head_dim)
/// * `k` - Key tensor: (batch, heads, seq_kv, head_dim)
/// * `v` - Value tensor: (batch, heads, seq_kv, head_dim)
/// * `mask` - Optional attention mask to add before softmax
/// * `scale` - Scaling factor (typically 1/sqrt(head_dim))
/// * `is_causal` - If true and mask is None, creates a causal mask
///
/// # Returns
/// Output tensor: (batch, heads, seq_q, head_dim)
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
) -> Result<Tensor> {
    if let Some(output) = try_metal_sdpa(q, k, v, mask, scale, is_causal, false)? {
        return Ok(output);
    }

    // Q @ K^T
    let attn_weights = q.matmul(&k.transpose(2, 3)?)?;

    // Scale
    let attn_weights = (attn_weights * scale)?;

    // Apply mask
    let attn_weights = match mask {
        Some(m) => attn_weights.broadcast_add(m)?,
        None if is_causal => {
            let seq_len = attn_weights.dim(2)?;
            let kv_len = attn_weights.dim(3)?;
            let causal_mask =
                create_causal_mask(seq_len, kv_len, attn_weights.dtype(), q.device())?;
            attn_weights.broadcast_add(&causal_mask)?
        }
        None => attn_weights,
    };

    // Compute eager softmax in F32, then restore the input dtype.
    let input_dtype = attn_weights.dtype();
    let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights.to_dtype(DType::F32)?)?
        .to_dtype(input_dtype)?;

    // Attention @ V
    attn_weights.matmul(v)
}

/// Soft cap for one attention chunk's F32 score scratch (~110 MiB — the
/// same footprint the shared 256-row vision default produces at ~6.9K
/// patches).
pub(crate) const ATTENTION_CHUNK_SCRATCH_BUDGET: usize = 110 * 1024 * 1024;

/// Largest query chunk whose F32 score scratch — one F32 row per head per
/// KV position — stays within `budget`. Callers clamp to their preferred
/// chunk so behavior only changes when a page outgrows it.
pub(crate) fn attention_query_chunk(num_heads: usize, kv_len: usize, budget: usize) -> usize {
    // Checked so an adversarial size cannot overflow: an overflowing row
    // is far beyond any budget, and the chunk floors at one row.
    let per_row = num_heads
        .max(1)
        .checked_mul(kv_len.max(1))
        .and_then(|v| v.checked_mul(4))
        .unwrap_or(usize::MAX);
    (budget / per_row).max(1)
}

/// Sequence length above which vision backends use query-chunked attention to
/// cap the size of the temporary attention-score matrix.
#[allow(dead_code)]
pub(crate) const VISION_CHUNKED_ATTN_SEQ_THRESHOLD: usize = 1024;
/// Query chunk size used by the shared eager vision-attention fallback.
#[allow(dead_code)]
pub(crate) const VISION_CHUNKED_ATTN_CHUNK_SIZE: usize = 256;

/// Non-causal scaled dot-product attention computed in query chunks. This has
/// the same result as one eager attention call while reducing peak memory.
#[allow(dead_code)]
pub(crate) fn chunked_vision_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    chunk_size: usize,
) -> Result<Tensor> {
    if chunk_size == 0 {
        candle_core::bail!("vision attention chunk size must be non-zero")
    }
    let seq_len = q.dim(2)?;
    if seq_len == 0 {
        return scaled_dot_product_attention(q, k, v, None, scale, false);
    }
    let mut chunks = Vec::with_capacity(seq_len.div_ceil(chunk_size));
    let mut start = 0usize;
    while start < seq_len {
        let len = (seq_len - start).min(chunk_size);
        let q_chunk = q.narrow(2, start, len)?;
        chunks.push(scaled_dot_product_attention(
            &q_chunk, k, v, None, scale, false,
        )?);
        start += len;
    }
    let chunks = chunks.iter().collect::<Vec<_>>();
    Tensor::cat(&chunks, 2)
}

/// Materialize a fallback head layout for Candle's eager GEMMs.
pub(crate) fn contiguous_vision_heads(x: &Tensor) -> Result<Tensor> {
    if x.device().is_metal()
        && matches!(x.dtype(), DType::BF16 | DType::F16)
        && !x.layout().start_offset().is_multiple_of(2)
        && !x.is_contiguous()
    {
        // The generic Metal strided copy requires four-byte buffer alignment.
        // Stage this uncommon fallback layout through an aligned buffer.
        return x
            .to_device(&Device::Cpu)?
            .contiguous()?
            .to_device(x.device());
    }
    x.contiguous()
}

/// Metal can attend to the whole sequence without materializing scores.
/// Other devices and unsupported Metal shapes retain the bounded query chunks.
pub(crate) fn vision_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    chunk_size: usize,
) -> Result<Tensor> {
    let len = q.dim(2)?;
    // A singleton query uses eager attention with model-dtype rounding. Keep
    // that result when the former chunking left a final row on its own.
    let singleton =
        chunk_size == 1 || (chunk_size > 1 && len > chunk_size && len % chunk_size == 1);
    if chunk_size > 0
        && !singleton
        && let Some(output) = try_fused_sdpa(q, k, v, None, scale, false)?
    {
        return Ok(output);
    }
    if q.device().is_metal() {
        // The eager Metal GEMMs accept fewer batch/row strides than tiled SDPA.
        return chunked_vision_attention(
            &contiguous_vision_heads(q)?,
            &contiguous_vision_heads(k)?,
            &contiguous_vision_heads(v)?,
            scale,
            chunk_size,
        );
    }
    chunked_vision_attention(q, k, v, scale, chunk_size)
}

/// Full bidirectional attention for a ViT page. Bound the eager score scratch by chunking queries.
pub(crate) fn global_vision_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
) -> Result<Tensor> {
    let (batch, heads, length, head_dim) = query.dims4()?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    match flash_attention(query, key, value, scale, false)? {
        Some(context) => Ok(context),
        None => {
            let chunk =
                attention_query_chunk(batch * heads, length, ATTENTION_CHUNK_SCRATCH_BUDGET)
                    .min(256);
            vision_attention(query, key, value, scale, chunk)
        }
    }
}

/// A speculative target row attends to the same prefix with the same Metal
/// vector reduction as an autoregressive step (including the two-pass cutoff).
pub(crate) fn speculative_decode_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    causal: bool,
    groups: usize,
) -> Result<Tensor> {
    if q.device().is_metal()
        && mask.is_none()
        && causal
        && let &[1, _, len @ 2..=8, _] = q.dims()
        && let Some(past) = k.dim(2)?.checked_sub(len)
        && past > 0
    {
        let mut context = Vec::with_capacity(len);
        for i in 0..len {
            let end = past + i + 1;
            context.push(scaled_dot_product_attention_gqa(
                &q.narrow(2, i, 1)?.contiguous()?,
                &k.narrow(2, 0, end)?,
                &v.narrow(2, 0, end)?,
                None,
                scale,
                false,
                groups,
            )?);
        }
        return Tensor::cat(&context, 2);
    }
    scaled_dot_product_attention_gqa(q, k, v, mask, scale, causal, groups)
}

/// Scaled dot-product attention for grouped-query attention without expanding
/// K/V heads. Query heads that share one KV head are folded into the matrix row
/// dimension, preserving the usual head order in the returned tensor.
pub fn scaled_dot_product_attention_gqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
    num_kv_groups: usize,
) -> Result<Tensor> {
    if num_kv_groups == 1 {
        // The plain attention API keeps decode eager. An equal-head GQA
        // decoder can use vector SDPA under the same contract as grouped heads.
        if q.device().is_metal()
            && matches!(q.dims(), [_, _, 1, _])
            && q.dims().get(1) == k.dims().get(1)
            && let Some(output) = try_metal_sdpa(q, k, v, mask, scale, is_causal, true)?
        {
            return Ok(output);
        }
        return scaled_dot_product_attention(q, k, v, mask, scale, is_causal);
    }

    let (batch, num_heads, query_len, head_dim) = q.dims4()?;
    let (k_batch, num_kv_heads, kv_len, k_head_dim) = k.dims4()?;
    let (v_batch, v_heads, v_len, v_head_dim) = v.dims4()?;
    if batch != k_batch
        || batch != v_batch
        || num_heads != num_kv_heads * num_kv_groups
        || num_kv_heads != v_heads
        || kv_len != v_len
        || head_dim != k_head_dim
        || head_dim != v_head_dim
    {
        candle_core::bail!(
            "invalid GQA shapes q={:?}, k={:?}, v={:?}, groups={num_kv_groups}",
            q.dims(),
            k.dims(),
            v.dims()
        )
    }

    if let Some(output) = try_metal_sdpa(q, k, v, mask, scale, is_causal, true)? {
        return Ok(output);
    }

    let grouped_queries = num_kv_groups * query_len;
    let grouped_q = q.reshape((batch, num_kv_heads, grouped_queries, head_dim))?;
    // Preserve the cache's batch/head strides: flattening these axes would
    // materialize the entire logical history when capacity exceeds kv_len.
    let cache_layout = |tensor: &Tensor| -> Result<Tensor> {
        let stride = tensor.stride();
        if stride[3] == 1
            && stride[2] == head_dim
            && stride[1] >= kv_len * head_dim
            && stride[0] == num_kv_heads * stride[1]
        {
            Ok(tensor.clone())
        } else {
            // Arbitrary public-API inputs can have nonuniform batch strides;
            // retain the old materialization for layouts matmul cannot use.
            tensor.contiguous()
        }
    };
    let grouped_k = cache_layout(k)?.transpose(2, 3)?;
    let mut weights =
        (grouped_q.matmul(&grouped_k)? * scale)?.reshape((batch, num_heads, query_len, kv_len))?;

    weights = match mask {
        Some(mask) => weights.broadcast_add(mask)?,
        None if is_causal => {
            let causal = create_causal_mask(query_len, kv_len, weights.dtype(), q.device())?;
            weights.broadcast_add(&causal)?
        }
        None => weights,
    };

    let weight_dtype = weights.dtype();
    let weights = candle_nn::ops::softmax_last_dim(&weights.to_dtype(DType::F32)?)?
        .to_dtype(weight_dtype)?
        .reshape((batch, num_kv_heads, grouped_queries, kv_len))?;
    weights
        .matmul(&cache_layout(v)?)?
        .reshape((batch, num_heads, query_len, head_dim))
}

/// Grouped-query attention over multiple logical KV segments.
///
/// This is the eager equivalent of paged attention for forked requests: the
/// shared prefix and the branch-private tail remain separate Tensor views. We
/// concatenate only the score matrix, never the (much larger) K/V tensors.
/// It is exact and keeps forked prefixes zero-copy. When `is_causal` is true,
/// queries must represent the final `query_len` positions of the concatenated
/// segments (right-aligned causal masking). A supplied mask's last dimension
/// must cover every segment, including both the shared prefix and private tail.
pub fn segmented_scaled_dot_product_attention_gqa(
    q: &Tensor,
    segments: &[(&Tensor, &Tensor)],
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
    num_kv_groups: usize,
) -> Result<Tensor> {
    if segments.is_empty() {
        candle_core::bail!("segmented attention requires at least one KV segment")
    }
    if segments.len() == 1 {
        return scaled_dot_product_attention_gqa(
            q,
            segments[0].0,
            segments[0].1,
            mask,
            scale,
            is_causal,
            num_kv_groups,
        );
    }

    let (batch, num_heads, query_len, head_dim) = q.dims4()?;
    let (_, num_kv_heads, _, _) = segments[0].0.dims4()?;
    if num_heads != num_kv_heads * num_kv_groups {
        candle_core::bail!(
            "invalid segmented GQA heads q={} kv={} groups={num_kv_groups}",
            num_heads,
            num_kv_heads
        )
    }
    let grouped_batch = batch * num_kv_heads;
    let grouped_queries = num_kv_groups * query_len;
    let grouped_q = q.reshape((grouped_batch, grouped_queries, head_dim))?;
    let mut score_segments = Vec::with_capacity(segments.len());
    let mut lengths = Vec::with_capacity(segments.len());
    for &(k, v) in segments {
        let (k_batch, k_heads, len, k_dim) = k.dims4()?;
        let (v_batch, v_heads, v_len, v_dim) = v.dims4()?;
        if k_batch != batch
            || v_batch != batch
            || k_heads != num_kv_heads
            || v_heads != num_kv_heads
            || v_len != len
            || k_dim != head_dim
            || v_dim != head_dim
        {
            candle_core::bail!(
                "invalid segmented GQA shapes q={:?}, k={:?}, v={:?}",
                q.dims(),
                k.dims(),
                v.dims()
            )
        }
        let grouped_k = k.reshape((grouped_batch, len, head_dim))?.transpose(1, 2)?;
        score_segments.push(
            (grouped_q.matmul(&grouped_k)? * scale)?.reshape((batch, num_heads, query_len, len))?,
        );
        lengths.push(len);
    }
    let score_refs = score_segments.iter().collect::<Vec<_>>();
    let mut weights = Tensor::cat(&score_refs, 3)?;
    let kv_len = lengths.iter().sum();
    if let Some(mask) = mask {
        let mask_kv_len = mask.dim(D::Minus1)?;
        if mask_kv_len != kv_len {
            candle_core::bail!(
                "segmented GQA mask covers {mask_kv_len} KV positions, expected {kv_len} across all segments"
            )
        }
    }
    weights = match mask {
        Some(mask) => weights.broadcast_add(mask)?,
        // A one-token Metal query can attend to the entire committed prefix.
        // Avoid building and uploading an all-zero mask for every forked layer.
        None if is_causal && !(query_len == 1 && q.device().is_metal()) => {
            let causal = create_causal_mask(query_len, kv_len, weights.dtype(), q.device())?;
            weights.broadcast_add(&causal)?
        }
        None => weights,
    };
    let weight_dtype = weights.dtype();
    let probabilities = candle_nn::ops::softmax_last_dim(&weights.to_dtype(DType::F32)?)?;
    // On Metal a half-precision private tail can begin at an odd element.
    // Slice probabilities in F32, then cast each segment from an aligned view.
    let cast_segments = q.device().is_metal() && matches!(weight_dtype, DType::BF16 | DType::F16);
    let weights = if cast_segments {
        probabilities
    } else {
        probabilities.to_dtype(weight_dtype)?
    };

    let mut offset = 0;
    let mut output: Option<Tensor> = None;
    for ((_, v), len) in segments.iter().zip(lengths) {
        let segment_weights = weights
            .narrow(3, offset, len)?
            .to_dtype(weight_dtype)?
            .reshape((grouped_batch, grouped_queries, len))?;
        let grouped_v = v.reshape((grouped_batch, len, head_dim))?;
        let segment_output = segment_weights.matmul(&grouped_v)?;
        output = Some(match output {
            Some(acc) => (acc + segment_output)?,
            None => segment_output,
        });
        offset += len;
    }
    output
        .expect("segments are non-empty")
        .reshape((batch, num_heads, query_len, head_dim))
}

#[cfg(any(feature = "cuda", test))]
fn flash_attention_dtype_supported(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16)
}

/// Run CUDA FlashAttention v2 for Q/K/V tensors in `(batch, heads, seq,
/// head_dim)` layout. Returns `None` on non-CUDA devices or for dtypes not
/// supported by the CUDA kernel so callers can retain their portable eager
/// fallback.
pub fn flash_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    causal: bool,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if q.device().is_cuda()
        && flash_attention_dtype_supported(q.dtype())
        && q.dim(3)? <= 256
        && q.dim(3)?.is_multiple_of(8)
        && k.dtype() == q.dtype()
        && v.dtype() == q.dtype()
    {
        // The CUDA kernel consumes (batch, seq, heads, head_dim) and natively
        // supports GQA when K/V have fewer heads than Q.
        let q = q.transpose(1, 2)?;
        let k = k.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;
        let output = candle_flash_attn::flash_attn(&q, &k, &v, scale as f32, causal)?;
        return Ok(Some(output.transpose(1, 2)?));
    }

    let _ = (q, k, v, scale, causal);
    Ok(None)
}

/// Single-row graph decode uses a device-side cumulative end with FlashAttention.
/// Only unsupported head widths and dtypes need a full-bucket mask.
#[cfg(feature = "cuda")]
pub(crate) fn dynamic_mask_positions(
    head_dim: usize,
    dtype: DType,
    capacity: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    if head_dim <= 256 && head_dim.is_multiple_of(8) && flash_attention_dtype_supported(dtype) {
        Ok(None)
    } else {
        Ok(Some(
            Tensor::arange(0u32, capacity as u32, device)?.reshape((1, 1, capacity))?,
        ))
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn dynamic_decode_mask(
    positions: Option<&Tensor>,
    ends: &Tensor,
    dtype: DType,
) -> Result<Option<Tensor>> {
    positions
        .map(|slots| {
            let end = ends.narrow(0, 1, 1)?.reshape((1, 1, 1))?;
            let fill = masked_score(dtype);
            slots
                .broadcast_lt(&end)?
                .to_dtype(dtype)?
                .affine(-fill, fill)?
                .unsqueeze(1)
        })
        .transpose()
}

#[cfg(feature = "cuda")]
pub(crate) fn dynamic_batch_decode_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    lengths: &Tensor,
    scaling: f64,
) -> Result<Tensor> {
    if !matches!(q.dim(3)?, 64 | 128 | 256) || !flash_attention_dtype_supported(q.dtype()) {
        let batch = q.dim(0)?;
        let ends = lengths.reshape((batch, 1, 1, 1))?;
        let slots = Tensor::arange(0u32, k.dim(2)? as u32, q.device())?.reshape((1, 1, 1, ()))?;
        let fill = masked_score(q.dtype());
        let mask = slots
            .broadcast_lt(&ends)?
            .to_dtype(q.dtype())?
            .affine(-fill, fill)?;
        let output = scaled_dot_product_attention_gqa(
            q,
            k,
            v,
            Some(&mask),
            scaling,
            false,
            q.dim(1)? / k.dim(1)?,
        )?;
        return output.broadcast_mul(&ends.gt(0u32)?.to_dtype(q.dtype())?);
    }
    q.contiguous()?.apply_op3_no_bwd(
        k,
        v,
        &super::cuda::dynamic_kv::FlashDecodeGqa {
            lengths,
            scale: scaling as f32,
        },
    )
}

#[cfg(feature = "cuda")]
pub(crate) fn dynamic_decode_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    query_lengths: &Tensor,
    kv_lengths: &Tensor,
    mask: Option<&Tensor>,
    scaling: f64,
) -> Result<Tensor> {
    if let Some(mask) = mask {
        return scaled_dot_product_attention_gqa(
            q,
            k,
            v,
            Some(mask),
            scaling,
            false,
            q.dim(1)? / k.dim(1)?,
        );
    }
    if q.dim(2)? == 1 {
        return dynamic_batch_decode_attention(q, k, v, &kv_lengths.narrow(0, 1, 1)?, scaling);
    }
    let as_tokens = |x: &Tensor| x.squeeze(0)?.transpose(0, 1);
    let query_len = q.dim(2)?;
    candle_flash_attn::flash_attn_varlen(
        &as_tokens(q)?,
        &as_tokens(k)?,
        &as_tokens(v)?,
        query_lengths,
        kv_lengths,
        query_len,
        k.dim(2)?,
        scaling as f32,
        super::decoder_graph::decoder_attention_is_causal(query_len),
    )?
    .transpose(0, 1)?
    .unsqueeze(0)
}

/// Request-local reuse for HPD's eager verification/decode masks. Entries are
/// immutable and keyed by exact logical lengths, dtype and device, so cache
/// forks and rollbacks need no invalidation. Never pass these masks to an
/// otherwise unmasked flash/Metal path: an explicit mask changes dispatch.
pub(crate) struct CausalMaskCache {
    entries: VecDeque<Tensor>,
    bytes: usize,
    max_bytes: usize,
    max_entries: usize,
}

impl Default for CausalMaskCache {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            bytes: 0,
            max_bytes: 32 * 1024 * 1024,
            max_entries: 64,
        }
    }
}

impl CausalMaskCache {
    pub(crate) fn get(
        &mut self,
        query_len: usize,
        kv_len: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        if let Some(mask) = self.entries.iter().find(|mask| {
            mask.dims() == [1, 1, query_len, kv_len]
                && mask.dtype() == dtype
                && mask.device().same_device(device)
        }) {
            return Ok(mask.clone());
        }
        // Use exactly the uncached integer comparison and dtype conversion.
        // In particular, do not compare positions in BF16 or skip the zero
        // mask for a one-token query.
        let mask = create_causal_mask(query_len, kv_len, dtype, device)?;
        let bytes = mask.elem_count() * dtype.size_in_bytes();
        if bytes <= self.max_bytes && self.max_entries != 0 {
            while self.entries.len() >= self.max_entries || self.bytes + bytes > self.max_bytes {
                let old = self
                    .entries
                    .pop_front()
                    .expect("cache has an entry to evict");
                self.bytes -= old.elem_count() * old.dtype().size_in_bytes();
            }
            self.entries.push_back(mask.clone());
            self.bytes += bytes;
        }
        Ok(mask)
    }
}

/// Create a causal (lower-triangular) attention mask.
///
/// Queries are right-aligned with the KV sequence: query row `i` represents KV
/// position `kv_len - seq_len + i` and can attend through that position. This
/// requires `kv_len >= seq_len`.
/// The mask contains 0 for allowed positions and -inf for masked positions.
///
/// # Arguments
/// * `seq_len` - Query sequence length
/// * `kv_len` - Key/Value sequence length
/// * `dtype` - Data type for the mask tensor
/// * `device` - Device for the mask tensor
///
/// # Returns
/// Mask tensor of shape (1, 1, seq_len, kv_len)
pub fn create_causal_mask(
    seq_len: usize,
    kv_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    if kv_len < seq_len {
        candle_core::bail!(
            "causal mask requires right-aligned queries with kv_len ({kv_len}) >= seq_len ({seq_len})"
        )
    }
    on_compute_device(device, |compute_device| {
        let row_idx =
            Tensor::arange(0u32, seq_len as u32, compute_device)?.reshape((seq_len, 1))?;
        let col_idx = Tensor::arange(0u32, kv_len as u32, compute_device)?.reshape((1, kv_len))?;

        let offset = (kv_len - seq_len) as u32;
        // Condition: col <= row + offset
        // Keep this comparison in integer space. BF16 cannot distinguish
        // adjacent absolute positions once a document context grows beyond
        // 256 tokens, which would let verification queries see future draft
        // tokens and invalidate speculative decoding.
        let row_limit = row_idx.broadcast_add(&Tensor::new(offset, compute_device)?)?;
        let mask_cond = col_idx.broadcast_le(&row_limit)?;

        let zero = Tensor::new(0f32, compute_device)?
            .to_dtype(dtype)?
            .broadcast_as(mask_cond.shape())?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, compute_device)?
            .to_dtype(dtype)?
            .broadcast_as(mask_cond.shape())?;

        mask_cond
            .where_cond(&zero, &neg_inf)?
            .reshape((1, 1, seq_len, kv_len))
    })
}

/// Create a padding mask from sequence lengths.
///
/// # Arguments
/// * `seq_lens` - Sequence lengths for each batch item
/// * `max_len` - Maximum sequence length
/// * `dtype` - Data type for the mask tensor
/// * `device` - Device for the mask tensor
///
/// # Returns
/// Mask tensor of shape (batch, 1, 1, max_len)
pub fn create_padding_mask(
    seq_lens: &[usize],
    max_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let batch_size = seq_lens.len();

    on_compute_device(device, |compute_device| {
        // (B, 1, 1, 1) — compare in U32 before casting to `dtype` so BF16/F16
        // integer rounding above 256 cannot shift padding boundaries.
        let lens_tensor = Tensor::from_vec(
            seq_lens.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            (batch_size, 1, 1, 1),
            compute_device,
        )?;

        // (1, 1, 1, max_len)
        let pos_tensor =
            Tensor::arange(0u32, max_len as u32, compute_device)?.reshape((1, 1, 1, max_len))?;

        // Mask: pos < len -> 0, else -inf
        let mask_cond = pos_tensor.broadcast_lt(&lens_tensor)?;

        let zero = Tensor::new(0f32, compute_device)?
            .to_dtype(dtype)?
            .broadcast_as(mask_cond.shape())?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, compute_device)?
            .to_dtype(dtype)?
            .broadcast_as(mask_cond.shape())?;

        mask_cond.where_cond(&zero, &neg_inf)
    })
}

/// Combine causal and padding masks.
///
/// # Arguments
/// * `causal_mask` - Causal mask (1, 1, seq_len, kv_len)
/// * `padding_mask` - Padding mask (batch, 1, 1, kv_len)
///
/// # Returns
/// Combined mask (batch, 1, seq_len, kv_len)
pub fn combine_masks(causal_mask: &Tensor, padding_mask: &Tensor) -> Result<Tensor> {
    causal_mask.broadcast_add(padding_mask)
}

/// Flattens per-row decode positions into the buffer a `(axes, batch, 1)` MRoPE
/// position tensor expects.
///
/// The buffer is axis-major: every row's position for axis 0, then axis 1, and
/// so on. Writing it batch-major (`[p0, p0, p0, p1, ...]`) transposes the tensor
/// and hands each row another row's positions. The two layouts coincide at
/// `batch_size == 1`, so the mistake stays invisible until a real batch.
#[allow(dead_code)]
pub(crate) fn decode_position_buffer(positions: &[i64], axes: usize) -> Vec<i64> {
    (0..axes).flat_map(|_| positions.iter().copied()).collect()
}

/// Additive "cannot attend" fill: very negative, but finite in `dtype` with room
/// left to absorb attention logits before the softmax.
///
/// F16 tops out at 65504, so the value used for wider dtypes saturates to -inf
/// there — which is exactly the all-masked-row NaN a finite fill exists to
/// avoid. Staying well inside the range also keeps `score + fill` finite.
pub(crate) fn masked_score(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => -1e4,
        _ => -1e9,
    }
}

/// Create a left-padding mask for batched sequences (right-aligned, standard for
/// autoregressive generation).
///
/// Returns a `(batch, 1, 1, max_len)` mask where left-padded positions
/// (`j < max_len - seq_len`) are strongly negative and valid positions are `0`.
/// With `seq_lens = [3, 5]` and `max_len = 5`, item 0 is `[m, m, 0, 0, 0]`.
///
/// Every `seq_lens` entry must be `<= max_len`; a longer entry is an error
/// (rather than silently being treated as unpadded).
pub fn create_left_padding_mask(
    seq_lens: &[usize],
    max_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let batch_size = seq_lens.len();
    if let Some(&len) = seq_lens.iter().find(|&&len| len > max_len) {
        candle_core::bail!(
            "create_left_padding_mask: sequence length {len} exceeds max_len {max_len}"
        );
    }

    on_compute_device(device, |compute_device| {
        // Keep the comparison in integer space, like the causal mask: BF16
        // cannot represent ~1500-scale lengths exactly (8-bit mantissa), so
        // computing `max_len - len` in the mask dtype rounds pad lengths by
        // up to ±16 positions and spuriously masks real prefix tokens of
        // unequal-length batches.
        // pad_len: (B, 1, 1, 1), already the difference in u32.
        let pad_len = Tensor::from_vec(
            seq_lens
                .iter()
                .map(|&len| max_len.saturating_sub(len) as u32)
                .collect::<Vec<_>>(),
            (batch_size, 1, 1, 1),
            compute_device,
        )?;

        // pos: (1, 1, 1, max_len)
        let pos_tensor =
            Tensor::arange(0u32, max_len as u32, compute_device)?.reshape((1, 1, 1, max_len))?;

        // Mask: pos < pad_len -> suppressed, else 0
        let mask_cond = pos_tensor.broadcast_lt(&pad_len)?;

        let zero = Tensor::new(0f32, compute_device)?
            .to_dtype(dtype)?
            .broadcast_as(mask_cond.shape())?;
        // Finite, not -inf: with the causal mask a query inside the padding
        // region reaches only padding keys, so -inf makes the row all -inf and
        // its softmax NaN, which `0 * NaN` then spreads everywhere.
        let masked = Tensor::new(masked_score(dtype) as f32, compute_device)?
            .to_dtype(dtype)?
            .broadcast_as(mask_cond.shape())?;

        // if pos < pad_len (padded region), suppress
        mask_cond.where_cond(&masked, &zero)
    })
}

/// Builds the per-step decode attention mask for a left-padded batch.
///
/// Masks out the leading `pad_lens[i]` padding positions of each row so the new
/// token never attends to padding KV (which would corrupt unequal-length
/// batches). Returns a `(batch, 1, 1, kv_len)` additive mask (`0` attendable, a
/// large negative for padding); a no-op when there is no padding.
///
/// Every `pad_lens` entry must be `< kv_len`: `kv_len` includes the current
/// token, so `pad_len >= kv_len` would mask every position of the row and
/// degenerate the softmax to NaN — an error, not a mask.
pub fn create_generation_mask(
    pad_lens: &[usize],
    kv_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let batch_size = pad_lens.len();
    if let Some(&pad) = pad_lens.iter().find(|&&pad| pad >= kv_len) {
        candle_core::bail!(
            "create_generation_mask: pad_len {pad} leaves no attendable position in kv_len {kv_len}"
        );
    }

    on_compute_device(device, |compute_device| {
        // Integer-space comparison, matching `create_left_padding_mask`:
        // float dtypes round kv-scale positions and shift the mask.
        // pad_lens as tensor: (batch, 1, 1, 1)
        let pad_lens_tensor = Tensor::from_vec(
            pad_lens.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            (batch_size, 1, 1, 1),
            compute_device,
        )?;

        // Position indices: (1, 1, 1, kv_len)
        let pos_tensor =
            Tensor::arange(0u32, kv_len as u32, compute_device)?.reshape((1, 1, 1, kv_len))?;

        // Mask condition: pos < pad_len -> masked (large negative value)
        let mask_cond = pos_tensor.broadcast_lt(&pad_lens_tensor)?;

        let zero = Tensor::zeros(mask_cond.shape(), dtype, compute_device)?;
        // Large negative rather than -inf, and finite in every dtype.
        let mask_value = Tensor::full(
            masked_score(dtype) as f32,
            mask_cond.shape(),
            compute_device,
        )?
        .to_dtype(dtype)?;

        mask_cond.where_cond(&mask_value, &zero)
    })
}

/// Avoid materializing an all-zero decode mask when every prompt in a batch
/// has the same length. Besides saving an allocation, `None` lets Metal select
/// its fused single-token GQA kernel.
#[allow(dead_code)]
pub(crate) fn create_generation_mask_if_needed(
    pad_lens: &[usize],
    kv_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    if pad_lens.iter().all(|&len| len == 0) {
        Ok(None)
    } else {
        create_generation_mask(pad_lens, kv_len, dtype, device).map(Some)
    }
}

/// Request-local decode mask: padding stays fixed while attendable KV grows.
/// The backing tensor grows geometrically; each step only takes a logical view.
/// Eager attention broadcasts that strided view directly, without repacking it.
pub(crate) struct GenerationMask {
    pad_lens: Vec<usize>,
    dtype: DType,
    device: Device,
    storage: Option<Tensor>,
    capacity: usize,
}

impl GenerationMask {
    pub(crate) fn new(pad_lens: Vec<usize>, dtype: DType, device: &Device) -> Self {
        Self {
            pad_lens,
            dtype,
            device: device.clone(),
            storage: None,
            capacity: 0,
        }
    }

    pub(crate) fn view(&mut self, kv_len: usize) -> Result<Option<Tensor>> {
        if self.pad_lens.iter().all(|&pad| pad == 0) {
            return Ok(None);
        }
        // Validate the logical length, not the larger backing allocation.
        if let Some(&pad) = self.pad_lens.iter().find(|&&pad| pad >= kv_len) {
            candle_core::bail!(
                "create_generation_mask: pad_len {pad} leaves no attendable position in kv_len {kv_len}"
            );
        }
        if kv_len > self.capacity {
            let capacity = kv_len
                .checked_next_power_of_two()
                .filter(|&n| n <= u32::MAX as usize)
                .unwrap_or(kv_len);
            // Preserve the integer comparison and dtype casts of the original
            // mask builder; every newly available key is already zero-filled.
            let storage =
                create_generation_mask(&self.pad_lens, capacity, self.dtype, &self.device)?;
            self.storage = Some(storage);
            self.capacity = capacity;
        }
        self.storage
            .as_ref()
            .expect("allocated decode mask")
            .narrow(D::Minus1, 0, kv_len)
            .map(Some)
    }
}

// Rotary Positional Embedding (RoPE)

/// Unified Rotary Positional Embedding supporting single-axis RoPE, MRoPE
/// (3-axis text/height/width, PaddleOCR-VL), and XDRoPE (configurable `num_dims`,
/// HunyuanOCR). All variants share one `Dynamic` representation parameterized by
/// `num_dims`; constructors pick the right value per model family.
#[derive(Debug, Clone)]
pub enum RotaryEmbedding {
    /// Dynamic computation from inverse frequencies (used by PaddleOCR-VL, HunyuanOCR).
    /// Supports multi-axis position encoding.
    Dynamic {
        inv_freq: Tensor,
        /// Number of position dimensions (1 for standard, 3 for MRoPE/XDRoPE)
        num_dims: usize,
    },
}

impl RotaryEmbedding {
    /// Create a dynamic single-axis RoPE computed on-the-fly from position IDs
    /// (suitable for variable-length sequences).
    ///
    /// `head_dim` must be even; `rope_theta` is the base frequency (typically 10000.0).
    pub fn new_dynamic(
        head_dim: usize,
        rope_theta: f64,
        device: &Device,
    ) -> std::result::Result<Self, Error> {
        Self::new_multi_axis(head_dim, rope_theta, 1, device)
    }

    /// Create a multi-axis RoPE (MRoPE/XDRoPE) with `num_dims` position
    /// dimensions (1 = standard, 3 = MRoPE text/height/width).
    ///
    /// `head_dim` must be even; `rope_theta` is the base frequency (typically 10000.0).
    pub fn new_multi_axis(
        head_dim: usize,
        rope_theta: f64,
        num_dims: usize,
        device: &Device,
    ) -> std::result::Result<Self, Error> {
        if num_dims == 0 {
            return Err(Error::Config {
                message: "RotaryEmbedding: num_dims must be > 0".to_string(),
            });
        }
        if !head_dim.is_multiple_of(2) {
            return Err(Error::Config {
                message: format!("RotaryEmbedding: head_dim must be even, got {head_dim}"),
            });
        }
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in (0..head_dim).step_by(2) {
            let v = 1f64 / rope_theta.powf(i as f64 / head_dim as f64);
            inv_freq.push(v as f32);
        }
        let inv_freq = Tensor::from_vec(inv_freq, (half,), device).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "RotaryEmbedding: failed to create inv_freq tensor",
                e,
            )
        })?;
        Ok(Self::Dynamic { inv_freq, num_dims })
    }

    /// Forward pass for multi-axis RoPE.
    ///
    /// Computes cos/sin from position IDs dynamically. Supports multi-dimensional
    /// position encoding.
    ///
    /// # Arguments
    /// * `position_ids` - Position tensor, shape: (num_dims, batch, seq)
    /// * `dtype` - Target data type for output
    ///
    /// # Returns
    /// Tuple of (cos, sin) tensors, shape: (num_dims, batch, seq, head_dim)
    pub fn forward_multi_axis(
        &self,
        position_ids: &Tensor,
        dtype: DType,
    ) -> std::result::Result<(Tensor, Tensor), Error> {
        match self {
            Self::Dynamic { inv_freq, num_dims } => {
                let dims = position_ids.dims();
                if dims.len() != 3 || dims[0] != *num_dims {
                    return Err(Error::InvalidInput {
                        message: format!(
                            "RotaryEmbedding: expected position_ids shape ({}, B, S), got {:?}",
                            num_dims, dims
                        ),
                    });
                }

                let position_ids = position_ids.to_dtype(DType::F32).map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        format!("RotaryEmbedding: position_ids cast to f32 failed (dims {dims:?})"),
                        e,
                    )
                })?;

                let inv_len = inv_freq.dims1().map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        "RotaryEmbedding: inv_freq dims1 failed",
                        e,
                    )
                })?;
                let inv = inv_freq
                    .reshape((1usize, 1usize, 1usize, inv_len))
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: inv_freq reshape failed",
                            e,
                        )
                    })?;

                let freqs = position_ids
                    .unsqueeze(3)
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: position_ids unsqueeze failed",
                            e,
                        )
                    })?
                    .broadcast_mul(&inv)
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: rotary freqs multiply failed",
                            e,
                        )
                    })?;

                let emb = Tensor::cat(&[&freqs, &freqs], D::Minus1).map_err(|e| {
                    candle_to_ocr_processing(
                        crate::error::ProcessingStage::TensorOperation,
                        "RotaryEmbedding: rotary emb cat failed",
                        e,
                    )
                })?;

                let cos = emb
                    .cos()
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: rotary cos failed",
                            e,
                        )
                    })?
                    .to_dtype(dtype)
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: rotary cos cast failed",
                            e,
                        )
                    })?;

                let sin = emb
                    .sin()
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: rotary sin failed",
                            e,
                        )
                    })?
                    .to_dtype(dtype)
                    .map_err(|e| {
                        candle_to_ocr_processing(
                            crate::error::ProcessingStage::TensorOperation,
                            "RotaryEmbedding: rotary sin cast failed",
                            e,
                        )
                    })?;
                Ok((cos, sin))
            }
        }
    }
}

/// Repeat KV heads for Grouped Query Attention (GQA).
///
/// When num_heads > num_kv_heads, the KV heads need to be repeated
/// to match the number of query heads.
///
/// # Arguments
/// * `x` - Input tensor: (batch, num_kv_heads, seq, head_dim)
/// * `n_rep` - Number of times to repeat each KV head
///
/// # Returns
/// Output tensor: (batch, num_kv_heads * n_rep, seq, head_dim)
pub fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (batch, num_kv_heads, seq_len, head_dim) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((batch, num_kv_heads, n_rep, seq_len, head_dim))?
        .reshape((batch, num_kv_heads * n_rep, seq_len, head_dim))
}

/// Select and combine RoPE sections for multi-axis encoding (MRoPE 3-axis,
/// XDRoPE 4-axis): different `head_dim` sections take different position
/// dimensions, encoding spatial (height, width) and temporal positions separately.
///
/// `cos_or_sin` is `(num_dims, batch, seq, head_dim)`, `rope_section` sums to
/// `head_dim/2`; returns `(batch, 1, seq, head_dim)`.
///
/// # Example
/// MRoPE with `rope_section=[16, 24, 24]`, `head_dim=128`: sections double to
/// `[16, 24, 24, 16, 24, 24]`, each picking dim `i % 3`, concatenated along `head_dim`.
pub fn select_rope_sections(
    cos_or_sin: &Tensor,
    rope_section: &[usize],
    num_dims: usize,
) -> std::result::Result<Tensor, Error> {
    if rope_section.is_empty() {
        return Err(Error::Config {
            message: "rope_section is empty".to_string(),
        });
    }

    let dims = cos_or_sin.dims();
    let head_dim = dims.get(3).copied().unwrap_or(0);
    let section_sum: usize = rope_section.iter().sum();
    if section_sum * 2 != head_dim {
        return Err(Error::Config {
            message: format!(
                "rope_section sum ({}) * 2 != head_dim ({})",
                section_sum, head_dim
            ),
        });
    }

    if num_dims == 0 {
        return Err(Error::InvalidInput {
            message: "select_rope_sections: num_dims must be > 0".to_string(),
        });
    }

    let actual_dims = dims.first().copied().unwrap_or(0);
    if actual_dims != num_dims {
        return Err(Error::InvalidInput {
            message: format!(
                "rope tensor has {} dims, expected {}",
                actual_dims, num_dims
            ),
        });
    }

    // Double the sections: [a, b, c] -> [a, b, c, a, b, c]
    let doubled_sections: Vec<usize> = rope_section
        .iter()
        .chain(rope_section.iter())
        .copied()
        .collect();

    let mut offset = 0usize;
    let mut chunks: Vec<Tensor> = Vec::with_capacity(doubled_sections.len());
    for (i, &sec) in doubled_sections.iter().enumerate() {
        let next = offset + sec;
        let seg = cos_or_sin.i((.., .., .., offset..next)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!(
                    "rope slice failed at chunk {} (offset {}..{})",
                    i, offset, next
                ),
                e,
            )
        })?;
        let picked = seg.i((i % num_dims, .., .., ..)).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                format!("rope pick failed at chunk {} (dim {})", i, i % num_dims),
                e,
            )
        })?;
        chunks.push(picked);
        offset = next;
    }

    let refs: Vec<&Tensor> = chunks.iter().collect();
    let cat = Tensor::cat(&refs, D::Minus1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "rope cat failed",
            e,
        )
    })?;
    cat.unsqueeze(1).map_err(|e| {
        candle_to_ocr_processing(
            crate::error::ProcessingStage::TensorOperation,
            "rope unsqueeze failed",
            e,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn deepseek_equal_head_vector_and_two_pass_match_eager() -> Result<()> {
        let device = Device::new_metal(0)?;
        for dtype in [DType::BF16, DType::F16] {
            for len in [83, 1025] {
                let tensor = |seq, offset| {
                    let values: Vec<f32> = (0..4 * seq * 128)
                        .map(|i| (((i * 17 + offset) % 131) as f32 - 65.) / 59.)
                        .collect();
                    Tensor::from_vec(values, (1, 4, seq, 128), &device)?.to_dtype(dtype)
                };
                let (q, k, v) = (tensor(1, 7)?, tensor(len, 29)?, tensor(len, 3)?);
                let scale = 1. / 128f64.sqrt();
                let fused = try_metal_sdpa(&q, &k, &v, None, scale, true, true)?
                    .expect("Metal decode SDPA");
                let actual = scaled_dot_product_attention_gqa(&q, &k, &v, None, scale, true, 1)?;
                let eager = scaled_dot_product_attention(&q, &k, &v, None, scale, true)?;
                assert_eq!(max_abs_diff(&fused, &actual)?, 0.);
                let error = max_abs_diff(&eager, &actual)?;
                assert!(
                    error <= if dtype == DType::BF16 { 0.008 } else { 0.001 },
                    "DeepSeek decode {dtype:?} kv={len} max_abs={error}"
                );
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_global_vision_attention_matches_chunked_reference() -> Result<()> {
        use crate::runtime::metal::offset_fixture;

        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        for (dim, dtype) in [
            (64, DType::BF16),
            (72, DType::F16),
            (80, DType::F32),
            (48, DType::F32),
        ] {
            for len in [257, 278] {
                let tensor = |seed| {
                    offset_fixture((2, len, 3, dim), dtype, |i| {
                        ((i * 31 + seed) % 257) as f32 / 128. - 1.
                    })?
                    .transpose(1, 2)
                };
                let (q, k, v) = (tensor(11usize)?, tensor(43usize)?, tensor(71usize)?);
                let scale = 1.0 / (dim as f64).sqrt();
                let eager = chunked_vision_attention(
                    &q.to_dtype(DType::F32)?.contiguous()?,
                    &k.to_dtype(DType::F32)?.contiguous()?,
                    &v.to_dtype(DType::F32)?.contiguous()?,
                    scale,
                    31,
                )?;
                let (q, k, v) = (
                    q.to_device(&device)?,
                    k.to_device(&device)?,
                    v.to_device(&device)?,
                );
                assert_eq!(q.layout().start_offset(), 1);
                assert_eq!(
                    try_fused_sdpa(&q, &k, &v, None, scale, false)?.is_some(),
                    dim != 48
                );
                let actual = global_vision_attention(&q, &k, &v)?;
                let old = chunked_vision_attention(
                    &contiguous_vision_heads(&q)?,
                    &contiguous_vision_heads(&k)?,
                    &contiguous_vision_heads(&v)?,
                    scale,
                    256,
                )?;
                assert!(
                    f32_bits(&actual)? == f32_bits(&old)?,
                    "head width {dim}, length {len}, max drift {}",
                    max_abs_diff(&actual, &old)?
                );
                let tolerance = match dtype {
                    DType::BF16 => 0.008,
                    DType::F16 => 0.002,
                    _ => 2e-5,
                };
                assert!(max_abs_diff(&actual.to_device(&Device::Cpu)?, &eager)? < tolerance);
            }
        }
        // The full kernel has no last-axis stride parameter.
        let strided = offset_fixture((1, 2, 64, 37), DType::F16, |i| (i % 53) as f32 / 32.)?
            .transpose(2, 3)?
            .to_device(&device)?;
        assert!(try_fused_sdpa(&strided, &strided, &strided, None, 0.125, false)?.is_none());
        let packed = contiguous_vision_heads(&strided)?;
        assert!(
            f32_bits(&global_vision_attention(&strided, &strided, &strided)?)?
                == f32_bits(&global_vision_attention(&packed, &packed, &packed)?)?
        );
        device.synchronize()
    }

    fn check_gqa_cache_views(device: &Device, dtype: DType) -> Result<()> {
        let (batch, groups, len, cap, dim) = (2, 3, 7, 13, 16);
        let tensor = |shape: (usize, usize, usize, usize), seed: usize| {
            let values = (0..shape.0 * shape.1 * shape.2 * shape.3)
                .map(|i| ((i * 37 + seed) % 101) as f32 / 51.0 - 1.0)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, shape, device)?.to_dtype(dtype)
        };
        for heads in [1, 2, 4] {
            for queries in [1, 3] {
                let q = tensor((batch, heads * groups, queries, dim), 7)?;
                let k = tensor((batch, heads, cap, dim), 19)?.narrow(2, 0, len)?;
                let v = tensor((batch, heads, cap, dim), 43)?.narrow(2, 0, len)?;
                let (k, v) = if heads == 2 && queries == 3 {
                    (k.transpose(0, 1)?, v.transpose(0, 1)?)
                } else {
                    (k, v)
                };
                assert!(!k.is_contiguous());
                let mask = create_causal_mask(queries, len, dtype, device)?;
                for mask in [None, Some(&mask)] {
                    let old_q = q.reshape((batch * heads, groups * queries, dim))?;
                    let old_k = k.reshape((batch * heads, len, dim))?.transpose(1, 2)?;
                    let scores = (old_q.matmul(&old_k)? * 0.25)?.reshape((
                        batch,
                        heads * groups,
                        queries,
                        len,
                    ))?;
                    let scores = match mask {
                        Some(m) => scores.broadcast_add(m)?,
                        None => scores,
                    };
                    let weights = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                        .to_dtype(dtype)?
                        .reshape((batch * heads, groups * queries, len))?;
                    let expected = weights.matmul(&v.reshape((batch * heads, len, dim))?)?;
                    let actual =
                        scaled_dot_product_attention_gqa(&q, &k, &v, mask, 0.25, false, groups)?;
                    assert_eq!(f32_bits(&actual)?, f32_bits(&expected)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gqa_cache_views_match_flattened_history_bits() -> Result<()> {
        check_gqa_cache_views(&Device::Cpu, DType::F32)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gqa_cache_views_match_flattened_history_bits() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        check_gqa_cache_views(&device, DType::F32)?;
        check_gqa_cache_views(&device, DType::BF16)
    }

    #[test]
    fn sdpa_gqa_chunked_and_segmented_parity() -> Result<()> {
        assert!(flash_attention_dtype_supported(DType::F16));
        assert!(flash_attention_dtype_supported(DType::BF16));
        assert!(!flash_attention_dtype_supported(DType::F32));

        let device = Device::Cpu;
        let scale = 1.0 / 8f64.sqrt();
        let q = Tensor::randn(0f32, 1., (1, 2, 7, 8), &device)?;
        let k = Tensor::randn(0f32, 1., (1, 2, 5, 8), &device)?;
        let v = Tensor::randn(0f32, 1., (1, 2, 5, 8), &device)?;
        assert_eq!(repeat_kv(&k, 1)?.dims(), &[1, 2, 5, 8]);
        assert_eq!(repeat_kv(&k, 2)?.dims(), &[1, 4, 5, 8]);

        let eager = scaled_dot_product_attention(&q, &k, &v, None, scale, false)?;
        let chunked = chunked_vision_attention(&q, &k, &v, scale, 3)?;
        assert!(max_abs_diff(&eager, &chunked)? < 1e-6);

        let q = Tensor::randn(0f32, 1., (1, 4, 3, 8), &device)?;
        let prefix_k = Tensor::randn(0f32, 1., (1, 2, 5, 8), &device)?;
        let prefix_v = Tensor::randn(0f32, 1., (1, 2, 5, 8), &device)?;
        let tail_k = Tensor::randn(0f32, 1., (1, 2, 3, 8), &device)?;
        let tail_v = Tensor::randn(0f32, 1., (1, 2, 3, 8), &device)?;
        let full_k = Tensor::cat(&[&prefix_k, &tail_k], 2)?;
        let full_v = Tensor::cat(&[&prefix_v, &tail_v], 2)?;
        let mask = CausalMaskCache::default().get(3, 8, DType::F32, &device)?;

        let repeated = scaled_dot_product_attention(
            &q,
            &repeat_kv(&full_k, 2)?,
            &repeat_kv(&full_v, 2)?,
            Some(&mask),
            scale,
            false,
        )?;
        let grouped = scaled_dot_product_attention_gqa(&q, &full_k, &full_v, None, scale, true, 2)?;
        assert!(max_abs_diff(&repeated, &grouped)? < 1e-5);

        let segmented = segmented_scaled_dot_product_attention_gqa(
            &q,
            &[(&prefix_k, &prefix_v), (&tail_k, &tail_v)],
            None,
            scale,
            true,
            2,
        )?;
        let cached = segmented_scaled_dot_product_attention_gqa(
            &q,
            &[(&prefix_k, &prefix_v), (&tail_k, &tail_v)],
            Some(&mask),
            scale,
            true,
            2,
        )?;
        assert_eq!(f32_bits(&cached)?, f32_bits(&segmented)?);
        assert!(max_abs_diff(&grouped, &segmented)? < 1e-5);

        let incomplete_mask = Tensor::zeros((1, 1, 3, 3), DType::F32, &device)?;
        let err = segmented_scaled_dot_product_attention_gqa(
            &q,
            &[(&prefix_k, &prefix_v), (&tail_k, &tail_v)],
            Some(&incomplete_mask),
            scale,
            false,
            2,
        )
        .unwrap_err();
        assert!(err.to_string().contains("expected 8 across all segments"));
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_sdpa_gqa_and_fallback_parity() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let f16 = |shape: (usize, usize, usize, usize)| {
            Tensor::randn(0f32, 1f32, shape, &device)?.to_dtype(DType::F16)
        };
        let check_gqa = |q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>| -> Result<()> {
            let fused = scaled_dot_product_attention_gqa(q, k, v, mask, 0.125, false, 2)?;
            let rep = scaled_dot_product_attention(
                q,
                &repeat_kv(k, 2)?.contiguous()?,
                &repeat_kv(v, 2)?.contiguous()?,
                mask,
                0.125,
                false,
            )?;
            assert!(max_abs_diff(&fused, &rep)? <= 0.01);
            Ok(())
        };
        let mask = create_causal_mask(16, 16, DType::F16, &device)?;
        check_gqa(
            &f16((1, 4, 16, 64))?,
            &f16((1, 2, 16, 64))?,
            &f16((1, 2, 16, 64))?,
            Some(&mask),
        )?;
        check_gqa(
            &f16((1, 4, 1, 64))?,
            &f16((1, 2, 32, 64))?,
            &f16((1, 2, 32, 64))?,
            None,
        )?;
        let (qb, kb, vb) = (
            f16((2, 4, 1, 64))?,
            f16((2, 2, 32, 64))?,
            f16((2, 2, 32, 64))?,
        );
        assert!(try_metal_sdpa(&qb, &kb, &vb, None, 0.125, false, true)?.is_some());
        check_gqa(&qb, &kb, &vb, None)?;

        let mut mv = vec![0f32; 64];
        mv[..16].fill(f32::NEG_INFINITY);
        mv[32..40].fill(f32::NEG_INFINITY);
        let dmask = Tensor::from_vec(mv, (2, 1, 1, 32), &device)?.to_dtype(DType::F16)?;
        assert!(try_metal_sdpa(&qb, &kb, &vb, Some(&dmask), 0.125, false, true)?.is_none());
        check_gqa(&qb, &kb, &vb, Some(&dmask))?;

        let (qu, ku, vu) = (
            f16((1, 4, 3, 48))?,
            f16((1, 2, 3, 48))?,
            f16((1, 2, 3, 48))?,
        );
        assert!(try_metal_sdpa(&qu, &ku, &vu, None, 0.125, false, true)?.is_none());
        scaled_dot_product_attention_gqa(&qu, &ku, &vu, None, 0.125, false, 2)?;
        assert!(
            try_metal_sdpa(
                &f16((1, 4, 8, 64))?,
                &f16((1, 2, 8, 64))?,
                &f16((1, 2, 8, 64))?,
                None,
                0.125,
                false,
                false
            )?
            .is_none()
        );
        let (ql, kl, vl) = (
            f16((1, 2, 8, 64))?,
            f16((1, 2, 3, 64))?,
            f16((1, 2, 3, 64))?,
        );
        assert!(try_metal_sdpa(&ql, &kl, &vl, None, 0.125, true, false)?.is_none());
        assert!(scaled_dot_product_attention(&ql, &kl, &vl, None, 0.125, true).is_err());
        Ok(())
    }

    #[test]
    fn causal_mask_cache_and_long_bf16_precision() -> Result<()> {
        let device = Device::Cpu;
        let mut cache = CausalMaskCache {
            max_bytes: 4096,
            max_entries: 2,
            ..Default::default()
        };
        for (q, kv, dtype) in [
            (3, 257, DType::F32),
            (3, 258, DType::F32),
            (1, 9, DType::F32),
            (3, 258, DType::BF16),
            (1, 8, DType::F32),
            (3, 257, DType::F32),
            (3, 1000, DType::F32),
        ] {
            let mask = cache.get(q, kv, dtype, &device)?;
            let values = mask.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(values.len(), q * kv);
            for (i, value) in values.iter().enumerate() {
                let expected = if i % kv <= kv - q + i / kv {
                    0f32
                } else {
                    f32::NEG_INFINITY
                };
                assert_eq!(value.to_bits(), expected.to_bits());
            }
            if q * kv * dtype.size_in_bytes() <= cache.max_bytes {
                assert_eq!(mask.id(), cache.get(q, kv, dtype, &device)?.id());
            }
            assert!(cache.entries.len() <= 2 && cache.bytes <= 4096);
        }
        assert!(cache.get(4, 3, DType::F32, &device).is_err());
        assert!(create_causal_mask(3, 2, DType::F32, &device).is_err());

        // Long-context BF16 causal mask must preserve adjacent diagonals.
        let (q_len, kv_len) = (16, 2048);
        let mask = create_causal_mask(q_len, kv_len, DType::BF16, &device)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for row in 0..q_len {
            let last_vis = kv_len - q_len + row;
            assert_eq!(mask[row * kv_len + last_vis], 0.0);
            if last_vis + 1 < kv_len {
                assert!(mask[row * kv_len + last_vis + 1] == f32::NEG_INFINITY);
            }
        }
        Ok(())
    }

    #[test]
    fn padding_masks_bf16_precision_finiteness_and_validation() -> Result<()> {
        let device = Device::Cpu;
        // Integer-space boundary check in BF16 (~1500 scale avoids rounding).
        let seq_lens = [1493usize, 1417, 1325];
        let max_len = 1493usize;
        let check_prefix = |t: Tensor, width: usize| -> Result<()> {
            let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (row, &len) in seq_lens.iter().enumerate() {
                let pad = max_len - len;
                for (pos, &v) in vals[row * width..(row + 1) * width].iter().enumerate() {
                    assert_eq!(v < 0.0, pos < pad, "row {row} pos {pos}");
                }
            }
            Ok(())
        };
        check_prefix(
            create_left_padding_mask(&seq_lens, max_len, DType::BF16, &device)?,
            max_len,
        )?;
        let pads: Vec<usize> = seq_lens.iter().map(|&l| max_len - l).collect();
        check_prefix(
            create_generation_mask(&pads, max_len + 64, DType::BF16, &device)?,
            max_len + 64,
        )?;

        // Right-padding mask and overlong validation.
        let rpad = create_padding_mask(&[3, 5], 5, DType::F32, &device)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(&rpad[0..3], &[0.0, 0.0, 0.0]);
        assert!(rpad[3].is_infinite() && rpad[4].is_infinite());
        assert_eq!(&rpad[5..10], &[0.0; 5]);
        assert!(create_left_padding_mask(&[3, 7], 5, DType::F32, &device).is_err());
        assert!(create_generation_mask(&[2, 9], 5, DType::F32, &device).is_err());
        assert!(create_generation_mask(&[5], 5, DType::F32, &device).is_err());

        // Left-padding stays finite across all dtypes and prevents softmax/SDPA NaNs.
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let combined = combine_masks(
                &create_causal_mask(6, 6, dtype, &device)?,
                &create_left_padding_mask(&[6, 4], 6, dtype, &device)?,
            )?;
            let row: Vec<f32> = combined.i((1, 0, 0))?.to_dtype(DType::F32)?.to_vec1()?;
            assert!(row.iter().any(|v| v.is_finite()), "{dtype:?}");
            let probs = candle_nn::ops::softmax_last_dim(&combined.to_dtype(DType::F32)?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(probs.iter().all(|v| v.is_finite()), "{dtype:?}");
        }
        let combined = combine_masks(
            &create_causal_mask(6, 6, DType::F32, &device)?,
            &create_left_padding_mask(&[6, 4], 6, DType::F32, &device)?,
        )?;
        let q = Tensor::randn(0f32, 1f32, (2, 2, 6, 8), &device)?;
        let out = scaled_dot_product_attention(&q, &q, &q, Some(&combined), 0.35, false)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(out.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn generation_mask_growth_and_axis_major_positions() -> Result<()> {
        let device = Device::Cpu;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let mut equal = GenerationMask::new(vec![0, 0, 0], dtype, &device);
            assert!(equal.view(32)?.is_none());
            let mut mask = GenerationMask::new(vec![3, 0, 1], dtype, &device);
            for kv_len in [4, 7, 8, 9, 16, 17, 2049] {
                let prev = mask.storage.as_ref().map(Tensor::id);
                let cap = mask.capacity;
                let actual = mask.view(kv_len)?.expect("unequal prompts need a mask");
                let expected = create_generation_mask(&[3, 0, 1], kv_len, dtype, &device)?;
                assert_eq!(f32_bits(&actual)?, f32_bits(&expected)?);
                if kv_len <= cap {
                    assert_eq!(mask.storage.as_ref().map(Tensor::id), prev);
                }
            }
        }
        let positions = vec![10i64, 20, 30];
        for axes in [3usize, 4] {
            let pos = Tensor::new(decode_position_buffer(&positions, axes), &device)?.reshape((
                axes,
                positions.len(),
                1,
            ))?;
            for axis in 0..axes {
                assert_eq!(pos.i(axis)?.flatten_all()?.to_vec1::<i64>()?, positions);
            }
        }
        Ok(())
    }

    #[test]
    fn rotary_embedding_shapes_and_validation() -> std::result::Result<(), Error> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new_dynamic(64, 10000.0, &device)?;
        let pos = Tensor::arange(0u32, 8u32, &device)
            .unwrap()
            .reshape((1, 1, 8))
            .unwrap();
        let (cos, sin) = rope.forward_multi_axis(&pos, DType::F32)?;
        assert_eq!(
            (cos.dims(), sin.dims()),
            (&[1, 1, 8, 64][..], &[1, 1, 8, 64][..])
        );

        let rope3 = RotaryEmbedding::new_multi_axis(128, 10000.0, 3, &device)?;
        let (cos, sin) = rope3.forward_multi_axis(
            &Tensor::zeros((3, 2, 16), DType::U32, &device).unwrap(),
            DType::F16,
        )?;
        assert_eq!(
            (cos.dims(), sin.dims(), cos.dtype()),
            (&[3, 2, 16, 128][..], &[3, 2, 16, 128][..], DType::F16)
        );
        assert!(RotaryEmbedding::new_multi_axis(63, 10000.0, 1, &device).is_err());
        assert!(RotaryEmbedding::new_multi_axis(64, 10000.0, 0, &device).is_err());
        assert!(
            rope3
                .forward_multi_axis(
                    &Tensor::zeros((2, 2, 16), DType::U32, &device).unwrap(),
                    DType::F32
                )
                .is_err()
        );
        // BF16 rounds integers > 256 (259 -> 260), so padding masks must compare in integer space.
        let mask = create_padding_mask(&[259], 264, DType::BF16, &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(mask[258], 0.0);
        assert_eq!(mask[259], f32::NEG_INFINITY);
        Ok(())
    }
}
