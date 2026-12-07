//! Shared tensor and rotary-embedding helpers.

use crate::api::error::{Error, ProcessingStage};
use crate::runtime::errors::candle_to_ocr_processing;
use candle_core::{D, DType, Device, IndexOp, Tensor};

pub fn vision_inv_freq(
    dim: usize,
    theta: f64,
    model_name: &str,
    device: &Device,
) -> Result<Tensor, Error> {
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|index| (1f64 / theta.powf(index as f64 / dim as f64)) as f32)
        .collect();
    Tensor::from_vec(inv_freq, (dim / 2,), device).map_err(|error| {
        candle_to_ocr_processing(
            ProcessingStage::TensorOperation,
            format!("{model_name}: vision inv_freq tensor failed"),
            error,
        )
    })
}

/// `gelu_pytorch_tanh` with F32 intermediates and one rounding for half-precision input, as
/// PyTorch computes it. Candle's BF16/F16 GELU rounds every intermediate step, which compounds
/// through deep vision towers.
pub(crate) fn gelu_tanh(xs: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(feature = "cuda")]
    if xs.device().is_cuda()
        && xs.dtype() == DType::BF16
        && xs.is_contiguous()
        && xs.elem_count() > 0
        && u32::try_from(xs.elem_count()).is_ok()
    {
        return xs.apply_op1_no_bwd(&crate::runtime::cuda::GeluTanhBf16);
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if xs.device().is_metal()
        && matches!(xs.dtype(), DType::F16 | DType::BF16)
        && xs.is_contiguous()
        && u32::try_from(xs.elem_count()).is_ok()
    {
        return xs.apply_op1_no_bwd(&super::metal::ops::GeluMetal::Tanh);
    }
    match xs.dtype() {
        DType::F16 | DType::BF16 => xs.to_dtype(DType::F32)?.gelu()?.to_dtype(xs.dtype()),
        _ => xs.gelu(),
    }
}

pub fn rotate_half(tensor: &Tensor) -> Result<Tensor, Error> {
    let dimension = tensor.dim(D::Minus1).map_err(|error| {
        candle_to_ocr_processing(ProcessingStage::TensorOperation, "rotate_half dim", error)
    })?;
    let half = dimension / 2;
    let first = tensor.narrow(D::Minus1, 0, half).map_err(|error| {
        candle_to_ocr_processing(ProcessingStage::TensorOperation, "rotate_half first", error)
    })?;
    let second = tensor
        .narrow(D::Minus1, half, dimension - half)
        .map_err(|error| {
            candle_to_ocr_processing(
                ProcessingStage::TensorOperation,
                "rotate_half second",
                error,
            )
        })?;
    let negative_second = second.neg().map_err(|error| {
        candle_to_ocr_processing(
            ProcessingStage::TensorOperation,
            "rotate_half negate",
            error,
        )
    })?;
    Tensor::cat(&[&negative_second, &first], D::Minus1).map_err(|error| {
        candle_to_ocr_processing(
            ProcessingStage::TensorOperation,
            "rotate_half concatenate",
            error,
        )
    })
}

fn rotary_err(model_name: &str, what: &str, error: candle_core::Error) -> Error {
    candle_to_ocr_processing(
        ProcessingStage::TensorOperation,
        format!("{model_name}: rotary {what} failed"),
        error,
    )
}

/// `x * cos + rotate_half(x) * sin` for `q` and `k`, computed in F32 and cast
/// back to each input's dtype: the shared F32 rotary of the Qwen-VL vision
/// towers (`apply_rotary_pos_emb_vision`) and HunyuanOCR's XDRoPE
/// (`apply_rotary_pos_emb_xdrope`).
///
/// `cos`/`sin` must already broadcast against `q`/`k`; they are cast to F32
/// too (a no-op when the caller prepared them in F32).
pub(crate) fn apply_rotary_f32(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    model_name: &str,
) -> Result<(Tensor, Tensor), Error> {
    let cos = cos
        .to_dtype(DType::F32)
        .map_err(|e| rotary_err(model_name, "cos cast", e))?;
    let sin = sin
        .to_dtype(DType::F32)
        .map_err(|e| rotary_err(model_name, "sin cast", e))?;
    let apply = |x: &Tensor, name: &str| -> Result<Tensor, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(result) = super::metal::ops::try_rotary_f32(x, &cos, &sin) {
            return result.map_err(|e| rotary_err(model_name, name, e));
        }
        let dtype = x.dtype();
        let x = x
            .to_dtype(DType::F32)
            .map_err(|e| rotary_err(model_name, &format!("{name} cast"), e))?;
        let rotated = rotate_half(&x)?;
        x.broadcast_mul(&cos)
            .and_then(|lhs| lhs.broadcast_add(&rotated.broadcast_mul(&sin)?))
            .and_then(|embedded| embedded.to_dtype(dtype))
            .map_err(|e| rotary_err(model_name, &format!("{name} apply"), e))
    };
    Ok((apply(q, "q")?, apply(k, "k")?))
}

/// Merge `[batch, heads, sequence, dim]` into the requested token-major shape.
pub(crate) fn merge_heads(
    x: &Tensor,
    shape: impl Into<candle_core::Shape>,
) -> candle_core::Result<Tensor> {
    let shape = shape.into();
    let transposed = x.transpose(1, 2)?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if !transposed.is_contiguous()
        && let Some(result) = super::metal::ops::try_merge_heads(x)
    {
        return result?.reshape(shape);
    }
    transposed.reshape(shape)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn unpack_vision_heads(packed: Tensor) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
    Ok((packed.get(0)?, packed.get(1)?, packed.get(2)?))
}

/// Apply vision RoPE to a freshly projected `[sequence, 3, heads, dim]` and
/// return contiguous Q, K and V in attention's `[1, heads, sequence, dim]` layout.
pub(crate) fn vision_qkv_rotary(
    qkv: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    model_name: &str,
) -> Result<(Tensor, Tensor, Tensor), Error> {
    let layout_err = |e| rotary_err(model_name, "vision QKV layout", e);
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if qkv.device().is_metal() {
        if let Some(result) = super::metal::ops::try_pack_qkv(qkv, Some((cos, sin)), None) {
            return result.and_then(unpack_vision_heads).map_err(layout_err);
        }
        // One permutation lays out all three projections for attention. The
        // Q/K slices are now contiguous inputs to the fused rotary kernel.
        let packed = qkv
            .permute((1, 2, 0, 3))
            .and_then(|x| super::attention::contiguous_vision_heads(&x))
            .map_err(layout_err)?;
        let head = |i| {
            packed
                .get(i)
                .and_then(|x| x.unsqueeze(0))
                .map_err(layout_err)
        };
        let (q, k) = apply_rotary_f32(&head(0)?, &head(1)?, cos, sin, model_name)?;
        return Ok((q, k, head(2)?));
    }

    let slice = |i: usize| qkv.i((.., i, .., ..)).map_err(layout_err);
    let (q, k) = apply_rotary_f32(
        &slice(0)?,
        &slice(1)?,
        &cos.unsqueeze(1).map_err(layout_err)?,
        &sin.unsqueeze(1).map_err(layout_err)?,
        model_name,
    )?;
    let heads = |x: Tensor| x.transpose(0, 1)?.unsqueeze(0)?.contiguous();
    Ok((
        heads(q).map_err(layout_err)?,
        heads(k).map_err(layout_err)?,
        heads(slice(2)?).map_err(layout_err)?,
    ))
}

/// One-axis inverse-frequency table for the 2D vision RoPE
/// (`VisionRotaryEmbedding(head_dim // 2)` in the Qwen-VL references).
#[derive(Debug, Clone)]
pub(crate) struct VisionRotaryEmbedding {
    inv_freq: Tensor,
    model_name: &'static str,
}

impl VisionRotaryEmbedding {
    pub(crate) fn new(
        dim: usize,
        theta: f64,
        model_name: &'static str,
        device: &Device,
    ) -> Result<Self, Error> {
        let inv_freq = vision_inv_freq(dim, theta, model_name, device)?;
        Ok(Self {
            inv_freq,
            model_name,
        })
    }

    /// F32 `(seqlen, dim / 2)` table of `position * inv_freq`.
    pub(crate) fn forward(&self, seqlen: usize, device: &Device) -> Result<Tensor, Error> {
        // arange is unsupported on Metal.
        crate::runtime::attention::on_compute_device(device, |compute_device| {
            let seq = Tensor::arange(0u32, seqlen as u32, compute_device)?.to_dtype(DType::F32)?;
            let inv = self
                .inv_freq
                .to_device(compute_device)?
                .to_dtype(DType::F32)?;
            seq.unsqueeze(1)?.matmul(&inv.unsqueeze(0)?)
        })
        .map_err(|e| rotary_err(self.model_name, "vision frequency table", e))
    }
}

/// Per-patch `(h, w)` rotary position ids in the merge-grouped order the
/// Qwen-VL patchifiers emit: merge blocks in raster order `(hb, wb)`, then
/// the `(h_inner, w_inner)` offsets inside each block, repeated per frame.
pub(crate) fn merge_grouped_positions(
    grid_thw: (usize, usize, usize),
    merge_size: usize,
    model_name: &str,
) -> Result<(Vec<u32>, Vec<u32>), Error> {
    let (grid_t, grid_h, grid_w) = grid_thw;
    if grid_t == 0
        || grid_h == 0
        || grid_w == 0
        || merge_size == 0
        || !grid_h.is_multiple_of(merge_size)
        || !grid_w.is_multiple_of(merge_size)
    {
        return Err(Error::InvalidInput {
            message: format!(
                "{model_name} invalid merge-grouped grid: grid={grid_thw:?}, merge={merge_size}"
            ),
        });
    }
    let num_patches = grid_t
        .checked_mul(grid_h)
        .and_then(|value| value.checked_mul(grid_w))
        .filter(|&value| u32::try_from(value).is_ok())
        .ok_or_else(|| Error::InvalidInput {
            message: format!("{model_name} merge-grouped patch count overflow"),
        })?;
    let mut hpos = Vec::with_capacity(num_patches);
    let mut wpos = Vec::with_capacity(num_patches);
    for _ in 0..grid_t {
        for hb in 0..grid_h / merge_size {
            for wb in 0..grid_w / merge_size {
                for h_inner in 0..merge_size {
                    for w_inner in 0..merge_size {
                        hpos.push((hb * merge_size + h_inner) as u32);
                        wpos.push((wb * merge_size + w_inner) as u32);
                    }
                }
            }
        }
    }
    Ok((hpos, wpos))
}

/// `(cos, sin)` of shape `(patches, head_dim)` for the 2D vision RoPE:
/// gather the frequency table at each patch's `(h, w)` id, concatenate the
/// two axes, then double for `rotate_half` (`emb = cat(rot, rot)`).
pub(crate) fn vision_rotary_cos_sin(
    frequency_table: &Tensor,
    hpos: &[u32],
    wpos: &[u32],
    model_name: &str,
    device: &Device,
) -> Result<(Tensor, Tensor), Error> {
    let gather = |ids: &[u32]| -> Result<Tensor, Error> {
        Tensor::from_slice(ids, ids.len(), device)
            .and_then(|ids| frequency_table.index_select(&ids, 0))
            .map_err(|e| rotary_err(model_name, "vision position gather", e))
    };
    let rotary = Tensor::cat(&[&gather(hpos)?, &gather(wpos)?], D::Minus1)
        .map_err(|e| rotary_err(model_name, "vision axes cat", e))?;
    let embedding = Tensor::cat(&[&rotary, &rotary], D::Minus1)
        .map_err(|e| rotary_err(model_name, "vision emb cat", e))?;
    let cos = embedding
        .cos()
        .map_err(|e| rotary_err(model_name, "vision cos", e))?;
    let sin = embedding
        .sin()
        .map_err(|e| rotary_err(model_name, "vision sin", e))?;
    Ok((cos, sin))
}

/// `x * cos + rotate_half(x) * sin` in the input dtype (no upcast).
/// `cos`/`sin` must broadcast against `x`.
pub(crate) fn rope_native(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    model_name: &str,
) -> Result<Tensor, Error> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Some(result) = super::metal::ops::try_rotary_native(x, cos, sin, false) {
        return result.map_err(|e| rotary_err(model_name, "apply", e));
    }
    let rotated = rotate_half(x)?;
    x.broadcast_mul(cos)
        .and_then(|lhs| rotated.broadcast_mul(sin).and_then(|rhs| &lhs + &rhs))
        .map_err(|e| rotary_err(model_name, "apply", e))
}

/// Per-pass rotary tables shared by every attention layer. The CUDA BF16
/// kernels read cosine and sine consecutively for a single sequence.
pub(crate) struct RotaryTables {
    pub cos: Tensor,
    pub sin: Tensor,
    #[cfg(feature = "cuda")]
    pub packed: Option<Tensor>,
}

impl RotaryTables {
    pub fn new(cos: Tensor, sin: Tensor) -> candle_core::Result<Self> {
        #[cfg(feature = "cuda")]
        let packed = if cos.device().is_cuda() && cos.dtype() == DType::BF16 && cos.dim(0)? == 1 {
            Some(Tensor::cat(&[&cos, &sin], 0)?)
        } else {
            None
        };
        Ok(Self {
            cos,
            sin,
            #[cfg(feature = "cuda")]
            packed,
        })
    }
}

/// [`rope_native`] over the leading `cos.dim(-1)` channels of `x`; the
/// remaining channels pass through unchanged (partial rotary).
pub(crate) fn rope_partial(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    model_name: &str,
) -> Result<Tensor, Error> {
    let rotary_dim = cos
        .dim(D::Minus1)
        .map_err(|e| rotary_err(model_name, "rotary dimension", e))?;
    let head_dim = x
        .dim(D::Minus1)
        .map_err(|e| rotary_err(model_name, "head dimension", e))?;
    if rotary_dim == head_dim {
        return rope_native(x, cos, sin, model_name);
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Some(result) = super::metal::ops::try_rotary_native(x, cos, sin, true) {
        return result.map_err(|e| rotary_err(model_name, "partial", e));
    }
    let rotary = x
        .narrow(D::Minus1, 0, rotary_dim)
        .map_err(|e| rotary_err(model_name, "rotary slice", e))?;
    let pass = x
        .narrow(D::Minus1, rotary_dim, head_dim - rotary_dim)
        .map_err(|e| rotary_err(model_name, "pass-through slice", e))?;
    let embedded = rope_native(&rotary, cos, sin, model_name)?;
    Tensor::cat(&[&embedded, &pass], D::Minus1).map_err(|e| rotary_err(model_name, "output", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Empty and strided BF16 input skips the CUDA kernel and still rounds once from F32.
    #[test]
    fn gelu_tanh_falls_back_for_empty_and_strided_bf16() -> candle_core::Result<()> {
        // Candle's CUDA backend cannot allocate empty tensors, so the empty case is CPU-only.
        let empty = Tensor::zeros((0, 4), DType::BF16, &Device::Cpu)?;
        assert_eq!(gelu_tanh(&empty)?.dims(), &[0, 4]);
        #[cfg(feature = "cuda")]
        let cuda = crate::runtime::cuda::CudaTestDevice::new().ok();
        #[cfg(feature = "cuda")]
        let device = cuda.as_deref().unwrap_or(&Device::Cpu);
        #[cfg(not(feature = "cuda"))]
        let device = &Device::Cpu;
        let values: Vec<f32> = (0..12).map(|i| i as f32 - 6.0).collect();
        let strided = Tensor::from_vec(values, (3, 4), device)?
            .to_dtype(DType::BF16)?
            .t()?;
        assert!(!strided.is_contiguous());
        let expected = strided
            .to_dtype(DType::F32)?
            .gelu()?
            .to_dtype(DType::BF16)?;
        assert_eq!(
            gelu_tanh(&strided)?.to_vec2::<half::bf16>()?,
            expected.to_vec2::<half::bf16>()?
        );
        Ok(())
    }

    #[test]
    fn merge_grouped_positions_match_patchifier_order() {
        // 2x3 merge blocks in raster order, each listing its four inner
        // patches in (h_inner, w_inner) order (HF's permute(0, 2, 1, 3)).
        let (hpos, wpos) = merge_grouped_positions((1, 4, 6), 2, "test").unwrap();
        assert_eq!(
            hpos,
            [
                0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3, 2, 2, 3, 3
            ]
        );
        assert_eq!(
            wpos,
            [
                0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5
            ]
        );
        assert!(merge_grouped_positions((1, 3, 4), 2, "test").is_err());
        assert!(merge_grouped_positions((0, 4, 4), 2, "test").is_err());
    }
}
