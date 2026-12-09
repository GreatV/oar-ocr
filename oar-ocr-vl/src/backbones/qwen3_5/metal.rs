//! Dispatch for Qwen3.5 kernels with multiple outputs, including persistent KV and GDN state.
use crate::runtime::metal::load_pipeline;
use candle_core::{DType, MetalStorage, Result, Shape, Storage, Tensor, op::BackpropOp};
use objc2_metal::MTLSize;

pub(super) fn buffer(like: &Tensor, shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    let dev = like.device().as_metal_device()?;
    let shape = shape.into();
    let n = shape.elem_count();
    let storage = MetalStorage::new(
        dev.new_buffer(n, dtype, "Qwen3.5 output")?,
        dev.clone(),
        n,
        dtype,
    );
    Ok(Tensor::from_storage(
        Storage::Metal(storage),
        shape,
        BackpropOp::none(),
        false,
    ))
}

pub(super) fn launch<const N: usize>(
    library: (&'static str, &'static str),
    names: [&'static str; 2],
    inputs: &[&Tensor],
    outputs: &[&Tensor],
    params: &[u32; N],
    grid: [usize; 3],
    dtype: DType,
) -> Result<()> {
    let dev = inputs[0].device().as_metal_device()?;
    let name = names[usize::from(dtype == DType::BF16)];
    let pipe = load_pipeline(dev, library.0, library.1, name)?;
    let guard = dev.command_encoder()?;
    let enc = guard.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    for (i, &t) in inputs.iter().chain(outputs).enumerate() {
        let (s, l) = t.storage_and_layout();
        let Storage::Metal(s) = &*s else {
            candle_core::bail!("expected Metal Qwen3.5 tensor")
        };
        let offset = l.start_offset() * t.dtype().size_in_bytes();
        if i < inputs.len() {
            enc.set_input_buffer(i, Some(s.buffer()), offset);
        } else {
            enc.set_output_buffer(i, Some(s.buffer()), offset);
        }
    }
    enc.set_bytes(inputs.len() + outputs.len(), params);
    let size = |width, height| MTLSize {
        width,
        height,
        depth: 1,
    };
    enc.dispatch_thread_groups(size(grid[0], grid[1]), size(grid[2], 1));
    Ok(())
}

const TEXT: (&str, &str) = (
    file!(),
    concat!(
        include_str!("../../runtime/metal/half.metal"),
        "\n",
        include_str!("sigmoid.metal"),
        "\n",
        include_str!("text.metal")
    ),
);

pub(super) fn supports(x: &Tensor) -> bool {
    matches!(x.dtype(), DType::F16 | DType::BF16)
        && crate::runtime::metal::supports_apple7(x.device())
}

pub(super) fn additive_norm(
    x: &Tensor,
    delta: Option<&Tensor>,
    scale: &Tensor,
    eps: f64,
) -> Result<Option<(Tensor, Tensor)>> {
    let dim = x.dim(candle_core::D::Minus1)?;
    if !supports(x)
        || !(64..=4096).contains(&dim)
        || x.elem_count() == 0
        || delta.is_some_and(|d| {
            d.shape() != x.shape()
                || d.dtype() != x.dtype()
                || !d.device().same_device(x.device())
                || x.elem_count() / dim > 8
        })
    {
        return Ok(None);
    }
    let x = x.contiguous()?;
    let normalized = buffer(&x, x.shape(), x.dtype())?;
    let add = delta.is_some();
    let sum = if add {
        buffer(&x, x.shape(), x.dtype())?
    } else {
        x.clone()
    };
    let d = delta.map(Tensor::contiguous).transpose()?;
    // Standalone rows have no residual store. Bind a valid output for both variants.
    launch(
        TEXT,
        ["additive_norm_f16", "additive_norm_bf16"],
        &[&x, d.as_ref().unwrap_or(&x), scale],
        &[&normalized, if add { &sum } else { &normalized }],
        &[dim.try_into()?, (eps as f32).to_bits(), add.into()],
        [
            x.elem_count() / dim,
            1,
            (dim / 2).next_power_of_two().min(1024),
        ],
        x.dtype(),
    )?;
    Ok(Some((sum, normalized)))
}

pub(super) struct GatedRotary<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub scales: [&'a Tensor; 2],
    pub eps: f32,
}

impl GatedRotary<'_> {
    pub(super) fn append(
        &self,
        x: &Tensor,
        projection: &crate::runtime::layers::ParallelLinear<3>,
        cache: &mut crate::runtime::cache::TrimmableKvCache,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Option<(Tensor, Tensor, Tensor, Tensor)>> {
        let (heads, kv_heads, dim) = (self.heads, self.kv_heads, self.dim);
        if !matches!(x.dims(), [1, 1, _]) || !matches!(dim, 64 | 128) || !supports(x) {
            return Ok(None);
        }
        let capacity = cache.storage_capacity();
        let pos = cache.current_seq_len();
        let Some((k, v)) = cache.storage().filter(|_| pos < capacity) else {
            return Ok(None);
        };
        let rotary = cos.elem_count();
        if cos.dims() != [1, 1, rotary]
            || sin.shape() != cos.shape()
            || rotary == 0
            || rotary > dim
            || !rotary.is_multiple_of(2)
            || k.dims() != [1, kv_heads, capacity, dim]
            || v.shape() != k.shape()
            || [cos, sin, &k, &v].iter().any(|t| {
                t.dtype() != x.dtype() || !t.is_contiguous() || !t.device().same_device(x.device())
            })
        {
            return Ok(None);
        }
        let packed = projection.forward_packed(x)?;
        let q = buffer(x, (1, heads, 1, dim), x.dtype())?;
        launch(
            TEXT,
            ["qwen_append_f16", "qwen_append_bf16"],
            &[&packed, self.scales[0], self.scales[1], cos, sin],
            &[&q, &k, &v],
            &[
                heads.try_into()?,
                kv_heads.try_into()?,
                dim.try_into()?,
                rotary.try_into()?,
                capacity.try_into()?,
                pos.try_into()?,
                self.eps.to_bits(),
            ],
            [heads + kv_heads, 1, dim / 2],
            x.dtype(),
        )?;
        cache.set_current_len(pos + 1)?;
        Ok(Some((
            q,
            cache.k().unwrap().clone(),
            cache.v().unwrap().clone(),
            packed,
        )))
    }
}

pub(super) fn output_gate(x: &Tensor, proj: &Tensor) -> Result<Tensor> {
    let (_, heads, _, dim) = x.dims4()?;
    let count = heads * dim;
    let out = buffer(proj, (1, 1, count), proj.dtype())?;
    launch(
        TEXT,
        ["qwen_output_gate_f16", "qwen_output_gate_bf16"],
        &[&x.contiguous()?, proj],
        &[&out],
        &[count.try_into()?, dim.try_into()?],
        [count.div_ceil(128), 1, 128],
        proj.dtype(),
    )?;
    Ok(out)
}
