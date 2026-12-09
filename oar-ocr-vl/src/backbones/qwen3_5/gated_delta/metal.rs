use super::super::metal::{buffer, launch};
use candle_core::{DType, Result, Tensor};

pub(in super::super) const LIBRARY: (&str, &str) = (
    file!(),
    concat!(
        include_str!("../../../runtime/metal/half.metal"),
        "\n",
        include_str!("../../../runtime/metal/silu.metal"),
        "\n",
        include_str!("../sigmoid.metal"),
        "\n",
        include_str!("../gated_delta.metal")
    ),
);

pub(in super::super) fn conv_step(
    state: &Tensor,
    proj: &Tensor,
    weight: &Tensor,
) -> Result<Tensor> {
    let (batch, channels, taps) = state.dims3()?;
    let count = batch * channels;
    let out = buffer(proj, (batch, 1, channels), proj.dtype())?;
    launch(
        LIBRARY,
        ["gd_conv_f16", "gd_conv_bf16"],
        &[proj, weight],
        &[state, &out],
        &[
            channels.try_into()?,
            taps.try_into()?,
            proj.dim(2)?.try_into()?,
            count.try_into()?,
        ],
        [count.div_ceil(128), 1, 128],
        proj.dtype(),
    )?;
    Ok(out)
}

pub(in super::super) fn tiled(
    state: &Tensor,
    mixed: &Tensor,
    proj: &Tensor,
    gates: &Tensor,
    key_heads: usize,
) -> Result<Tensor> {
    let (batch, seq, _) = mixed.dims3()?;
    let heads = gates.dim(1)?;
    let out = buffer(proj, (batch, seq, heads, 128), DType::F32)?;
    launch(
        LIBRARY,
        ["gd_tiled_packed_f16", "gd_tiled_packed_bf16"],
        &[mixed, proj, gates],
        &[state, &out],
        &[
            batch.try_into()?,
            seq.try_into()?,
            heads.try_into()?,
            key_heads.try_into()?,
        ],
        [batch * heads, 8, 128],
        proj.dtype(),
    )?;
    Ok(out)
}

pub(in super::super) fn norm_gate(
    core: &Tensor,
    proj: &Tensor,
    norm: &candle_nn::RmsNorm,
) -> Result<Tensor> {
    let (batch, seq, heads, dim) = core.dims4()?;
    let channels = proj.dim(2)? - heads * (dim + 2);
    let out = buffer(proj, (batch, seq, heads * dim), proj.dtype())?;
    launch(
        LIBRARY,
        ["gd_norm_gate_f16", "gd_norm_gate_bf16"],
        &[core, proj, norm.weight()],
        &[&out],
        &[
            heads.try_into()?,
            channels.try_into()?,
            (norm.eps() as f32).to_bits(),
        ],
        [batch * seq * heads, 1, 64],
        proj.dtype(),
    )?;
    Ok(out)
}
