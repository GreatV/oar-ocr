pub(super) use crate::runtime::layers::SwiGluMlp as Mlp;
use candle_core::{D, DType, Device, Result, Tensor};

pub(super) fn rotary(
    xs: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    interleave: bool,
    upcast: bool,
) -> Result<Tensor> {
    let dtype = xs.dtype();
    let mut xs = if upcast {
        xs.to_dtype(DType::F32)?
    } else {
        xs.clone()
    };
    let dim = xs.dim(D::Minus1)?;
    if interleave {
        let mut shape = xs.dims().to_vec();
        shape.pop();
        shape.extend([dim / 2, 2]);
        xs = xs
            .reshape(shape)?
            .transpose(D::Minus1, D::Minus2)?
            .flatten(D::Minus2, D::Minus1)?;
    }
    let first = xs.narrow(D::Minus1, 0, dim / 2)?;
    let second = xs.narrow(D::Minus1, dim / 2, dim / 2)?.neg()?;
    let rotated = Tensor::cat(&[&second, &first], D::Minus1)?;
    (xs.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?)?.to_dtype(dtype)
}

pub(super) fn cos_sin(
    angles: Vec<f32>,
    len: usize,
    half_dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let angles = Tensor::from_vec(angles, (len, half_dim), device)?;
    let angles = Tensor::cat(&[&angles, &angles], 1)?.reshape((1, 1, len, half_dim * 2))?;
    Ok((
        angles.cos()?.to_dtype(dtype)?,
        angles.sin()?.to_dtype(dtype)?,
    ))
}
