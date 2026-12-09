//! Small, deterministic nonzero checkpoints for Metal vision parity tests.
use crate::Error;
use candle_core::{DType, Device, Result, Shape, Tensor};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};

struct Weights;
impl SimpleBackend for Weights {
    fn get(&self, shape: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let mut seed = name
            .bytes()
            .fold(17u32, |h, c| h.wrapping_mul(31).wrapping_add(c.into()));
        let scale = if shape.rank() == 1 {
            0.1
        } else {
            0.5 / (shape.dims()[1..].iter().product::<usize>() as f32).sqrt()
        };
        let offset = if shape.rank() == 1 && name.ends_with("weight") {
            1.0
        } else {
            0.0
        };
        let values = (0..shape.elem_count())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                offset + ((seed >> 8) as f32 / 8388608.0 - 1.0) * scale
            })
            .collect();
        Tensor::from_vec(values, shape, dev)?.to_dtype(dtype)
    }
    fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> Result<Tensor> {
        candle_core::bail!("fixture needs the shape of {name}")
    }
    fn contains_tensor(&self, _: &str) -> bool {
        true
    }
}

pub(crate) fn weights(dtype: DType, dev: &Device) -> VarBuilder<'static> {
    VarBuilder::from_backend(Box::new(Weights), dtype, dev.clone())
}

pub(crate) fn check_crops(
    device: &Device,
    dtype: DType,
    patch_shape: &[usize],
    merge: usize,
    encode: impl Fn(&Tensor, &[(usize, usize, usize)]) -> std::result::Result<Vec<Tensor>, Error>,
) -> std::result::Result<(), Error> {
    let grids = [
        (1, merge, 19 * merge),
        (1, 5 * merge, 3 * merge),
        (1, 13 * merge, merge),
    ];
    let lengths: Vec<_> = grids.iter().map(|(_, h, w)| h * w).collect();
    let mut shape = vec![lengths.iter().sum()];
    shape.extend_from_slice(patch_shape);
    let pixels = Weights.get(shape.into(), "pixels", Init::Const(0.), dtype, device)?;
    let packed = encode(&pixels, &grids)?;
    let mut start = 0;
    for (&grid, &length) in grids.iter().zip(&lengths) {
        let single = encode(&pixels.narrow(0, start, length)?, &[grid])?;
        assert_eq!(single.len(), packed.len());
        for (whole, sample) in packed.iter().zip(&single) {
            let slice = whole.narrow(0, start / (merge * merge), sample.dim(0)?)?;
            assert_eq!(slice.dims(), sample.dims());
            let diff = (slice.to_dtype(DType::F32)? - sample.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-2, "{dtype:?} {grid:?} error {diff}");
        }
        start += length;
    }
    let changed = pixels.copy()?;
    changed.slice_set(
        &pixels.narrow(0, lengths[0], lengths[1])?.neg()?,
        0,
        lengths[0],
    )?;
    let second = encode(&changed, &grids)?;
    for (a, b) in packed.iter().zip(&second) {
        let [first, second, last] = grids.map(|(_, h, w)| h * w / (merge * merge));
        assert_eq!(a.dim(0)?, first + second + last);
        let compare = |t: &Tensor, offset, n| super::float_bits(&t.narrow(0, offset, n)?);
        assert_eq!(compare(a, 0, first)?, compare(b, 0, first)?);
        assert_ne!(compare(a, first, second)?, compare(b, first, second)?);
        assert_eq!(
            compare(a, first + second, last)?,
            compare(b, first + second, last)?
        );
    }
    Ok(())
}
