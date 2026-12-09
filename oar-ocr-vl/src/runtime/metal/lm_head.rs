//! Project compact decoder rows directly to greedy token IDs on Apple GPUs.
use super::{Grid, OutputMemory, dispatch, dispatch_with_output, load_pipeline, supports_apple7};
use crate::runtime::layers::LinearLayer;
use candle_core::backend::BackendStorage;
use candle_core::{DType, MetalStorage, Result, Storage, Tensor, op::BackpropOp};
use objc2_metal::{MTLComputePipelineState, MTLResource, MTLStorageMode};

const SOURCE: &str = concat!(
    include_str!("half.metal"),
    include_str!("winner.metal"),
    include_str!("dense_multirow.metal"),
    include_str!("lm_head.metal")
);

fn metal(storage: &Storage) -> Result<&MetalStorage> {
    match storage {
        Storage::Metal(m) => Ok(m),
        _ => candle_core::bail!("expected Metal lm_head storage"),
    }
}

impl LinearLayer {
    /// Reduce verification blocks with the same projection geometry as single-token decode.
    pub(crate) fn try_metal_greedy_chunks(&self, rows: &Tensor) -> Result<Option<Tensor>> {
        let (count, _) = rows.dims2()?;
        if count <= 8 {
            return self.try_metal_greedy_argmax(&rows.unsqueeze(0)?, 1.);
        }
        let mut chunks = Vec::with_capacity(count.div_ceil(8));
        for start in (0..count).step_by(8) {
            let block = rows
                .narrow(0, start, (count - start).min(8))?
                .unsqueeze(0)?;
            let Some(ids) = self.try_metal_greedy_argmax(&block, 1.)? else {
                return Ok(None);
            };
            chunks.push(ids);
        }
        Ok(Some(Tensor::cat(&chunks, 0)?))
    }

    /// Returns one device-resident ID per row, or None when forward() uses a
    /// different arithmetic kernel. Keep the geometry of the original input.
    pub(crate) fn try_metal_greedy_argmax(
        &self,
        x: &Tensor,
        divisor: f64,
    ) -> Result<Option<Tensor>> {
        let (rows, k, batch) = match *x.dims() {
            [m @ 1..=8, k] => (m, k, m > 1),
            [1, m @ 1..=8, k] => (m, k, false),
            [m @ 2..=8, 1, k] => (m, k, true),
            _ => return Ok(None),
        };
        if !supports_apple7(x.device())
            || !matches!(x.dtype(), DType::F16 | DType::BF16)
            || !x.is_contiguous()
            || !x.layout().start_offset().is_multiple_of(8)
            || !divisor.is_finite()
            || divisor <= 0.
        {
            return Ok(None);
        }
        let multiplier = divisor.recip() as f32;
        let layer = match self {
            Self::Dense(l) => l,
            Self::MetalQuantized(l) => {
                return l
                    .greedy_tiles(x, rows, multiplier)?
                    .map(|tiles| reduce(tiles, OutputMemory::Private))
                    .transpose();
            }
            Self::CandleQuantized { .. } => return Ok(None),
        };
        let weight = layer.weight();
        let (n, wk) = weight.dims2()?;
        let bias = layer.bias();
        if k != wk
            || k == 0
            || n == 0
            || !k.is_multiple_of(8)
            || !weight.device().same_device(x.device())
            || weight.dtype() != x.dtype()
            || !weight.is_contiguous()
            || !weight.layout().start_offset().is_multiple_of(8)
            || (batch && x.rank() == 2)
            || (!batch && n > 1 && k <= 64)
            || bias.is_some_and(|b| {
                b.dims() != [n]
                    || !b.device().same_device(x.device())
                    || b.dtype() != x.dtype()
                    || !b.is_contiguous()
            })
        {
            return Ok(None);
        }
        if n == 1 {
            return Ok(Some(Tensor::zeros(rows, DType::U32, x.device())?));
        }
        let split = !batch && k / 16 >= n;
        let multi = rows > 1 && (batch || (k.is_multiple_of(128) && !split && n >= 4));
        let name = if multi {
            macro_rules! widths {
                ($prefix:literal) => {
                    [
                        concat!($prefix, "2"),
                        concat!($prefix, "3"),
                        concat!($prefix, "4"),
                        concat!($prefix, "5"),
                        concat!($prefix, "6"),
                        concat!($prefix, "7"),
                        concat!($prefix, "8"),
                    ][rows - 2]
                };
            }
            match (x.dtype(), batch) {
                (DType::F16, true) => widths!("head_batch_f16_"),
                (DType::BF16, true) => widths!("head_batch_bf16_"),
                (DType::F16, false) => widths!("head_seq_f16_"),
                _ => widths!("head_seq_bf16_"),
            }
        } else {
            match (x.dtype(), split) {
                (DType::F16, true) => "head_split_f16",
                (DType::BF16, true) => "head_split_bf16",
                (DType::F16, false) if !k.is_multiple_of(128) => "head_tail_f16",
                (DType::BF16, false) if !k.is_multiple_of(128) => "head_tail_bf16",
                (DType::F16, false) => "head_dense_f16",
                _ => "head_dense_bf16",
            }
        };
        let pipe = load_pipeline(x.device().as_metal_device()?, file!(), SOURCE, name)?;
        let groups = 8.min(pipe.max_total_threads_per_threadgroup() / 32);
        if pipe.as_ref().threadExecutionWidth() != 32 || groups == 0 || (split && groups != 8) {
            return Ok(None);
        }
        let channels_per_simd = if multi && rows > 4 { 2 } else { 4 };
        let tiles = n.div_ceil(if split { 4 } else { channels_per_simd * groups });
        let (xs, xl) = x.storage_and_layout();
        let (ws, wl) = weight.storage_and_layout();
        let (bs, bl) = bias.unwrap_or(x).storage_and_layout();
        let (partial, shape) = dispatch(
            &pipe,
            [(metal(&xs)?, xl), (metal(&ws)?, wl), (metal(&bs)?, bl)],
            &[
                u32::try_from(k)?,
                u32::try_from(n)?,
                u32::try_from(tiles)?,
                u32::from(bias.is_some()),
                multiplier.to_bits(),
            ],
            DType::U32,
            (rows, tiles, 2).into(),
            Grid::Threadgroups {
                width: if multi { tiles } else { rows },
                height: if multi { 1 } else { tiles },
                threads: groups * 32,
            },
        )?;
        let partial =
            Tensor::from_storage(Storage::Metal(partial), shape, BackpropOp::none(), false);
        let memory = if multi && batch {
            OutputMemory::HostVisible
        } else {
            OutputMemory::Private
        };
        reduce(partial, memory).map(Some)
    }
}

fn reduce(partial: Tensor, memory: OutputMemory) -> Result<Tensor> {
    let (rows, tiles, _) = partial.dims3()?;
    let pipe = load_pipeline(
        partial.device().as_metal_device()?,
        file!(),
        SOURCE,
        "head_reduce",
    )?;
    let (storage, layout) = partial.storage_and_layout();
    let (ids, shape) = dispatch_with_output(
        &pipe,
        [(metal(&storage)?, layout)],
        &u32::try_from(tiles)?,
        DType::U32,
        rows.into(),
        Grid::Threadgroups {
            width: rows,
            height: 1,
            threads: 256.min(pipe.max_total_threads_per_threadgroup()),
        },
        memory,
    )?;
    Ok(Tensor::from_storage(
        Storage::Metal(ids),
        shape,
        BackpropOp::none(),
        false,
    ))
}

/// Region scheduling needs the IDs on the CPU. For host-visible stage-two
/// output, synchronizing its writer suffices without an additional Metal blit.
pub(super) fn region_winner_ids(ids: Tensor) -> Result<Vec<u32>> {
    let rows = ids.dims1()?;
    {
        let (storage, layout) = ids.storage_and_layout();
        let s = metal(&storage)?;
        if s.dtype() == DType::U32
            && layout.is_contiguous()
            && layout.start_offset() == 0
            && s.buffer().as_ref().storageMode() == MTLStorageMode::Shared
            && rows <= s.buffer().length() / size_of::<u32>()
        {
            s.device().flush_and_wait_current()?;
            // SAFETY: This freshly produced result has contiguous, aligned U32
            // storage. Its only writer has completed and the guard keeps it alive.
            let data =
                unsafe { std::slice::from_raw_parts(s.buffer().contents().cast::<u32>(), rows) };
            return Ok(data.to_vec());
        }
    }
    ids.to_vec1()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Quantization;
    use candle_core::{D, Device};
    use candle_nn::{Linear, Module};

    // Construct repeatable nonconstant rows without a checkpoint or GPU RNG.
    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) as f32 - 32768.) / 32768.
            })
            .collect()
    }

    #[test]
    fn compact_heads_match_forward_in_both_geometries() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        for (n, k) in [
            (1, 96),
            (17, 96),
            (17, 4096),
            (17, 896),
            (4099, 1000),
            (131, 896),
            (4099, 1024),
            (16387, 896),
            (65537, 96),
            (131, 2048),
            (4099, 4096),
        ] {
            for dtype in [DType::F16, DType::BF16] {
                let weights = Tensor::from_vec(values(n * k, 13), (n, k), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(&dev)?;
                let bias = Tensor::from_vec(values(n, 19), n, &dev)?.to_dtype(dtype)?;
                let inputs = Tensor::from_vec(values(8 * k, 23), (8, k), &dev)?.to_dtype(dtype)?;
                for format in [Quantization::None, Quantization::Q8, Quantization::Q4] {
                    if format != Quantization::None && k % 32 != 0 {
                        continue;
                    }
                    for biased in [false, true] {
                        let layer = LinearLayer::from_linear(
                            Linear::new(weights.clone(), biased.then(|| bias.clone())),
                            format,
                        )?;
                        for rows in 1..=8 {
                            for shape in [(1, rows, k), (rows, 1, k)] {
                                let x = inputs.narrow(0, 0, rows)?.reshape(shape)?;
                                let divisor = if biased { 7.3 } else { 1. };
                                let reference =
                                    (layer.forward(&x)? / divisor)?.reshape((rows, n))?;
                                let actual = layer.try_metal_greedy_argmax(&x, divisor)?;
                                let ids = actual.expect("compact head");
                                assert_eq!(
                                    region_winner_ids(ids)?,
                                    reference.argmax(D::Minus1)?.to_vec1::<u32>()?,
                                    "{format:?}/{dtype:?} {shape:?} n={n} bias={biased}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn partial_dense_tile_preserves_near_tie() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        // This dot is on a half-precision rounding boundary. Reversing the
        // native tail order would tie token zero with the true winner, one.
        let k = 96;
        let source = values(6029 * k, 13);
        let mut weight = vec![0f32; 17 * k];
        weight[..k].copy_from_slice(&source[6028 * k..]);
        let mut bias = vec![-2f32; 17];
        bias[0] = 0.;
        bias[1] = -0.4038086;
        let layer = LinearLayer::Dense(Linear::new(
            Tensor::from_vec(weight, (17, k), &dev)?.to_dtype(DType::F16)?,
            Some(Tensor::from_vec(bias, 17, &dev)?.to_dtype(DType::F16)?),
        ));
        let x = Tensor::from_vec(values(k, 23), (1, 1, k), &dev)?.to_dtype(DType::F16)?;
        let logits = layer.forward(&x)?.flatten_all()?;
        assert_eq!(logits.argmax(0)?.to_scalar::<u32>()?, 1);
        let ids = layer.try_metal_greedy_argmax(&x, 1.)?.expect("dense tail");
        assert_eq!(ids.to_vec1::<u32>()?, [1]);
        Ok(())
    }

    #[test]
    fn ties_nan_negative_scores_and_scaling() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        if !supports_apple7(&dev) {
            return Ok(());
        }
        for dtype in [DType::F16, DType::BF16] {
            for format in [Quantization::None, Quantization::Q8, Quantization::Q4] {
                let x = Tensor::ones((8, 128), dtype, &dev)?;
                let w = Tensor::zeros((131, 128), dtype, &dev)?;
                for (a, b, divisor, expected) in [
                    (-2., -2., 1., 7),
                    (-2., -1., 1., 129),
                    (0., 1e-6, 1e36, 7),
                    (128., 256., 1e-38, 7),
                ] {
                    let mut scores = vec![-64f32; 131];
                    scores[0] = f32::NAN;
                    scores[7] = a;
                    scores[129] = b;
                    let bias = Tensor::new(scores.as_slice(), &dev)?.to_dtype(dtype)?;
                    let layer =
                        LinearLayer::from_linear(Linear::new(w.clone(), Some(bias)), format)?;
                    for (batch, seq) in [(1, 1), (1, 4), (4, 1), (1, 8), (8, 1)] {
                        let rows = batch * seq;
                        let x = x.narrow(0, 0, rows)?.reshape((batch, seq, 128))?;
                        let logits = (layer.forward(&x)? / divisor)?.reshape((rows, 131))?;
                        let reference: Vec<_> = logits
                            .to_dtype(DType::F32)?
                            .to_vec2()?
                            .iter()
                            .map(|row| crate::runtime::sampling::argmax_token(row))
                            .collect();
                        if divisor == 1. {
                            assert_eq!(reference, vec![expected; rows]);
                        }
                        let ids = layer
                            .try_metal_greedy_argmax(&x, divisor)?
                            .expect("eligible head");
                        assert_eq!(
                            ids.to_vec1::<u32>()?,
                            reference,
                            "{dtype:?} {format:?} {divisor} {batch}×{seq}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
