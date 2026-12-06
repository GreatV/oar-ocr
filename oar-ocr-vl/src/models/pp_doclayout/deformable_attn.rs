//! Fused multi-scale deformable attention for the PP-DocLayout decoder.
//!
//! One pass computes, per `(batch, query, head, channel)`, the bilinear
//! samples of every level and point (`grid_sample(align_corners=False,
//! padding_mode="zeros")`) weighted by the attention weights, replacing the
//! dozens of gather, mask and blend tensor ops of
//! [`reference_attention`](super::decoder::reference_attention). CPU runs it
//! with rayon and CUDA with `deformable_attn.cu`; other devices, dtypes, or
//! more than [`MAX_CUDA_LEVELS`] levels keep the tensor path.

use super::decoder::LevelShape;
use super::err::infer_err;
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::CUDA_KERNEL_MODULE;
#[cfg(feature = "cuda")]
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp3, DType, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/oar_vl_kernels.ptx"));

/// Levels the CUDA kernel takes as scalar arguments.
const MAX_CUDA_LEVELS: usize = 4;

/// Whether the fused op handles this value tensor and level layout.
pub(super) fn supports(value: &Tensor, shapes: &[LevelShape]) -> bool {
    value.dtype() == DType::F32
        && !shapes.is_empty()
        && shapes.len() <= MAX_CUDA_LEVELS
        && (value.device().is_cpu() || value.device().is_cuda())
}

/// `value` `(batch, sum(h*w), heads * head_dim)`, `locations`
/// `(batch, queries, heads, levels, points, 2)` and `weights`
/// `(batch, queries, heads, levels, points)`, all F32; returns
/// `(batch, queries, heads * head_dim)`.
pub(super) fn multi_scale_deformable_attention(
    value: &Tensor,
    locations: &Tensor,
    weights: &Tensor,
    shapes: &[LevelShape],
    num_heads: usize,
) -> std::result::Result<Tensor, Error> {
    let err = |e| infer_err("fused deformable attention", e);
    let (batch, total_len, d_model) = value.dims3().map_err(err)?;
    let &[_, num_queries, _, num_levels, num_points, 2] = locations.dims() else {
        return Err(Error::Config {
            message: format!(
                "PP-DocLayout: expected 6-d sampling locations, got {:?}",
                locations.shape()
            ),
        });
    };
    let op = MsDeformAttn {
        batch,
        total_len,
        num_queries,
        num_heads,
        head_dim: d_model / num_heads,
        num_points,
        levels: shapes.iter().map(|s| (s.height, s.width)).collect(),
    };
    if batch == 0 || num_queries == 0 || d_model == 0 {
        return Tensor::zeros((batch, num_queries, d_model), DType::F32, value.device())
            .map_err(err);
    }
    if num_levels != op.levels.len() {
        return Err(Error::Config {
            message: format!(
                "PP-DocLayout: {num_levels} sampling levels but {} feature levels",
                op.levels.len()
            ),
        });
    }
    let value = value
        .contiguous()
        .and_then(|t| t.reshape((batch, total_len, num_heads, op.head_dim)))
        .map_err(err)?;
    value
        .apply_op3_no_bwd(
            &locations.contiguous().map_err(err)?,
            &weights.contiguous().map_err(err)?,
            &op,
        )
        .map_err(err)
}

#[derive(Debug, Clone)]
struct MsDeformAttn {
    batch: usize,
    total_len: usize,
    num_queries: usize,
    num_heads: usize,
    head_dim: usize,
    num_points: usize,
    /// `(height, width)` per level, in the order the levels are flattened.
    levels: Vec<(usize, usize)>,
}

impl MsDeformAttn {
    fn output_shape(&self) -> Shape {
        Shape::from_dims(&[self.batch, self.num_queries, self.num_heads * self.head_dim])
    }

    fn level_offsets(&self) -> Vec<usize> {
        self.levels
            .iter()
            .scan(0, |offset, &(h, w)| {
                let start = *offset;
                *offset += h * w;
                Some(start)
            })
            .collect()
    }

    fn validate(&self, value: &Layout, locations: &Layout, weights: &Layout) -> Result<()> {
        let levels = self.levels.len();
        let expected = [
            (
                value,
                vec![self.batch, self.total_len, self.num_heads, self.head_dim],
            ),
            (
                locations,
                vec![
                    self.batch,
                    self.num_queries,
                    self.num_heads,
                    levels,
                    self.num_points,
                    2,
                ],
            ),
            (
                weights,
                vec![
                    self.batch,
                    self.num_queries,
                    self.num_heads,
                    levels,
                    self.num_points,
                ],
            ),
        ];
        for (layout, dims) in expected {
            if !layout.is_contiguous() || layout.shape().dims() != dims.as_slice() {
                candle_core::bail!(
                    "deformable attention expects contiguous {dims:?}, got {:?}",
                    layout.shape()
                )
            }
        }
        let total: usize = self.levels.iter().map(|&(h, w)| h * w).sum();
        if total != self.total_len {
            candle_core::bail!(
                "deformable attention levels cover {total} positions, value has {}",
                self.total_len
            )
        }
        Ok(())
    }
}

fn f32_slice<'a>(storage: &'a CpuStorage, layout: &Layout) -> Result<&'a [f32]> {
    let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
        candle_core::Error::Msg("deformable attention input must be contiguous".into())
    })?;
    Ok(&storage.as_slice::<f32>()?[start..end])
}

impl CustomOp3 for MsDeformAttn {
    fn name(&self) -> &'static str {
        "pp-doclayout-ms-deform-attn"
    }

    fn cpu_fwd(
        &self,
        value: &CpuStorage,
        value_layout: &Layout,
        locations: &CpuStorage,
        locations_layout: &Layout,
        weights: &CpuStorage,
        weights_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        self.validate(value_layout, locations_layout, weights_layout)?;
        let value = f32_slice(value, value_layout)?;
        let locations = f32_slice(locations, locations_layout)?;
        let weights = f32_slice(weights, weights_layout)?;
        let (heads, head_dim, points) = (self.num_heads, self.head_dim, self.num_points);
        let levels = self.levels.len();
        let offsets = self.level_offsets();
        let mut output = vec![0f32; self.batch * self.num_queries * heads * head_dim];
        output
            .par_chunks_exact_mut(heads * head_dim)
            .enumerate()
            .for_each(|(row, out)| {
                let b = row / self.num_queries;
                for h in 0..heads {
                    let acc = &mut out[h * head_dim..(h + 1) * head_dim];
                    for (level, (&(height, width), &offset)) in
                        self.levels.iter().zip(&offsets).enumerate()
                    {
                        for p in 0..points {
                            let sample = ((row * heads + h) * levels + level) * points + p;
                            let attention = weights[sample];
                            let x = locations[sample * 2] * width as f32 - 0.5;
                            let y = locations[sample * 2 + 1] * height as f32 - 0.5;
                            let (x0, y0) = (x.floor(), y.floor());
                            let (fx, fy) = (x - x0, y - y0);
                            let (x0, y0) = (x0 as i64, y0 as i64);
                            for (dx, dy, corner) in [
                                (0, 0, (1. - fx) * (1. - fy)),
                                (1, 0, fx * (1. - fy)),
                                (0, 1, (1. - fx) * fy),
                                (1, 1, fx * fy),
                            ] {
                                let (xi, yi) = (x0 + dx, y0 + dy);
                                if xi < 0 || yi < 0 || xi >= width as i64 || yi >= height as i64 {
                                    continue;
                                }
                                let position = offset + yi as usize * width + xi as usize;
                                let base = ((b * self.total_len + position) * heads + h) * head_dim;
                                let scale = attention * corner;
                                for (a, v) in acc.iter_mut().zip(&value[base..base + head_dim]) {
                                    *a += scale * v;
                                }
                            }
                        }
                    }
                }
            });
        Ok((CpuStorage::F32(output), self.output_shape()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        value: &candle_core::CudaStorage,
        value_layout: &Layout,
        locations: &candle_core::CudaStorage,
        locations_layout: &Layout,
        weights: &candle_core::CudaStorage,
        weights_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        self.validate(value_layout, locations_layout, weights_layout)?;
        if self.levels.len() > MAX_CUDA_LEVELS {
            candle_core::bail!(
                "deformable attention CUDA kernel takes at most {MAX_CUDA_LEVELS} levels"
            )
        }
        let device = value.device().clone();
        let value = value.as_cuda_slice::<f32>()?;
        let value = value.slice(value_layout.start_offset()..);
        let locations = locations.as_cuda_slice::<f32>()?;
        let locations = locations.slice(locations_layout.start_offset()..);
        let weights = weights.as_cuda_slice::<f32>()?;
        let weights = weights.slice(weights_layout.start_offset()..);
        let elements = self.batch * self.num_queries * self.num_heads * self.head_dim;
        if elements == 0 {
            candle_core::bail!("deformable attention CUDA kernel needs a non-empty output")
        }
        let output = unsafe { device.alloc::<f32>(elements) }?;
        let mut dims = [(0u32, 0u32, 0u32); MAX_CUDA_LEVELS];
        for (slot, (&(h, w), offset)) in dims
            .iter_mut()
            .zip(self.levels.iter().zip(self.level_offsets()))
        {
            *slot = (h as u32, w as u32, offset as u32);
        }
        let function = device.get_or_load_custom_func(
            "pp_doclayout_ms_deform_attn_f32",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = function.builder();
        builder.arg(&value);
        builder.arg(&locations);
        builder.arg(&weights);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            elements as u32,
            self.num_queries as u32,
            self.num_heads as u32,
            self.head_dim as u32,
            self.levels.len() as u32,
            self.num_points as u32,
            self.total_len as u32,
            dims[0].0,
            dims[1].0,
            dims[2].0,
            dims[3].0,
            dims[0].1,
            dims[1].1,
            dims[2].1,
            dims[3].1,
            dims[0].2,
            dims[1].2,
            dims[2].2,
            dims[3].2
        );
        const THREADS: u32 = 256;
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: ((elements as u32).div_ceil(THREADS), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            self.output_shape(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::decoder::reference_attention;
    use super::*;
    use candle_core::Device;

    /// The fused op on `device` equals the tensor reference on the same
    /// device for interior, border and out-of-range sampling locations, and an
    /// empty query set yields an empty output.
    fn check_against_reference(device: &Device) -> Result<()> {
        let shapes = [
            LevelShape {
                height: 6,
                width: 5,
            },
            LevelShape {
                height: 3,
                width: 4,
            },
            LevelShape {
                height: 2,
                width: 2,
            },
        ];
        let (batch, queries, heads, head_dim, points) = (2, 7, 4, 8, 3);
        let total: usize = shapes.iter().map(LevelShape::len).sum();
        let cpu = Device::Cpu;
        let value =
            Tensor::randn(0f32, 1., (batch, total, heads * head_dim), &cpu)?.to_device(device)?;
        // Locations in [-0.3, 1.3] cover the interior, both borders and
        // samples entirely outside the map.
        let locations = Tensor::rand(
            -0.3f32,
            1.3,
            (batch, queries, heads, shapes.len(), points, 2),
            &cpu,
        )?
        .to_device(device)?;
        let weights = Tensor::rand(
            0f32,
            1.,
            (batch, queries, heads, shapes.len(), points),
            &cpu,
        )?
        .to_device(device)?;
        assert!(supports(&value, &shapes));
        let fused =
            multi_scale_deformable_attention(&value, &locations, &weights, &shapes, heads).unwrap();
        let reference = reference_attention(&value, &locations, &weights, &shapes, heads).unwrap();
        assert_eq!(fused.dims(), reference.dims());
        let diff = (fused - reference)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-5, "fused attention on {device:?} off by {diff}");

        let empty = multi_scale_deformable_attention(
            &value,
            &locations.narrow(1, 0, 0)?,
            &weights.narrow(1, 0, 0)?,
            &shapes,
            heads,
        )
        .unwrap();
        assert_eq!(empty.dims(), &[batch, 0, heads * head_dim]);
        Ok(())
    }

    #[test]
    fn fused_attention_matches_the_tensor_reference() -> Result<()> {
        check_against_reference(&Device::Cpu)
    }

    /// The CUDA kernel against the tensor reference on the GPU; skipped when
    /// no CUDA device is available.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fused_attention_matches_the_tensor_reference() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            eprintln!("skipping: no CUDA device");
            return Ok(());
        };
        check_against_reference(&device)
    }
}
