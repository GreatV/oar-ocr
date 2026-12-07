//! Runtime compilation and dispatch for the VL Metal custom ops.

pub(crate) mod moe;
pub(crate) mod ops;

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::{DeviceId, MetalError};
use candle_core::{DType, Layout, MetalDevice, MetalStorage, Result, Shape};
use candle_metal_kernels::metal::{ComputePipeline, Library};
use objc2_metal::MTLSize;
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Mutex, OnceLock};

struct CompiledSource {
    library: Library,
    pipelines: HashMap<&'static str, ComputePipeline>,
}

type Libraries = HashMap<(DeviceId, &'static str), CompiledSource>;

pub(crate) fn load_pipeline(
    device: &MetalDevice,
    source_key: &'static str,
    source: &'static str,
    function: &'static str,
) -> Result<ComputePipeline> {
    static CACHE: OnceLock<Mutex<Libraries>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .map_err(MetalError::from)?;
    let metal = device.metal_device();
    let compiled = match cache.entry((device.id(), source_key)) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => entry.insert(CompiledSource {
            library: metal
                .new_library_with_source(source, None)
                .map_err(MetalError::from)?,
            pipelines: HashMap::new(),
        }),
    };
    let pipeline = match compiled.pipelines.entry(function) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            let function = compiled
                .library
                .get_function(function, None)
                .map_err(MetalError::from)?;
            entry.insert(
                metal
                    .new_compute_pipeline_state_with_function(&function)
                    .map_err(MetalError::from)?,
            )
        }
    };
    Ok(pipeline.clone())
}

pub(crate) enum Grid {
    /// Number of independent work items, in uniform groups of up to 256.
    Linear(usize),
    /// All threads in each group participate in cooperative reductions.
    Threadgroups {
        width: usize,
        height: usize,
        threads: usize,
    },
}

/// Bind the inputs, then the output buffer and inline kernel parameters.
pub(crate) fn dispatch<P, const N: usize>(
    pipeline: &ComputePipeline,
    inputs: [(&MetalStorage, &Layout); N],
    params: &P,
    dtype: DType,
    shape: Shape,
    grid: Grid,
) -> Result<(MetalStorage, Shape)> {
    let device = inputs[0].0.device();
    let elements = shape.elem_count();
    let width = match grid {
        Grid::Linear(count) => count,
        Grid::Threadgroups { width, .. } => width,
    };
    // Both the linear thread index and the cooperative group index are MSL uints.
    u32::try_from(width)?;
    let output = MetalStorage::new(
        device.new_buffer(elements, dtype, "VL custom op")?,
        device.clone(),
        elements,
        dtype,
    );
    let (groups, rows, threads) = match grid {
        Grid::Linear(_) => {
            let threads = pipeline.max_total_threads_per_threadgroup().clamp(1, 256);
            (width.div_ceil(threads), 1, threads)
        }
        Grid::Threadgroups {
            height, threads, ..
        } => (width, height, threads),
    };
    if elements == 0 || groups == 0 || rows == 0 {
        return Ok((output, shape));
    }
    let guard = device.command_encoder()?;
    let encoder = guard.as_ref();
    encoder.set_compute_pipeline_state(pipeline);
    for (index, (storage, layout)) in inputs.into_iter().enumerate() {
        let offset = layout.start_offset() * storage.dtype().size_in_bytes();
        encoder.set_input_buffer(index, Some(storage.buffer()), offset);
    }
    encoder.set_output_buffer(N, Some(output.buffer()), 0);
    encoder.set_bytes(N + 1, params);
    let size = |width, height| MTLSize {
        width,
        height,
        depth: 1,
    };
    encoder.dispatch_thread_groups(size(groups, rows), size(threads, 1));
    Ok((output, shape))
}

/// A contiguous CPU view starting one element into its storage. Moving the
/// tensor to Metal preserves the offset, including for two-byte QKV types.
#[cfg(test)]
pub(crate) fn offset_fixture(
    shape: impl Into<Shape>,
    dtype: DType,
    value: impl Fn(usize) -> f32,
) -> Result<candle_core::Tensor> {
    let shape = shape.into();
    let len = shape.elem_count();
    let data = std::iter::once(91.0)
        .chain((0..len).map(value))
        .collect::<Vec<_>>();
    candle_core::Tensor::from_vec(data, len + 1, &candle_core::Device::Cpu)?
        .to_dtype(dtype)?
        .narrow(0, 1, len)?
        .reshape(shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn metal_linear_dispatch_respects_pipeline_limit_and_empty_outputs() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        let metal = device.as_metal_device()?;
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            [[kernel, max_total_threads_per_threadgroup(32)]]
            void group_width(device float* out [[buffer(3)]], constant uint& count [[buffer(4)]],
                             uint i [[thread_position_in_grid]], uint width [[threads_per_threadgroup]]) {
                if (i < count) out[i] = float(width);
            }"#;
        let pipeline = load_pipeline(metal, file!(), source, "group_width")?;
        let limit = pipeline.max_total_threads_per_threadgroup();
        assert!((1..=32).contains(&limit));

        let input = MetalStorage::new(
            metal.new_buffer(1, DType::F32, "test input")?,
            metal.clone(),
            1,
            DType::F32,
        );
        let layout = Layout::contiguous(1);
        for count in [0, limit + 1] {
            let (output, shape) = dispatch(
                &pipeline,
                [(&input, &layout); 3],
                &u32::try_from(count)?,
                DType::F32,
                Shape::from(count),
                Grid::Linear(count),
            )?;
            assert_eq!(shape.dims(), &[count]);
            if count > 0 {
                // The final group has one valid output and the same width as the first.
                assert_eq!(
                    output.to_cpu_storage()?.as_slice::<f32>()?,
                    vec![limit as f32; count]
                );
            }
        }
        // A nonempty output exercises the grid guard independently of the shape.
        for (width, height) in [(0, 1), (1, 0)] {
            let (_, shape) = dispatch(
                &pipeline,
                [(&input, &layout); 3],
                &1u32,
                DType::F32,
                Shape::from(1),
                Grid::Threadgroups {
                    width,
                    height,
                    threads: 1,
                },
            )?;
            assert_eq!(shape.dims(), &[1]);
        }
        device.synchronize()
    }
}
