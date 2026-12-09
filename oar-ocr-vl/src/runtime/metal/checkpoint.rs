//! Stream immutable checkpoint tensors into Metal storage during model construction.
use candle_core::{
    DType, Device, MetalDevice, MetalStorage, Result, Shape, Storage, Tensor,
    metal_backend::{DeviceId, MetalError},
    op::BackpropOp,
    safetensors::Load,
};
use candle_metal_kernels::{BufferOffset, call_cast_contiguous};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use objc2_metal::MTLResourceOptions;
use safetensors::{
    SafeTensorError,
    tensor::{Dtype, Metadata, TensorInfo, TensorView},
};
use std::{
    collections::HashMap,
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

// Bound queued weight casts and linear packs before reclaiming their source buffers.
const STAGING_BUDGET: usize = 48 << 20;
const SCRATCH_LIMIT: usize = 8 << 20;

#[derive(Default)]
struct Pending {
    loaders: usize,
    bytes: usize,
}

impl Pending {
    fn stage_needs_flush(&mut self, bytes: usize) -> bool {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes < STAGING_BUDGET {
            return false;
        }
        self.bytes = 0;
        true
    }

    fn drain_loader(&mut self) {
        self.loaders -= 1;
        self.bytes = 0;
    }
}

// Quantized projections and dtype conversions submit to the same device queue.
// Overlapping builders share the budget; the last builder removes its entry.
static PENDING: LazyLock<Mutex<HashMap<DeviceId, Pending>>> = LazyLock::new(Default::default);

pub(super) fn stage_bytes(device: &MetalDevice, bytes: usize) -> Result<()> {
    {
        let mut devices = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pending) = devices.get_mut(&device.id())
            && !pending.stage_needs_flush(bytes)
        {
            return Ok(());
        }
    }
    // Outside model loading, keep the projection's original synchronous behavior.
    device.flush_and_wait_current()
}

struct Shard {
    file: File,
    header: Metadata,
    data_start: u64,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact_at(&mut prefix, 0)?;
        let header_len = u64::from_le_bytes(prefix);
        // Same header limit as safetensors::SafeTensors::read_metadata.
        if header_len > 100_000_000 {
            return Err(SafeTensorError::HeaderTooLarge.into());
        }
        let data_start = 8 + header_len;
        if data_start > len {
            return Err(SafeTensorError::InvalidHeaderLength.into());
        }
        let mut bytes = vec![0; header_len as usize];
        file.read_exact_at(&mut bytes, 8)?;
        // Metadata's deserializer validates shapes, sizes and contiguous offsets.
        let header: Metadata = serde_json::from_slice(&bytes)
            .map_err(SafeTensorError::InvalidHeaderDeserialization)?;
        if header.data_len() as u64 != len - data_start {
            return Err(SafeTensorError::MetadataIncompleteBuffer.into());
        }
        Ok(Self {
            file,
            header,
            data_start,
        })
    }

    fn read(&self, info: &TensorInfo, bytes: &mut [u8]) -> Result<()> {
        self.file
            .read_exact_at(bytes, self.data_start + info.data_offsets.0 as u64)?;
        Ok(())
    }
    fn upload_float(
        &self,
        info: &TensorInfo,
        size: usize,
        dtype: DType,
        metal: &MetalDevice,
    ) -> Result<Tensor> {
        let source_type = DType::try_from(info.dtype)?;
        let source = metal
            .metal_device()
            .new_buffer(size, MTLResourceOptions::StorageModeShared)
            .map_err(MetalError::from)?;
        // SAFETY: This fresh shared buffer owns exactly 'size' zero-initialized bytes.
        // It has not been exposed to any tensor or encoder while the file fills it.
        self.read(info, unsafe {
            std::slice::from_raw_parts_mut(source.data(), size)
        })?;
        let count = size / source_type.size_in_bytes();
        let cast = match (source_type, dtype) {
            (DType::BF16, DType::F16) => Some("cast_bf16_f16"),
            (DType::F32, DType::F16) => Some("cast_f32_f16"),
            _ => None,
        };
        let (buffer, ty) = if let Some(kernel) = cast {
            // Long-lived weights need their exact byte size, independent of
            // the allocator's power-of-two buckets for compute temporaries.
            let out = metal
                .metal_device()
                .new_buffer(
                    count * dtype.size_in_bytes(),
                    MTLResourceOptions::StorageModePrivate,
                )
                .map_err(MetalError::from)?;
            let encoder = metal.command_encoder()?;
            call_cast_contiguous(
                metal.metal_device(),
                &encoder,
                metal.kernels(),
                kernel,
                source_type.size_in_bytes(),
                count,
                BufferOffset {
                    buffer: &source,
                    offset_in_bytes: 0,
                },
                &out,
            )
            .map_err(MetalError::from)?;
            (out, dtype)
        } else {
            (source, source_type)
        };
        let storage = MetalStorage::new(buffer.into(), metal.clone(), count, ty);
        let tensor = Tensor::from_storage(
            Storage::Metal(storage),
            info.shape.as_slice(),
            BackpropOp::none(),
            false,
        )
        .to_dtype(dtype)?;
        if source_type != dtype {
            stage_bytes(metal, size)?;
        }
        Ok(tensor)
    }
}

struct Shards {
    files: Vec<Shard>,
    device: MetalDevice,
    scratch: Mutex<Vec<u8>>,
}

impl Drop for Shards {
    fn drop(&mut self) {
        {
            let mut devices = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pending) = devices.get_mut(&self.device.id()) {
                pending.drain_loader();
                if pending.loaders == 0 {
                    devices.remove(&self.device.id());
                }
            }
        }
        if let Err(error) = self.device.flush_and_wait_current() {
            tracing::error!(%error, "failed to finish Metal checkpoint uploads");
        }
    }
}

pub(crate) fn stream_weights(
    paths: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    let shards = Shards::open(paths, device.as_metal_device()?)?;
    Ok(VarBuilder::from_backend(
        Box::new(shards),
        dtype,
        device.clone(),
    ))
}

impl Shards {
    fn open(paths: &[PathBuf], device: &MetalDevice) -> Result<Self> {
        let files = paths
            .iter()
            .map(|path| Shard::open(path))
            .collect::<Result<_>>()?;
        PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(device.id())
            .or_default()
            .loaders += 1;
        Ok(Self {
            files,
            device: device.clone(),
            scratch: Mutex::default(),
        })
    }

    fn lookup(&self, name: &str) -> Result<(&Shard, &TensorInfo)> {
        // Candle resolves duplicate names to the last shard.
        self.files
            .iter()
            .rev()
            .find_map(|s| s.header.info(name).map(|i| (s, i)))
            .ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.into() })
    }

    fn load(&self, shard: &Shard, info: &TensorInfo, dtype: DType, dev: &Device) -> Result<Tensor> {
        let size = info.data_offsets.1 - info.data_offsets.0;
        if let Device::Metal(metal) = dev
            && size > 0
            && matches!(info.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
        {
            return shard.upload_float(info, size, dtype, metal);
        }

        // Preserve Candle's dtype-specific loading rules (e.g. U16 widens to U32).
        let read = |bytes: &mut [u8]| -> Result<Tensor> {
            shard.read(info, bytes)?;
            TensorView::new(info.dtype, info.shape.clone(), bytes)?.load(dev)
        };
        let source = if size > SCRATCH_LIMIT {
            read(&mut vec![0; size])?
        } else {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            if scratch.len() < size {
                let additional = size - scratch.len();
                scratch.reserve_exact(additional);
                scratch.resize(size, 0);
            }
            read(&mut scratch[..size])?
        };
        let source_bytes = source.elem_count() * source.dtype().size_in_bytes();
        let cast = source.dtype() != dtype;
        let result = source.to_dtype(dtype)?;
        drop(source);
        if cast && let Device::Metal(metal) = dev {
            stage_bytes(metal, source_bytes)?;
        }
        Ok(result)
    }
}

impl SimpleBackend for Shards {
    fn get(&self, shape: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let (shard, info) = self.lookup(name)?;
        if info.shape != shape.dims() {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: shape,
                got: Shape::from(info.shape.as_slice()),
            });
        }
        self.load(shard, info, dtype, dev)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        let (shard, info) = self.lookup(name)?;
        self.load(shard, info, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.files.iter().any(|s| s.header.info(name).is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Quantization,
        runtime::metal::{float_bits, quantized::MetalQuantizedLinear},
    };
    use candle_nn::{Linear, Module};

    #[test]
    fn resolves_shards_and_casts_like_candle() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let dir = tempfile::tempdir()?;
        let paths = [dir.path().join("a"), dir.path().join("b")];
        let a = Tensor::new(&[0.5f32, -3.25], &Device::Cpu)?;
        let b = Tensor::new(&[1.125f32, -0.0625], &Device::Cpu)?.to_dtype(DType::BF16)?;
        candle_core::safetensors::save(
            &HashMap::from([("first", a.clone()), ("duplicate", a.clone())]),
            &paths[0],
        )?;
        b.save_safetensors("duplicate", &paths[1])?;
        let vb = stream_weights(&paths, DType::F16, &dev)?;
        for (name, source) in [("first", a), ("duplicate", b)] {
            assert!(vb.contains_tensor(name));
            let expected = source.to_device(&dev)?.to_dtype(DType::F16)?;
            assert_eq!(float_bits(&vb.get(2, name)?)?, float_bits(&expected)?);
            assert_eq!(
                float_bits(&vb.get_unchecked(name)?)?,
                float_bits(&expected)?
            );
        }
        assert!(!vb.contains_tensor("absent"));
        assert!(matches!(
            vb.get(2, "absent"),
            Err(candle_core::Error::CannotFindTensor { .. })
        ));
        assert!(matches!(
            vb.get(3, "duplicate"),
            Err(candle_core::Error::UnexpectedShape { .. })
        ));
        drop(vb);
        // Truncation must fail before a builder can request any tensor data.
        let file = std::fs::OpenOptions::new().write(true).open(&paths[0])?;
        file.set_len(file.metadata()?.len() - 1)?;
        assert!(Shard::open(&paths[0]).is_err());
        Ok(())
    }

    #[test]
    fn reuses_scratch_without_retaining_outliers() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("weights");
        let small = Tensor::zeros(32, DType::U8, &Device::Cpu)?;
        let large = Tensor::zeros(SCRATCH_LIMIT + 1, DType::U8, &Device::Cpu)?;
        candle_core::safetensors::save(
            &HashMap::from([("small", small), ("large", large)]),
            &path,
        )?;
        let shards = Shards::open(&[path], dev.as_metal_device()?)?;
        let scratch = || {
            let buf = shards.scratch.lock().unwrap();
            (buf.as_ptr(), buf.capacity())
        };
        shards.get_unchecked("small", DType::U8, &dev)?;
        let first = scratch();
        assert!(first.1 >= 32 && first.1 <= SCRATCH_LIMIT);
        for name in ["small", "large", "small"] {
            shards.get_unchecked(name, DType::U8, &dev)?;
            assert_eq!(scratch(), first);
        }
        Ok(())
    }

    #[test]
    fn pending_budget_and_overlapping_loader_drains() {
        let mut pending = Pending::default();
        pending.loaders += 1;
        assert!(!pending.stage_needs_flush(STAGING_BUDGET - 1));
        pending.loaders += 1;
        assert!(pending.stage_needs_flush(1));
        assert_eq!(pending.bytes, 0);

        assert!(!pending.stage_needs_flush(4096));
        pending.drain_loader();
        assert_eq!((pending.loaders, pending.bytes), (1, 0));
        assert!(!pending.stage_needs_flush(1));
        pending.drain_loader();
        assert_eq!((pending.loaders, pending.bytes), (0, 0));
    }

    #[test]
    fn batched_projection_flush_preserves_outputs_and_drains_tail() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let metal = dev.as_metal_device()?;
        let weights = Tensor::arange(0u32, 2048, &dev)?
            .reshape((32, 64))?
            .to_dtype(DType::F16)?;
        let input = Tensor::ones((1, 64), DType::F16, &dev)?.affine(0.125, 0.)?;
        for format in [Quantization::Q8, Quantization::Q4] {
            let pack = || MetalQuantizedLinear::new(Linear::new(weights.clone(), None), format);
            let expected = float_bits(&pack()?.forward(&input)?)?;
            let vb = stream_weights(&[], DType::F16, &dev)?;
            let layer = pack()?;
            stage_bytes(metal, STAGING_BUDGET)?;
            let tail = pack()?;
            drop(vb);
            for l in [layer, tail] {
                assert_eq!(float_bits(&l.forward(&input)?)?, expected);
            }
        }
        Ok(())
    }
}
