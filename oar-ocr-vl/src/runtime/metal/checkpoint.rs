//! Keep only the current checkpoint tensor resident while packing weights.
use candle_core::{DType, Device, Result, Shape, Tensor, safetensors::Load};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use safetensors::{
    SafeTensors,
    tensor::{Metadata, TensorView},
};
use std::{fs::File, os::unix::fs::FileExt, path::PathBuf};

struct Shard {
    file: File,
    header: Metadata,
    data_start: u64,
}

struct Shards(Vec<Shard>);

pub(crate) fn stream_weights(
    paths: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    let mut shards = Vec::with_capacity(paths.len());
    for path in paths {
        let file = File::open(path)?;
        // SAFETY: The checkpoint is immutable during loading. Only the validated
        // header is accessed through this mapping, which drops before any uploads.
        let mapping = unsafe { memmap2::Mmap::map(&file)? };
        let (len, header) = SafeTensors::read_metadata(&mapping)?;
        shards.push(Shard {
            file,
            header,
            data_start: (8 + len) as u64,
        });
    }
    Ok(VarBuilder::from_backend(
        Box::new(Shards(shards)),
        dtype,
        device.clone(),
    ))
}

impl SimpleBackend for Shards {
    fn get(&self, shape: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let tensor = self.get_unchecked(name, dtype, dev)?;
        if tensor.shape() != &shape {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: shape,
                got: tensor.shape().clone(),
            });
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        // Candle resolves duplicate names to the last shard.
        let (shard, info) = self
            .0
            .iter()
            .rev()
            .find_map(|s| s.header.info(name).map(|i| (s, i)))
            .ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.into() })?;
        let (start, end) = info.data_offsets;
        let mut data = vec![0; end - start];
        shard
            .file
            .read_exact_at(&mut data, shard.data_start + start as u64)?;
        TensorView::new(info.dtype, info.shape.clone(), &data)?
            .load(dev)?
            .to_dtype(dtype)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.0.iter().any(|s| s.header.info(name).is_some())
    }
}
