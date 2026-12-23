//! Checkpoint discovery, JSON loading, bounded safetensors streaming, and shared configuration validation.

use crate::api::error::Error;
use candle_core::{DType, Device, Shape, Tensor, safetensors::Load};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use safetensors::{
    SafeTensorError,
    tensor::{Metadata, TensorInfo, TensorView},
};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

// Same header size limit as safetensors::SafeTensors::read_metadata.
const MAX_SAFETENSORS_HEADER_LEN: u64 = 100_000_000;
// Reuse a bounded host staging buffer for small/medium tensors; larger tensors use
// transient buffers that are released immediately after upload.
const STREAM_SCRATCH_LIMIT: usize = 8 << 20;

/// Open immutable checkpoint shards for model construction.
pub(crate) fn load_safetensors(
    paths: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> candle_core::Result<VarBuilder<'static>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if device.is_metal() {
        return super::metal::checkpoint::stream_weights(paths, dtype, device);
    }
    if device.is_cuda() {
        return stream_weights(paths, dtype, device);
    }
    // SAFETY: Model checkpoint files must remain unchanged while mapped.
    unsafe { VarBuilder::from_mmaped_safetensors(paths, dtype, device) }
}

/// Stream safetensors shards through a bounded reusable host staging buffer instead
/// of keeping every shard memory-mapped for the entire model load.
pub(crate) fn stream_weights(
    paths: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> candle_core::Result<VarBuilder<'static>> {
    let shards = BoundedShards::open(paths)?;
    Ok(VarBuilder::from_backend(
        Box::new(shards),
        dtype,
        device.clone(),
    ))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(file: &Mutex<File>, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut guard = file.lock().unwrap_or_else(|e| e.into_inner());
    guard.seek(SeekFrom::Start(offset))?;
    guard.read_exact(buf)
}

struct SafetensorsShard {
    #[cfg(any(unix, windows))]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: Mutex<File>,
    header: Metadata,
    data_start: u64,
}

impl SafetensorsShard {
    fn open(path: &Path) -> candle_core::Result<Self> {
        let raw_file = File::open(path)?;
        let len = raw_file.metadata()?.len();
        if len < 8 {
            return Err(SafeTensorError::HeaderTooSmall.into());
        }
        #[cfg(any(unix, windows))]
        let file = raw_file;
        #[cfg(not(any(unix, windows)))]
        let file = Mutex::new(raw_file);

        let mut prefix = [0u8; 8];
        read_exact_at(&file, &mut prefix, 0)?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len > MAX_SAFETENSORS_HEADER_LEN {
            return Err(SafeTensorError::HeaderTooLarge.into());
        }
        let header_len_usize =
            usize::try_from(header_len).map_err(|_| SafeTensorError::HeaderTooLarge)?;
        let data_start = 8u64
            .checked_add(header_len)
            .ok_or(SafeTensorError::InvalidHeaderLength)?;
        if data_start > len {
            return Err(SafeTensorError::InvalidHeaderLength.into());
        }
        let mut bytes = vec![0u8; header_len_usize];
        read_exact_at(&file, &mut bytes, 8)?;
        let header_str = std::str::from_utf8(&bytes).map_err(SafeTensorError::InvalidHeader)?;
        // Metadata's deserializer validates shapes, byte sizes, and contiguous offsets.
        let header: Metadata = serde_json::from_str(header_str)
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

    fn read_bytes(&self, info: &TensorInfo, bytes: &mut [u8]) -> candle_core::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let offset = self
            .data_start
            .checked_add(info.data_offsets.0 as u64)
            .ok_or(SafeTensorError::ValidationOverflow)?;
        read_exact_at(&self.file, bytes, offset)?;
        Ok(())
    }
}

struct BoundedShards {
    files: Vec<SafetensorsShard>,
    scratch: Mutex<Vec<u8>>,
}

impl BoundedShards {
    fn open(paths: &[PathBuf]) -> candle_core::Result<Self> {
        let files = paths
            .iter()
            .map(|path| SafetensorsShard::open(path).map_err(|err| err.with_path(path)))
            .collect::<candle_core::Result<_>>()?;
        Ok(Self {
            files,
            scratch: Mutex::default(),
        })
    }

    fn lookup(&self, name: &str) -> candle_core::Result<(&SafetensorsShard, &TensorInfo)> {
        // Match Candle's multi-shard precedence: the last shard wins for duplicate keys.
        self.files
            .iter()
            .rev()
            .find_map(|shard| shard.header.info(name).map(|info| (shard, info)))
            .ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.into() })
    }

    fn load(
        &self,
        shard: &SafetensorsShard,
        info: &TensorInfo,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        // `safetensors` validates the forward element product, which zeroes out when a
        // leading dimension is 0; validate trailing stride products in reverse so Candle's
        // contiguous-stride computation cannot overflow on crafted zero-sized shapes.
        info.shape
            .iter()
            .rev()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or(SafeTensorError::ValidationOverflow)?;
        let size = info.data_offsets.1 - info.data_offsets.0;
        let read_tensor = |bytes: &mut [u8]| -> candle_core::Result<Tensor> {
            shard.read_bytes(info, bytes)?;
            TensorView::new(info.dtype, info.shape.clone(), bytes)?.load(dev)
        };
        let source = if size == 0 {
            read_tensor(&mut [])?
        } else if size > STREAM_SCRATCH_LIMIT {
            read_tensor(&mut vec![0u8; size])?
        } else {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            if scratch.len() < size {
                let additional = size - scratch.len();
                scratch.reserve_exact(additional);
                scratch.resize(size, 0);
            }
            read_tensor(&mut scratch[..size])?
        };
        source.to_dtype(dtype)
    }
}

impl SimpleBackend for BoundedShards {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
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

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        let (shard, info) = self.lookup(name)?;
        self.load(shard, info, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.files
            .iter()
            .any(|shard| shard.header.info(name).is_some())
    }
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

pub fn collect_safetensors(model_dir: &Path, model_name: &str) -> Result<Vec<PathBuf>, Error> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let index: SafetensorsIndex =
            load_json_config(&index_path, model_name, "model.safetensors.index.json")?;
        let files: BTreeSet<_> = index
            .weight_map
            .into_values()
            .map(|name| model_dir.join(name))
            .collect();
        if files.is_empty() {
            return Err(Error::config(format!(
                "{model_name}: safetensors index contains no weight shards"
            )));
        }
        for file in &files {
            if !file.is_file() {
                return Err(Error::config(format!(
                    "{model_name}: safetensors index references missing shard {}",
                    file.display()
                )));
            }
        }
        return Ok(files.into_iter().collect());
    }
    let single = model_dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let entries = std::fs::read_dir(model_dir).map_err(|error| {
        Error::config(format!(
            "{model_name}: cannot read model dir {}: {error}",
            model_dir.display()
        ))
    })?;
    let mut shards = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|error| {
                Error::config(format!(
                    "{model_name}: error reading entry in model dir {}: {error}",
                    model_dir.display()
                ))
            })?
            .path();
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("model-") && name.ends_with(".safetensors"))
        {
            shards.push(path);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(Error::config(format!(
            "{model_name}: no model.safetensors or model-*.safetensors found in {}",
            model_dir.display()
        )));
    }
    Ok(shards)
}

pub fn load_json_config<T: serde::de::DeserializeOwned>(
    path: impl AsRef<Path>,
    model_name: &str,
    file_name: &str,
) -> Result<T, Error> {
    let contents = std::fs::read_to_string(path)?;
    serde_json::from_str(&contents).map_err(|error| {
        Error::config(format!("failed to parse {model_name} {file_name}: {error}"))
    })
}

/// Load an optional JSON sidecar. Absence is allowed; malformed or unreadable
/// files are reported instead of silently changing inference behavior.
pub fn load_optional_json_config<T: serde::de::DeserializeOwned>(
    path: impl AsRef<Path>,
    model_name: &str,
    file_name: &str,
) -> Result<Option<T>, Error> {
    let path = path.as_ref();
    let contents = match std::fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(Error::Io(error)),
    };
    serde_json::from_str(&contents).map(Some).map_err(|error| {
        Error::config(format!("failed to parse {model_name} {file_name}: {error}"))
    })
}

pub const fn default_true() -> bool {
    true
}

pub const fn default_rescale_factor() -> f32 {
    1.0 / 255.0
}

pub fn validate_image_mean_std(
    model_name: &str,
    image_mean: &[f32],
    image_std: &[f32],
) -> Result<(), Error> {
    if image_mean.len() != 3 || image_std.len() != 3 {
        return Err(Error::config(format!(
            "{model_name} image_mean/std must have length 3, got mean={} std={}",
            image_mean.len(),
            image_std.len()
        )));
    }
    Ok(())
}

pub fn validate_patch_merge_temporal(
    model_name: &str,
    patch_size: usize,
    merge_size: usize,
    temporal_patch_size: usize,
) -> Result<(), Error> {
    if patch_size == 0 || merge_size == 0 || temporal_patch_size == 0 {
        return Err(Error::config(format!(
            "{model_name} patch_size/merge_size/temporal_patch_size must be > 0"
        )));
    }
    Ok(())
}

/// Open a PyTorch state dictionary stored directly or under `model`.
pub(crate) fn pytorch_builder(
    path: &Path,
    probe: &str,
    device: &candle_core::Device,
) -> candle_core::Result<candle_nn::VarBuilder<'static>> {
    let plain = candle_nn::VarBuilder::from_pth(path, candle_core::DType::F32, device);
    if let Ok(builder) = &plain
        && builder.contains_tensor(probe)
    {
        return plain;
    }
    let builder =
        candle_nn::VarBuilder::from_pth_with_state(path, candle_core::DType::F32, "model", device)?;
    if !builder.contains_tensor(probe) {
        candle_core::bail!("PyTorch checkpoint {} is missing {probe}", path.display());
    }
    Ok(builder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn index_is_authoritative_and_deduplicates_shards() {
        let directory = tempfile::tempdir().unwrap();
        fs::write(directory.path().join("model-00001.safetensors"), []).unwrap();
        fs::write(directory.path().join("model-00002.safetensors"), []).unwrap();
        fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00002.safetensors","b":"model-00001.safetensors","c":"model-00002.safetensors"}}"#,
        )
        .unwrap();
        let files = collect_safetensors(directory.path(), "test").unwrap();
        assert_eq!(files.len(), 2);
        assert!(files[0].ends_with("model-00001.safetensors"));
        assert!(files[1].ends_with("model-00002.safetensors"));
    }

    #[test]
    fn index_rejects_missing_shard() {
        let directory = tempfile::tempdir().unwrap();
        fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"missing.safetensors"}}"#,
        )
        .unwrap();
        assert!(collect_safetensors(directory.path(), "test").is_err());
    }

    #[test]
    fn optional_json_distinguishes_absent_from_malformed() {
        let directory = tempfile::tempdir().unwrap();
        let missing: Option<serde_json::Value> = load_optional_json_config(
            directory.path().join("missing.json"),
            "test",
            "missing.json",
        )
        .unwrap();
        assert!(missing.is_none());
        fs::write(directory.path().join("broken.json"), "{").unwrap();
        assert!(
            load_optional_json_config::<serde_json::Value>(
                directory.path().join("broken.json"),
                "test",
                "broken.json"
            )
            .is_err()
        );
    }

    #[test]
    fn stream_weights_resolves_shards_casts_and_validates_errors() -> candle_core::Result<()> {
        let dir = tempfile::tempdir()?;
        let paths = [
            dir.path().join("a.safetensors"),
            dir.path().join("b.safetensors"),
        ];
        let a = Tensor::new(&[0.5f32, -3.25], &Device::Cpu)?;
        let b = Tensor::new(&[1.125f32, -0.0625], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let empty = Tensor::zeros((0, 4), DType::F32, &Device::Cpu)?;
        candle_core::safetensors::save(
            &HashMap::from([
                ("first", a.clone()),
                ("duplicate", a.clone()),
                ("empty", empty.clone()),
            ]),
            &paths[0],
        )?;
        b.save_safetensors("duplicate", &paths[1])?;

        let vb = stream_weights(&paths, DType::F16, &Device::Cpu)?;
        for (name, source) in [("first", a), ("duplicate", b)] {
            assert!(vb.contains_tensor(name));
            let expected = source
                .to_dtype(DType::F16)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            assert_eq!(
                vb.get(2, name)?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
                expected
            );
            assert_eq!(
                vb.get_unchecked(name)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?,
                expected
            );
        }
        assert_eq!(vb.get((0, 4), "empty")?.dims(), [0, 4]);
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

        // Truncated data body must fail eagerly on open and include the shard path.
        let file = fs::OpenOptions::new().write(true).open(&paths[0])?;
        file.set_len(file.metadata()?.len() - 1)?;
        let err = stream_weights(&paths, DType::F32, &Device::Cpu)
            .err()
            .expect("truncated shard should fail");
        assert!(err.to_string().contains("a.safetensors"), "{err}");

        // Short header (< 8 bytes) and oversized header length must fail eagerly on open.
        let short = dir.path().join("short.safetensors");
        fs::write(&short, [1u8, 2, 3])?;
        assert!(SafetensorsShard::open(&short).is_err());

        let huge = dir.path().join("huge.safetensors");
        fs::write(&huge, (MAX_SAFETENSORS_HEADER_LEN + 1).to_le_bytes())?;
        assert!(SafetensorsShard::open(&huge).is_err());

        // Zero-sized tensor whose trailing dimensions overflow reverse stride multiplication.
        let crafted = dir.path().join("crafted.safetensors");
        let header = format!(
            r#"{{"bad":{{"dtype":"U8","shape":[0,{},2],"data_offsets":[0,0]}}}}"#,
            usize::MAX
        );
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header.as_bytes());
        fs::write(&crafted, raw)?;
        let crafted_vb = stream_weights(&[crafted], DType::U8, &Device::Cpu)?;
        assert!(crafted_vb.get_unchecked("bad").is_err());

        let empty_shards = stream_weights(&[], DType::F32, &Device::Cpu)?;
        assert!(!empty_shards.contains_tensor("anything"));
        Ok(())
    }

    #[test]
    fn stream_weights_reuses_bounded_scratch_without_retaining_outliers() -> candle_core::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("weights.safetensors");
        let small = Tensor::zeros(32, DType::U8, &Device::Cpu)?;
        let large = Tensor::zeros(STREAM_SCRATCH_LIMIT + 1, DType::U8, &Device::Cpu)?;
        candle_core::safetensors::save(
            &HashMap::from([("small", small), ("large", large)]),
            &path,
        )?;
        let shards = BoundedShards::open(&[path])?;
        let scratch = || {
            let buf = shards.scratch.lock().unwrap();
            (buf.as_ptr(), buf.capacity())
        };
        shards.get_unchecked("small", DType::U8, &Device::Cpu)?;
        let first = scratch();
        assert!(first.1 >= 32 && first.1 <= STREAM_SCRATCH_LIMIT);
        for name in ["small", "large", "small"] {
            shards.get_unchecked(name, DType::U8, &Device::Cpu)?;
            assert_eq!(scratch(), first);
        }
        Ok(())
    }
}
