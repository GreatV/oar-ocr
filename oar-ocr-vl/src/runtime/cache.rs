//! KV-cache wrapper supporting head-only trimming and gather.
//!
//! Unlike `candle_nn::kv_cache::KvCache` (only `append` / `reset`), this lets
//! callers roll the cache back to an earlier sequence length or keep an
//! arbitrary subset of positions, leaving the rest of the attention path intact.
//!
//! Append uses a fixed-capacity backing tensor and `slice_set`, so speculative
//! verification never copies the accepted history. `kv` contains narrow views
//! over that backing storage and rollback only changes the logical length.

use candle_core::{Result, Tensor};

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
#[derive(Debug, Clone)]
enum Q8Kv {
    #[cfg(feature = "cuda")]
    Cuda(super::cuda::kv_q8::CudaQ8Kv),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(super::metal::kv_q8::MetalQ8Kv),
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
impl Q8Kv {
    fn supported(device: &candle_core::Device) -> bool {
        #[cfg(all(feature = "cuda", feature = "metal", target_os = "macos"))]
        {
            device.is_cuda() || super::metal::supports_apple7(device)
        }
        #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
        {
            device.is_cuda()
        }
        #[cfg(all(not(feature = "cuda"), feature = "metal", target_os = "macos"))]
        {
            super::metal::supports_apple7(device)
        }
    }

    fn new(k: &Tensor, capacity: usize) -> Result<Self> {
        match k.device() {
            #[cfg(feature = "cuda")]
            candle_core::Device::Cuda(_) => {
                super::cuda::kv_q8::CudaQ8Kv::new(k, capacity).map(Self::Cuda)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            candle_core::Device::Metal(_) => {
                super::metal::kv_q8::MetalQ8Kv::new(k, capacity).map(Self::Metal)
            }
            _ => candle_core::bail!("unsupported Q8 KV device"),
        }
    }

    fn copy_prefix(&mut self, old: &Self, len: usize) -> Result<()> {
        match (self, old) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(dst), Self::Cuda(src)) => dst.copy_prefix(src, len),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            (Self::Metal(dst), Self::Metal(src)) => dst.copy_prefix(src, len),
            #[cfg(all(feature = "cuda", feature = "metal", target_os = "macos"))]
            _ => candle_core::bail!("Q8 cache backend changed"),
        }
    }

    fn capacity(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(cache) => cache.capacity(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(cache) => cache.capacity(),
        }
    }

    fn append(&self, k: &Tensor, v: &Tensor, start: usize) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(cache) => cache.append(k, v, start),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(cache) => cache.append(k, v, start),
        }
    }

    fn attend(&self, q: &Tensor, len: usize, scale: f64) -> Result<Tensor> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(cache) => cache.attend(q, len, scale),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(cache) => cache.attend(q, len, scale),
        }
    }
}

/// Append-and-trim KV cache.
///
/// `Clone` mirrors `candle_nn::kv_cache::KvCache::Clone`: it produces a
/// shallow copy that shares the same underlying `Tensor` storage. Cheap; only
/// useful for structures that need to derive `Clone` (e.g. GLM-OCR's text
/// model, which is held by value in multiple places).
#[derive(Debug, Clone)]
pub struct TrimmableKvCache {
    /// Concatenation axis (typically `2` for the seq dim of `(B, H, T, D)` tensors).
    cat_dim: usize,
    /// Full-capacity backing storage, allocated lazily once the batch/head
    /// dimensions are known and retained across page-level resets.
    storage: Option<(Tensor, Tensor)>,
    /// Current `(B, H, cur_len, D)` views into `storage`.
    kv: Option<(Tensor, Tensor)>,
    cur_len: usize,
    /// Capacity of `storage` along `cat_dim`, zero until the first `append`
    /// or `initialize_storage` call. `append` grows this organically (like a
    /// `Vec`) instead of jumping straight to `configured_capacity`, so a
    /// cache that never needs a fixed CUDA-graph buffer doesn't pay for one.
    capacity: usize,
    /// Capacity requested via `new()`. Used by `initialize_storage` (CUDA
    /// graph decode paths that need a fixed-size buffer pinned before the
    /// first append) and the `max_seq_len()` accessor; organic growth in
    /// `append` does not preallocate to this size.
    configured_capacity: usize,
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    quantization: crate::KvCacheQuantization,
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    q8: Option<Box<Q8Kv>>,
}

// `TrimmableKvCache` lives at the crate root so every model's attention path
// can store one. Several of its trim/gather methods (`trim_to`,
// `keep_indices`, `current_seq_len`, `max_seq_len`, `k`, `v`) are not used on
// the baseline decode path; they stay available for external callers without
// triggering dead-code warnings.
#[allow(dead_code)]
impl TrimmableKvCache {
    pub fn new(cat_dim: usize, max_len: usize) -> Self {
        Self {
            cat_dim,
            storage: None,
            kv: None,
            cur_len: 0,
            capacity: 0,
            configured_capacity: max_len,
            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            quantization: crate::KvCacheQuantization::None,
            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            q8: None,
        }
    }

    /// Borrow the backing tensors of a single CUDA slot while its owner holds the graph lock.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn from_slot(k: &Tensor, v: &Tensor, len: usize) -> Result<Self> {
        let (batch, _, capacity, _) = k.dims4()?;
        if batch != 1 || k.dims() != v.dims() {
            candle_core::bail!("invalid single-slot KV layout");
        }
        let mut cache = Self::new(2, capacity);
        cache.capacity = capacity;
        cache.storage = Some((k.clone(), v.clone()));
        cache.set_current_len(len)?;
        Ok(cache)
    }

    pub fn new_with_quant(
        cat_dim: usize,
        max_len: usize,
        kv_quant: crate::KvCacheQuantization,
    ) -> Self {
        let mut cache = Self::new(cat_dim, max_len);
        cache.configure_quantization(kv_quant);
        cache
    }

    // Called when constructing a decoder, before the first append.
    pub(crate) fn configure_quantization(&mut self, _mode: crate::KvCacheQuantization) {
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        {
            self.quantization = _mode;
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn allows_dense_graphs(&self) -> bool {
        self.quantization != crate::KvCacheQuantization::Q8
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn uses_q8(&self, x: &Tensor, dim: usize) -> bool {
        self.quantization == crate::KvCacheQuantization::Q8
            && self.cat_dim == 2
            && self.kv.is_none()
            && x.dims().first() == Some(&1)
            && matches!(dim, 64 | 128)
            && matches!(
                x.dtype(),
                candle_core::DType::F16 | candle_core::DType::BF16
            )
            && Q8Kv::supported(x.device())
    }

    /// Append once. For the initial multi-token prompt the caller attends to
    /// the original K/V. Subsequent rows attend to their respective live prefix.
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn append_q8(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
    ) -> Result<Option<Tensor>> {
        let (batch, heads, seq, dim) = q.dims4()?;
        let (kb, kh, ks, kd) = k.dims4()?;
        if !self.uses_q8(q, dim)
            || batch != 1
            || kb != batch
            || kh == 0
            || heads == 0
            || !heads.is_multiple_of(kh)
            || seq == 0
            || ks != seq
            || kd != dim
            || k.dtype() != q.dtype()
            || !k.device().same_device(q.device())
        {
            candle_core::bail!("incompatible Q8 query and KV geometry");
        }
        if v.shape() != k.shape() || v.dtype() != k.dtype() || !v.device().same_device(k.device()) {
            candle_core::bail!("Q8 values must match the key shape, dtype and device");
        }
        // A prior padded batch may have left a reusable dense allocation at reset.
        if self.storage.is_some() {
            if self.cur_len != 0 {
                candle_core::bail!("cannot quantize a live dense KV prefix");
            }
            self.storage = None;
            self.capacity = 0;
        }
        let required = self
            .cur_len
            .checked_add(seq)
            .ok_or_else(|| candle_core::Error::Msg("Q8 cache length overflow".into()))?;
        let past = self.cur_len;
        if self
            .q8
            .as_ref()
            .is_none_or(|cache| required > cache.capacity())
        {
            let capacity = required
                .saturating_add(128)
                .max(self.capacity.saturating_mul(2));
            let capacity = if required <= self.configured_capacity {
                capacity.min(self.configured_capacity)
            } else {
                capacity
            };
            let mut grown = Q8Kv::new(k, capacity)?;
            if let Some(old) = &self.q8 {
                grown.copy_prefix(old, past)?;
            }
            self.q8 = Some(Box::new(grown));
            self.capacity = capacity;
        }
        let cache = self.q8.as_ref().expect("Q8 storage initialized");
        cache.append(k, v, past)?;
        let output = if past == 0 && seq > 1 {
            None
        } else {
            Some(cache.attend(q, required, scale)?)
        };
        self.cur_len = required;
        Ok(output)
    }

    /// Append `(k_new, v_new)` into preallocated storage and return current
    /// logical K/V views.
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        if self.q8.is_some() {
            if self.cur_len != 0 {
                candle_core::bail!("cannot append dense KV to a live Q8 prefix");
            }
            self.reset();
        }
        let new_len = k_new.dim(self.cat_dim)?;
        let reusable = self.storage.as_ref().is_some_and(|(storage_k, storage_v)| {
            storage_k.dtype() == k_new.dtype()
                && storage_v.dtype() == v_new.dtype()
                && storage_k.device().same_device(k_new.device())
                && storage_v.device().same_device(v_new.device())
                && storage_k.dims().len() == k_new.dims().len()
                && storage_k
                    .dims()
                    .iter()
                    .zip(k_new.dims())
                    .enumerate()
                    .all(|(dim, (stored, new))| dim == self.cat_dim || stored == new)
                && storage_v
                    .dims()
                    .iter()
                    .zip(v_new.dims())
                    .enumerate()
                    .all(|(dim, (stored, new))| dim == self.cat_dim || stored == new)
        });
        if self.storage.is_some() && !reusable {
            self.storage = None;
            self.kv = None;
            self.cur_len = 0;
        }
        // Compatibility changes start a new logical cache. Compute this only
        // after the reset above; otherwise the old length becomes a zero-filled
        // prefix in the replacement storage.
        let required = self.cur_len + new_len;
        if self.storage.is_none() {
            // Grow from what's actually needed rather than jumping straight
            // to `configured_capacity`: most callers never trigger a CUDA
            // graph (which instead pins a fixed buffer up front via
            // `initialize_storage`), so a short document should not reserve
            // e.g. 16K tokens of K/V per layer on its first token.
            let capacity = required;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let capacity = if new_len > 1 && k_new.device().is_metal() {
                // Let the first decode append directly to the prefill storage.
                required
                    .saturating_add(128)
                    .min(self.configured_capacity.max(required))
            } else {
                capacity
            };
            let mut shape = k_new.dims().to_vec();
            shape[self.cat_dim] = capacity;
            let mut v_shape = v_new.dims().to_vec();
            v_shape[self.cat_dim] = capacity;
            self.capacity = capacity;
            self.storage = Some((
                Tensor::zeros(shape.as_slice(), k_new.dtype(), k_new.device())?,
                Tensor::zeros(v_shape.as_slice(), v_new.dtype(), v_new.device())?,
            ));
        } else if required > self.capacity {
            let new_capacity = self.capacity + self.capacity.max(new_len);
            let mut k_shape = k_new.dims().to_vec();
            k_shape[self.cat_dim] = new_capacity;
            let mut v_shape = v_new.dims().to_vec();
            v_shape[self.cat_dim] = new_capacity;
            // Grow K and drop the old K buffer before allocating V so transient
            // VRAM stays near 2.5x rather than peaking at 4x (old + extra + cat).
            // Clear metadata before taking storage so an OOM leaves an empty,
            // internally consistent cache rather than `storage: None` with `cur_len > 0`.
            self.kv = None;
            let cur_len = self.cur_len;
            self.cur_len = 0;
            self.capacity = 0;
            let (old_k, old_v) = self.storage.take().expect("storage initialized");
            let new_k = Tensor::zeros(k_shape.as_slice(), k_new.dtype(), k_new.device())?;
            if cur_len > 0 {
                let live_k = old_k.narrow(self.cat_dim, 0, cur_len)?.contiguous()?;
                new_k.slice_set(&live_k, self.cat_dim, 0)?;
            }
            drop(old_k);
            let new_v = Tensor::zeros(v_shape.as_slice(), v_new.dtype(), v_new.device())?;
            if cur_len > 0 {
                let live_v = old_v.narrow(self.cat_dim, 0, cur_len)?.contiguous()?;
                new_v.slice_set(&live_v, self.cat_dim, 0)?;
            }
            drop(old_v);
            self.storage = Some((new_k, new_v));
            self.capacity = new_capacity;
            self.cur_len = cur_len;
        }

        let (storage_k, storage_v) = self.storage.as_mut().expect("storage initialized");
        storage_k.slice_set(k_new, self.cat_dim, self.cur_len)?;
        storage_v.slice_set(v_new, self.cat_dim, self.cur_len)?;
        self.cur_len = required;
        let k_all = storage_k.narrow(self.cat_dim, 0, self.cur_len)?;
        let v_all = storage_v.narrow(self.cat_dim, 0, self.cur_len)?;
        self.kv = Some((k_all.clone(), v_all.clone()));
        Ok((k_all, v_all))
    }

    /// Drop everything at sequence indices `>= len`. No-op if `len >= cur_len`.
    pub fn trim_to(&mut self, len: usize) -> Result<()> {
        if len >= self.cur_len {
            return Ok(());
        }
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        if self.q8.is_some() {
            self.cur_len = len;
            return Ok(());
        }
        if len == 0 {
            self.reset();
            return Ok(());
        }
        // `cur_len > 0` implies `kv.is_some()` by the invariant maintained in
        // `append` / `reset`.
        if self.kv.is_none() {
            return Err(candle_core::Error::Msg(
                "TrimmableKvCache::trim_to: cache empty but cur_len > 0".into(),
            ));
        }
        let (storage_k, storage_v) = self.storage.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(
                "TrimmableKvCache::trim_to: storage empty but cur_len > 0".into(),
            )
        })?;
        let k = storage_k.narrow(self.cat_dim, 0, len)?;
        let v = storage_v.narrow(self.cat_dim, 0, len)?;
        self.kv = Some((k, v));
        self.cur_len = len;
        Ok(())
    }

    /// Gather the cache to keep only the supplied positions, in the supplied
    /// order — e.g. keep `[0..prefix_len)` (an accepted history) then append
    /// a selected subset of newer positions.
    ///
    /// Each index must be `< current_seq_len()`. Indices may be repeated,
    /// though typical callers pass distinct positions.
    pub fn keep_indices(&mut self, indices: &[u32]) -> Result<()> {
        for &i in indices {
            if (i as usize) >= self.cur_len {
                return Err(candle_core::Error::Msg(format!(
                    "TrimmableKvCache::keep_indices: index {} out of bounds (cur_len={})",
                    i, self.cur_len
                )));
            }
        }
        if indices.iter().enumerate().all(|(i, &x)| x as usize == i) {
            return self.trim_to(indices.len());
        }
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        if self.q8.is_some() {
            candle_core::bail!("Q8 keep_indices only supports an identity prefix");
        }
        let Some((k, v)) = self.kv.as_ref() else {
            return Err(candle_core::Error::Msg(
                "TrimmableKvCache::keep_indices on empty cache".into(),
            ));
        };
        let device = k.device();
        // `Tensor::new(&[u32], device)` lands the slice directly via candle's
        // `NdArray for &[S]` impl — no `indices.to_vec()` allocation needed.
        let idx_t = Tensor::new(indices, device)?;
        let new_k = k.index_select(&idx_t, self.cat_dim)?.contiguous()?;
        let new_v = v.index_select(&idx_t, self.cat_dim)?.contiguous()?;
        self.cur_len = 0;
        self.kv = None;
        self.append(&new_k, &new_v).map(|_| ())
    }

    pub fn current_seq_len(&self) -> usize {
        self.cur_len
    }

    /// Ensure fixed-capacity storage exists without retaining a logical token.
    /// This is used by CUDA-graph decode paths whose device kernel writes at a
    /// runtime offset while the host only tracks the resulting logical length.
    pub fn initialize_storage(&mut self, template: &Tensor) -> Result<()> {
        self.initialize_storage_with_capacity(template, self.configured_capacity)
    }

    /// Ensure fixed-capacity storage of exactly `capacity` tokens exists.
    /// CUDA graphs capture the backing pointers and the physical head stride,
    /// so a larger existing allocation cannot be reused with a smaller
    /// captured `cache_len` value.
    pub fn initialize_storage_with_capacity(
        &mut self,
        template: &Tensor,
        capacity: usize,
    ) -> Result<()> {
        if capacity == 0 {
            return Err(candle_core::Error::Msg(
                "TrimmableKvCache capacity must be non-zero".into(),
            ));
        }
        let reusable = self.storage.as_ref().is_some_and(|(storage_k, storage_v)| {
            self.capacity == capacity
                && storage_k.dtype() == template.dtype()
                && storage_v.dtype() == template.dtype()
                && storage_k.device().same_device(template.device())
                && storage_v.device().same_device(template.device())
                && storage_k.dims().len() == template.dims().len()
                && storage_k
                    .dims()
                    .iter()
                    .zip(template.dims())
                    .enumerate()
                    .all(|(dim, (stored, new))| {
                        if dim == self.cat_dim {
                            *stored == capacity
                        } else {
                            stored == new
                        }
                    })
                && storage_v.dims() == storage_k.dims()
        });
        if !reusable {
            let mut shape = template.dims().to_vec();
            shape[self.cat_dim] = capacity;
            self.capacity = capacity;
            self.storage = Some((
                Tensor::zeros(shape.as_slice(), template.dtype(), template.device())?,
                Tensor::zeros(shape.as_slice(), template.dtype(), template.device())?,
            ));
            self.kv = None;
            self.cur_len = 0;
        }
        Ok(())
    }

    /// Layout of the fixed-capacity storage: `(batch, capacity)`, present
    /// only while fixed storage exists. Callers compare it against the
    /// incoming request: graphs can disappear while their fixed KV survives
    /// (the bucket-ceiling eager fallback), so the storage — not the graph —
    /// is what decides reuse.
    pub fn fixed_storage_layout(&self) -> Option<(usize, usize)> {
        self.storage
            .as_ref()
            .map(|(storage_k, _)| (storage_k.dim(0).unwrap_or(0), self.capacity))
    }

    /// Drop fixed-capacity storage entirely, restoring the organically
    /// grown eager form. Returns the backing tensors so the caller can free
    /// them next to a context drain; nothing is retained.
    pub fn take_fixed_storage(&mut self) -> Option<(Tensor, Tensor)> {
        let storage = self.storage.take()?;
        self.kv = None;
        self.cur_len = 0;
        self.capacity = 0;
        Some(storage)
    }

    /// Shrink fixed-capacity storage back to the organically grown form,
    /// preserving the live history: the `cur_len` prefix is copied into
    /// fresh right-sized tensors that become the backing storage, and the
    /// old bucket is returned so the caller can free it next to a context
    /// drain. Used when a CUDA-graph capture fails after the buckets were
    /// preallocated — the eager fallback keeps its KV while the unused spare
    /// capacity stops holding memory.
    ///
    /// The shrunk copies are allocated BEFORE `self` is touched: this
    /// recovery runs right after an allocation failure (typically OOM), so
    /// these copies are exactly what may fail — and a failure must leave
    /// the cache exactly as it was, fixed storage included.
    pub fn shrink_fixed_storage_preserving_history(&mut self) -> Result<Option<(Tensor, Tensor)>> {
        if self.storage.is_none() {
            return Ok(None);
        }
        if self.cur_len == 0 {
            // Nothing to preserve and nothing to allocate: taking is safe.
            self.kv = None;
            self.capacity = 0;
            return Ok(self.storage.take());
        }
        let (storage_k, storage_v) = self.storage.as_ref().expect("storage checked above");
        let new_k = Self::compact_prefix(storage_k, self.cat_dim, self.cur_len)?;
        let new_v = Self::compact_prefix(storage_v, self.cat_dim, self.cur_len)?;
        // Both copies succeeded: only now swap, keeping `self` fully intact
        // on every error path above.
        let old = self.storage.take().expect("storage checked above");
        self.capacity = self.cur_len;
        self.kv = Some((new_k.clone(), new_v.clone()));
        self.storage = Some((new_k, new_v));
        Ok(Some(old))
    }

    /// Copy the `[0, len)` prefix of `t` along `dim` into a fresh,
    /// right-sized tensor. Never a view: `contiguous()` would clone the view
    /// without copying when the prefix is layout-contiguous (a prefix narrow
    /// at offset 0 with size-1 leading dims, e.g. a single KV head), keeping
    /// the whole original buffer referenced; `copy()` clones the full
    /// backing buffer, not just the prefix. Zeros + `slice_set` is the only
    /// form that always yields exactly `len`-sized owned storage.
    fn compact_prefix(t: &Tensor, dim: usize, len: usize) -> Result<Tensor> {
        let view = t.narrow(dim, 0, len)?;
        let dense = view.contiguous()?;
        let out = Tensor::zeros(view.shape(), view.dtype(), view.device())?;
        out.slice_set(&dense, dim, 0)?;
        Ok(out)
    }

    /// Return the fixed backing tensors used by dynamic CUDA-graph appends.
    pub fn storage(&self) -> Option<(Tensor, Tensor)> {
        self.storage.as_ref().map(|(k, v)| (k.clone(), v.clone()))
    }

    /// Grow fixed-capacity storage to `capacity`, preserving the appended
    /// history. CUDA-graph decode paths call this mid-generation when the
    /// captured bucket must double; the caller disposes the captured graphs
    /// first, so replacing the backing tensors here is safe. When storage
    /// is absent (or already dead) this simply initializes at `capacity`.
    ///
    /// Returns the replaced backing storage: the disposed graph referenced
    /// it, so the caller must release it through the drain path
    /// (`drop_and_drain`) rather than a plain drop. `None` means nothing was
    /// replaced — first initialization or an already-matching bucket.
    pub fn grow_fixed_storage(
        &mut self,
        template: &Tensor,
        capacity: usize,
    ) -> Result<Option<(Tensor, Tensor)>> {
        if capacity == 0 {
            return Err(candle_core::Error::Msg(
                "TrimmableKvCache capacity must be non-zero".into(),
            ));
        }
        let reusable = self.storage.as_ref().is_some_and(|(storage_k, storage_v)| {
            self.capacity == capacity
                && storage_k.dtype() == template.dtype()
                && storage_v.dtype() == template.dtype()
                && storage_k.device().same_device(template.device())
                && storage_v.device().same_device(template.device())
                && storage_k.dims().len() == template.dims().len()
                && storage_v.dims().len() == template.dims().len()
                && storage_v.dims()[self.cat_dim] == capacity
                && storage_k
                    .dims()
                    .iter()
                    .zip(template.dims())
                    .enumerate()
                    .all(|(dim, (stored, new))| {
                        if dim == self.cat_dim {
                            *stored == capacity
                        } else {
                            stored == new
                        }
                    })
        });
        if reusable {
            return Ok(None);
        }
        let growable = self.storage.as_ref().is_some_and(|(storage_k, storage_v)| {
            self.cur_len > 0
                && self.cur_len <= capacity
                && storage_k.dtype() == template.dtype()
                && storage_v.dtype() == template.dtype()
                && storage_k.device().same_device(template.device())
                && storage_v.device().same_device(template.device())
                && storage_k.dims().len() == template.dims().len()
                && storage_v.dims().len() == template.dims().len()
                && storage_k
                    .dims()
                    .iter()
                    .zip(template.dims())
                    .enumerate()
                    .all(|(dim, (stored, new))| dim == self.cat_dim || stored == new)
        });
        // Allocate the fresh bucket before replacing anything, so an
        // allocation failure leaves the old storage in place. Preserve V's own
        // width when growing an existing cache with asymmetric K/V head dims.
        let mut k_shape = template.dims().to_vec();
        k_shape[self.cat_dim] = capacity;
        let mut v_shape = if growable {
            self.storage
                .as_ref()
                .expect("storage checked above")
                .1
                .dims()
                .to_vec()
        } else {
            k_shape.clone()
        };
        v_shape[self.cat_dim] = capacity;
        let new_k = Tensor::zeros(k_shape.as_slice(), template.dtype(), template.device())?;
        let new_v = Tensor::zeros(v_shape.as_slice(), template.dtype(), template.device())?;
        if growable {
            let (storage_k, storage_v) = self.storage.as_ref().expect("storage checked above");
            let old_k = storage_k
                .narrow(self.cat_dim, 0, self.cur_len)?
                .contiguous()?;
            let old_v = storage_v
                .narrow(self.cat_dim, 0, self.cur_len)?
                .contiguous()?;
            new_k.slice_set(&old_k, self.cat_dim, 0)?;
            new_v.slice_set(&old_v, self.cat_dim, 0)?;
        }
        let old = self.storage.replace((new_k, new_v));
        self.capacity = capacity;
        self.kv = None;
        if growable && self.cur_len > 0 {
            let (storage_k, storage_v) = self.storage.as_ref().expect("just assigned");
            self.kv = Some((
                storage_k.narrow(self.cat_dim, 0, self.cur_len)?,
                storage_v.narrow(self.cat_dim, 0, self.cur_len)?,
            ));
        } else {
            self.cur_len = 0;
        }
        Ok(old)
    }

    /// Update only the logical length after a device-side graph append.
    pub fn set_current_len(&mut self, len: usize) -> Result<()> {
        if len > self.capacity {
            return Err(candle_core::Error::Msg(format!(
                "TrimmableKvCache::set_current_len: {len} exceeds capacity {}",
                self.capacity
            )));
        }
        if len == 0 {
            self.kv = None;
            self.cur_len = 0;
            return Ok(());
        }
        let (storage_k, storage_v) = self.storage.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(
                "TrimmableKvCache::set_current_len: storage is not initialized".into(),
            )
        })?;
        self.kv = Some((
            storage_k.narrow(self.cat_dim, 0, len)?,
            storage_v.narrow(self.cat_dim, 0, len)?,
        ));
        self.cur_len = len;
        Ok(())
    }

    pub fn max_seq_len(&self) -> usize {
        self.configured_capacity
    }

    /// Physical sequence capacity of the current backing storage.
    pub fn storage_capacity(&self) -> usize {
        self.capacity
    }

    pub fn reset(&mut self) {
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        if self.q8.take().is_some() {
            self.capacity = 0;
        }
        self.kv = None;
        self.cur_len = 0;
    }

    /// Borrow the current K cache, if any.
    pub fn k(&self) -> Option<&Tensor> {
        self.kv.as_ref().map(|(k, _)| k)
    }

    /// Borrow the current V cache, if any.
    pub fn v(&self) -> Option<&Tensor> {
        self.kv.as_ref().map(|(_, v)| v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn slot_verification_rollback_and_replay_share_storage() -> Result<()> {
        let k = Tensor::zeros((1, 1, 6, 1), DType::F32, &Device::Cpu)?;
        let v = k.zeros_like()?;
        let mut cache = TrimmableKvCache::from_slot(&k, &v, 2)?;
        let block = Tensor::ones((1, 1, 3, 1), DType::F32, &Device::Cpu)?;
        cache.append(&block, &block)?;
        cache.trim_to(3)?;
        // Simulate a single graph replay overwriting the first rejected row.
        k.slice_set(&Tensor::new(&[[[[2f32]]]], &Device::Cpu)?, 2, 3)?;
        cache.set_current_len(4)?;
        assert_eq!(
            cache.k().unwrap().flatten_all()?.to_vec1::<f32>()?,
            [0., 0., 1., 2.]
        );
        assert_eq!(v.flatten_all()?.to_vec1::<f32>()?, [0., 0., 1., 1., 1., 0.]);
        assert_eq!(cache.storage().unwrap().0.id(), k.id());
        assert!(TrimmableKvCache::from_slot(&k, &v, 7).is_err());
        Ok(())
    }

    #[test]
    fn append_trim_reset_and_latent_widths() -> Result<()> {
        let dev = Device::Cpu;
        let mut c = TrimmableKvCache::new(2, 64);
        let k = Tensor::ones((1, 1, 2, 4), DType::F32, &dev)?;
        let v = Tensor::zeros((1, 1, 2, 6), DType::F32, &dev)?;
        c.append(&k, &v)?;
        let (ks, vs) = c.append(&k, &v)?;
        assert_eq!(
            (ks.dims(), vs.dims(), c.current_seq_len()),
            (&[1, 1, 4, 4][..], &[1, 1, 4, 6][..], 4)
        );

        c.trim_to(10)?; // longer trim is a no-op
        assert_eq!(c.current_seq_len(), 4);
        c.trim_to(1)?;
        assert_eq!(c.current_seq_len(), 1);
        let (_, vs) = c.append(&k, &v)?;
        assert_eq!(vs.dims(), &[1, 1, 3, 6]);
        c.trim_to(0)?;
        assert_eq!((c.current_seq_len(), c.k().is_none()), (0, true));
        c.reset();
        c.append(&k, &v)?;
        assert_eq!(c.current_seq_len(), 2);
        Ok(())
    }

    #[test]
    fn fixed_storage_grow_shrink_and_incompatible_reset() -> Result<()> {
        let dev = Device::Cpu;
        let mut c = TrimmableKvCache::new(2, 64);
        let tmpl = Tensor::zeros((1, 1, 1, 2), DType::F32, &dev)?;
        assert!(c.initialize_storage_with_capacity(&tmpl, 0).is_err());
        c.initialize_storage_with_capacity(&tmpl, 8)?;
        assert_eq!(c.storage_capacity(), 8);

        let a = Tensor::from_vec(vec![1f32, 2., 3., 4.], (1, 1, 2, 2), &dev)?;
        c.append(&a, &a)?;
        assert!(c.grow_fixed_storage(&tmpl, 16)?.is_some());
        assert_eq!((c.storage_capacity(), c.current_seq_len()), (16, 2));
        assert_eq!(
            c.k().unwrap().flatten_all()?.to_vec1::<f32>()?,
            vec![1., 2., 3., 4.]
        );

        // Shrink must copy into fresh right-sized storage (not alias the 16-slot buffer).
        let old = c
            .shrink_fixed_storage_preserving_history()?
            .expect("old bucket");
        assert_eq!((c.storage_capacity(), old.0.dims()[2]), (2, 16));
        assert_eq!(
            c.k().unwrap().flatten_all()?.to_vec1::<f32>()?,
            vec![1., 2., 3., 4.]
        );

        // Incompatible batch shape starts a fresh cache.
        let b2 = Tensor::ones((2, 1, 3, 2), DType::F32, &dev)?;
        let (ks, _) = c.append(&b2, &b2)?;
        assert_eq!(ks.dims(), &[2, 1, 3, 2]);
        Ok(())
    }

    #[test]
    fn keep_indices_gathers_prefix_trims_and_validates() -> Result<()> {
        let dev = Device::Cpu;
        let mut c = TrimmableKvCache::new(2, 64);
        let data = Tensor::from_vec((0..8).map(|i| i as f32).collect(), (1, 1, 4, 2), &dev)?;
        c.append(&data, &data)?;
        c.keep_indices(&[0, 1, 2])?; // prefix fast path
        assert_eq!(c.current_seq_len(), 3);
        c.keep_indices(&[0, 2])?; // gather non-contiguous
        assert_eq!(
            c.k().unwrap().flatten_all()?.to_vec1::<f32>()?,
            vec![0., 1., 4., 5.]
        );
        assert!(c.keep_indices(&[5]).is_err());
        c.keep_indices(&[])?;
        assert_eq!(c.current_seq_len(), 0);
        Ok(())
    }
}
