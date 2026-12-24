//! Capture uses Candle's MMVQ launchers with graph-owned Q8_1 scratch.
//! Candle's eager workspace can move after any larger projection on the same
//! device, including a projection made outside this crate.
use super::{QUANTIZED_GRAPH_MAX_BATCH, QUANTIZED_GRAPH_MAX_K};
use candle_core::{
    CudaStorage, DType, Device, Result, Storage, Tensor,
    cuda_backend::{
        DeviceId,
        cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut},
        kernels::ffi,
    },
    quantized::{GgmlDType, QMatMul, QTensor, cuda::MATRIX_ROW_PADDING},
};
use candle_nn::Module;
use std::{
    cell::RefCell,
    collections::HashSet,
    sync::{Arc, Mutex, OnceLock},
};

pub(crate) fn prewarm_quantized_mmvq(device: &Device) -> Result<()> {
    // Candle keys WORKSPACE by device instance, not physical GPU ordinal.
    static READY: OnceLock<Mutex<HashSet<DeviceId>>> = OnceLock::new();
    let id = device.as_cuda_device()?.id();
    let mut ready = READY
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !ready.contains(&id) {
        let w = Tensor::zeros((1, QUANTIZED_GRAPH_MAX_K), DType::F32, &Device::Cpu)?;
        let w = QTensor::quantize_onto(&w, GgmlDType::Q8_0, device)?;
        let x = Tensor::zeros(
            (QUANTIZED_GRAPH_MAX_BATCH, QUANTIZED_GRAPH_MAX_K),
            DType::F32,
            device,
        )?;
        QMatMul::QTensor(Arc::new(w)).forward(&x)?;
        ready.insert(id);
    }
    Ok(())
}

struct State {
    device: DeviceId,
    bytes: usize,
    recording: bool,
    scratch: Option<CudaSlice<u8>>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

// Decoder bodies execute synchronously on the thread doing stream capture.
// The guard clears the scope on every early return, including unwinding.
pub(super) struct Scope<'a>(&'a Device);

impl<'a> Scope<'a> {
    pub(super) fn enter(device: &'a Device) -> Result<Self> {
        STATE.with_borrow_mut(|state| {
            if state.is_some() {
                candle_core::bail!("nested decoder graph capture");
            }
            *state = Some(State {
                device: device.as_cuda_device()?.id(),
                bytes: 0,
                recording: false,
                scratch: None,
            });
            Ok(Self(device))
        })
    }

    pub(super) fn prepare(&self) -> Result<()> {
        STATE.with_borrow_mut(|state| {
            let state = state.as_mut().unwrap();
            if state.bytes > 0 {
                state.scratch = Some(self.0.as_cuda_device()?.alloc_zeros(state.bytes)?);
            }
            state.recording = true;
            Ok(())
        })
    }

    pub(super) fn finish(self) -> Option<CudaSlice<u8>> {
        STATE.with_borrow_mut(|state| state.take().unwrap().scratch)
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = STATE.take().and_then(|state| state.scratch) {
            super::drop_and_drain(scratch, self.0);
        }
    }
}

// None leaves eager inference (including its dtype fallback) untouched.
pub(crate) fn project(matmul: &QMatMul, input: &Tensor) -> Result<Option<Tensor>> {
    STATE.with_borrow_mut(|state| {
        let Some(state) = state else { return Ok(None) };
        let QMatMul::QTensor(weight) = matmul else {
            candle_core::bail!("unsupported graph projection");
        };
        let (rows, k) = input.dims2()?;
        let (n, cols) = weight.shape().dims2()?;
        let dev = input.device().as_cuda_device()?;
        if dev.id() != state.device
            || weight.device().as_cuda_device()?.id() != state.device
            || !super::quantized_graph_shape(rows, k)
            || cols != k
            || n == 0
            || n > i32::MAX as usize / rows
            || !matches!(input.dtype(), DType::F32 | DType::BF16 | DType::F16)
            || !matches!(
                weight.dtype(),
                GgmlDType::Q4K | GgmlDType::Q4_0 | GgmlDType::Q8_0
            )
            || !input.is_contiguous()
            || !(input.layout().start_offset() * input.dtype().size_in_bytes()).is_multiple_of(16)
        {
            candle_core::bail!("unsupported graph MMVQ projection: {rows}x{k} by {n}x{cols}");
        }
        let padded = k.next_multiple_of(MATRIX_ROW_PADDING);
        // Candle 0.11 MMVQ stores two halves and 32 signed bytes per Q8_1 block.
        let bytes = rows * (padded / 32) * 36;
        if !state.recording {
            if state.bytes == 0 {
                super::prewarm_quantized_mmvq(input.device())?;
            }
            state.bytes = state.bytes.max(bytes);
            return matmul.forward(input).map(Some);
        }
        let Some(scratch) = state.scratch.as_mut().filter(|_| bytes <= state.bytes) else {
            candle_core::bail!("MMVQ projection exceeded graph warmup scratch");
        };
        let stream = dev.cuda_stream();
        let (scratch_ptr, _scratch_guard) = scratch.device_ptr_mut(&stream);
        let (storage, layout) = input.storage_and_layout();
        let Storage::Cuda(x) = &*storage else {
            candle_core::bail!("expected CUDA activation")
        };
        let range = layout.start_offset()..layout.start_offset() + rows * k;
        let (weight_ptr, _weight_read) = weight.device_ptr_with_guard(&stream)?;
        let stream_ptr = stream.cu_stream().cast();
        macro_rules! launch {
            ($ty:ty, $quant:ident, $q8:ident, $q4:ident, $q4k:ident) => {{
                let kernel = match weight.dtype() {
                    GgmlDType::Q8_0 => ffi::$q8,
                    GgmlDType::Q4_0 => ffi::$q4,
                    GgmlDType::Q4K => ffi::$q4k,
                    _ => unreachable!(),
                };
                let x = x.as_cuda_slice::<$ty>()?.slice(range);
                let (src, _read) = x.device_ptr(&stream);
                // SAFETY: Both launchers use the owning stream. The checked
                // contiguous rows fit the padded Q8_1 scratch. The second
                // launcher initializes all rows*n output elements. The graph
                // retains scratch and its model/input bundle owns the weights.
                let mut out = unsafe { dev.alloc::<$ty>(rows * n)? };
                {
                    let (dst, _write) = out.device_ptr_mut(&stream);
                    unsafe {
                        ffi::$quant(
                            src as _,
                            scratch_ptr as _,
                            k as i32,
                            padded as i32,
                            rows as i32,
                            stream_ptr,
                        );
                        kernel(
                            weight_ptr.cast(),
                            scratch_ptr as _,
                            dst as _,
                            k as i32,
                            n as i32,
                            (padded / 32) as i32,
                            n as i32,
                            rows as i32,
                            stream_ptr,
                        );
                    }
                }
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let output = match input.dtype() {
            DType::F32 => launch!(
                f32,
                launch_mmvq_gguf_quantize_q8_1_f32,
                launch_mmvq_gguf_q8_0_f32_plain,
                launch_mmvq_gguf_q4_0_f32_plain,
                launch_mmvq_gguf_q4_k_f32_plain
            ),
            DType::F16 => launch!(
                half::f16,
                launch_mmvq_gguf_quantize_q8_1_f16,
                launch_mmvq_gguf_q8_0_f16_plain,
                launch_mmvq_gguf_q4_0_f16_plain,
                launch_mmvq_gguf_q4_k_f16_plain
            ),
            DType::BF16 => launch!(
                half::bf16,
                launch_mmvq_gguf_quantize_q8_1_bf16,
                launch_mmvq_gguf_q8_0_bf16_plain,
                launch_mmvq_gguf_q4_0_bf16_plain,
                launch_mmvq_gguf_q4_k_bf16_plain
            ),
            _ => unreachable!(),
        };
        Ok(Some(Tensor::from_storage(
            Storage::Cuda(output),
            (rows, n),
            candle_core::op::BackpropOp::none(),
            false,
        )))
    })
}
