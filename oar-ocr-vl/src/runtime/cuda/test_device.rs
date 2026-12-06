use candle_core::{Device, Result};
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Serializes CUDA unit tests because even device creation or teardown on
/// another test thread can interfere with stream capture.
pub(crate) struct CudaTestDevice {
    device: Device,
    // Fields drop in declaration order: release the device before unlocking.
    _guard: MutexGuard<'static, ()>,
}

impl CudaTestDevice {
    pub(crate) fn new() -> Result<Self> {
        static LOCK: Mutex<()> = Mutex::new(());
        let guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Self {
            device: Device::new_cuda(0)?,
            _guard: guard,
        })
    }
}

impl Deref for CudaTestDevice {
    type Target = Device;

    fn deref(&self) -> &Device {
        &self.device
    }
}
