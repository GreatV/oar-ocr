//! Explicit model runtime selection.

use candle_core::{DType, Device};

/// Optional runtime weight quantization for decoder linear projections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Quantization {
    /// Keep weights in the resolved model compute dtype.
    #[default]
    None,
    /// Eight-bit weights with a scale per 32 values (1.0625 bytes per weight).
    Q8,
    /// Four-bit decoder weights with an eight-bit output head. PaddleOCR-VL also
    /// keeps its attention QKV projections in Q8 when F16 is explicitly selected on Metal.
    /// Metal uses affine groups of 32 (0.625 bytes per weight). CPU and CUDA use Q4_K or Q4_0.
    Q4,
}

impl std::fmt::Display for Quantization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        })
    }
}

impl std::str::FromStr for Quantization {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "q8" | "q8_0" | "int8" => Ok(Self::Q8),
            "q4" | "q4_0" | "int4" => Ok(Self::Q4),
            _ => Err(format!(
                "unknown quantization {value:?}, expected none, q8 or q4"
            )),
        }
    }
}

/// Compute dtype selection for model loading.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DTypePolicy {
    /// Probe the device and select the best supported dtype.
    #[default]
    Auto,
    /// Require an explicit compute dtype.
    Fixed(DType),
}

/// Device and compute policy used while constructing a model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RuntimeConfig {
    pub device: Device,
    pub dtype: DTypePolicy,
    /// Decoder weight storage policy.
    pub quantization: Quantization,
}

impl RuntimeConfig {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            dtype: DTypePolicy::Auto,
            quantization: Quantization::None,
        }
    }

    /// Select decoder weight quantization when loading the model.
    pub fn with_quantization(mut self, quantization: Quantization) -> Self {
        self.quantization = quantization;
        self
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = DTypePolicy::Fixed(dtype);
        self
    }

    pub fn with_dtype_policy(mut self, policy: DTypePolicy) -> Self {
        self.dtype = policy;
        self
    }

    pub(crate) fn resolve_all(self) -> (Device, DType, Quantization) {
        let quantization = self.quantization;
        let (device, dtype) = self.resolve();
        (device, dtype, quantization)
    }

    pub(crate) fn resolve(self) -> (Device, DType) {
        let dtype = match self.dtype {
            DTypePolicy::Auto => crate::runtime::device::select_dtype(&self.device),
            DTypePolicy::Fixed(dtype) => dtype,
        };
        (self.device, dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_names_and_options() {
        use crate::AnyPageParserLoadOptions;
        assert_eq!(
            RuntimeConfig::new(Device::Cpu).quantization,
            Quantization::None
        );
        assert_eq!(
            AnyPageParserLoadOptions::default().quantization,
            Quantization::None
        );
        #[cfg(feature = "auto-download")]
        assert_eq!(
            crate::AnyPageParserPretrainedOptions::default().quantization,
            Quantization::None
        );
        for (mode, aliases) in [
            (Quantization::None, &["none", "NONE"][..]),
            (Quantization::Q8, &["q8", "Q8_0", "Int8"][..]),
            (Quantization::Q4, &["q4", "Q4_0", "INT4"][..]),
        ] {
            assert_eq!(mode.to_string(), aliases[0]);
            for alias in aliases {
                assert_eq!(alias.parse(), Ok(mode));
            }
            let (_, ty, q) = RuntimeConfig::new(Device::Cpu)
                .with_quantization(mode)
                .with_dtype(DType::BF16)
                .resolve_all();
            assert_eq!((ty, q), (DType::BF16, mode));
            assert_eq!(
                AnyPageParserLoadOptions::default()
                    .with_quantization(mode)
                    .quantization,
                mode
            );
            #[cfg(feature = "auto-download")]
            assert_eq!(
                crate::AnyPageParserPretrainedOptions::default()
                    .with_quantization(mode)
                    .quantization,
                mode
            );
        }
        assert!(
            "q3".parse::<Quantization>()
                .unwrap_err()
                .contains("none, q8 or q4")
        );
    }

    #[test]
    fn fixed_dtype_overrides_automatic_selection() {
        let (device, dtype) = RuntimeConfig::new(Device::Cpu)
            .with_dtype(DType::F16)
            .resolve();
        assert!(device.is_cpu());
        assert_eq!(dtype, DType::F16);
    }
}
