//! Native Candle implementation of PP-DocLayoutV2, V3 and V4.
//!
//! All three checkpoints share an RT-DETR detector (HGNetV2-L backbone,
//! hybrid encoder, deformable-attention decoder) and differ in how they
//! predict geometry and reading order: V2 runs a separate LayoutLM-style
//! pointer network over the surviving boxes, V3 an order head inside the
//! decoder plus instance masks, and V4 regresses quadrilaterals, orders them
//! with successor and relative-order heads (D²RO), and can predict the page
//! deformation used to rectify region crops.
//!
//! Running these on Candle is what lets `oar-ocr-vl` stay ONNX-free.
//! [`PpDocLayout`] (V2/V3) and [`PpDocLayoutV4`] implement
//! [`LayoutSource`], so they drop straight into
//! [`DocParser`](crate::DocParser):
//!
//! ```no_run
//! use oar_ocr_vl::pp_doclayout::{PpDocLayout, PpDocLayoutV4};
//! use oar_ocr_vl::utils::parse_device;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let layout = PpDocLayout::from_dir(
//!     "PaddlePaddle/PP-DocLayoutV2_safetensors",
//!     parse_device("cpu")?,
//! )?;
//! let layout_v4 = PpDocLayoutV4::from_dir(
//!     "PaddlePaddle/PP-DocLayoutV4_safetensors",
//!     parse_device("cpu")?,
//! )?;
//! # let _ = (layout, layout_v4);
//! # Ok(())
//! # }
//! ```
//!
//! Weights are the `model.safetensors` checkpoints published as
//! `PaddlePaddle/PP-DocLayoutV2_safetensors`,
//! `PaddlePaddle/PP-DocLayoutV3_safetensors` and
//! `PaddlePaddle/PP-DocLayoutV4_safetensors`. V4 ships its own `model_type`
//! (`pp_doclayout_v4`), so a directory's `config.json` tells which loader to
//! use.

mod config;
mod d2ro;
mod decoder;
mod deformable_attn;
mod dw_conv2d;
mod encoder;
mod err;
mod hgnetv2;
mod layers;
mod mask_head;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_conv;
mod model;
mod order;
mod processing;
mod reading_order;
mod v4;

use crate::error::Error;
use crate::layout::{LayoutDetections, LayoutPostprocessOptions, LayoutPrediction, LayoutSource};
use crate::{DType, DTypePolicy, RuntimeConfig};
use image::RgbImage;

pub use config::{PpDocLayoutConfig, PpDocLayoutV4Config, PpDocLayoutVersion, ReadingOrderConfig};
pub use model::{Detection, PpDocLayout};
pub use v4::PpDocLayoutV4;

/// V2 checkpoint interface provided by the shared V2/V3 detector.
pub type PpDocLayoutV2 = PpDocLayout;
/// V3 checkpoint interface provided by the shared V2/V3 detector.
pub type PpDocLayoutV3 = PpDocLayout;

fn layout_dtype(policy: DTypePolicy) -> Result<DType, Error> {
    match policy {
        DTypePolicy::Auto => Ok(DType::F32),
        DTypePolicy::Fixed(dtype @ (DType::F32 | DType::F16 | DType::BF16)) => Ok(dtype),
        DTypePolicy::Fixed(dtype) => Err(Error::config(format!(
            "PP-DocLayout requires f32, f16 or bf16 compute, got {dtype:?}"
        ))),
    }
}

/// A native layout detector selected from the checkpoint's model type.
#[non_exhaustive]
pub enum PpDocLayoutSource {
    /// PP-DocLayoutV2 or V3.
    V2V3(Box<PpDocLayout>),
    /// PP-DocLayoutV4.
    V4(Box<PpDocLayoutV4>),
}

impl PpDocLayoutSource {
    /// Load a V2, V3, or V4 safetensors checkpoint.
    pub fn from_dir(
        dir: impl AsRef<std::path::Path>,
        device: candle_core::Device,
    ) -> Result<Self, Error> {
        Self::from_dir_with_runtime(dir, RuntimeConfig::new(device))
    }

    /// Load the checkpoint with an explicit compute policy. Auto uses F32 for layout.
    pub fn from_dir_with_runtime(
        dir: impl AsRef<std::path::Path>,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        match checkpoint_model_type(dir)?.as_str() {
            "pp_doclayout_v2" | "pp_doclayout_v3" => {
                Ok(PpDocLayout::from_dir_with_runtime(dir, runtime)?.into())
            }
            "pp_doclayout_v4" => Ok(PpDocLayoutV4::from_dir_with_runtime(dir, runtime)?.into()),
            other => Err(Error::config(format!(
                "unsupported PP-DocLayout model_type {other:?}"
            ))),
        }
    }

    fn source(&self) -> &dyn LayoutSource {
        match self {
            Self::V2V3(layout) => layout.as_ref(),
            Self::V4(layout) => layout.as_ref(),
        }
    }
}

impl From<PpDocLayout> for PpDocLayoutSource {
    fn from(layout: PpDocLayout) -> Self {
        Self::V2V3(Box::new(layout))
    }
}

impl From<PpDocLayoutV4> for PpDocLayoutSource {
    fn from(layout: PpDocLayoutV4) -> Self {
        Self::V4(Box::new(layout))
    }
}

impl LayoutSource for PpDocLayoutSource {
    fn detect(&self, image: &RgbImage) -> Result<LayoutDetections, Error> {
        self.source().detect(image)
    }

    fn detect_with_options(
        &self,
        image: &RgbImage,
        options: &LayoutPostprocessOptions,
    ) -> Result<LayoutPrediction, Error> {
        self.source().detect_with_options(image, options)
    }

    fn detect_prediction(&self, image: &RgbImage) -> Result<LayoutPrediction, Error> {
        self.source().detect_prediction(image)
    }
}

/// The `model_type` of a PP-DocLayout checkpoint directory's `config.json`,
/// for choosing between [`PpDocLayout`] and [`PpDocLayoutV4`].
pub fn checkpoint_model_type(
    dir: impl AsRef<std::path::Path>,
) -> Result<String, crate::error::Error> {
    #[derive(serde::Deserialize)]
    struct ModelType {
        model_type: String,
    }
    let config: ModelType = crate::utils::load_json_config(
        dir.as_ref().join("config.json"),
        "PP-DocLayout",
        "config.json",
    )?;
    Ok(config.model_type)
}

#[cfg(test)]
mod dtype_tests {
    use super::*;

    #[test]
    fn layout_policy_preserves_f32_auto_and_rejects_non_floating_weights() {
        assert_eq!(layout_dtype(DTypePolicy::Auto).unwrap(), DType::F32);
        for dtype in [DType::F16, DType::F32, DType::BF16] {
            assert_eq!(layout_dtype(DTypePolicy::Fixed(dtype)).unwrap(), dtype);
        }
        let runtime = RuntimeConfig::new(candle_core::Device::Cpu).with_dtype(DType::U8);
        assert!(matches!(
            PpDocLayoutV4::from_dir_with_runtime(".", runtime.clone()),
            Err(Error::Config { .. })
        ));
        assert!(matches!(
            PpDocLayout::from_dir_with_runtime(".", runtime),
            Err(Error::Config { .. })
        ));
    }
}
