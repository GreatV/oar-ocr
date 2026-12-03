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
//! [`LayoutSource`](crate::layout::LayoutSource), so they drop straight into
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
mod model;
mod order;
mod processing;
mod reading_order;
mod v4;

pub use config::{PpDocLayoutConfig, PpDocLayoutV4Config, PpDocLayoutVersion, ReadingOrderConfig};
pub use model::{Detection, PpDocLayout};
pub use v4::PpDocLayoutV4;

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
