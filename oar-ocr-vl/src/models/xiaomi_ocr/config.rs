//! Xiaomi-OCR-0 checkpoint configuration: the shared `Qwen3_5ForConditionalGeneration` schema.

pub use crate::backbones::qwen3_5::text::{Qwen35RopeParameters, Qwen35TextConfig};
pub use crate::backbones::qwen3_5::vlm_config::{
    Qwen35VlConfig as XiaomiOcrConfig, Qwen35VlProcessorConfig as XiaomiOcrProcessorConfig,
    Qwen35VlVisionConfig as XiaomiOcrVisionConfig,
};
