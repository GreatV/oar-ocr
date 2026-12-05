//! Qwen2-VL-family backbones shared across models.
//!
//! [`vision`] holds the vision tower (used by MinerU2.5 and
//! MinerU-Diffusion); [`text`] holds the Qwen2 text decoder shared by
//! MinerU2.5 and TeleOCR, parameterised by [`Qwen2VlTextConfig`]; [`vlm`]
//! hosts the shared VLM generation loop and [`batch`] region scheduler.

#[cfg(feature = "cuda")]
mod batch;
mod text;
mod vision;
mod vlm;

pub use text::{Qwen2VlTextConfig, Qwen2VlTextModel};
pub use vision::{Qwen2VlVisionConfig, Qwen2VlVisionModel};
#[cfg(test)]
pub(crate) use vlm::build_qwen2_vl_prompt;
pub(crate) use vlm::{Qwen2VlVisionEncoder, Qwen2VlVlm, Qwen2VlVlmSpec};
