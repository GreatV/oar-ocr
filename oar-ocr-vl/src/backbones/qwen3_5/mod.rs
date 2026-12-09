//! Qwen3.5 backbone shared by checkpoints with the `qwen3_5` architecture.
//!
//! The text decoder alternates three Gated DeltaNet linear-attention layers
//! with one full-attention layer ([`text`], zero-centred decoder RMSNorm,
//! gated attention output, interleaved MRoPE) and recurs through the Gated
//! Delta Rule kernel ([`gated_delta`]). [`vlm`] runs whole
//! `Qwen3_5ForConditionalGeneration` checkpoints (configuration in
//! [`vlm_config`], image preprocessing in [`vlm_processing`]): the checkpoint
//! layout, chat framing and greedy decoding they all share. Model modules own
//! their prompts, page sizes and post-processing.

pub(crate) mod gated_delta;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
pub(crate) mod text;
pub(crate) mod vlm;
pub(crate) mod vlm_config;
pub(crate) mod vlm_processing;
