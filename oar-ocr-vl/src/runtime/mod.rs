//! Shared Candle execution machinery used by model implementations.

pub mod attention;
pub(crate) mod cache;
pub(crate) mod checkpoint;
pub(crate) mod decoder_graph;
pub(crate) mod device;
pub(crate) mod errors;
pub(crate) mod image;
pub(crate) mod tensor;
pub(crate) mod trace;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) mod metal;

pub(crate) mod layers;
pub(crate) mod mtp;

pub(crate) mod resampling;

pub(crate) mod sampling;

#[cfg(any(test, feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) mod ngram_spec;
