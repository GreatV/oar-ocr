//! SigLIP NaViT vision tower and spatial-merge projector shared by PaddleOCR-VL and VenusOCR.
//!
//! The tower embeds pre-patchified pixels, adds the learned position table bilinearly resized to each image's
//! patch grid, and runs non-causal encoder layers with 2D rotary embeddings over the `(row, column)` patch ids. The
//! projector merges `spatial_merge_size x spatial_merge_size` patches into one language-model token.

mod projector;
mod vision;

pub(crate) use projector::SiglipNavitProjector;
pub(crate) use vision::SiglipNavitVision;

/// Vision-tower shape, converted by each model from its checkpoint config.
#[derive(Debug, Clone)]
pub(crate) struct SiglipNavitConfig {
    /// Model name prefixing every error message.
    pub(crate) model_name: &'static str,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_hidden_layers: usize,
    pub(crate) num_channels: usize,
    pub(crate) image_size: usize,
    pub(crate) patch_size: usize,
    pub(crate) spatial_merge_size: usize,
    pub(crate) layer_norm_eps: f64,
    pub(crate) hidden_act: String,
}
