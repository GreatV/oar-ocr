//! Common generation controls shared by high-level APIs.

/// Backend-neutral autoregressive generation controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GenerationOptions {
    /// Maximum number of tokens generated after the prompt.
    pub max_new_tokens: usize,
    /// Maximum number of concurrently decoding regions in a buffered request.
    pub region_batch_size: Option<usize>,
}

impl GenerationOptions {
    pub const fn new(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            region_batch_size: None,
        }
    }

    pub fn with_region_batch_size(mut self, slots: usize) -> Self {
        self.region_batch_size = Some(slots.max(1));
        self
    }
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self::new(4096)
    }
}
