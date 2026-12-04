use serde::Deserialize;

#[derive(Deserialize)]
pub(super) struct Config {
    pub image_token_id: u32,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
}

#[derive(Deserialize)]
pub(super) struct TextConfig {
    #[serde(default = "crate::runtime::checkpoint::default_true")]
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub num_mtp_layers: usize,
    pub attention_multiplier: f64,
    pub embedding_multiplier: f64,
    pub residual_multiplier: f64,
    pub logits_scaling: f64,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeConfig,
    pub eos_token_id: u32,
}
#[derive(Deserialize)]
pub(super) struct RopeConfig {
    pub rope_theta: f64,
}

#[derive(Deserialize)]
pub(super) struct VisionConfig {
    pub hidden_size: usize,
    pub out_hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub layer_norm_eps: f64,
    pub image_size: usize,
    pub patch_size: usize,
    pub scale_factor: usize,
    pub deepstack_visual_indexes: Vec<usize>,
    pub use_fine_route: bool,
}

impl Config {
    pub fn validate(&self) -> Result<(), crate::Error> {
        let v = &self.vision_config;
        let t = &self.text_config;
        if v.image_size != 512
            || v.patch_size != 16
            || v.scale_factor != 2
            || v.use_fine_route
            || v.num_attention_heads == 0
            || !v.hidden_size.is_multiple_of(v.num_attention_heads)
            || v.out_hidden_size != t.hidden_size
            || t.hidden_size == 0
            || !t.hidden_size.is_multiple_of(4)
            || t.num_key_value_heads == 0
            || t.num_attention_heads == 0
            || !t.num_attention_heads.is_multiple_of(t.num_key_value_heads)
            || !t.hidden_size.is_multiple_of(t.num_attention_heads)
            || !(t.hidden_size / t.num_attention_heads).is_multiple_of(2)
            || t.num_hidden_layers == 0
            || v.deepstack_visual_indexes.len() > t.num_hidden_layers
            || !v
                .deepstack_visual_indexes
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || v.deepstack_visual_indexes
                .iter()
                .any(|i| *i >= v.num_hidden_layers)
        {
            return Err(crate::Error::config(
                "unsupported Granite Docling tower or connector dimensions",
            ));
        }
        Ok(())
    }
}
