//! `config.json`, `preprocessor_config.json` and `ptp2/config.json` of the VenusOCR checkpoint.

use super::MODEL_NAME;
use crate::backbones::qwen2_vl::Qwen2VlTextConfig;
use crate::backbones::siglip_navit::SiglipNavitConfig;
use crate::error::Error;
use serde::Deserialize;
use std::path::Path;

fn config_error(message: String) -> Error {
    Error::Config {
        message: format!("{MODEL_NAME}: {message}"),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct VenusOcrRopeParameters {
    #[serde(default)]
    pub(crate) mrope_section: Vec<usize>,
    pub(crate) rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct VenusOcrTextConfig {
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_hidden_layers: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) vocab_size: usize,
    pub(crate) rms_norm_eps: f64,
    pub(crate) max_position_embeddings: usize,
    pub(crate) rope_parameters: VenusOcrRopeParameters,
    #[serde(default)]
    pub(crate) attention_bias: bool,
    #[serde(default)]
    pub(crate) use_sliding_window: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct VenusOcrVisionConfig {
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

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct VenusOcrConfig {
    pub(crate) text_config: VenusOcrTextConfig,
    pub(crate) vision_config: VenusOcrVisionConfig,
    pub(crate) image_token_id: u32,
    pub(crate) vision_start_token_id: u32,
    pub(crate) vision_end_token_id: u32,
    pub(crate) eos_token_id: u32,
    #[serde(default = "crate::runtime::checkpoint::default_true")]
    pub(crate) tie_word_embeddings: bool,
}

impl VenusOcrConfig {
    pub(crate) fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        let cfg: Self =
            crate::runtime::checkpoint::load_json_config(path, MODEL_NAME, "config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), Error> {
        let text = &self.text_config;
        let vision = &self.vision_config;
        if [
            text.hidden_size,
            text.intermediate_size,
            text.num_attention_heads,
            text.num_hidden_layers,
            text.num_key_value_heads,
            text.head_dim,
            text.vocab_size,
        ]
        .contains(&0)
            || !text
                .num_attention_heads
                .is_multiple_of(text.num_key_value_heads)
        {
            return Err(config_error(format!(
                "invalid text shape (hidden {}, layers {}, heads {}/{}, head_dim {}, vocab {})",
                text.hidden_size,
                text.num_hidden_layers,
                text.num_attention_heads,
                text.num_key_value_heads,
                text.head_dim,
                text.vocab_size
            )));
        }
        let section = &text.rope_parameters.mrope_section;
        if section.len() != 3 || section.iter().sum::<usize>() * 2 != text.head_dim {
            return Err(config_error(format!(
                "mrope_section {section:?} must be three sections summing to head_dim/2 ({})",
                text.head_dim / 2
            )));
        }
        if text.use_sliding_window {
            return Err(config_error(
                "sliding-window text attention is not supported".to_string(),
            ));
        }
        if [
            vision.hidden_size,
            vision.num_attention_heads,
            vision.num_hidden_layers,
            vision.patch_size,
            vision.spatial_merge_size,
            vision.image_size,
        ]
        .contains(&0)
            || !vision
                .hidden_size
                .is_multiple_of(vision.num_attention_heads)
        {
            return Err(config_error(format!(
                "invalid vision shape (hidden {}, heads {}, layers {}, patch {}, merge {})",
                vision.hidden_size,
                vision.num_attention_heads,
                vision.num_hidden_layers,
                vision.patch_size,
                vision.spatial_merge_size
            )));
        }
        if self.image_token_id as usize >= text.vocab_size {
            return Err(config_error(format!(
                "image_token_id {} is outside the vocabulary ({})",
                self.image_token_id, text.vocab_size
            )));
        }
        Ok(())
    }

    pub(crate) fn text(&self) -> Qwen2VlTextConfig {
        let text = &self.text_config;
        Qwen2VlTextConfig {
            model_name: MODEL_NAME,
            vocab_size: text.vocab_size,
            hidden_size: text.hidden_size,
            intermediate_size: text.intermediate_size,
            num_hidden_layers: text.num_hidden_layers,
            num_attention_heads: text.num_attention_heads,
            num_key_value_heads: text.num_key_value_heads,
            rms_norm_eps: text.rms_norm_eps,
            rope_theta: text.rope_parameters.rope_theta,
            max_position_embeddings: text.max_position_embeddings,
            head_dim: text.head_dim,
            mrope_section: text.rope_parameters.mrope_section.clone(),
            attention_bias: text.attention_bias,
            qk_head_norm: true,
            decode_cache_len: 16_384,
        }
    }

    pub(crate) fn vision(&self) -> SiglipNavitConfig {
        let vision = &self.vision_config;
        SiglipNavitConfig {
            model_name: MODEL_NAME,
            hidden_size: vision.hidden_size,
            intermediate_size: vision.intermediate_size,
            num_attention_heads: vision.num_attention_heads,
            num_hidden_layers: vision.num_hidden_layers,
            num_channels: vision.num_channels,
            image_size: vision.image_size,
            patch_size: vision.patch_size,
            spatial_merge_size: vision.spatial_merge_size,
            layer_norm_eps: vision.layer_norm_eps,
            hidden_act: vision.hidden_act.clone(),
        }
    }
}

/// `preprocessor_config.json`: pixel bounds, patch geometry and normalization.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct VenusOcrImageConfig {
    pub(crate) min_pixels: u32,
    pub(crate) max_pixels: u32,
    pub(crate) patch_size: usize,
    pub(crate) merge_size: usize,
    #[serde(default = "one")]
    pub(crate) temporal_patch_size: usize,
    pub(crate) image_mean: Vec<f64>,
    pub(crate) image_std: Vec<f64>,
    #[serde(default = "rescale_factor")]
    pub(crate) rescale_factor: f64,
    #[serde(default)]
    pub(crate) resample: Option<u32>,
}

fn one() -> usize {
    1
}

fn rescale_factor() -> f64 {
    1. / 255.
}

impl VenusOcrImageConfig {
    pub(crate) fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        let cfg: Self = crate::runtime::checkpoint::load_json_config(
            path,
            MODEL_NAME,
            "preprocessor_config.json",
        )?;
        if cfg.patch_size == 0
            || cfg.merge_size == 0
            || cfg.temporal_patch_size != 1
            || cfg.min_pixels > cfg.max_pixels
            || cfg.image_mean.len() != 3
            || cfg.image_std.len() != 3
            || cfg.image_std.contains(&0.)
            || !matches!(cfg.resample, None | Some(3))
        {
            return Err(config_error(format!(
                "unsupported preprocessor config (patch {}, merge {}, temporal {}, pixels {}..={}, resample {:?})",
                cfg.patch_size,
                cfg.merge_size,
                cfg.temporal_patch_size,
                cfg.min_pixels,
                cfg.max_pixels,
                cfg.resample
            )));
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Ptp2RopeParameters {
    pub(crate) rope_theta: f64,
}

/// The draft decoder layers (`transformer_layer_config`).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Ptp2LayerConfig {
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) num_hidden_layers: usize,
    pub(crate) rms_norm_eps: f64,
    pub(crate) vocab_size: usize,
    pub(crate) rope_parameters: Ptp2RopeParameters,
    #[serde(default)]
    pub(crate) attention_bias: bool,
    #[serde(default)]
    pub(crate) use_sliding_window: bool,
    #[serde(default)]
    pub(crate) sliding_window: Option<usize>,
    #[serde(default)]
    pub(crate) layer_types: Vec<String>,
}

/// `ptp2/config.json` (speculators `PTP2SpeculatorConfig`).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Ptp2Config {
    pub(crate) block_size: usize,
    pub(crate) aux_hidden_state_layer_ids: Vec<usize>,
    #[serde(default = "crate::runtime::checkpoint::default_true")]
    pub(crate) sample_from_anchor: bool,
    #[serde(default)]
    pub(crate) draft_vocab_size: Option<usize>,
    #[serde(default)]
    pub(crate) target_hidden_size: Option<usize>,
    pub(crate) transformer_layer_config: Ptp2LayerConfig,
}

impl Ptp2Config {
    pub(crate) fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        crate::runtime::checkpoint::load_json_config(path, MODEL_NAME, "ptp2/config.json")
    }

    /// The context window of each draft layer: the sliding window of `sliding_attention` layers, `None` for full
    /// attention.
    pub(crate) fn layer_window(&self, layer: usize) -> Option<usize> {
        let layers = &self.transformer_layer_config;
        let sliding = match layers.layer_types.get(layer) {
            Some(kind) => kind == "sliding_attention",
            None => layers.use_sliding_window,
        };
        sliding.then_some(layers.sliding_window).flatten()
    }

    /// Checks the draft against the target it accelerates.
    pub(crate) fn validate(&self, target: &VenusOcrTextConfig) -> Result<(), Error> {
        let layers = &self.transformer_layer_config;
        let target_hidden = self.target_hidden_size.unwrap_or(layers.hidden_size);
        if self.block_size == 0 || !self.sample_from_anchor {
            return Err(config_error(format!(
                "PTPv2 needs block_size > 0 and sample_from_anchor (got {} and {})",
                self.block_size, self.sample_from_anchor
            )));
        }
        if self.aux_hidden_state_layer_ids.is_empty()
            || self
                .aux_hidden_state_layer_ids
                .iter()
                .any(|&id| id > target.num_hidden_layers)
        {
            return Err(config_error(format!(
                "PTPv2 aux layers {:?} must be non-empty and within the {}-layer target",
                self.aux_hidden_state_layer_ids, target.num_hidden_layers
            )));
        }
        if [
            layers.hidden_size,
            layers.intermediate_size,
            layers.num_attention_heads,
            layers.num_key_value_heads,
            layers.head_dim,
            layers.num_hidden_layers,
        ]
        .contains(&0)
            || !layers
                .num_attention_heads
                .is_multiple_of(layers.num_key_value_heads)
            || !layers.head_dim.is_multiple_of(2)
        {
            return Err(config_error(format!(
                "invalid PTPv2 layer shape (hidden {}, layers {}, heads {}/{}, head_dim {})",
                layers.hidden_size,
                layers.num_hidden_layers,
                layers.num_attention_heads,
                layers.num_key_value_heads,
                layers.head_dim
            )));
        }
        let vocab = self.draft_vocab_size.unwrap_or(layers.vocab_size);
        if target_hidden != target.hidden_size
            || vocab != target.vocab_size
            || layers.vocab_size != target.vocab_size
        {
            return Err(config_error(format!(
                "PTPv2 draft does not match the target (hidden {target_hidden} vs {}, vocab {vocab} vs {})",
                target.hidden_size, target.vocab_size
            )));
        }
        if !layers.layer_types.is_empty() && layers.layer_types.len() != layers.num_hidden_layers {
            return Err(config_error(format!(
                "PTPv2 layer_types has {} entries for {} layers",
                layers.layer_types.len(),
                layers.num_hidden_layers
            )));
        }
        if (0..layers.num_hidden_layers).any(|layer| {
            let sliding = layers
                .layer_types
                .get(layer)
                .map_or(layers.use_sliding_window, |kind| {
                    kind == "sliding_attention"
                });
            sliding && !layers.sliding_window.is_some_and(|window| window > 0)
        }) {
            return Err(config_error(
                "PTPv2 sliding layers need a positive sliding_window".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> VenusOcrTextConfig {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 1024, "intermediate_size": 3072, "num_attention_heads": 16,
            "num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 151677, "rms_norm_eps": 1e-6, "max_position_embeddings": 40960,
            "rope_parameters": {"mrope_section": [16, 24, 24], "rope_theta": 1e6}
        }))
        .unwrap()
    }

    fn draft() -> serde_json::Value {
        serde_json::json!({
            "block_size": 5, "aux_hidden_state_layer_ids": [2, 10, 18, 26], "mask_token_id": 151677,
            "sample_from_anchor": true, "draft_vocab_size": 151677, "target_hidden_size": null,
            "transformer_layer_config": {
                "hidden_size": 1024, "intermediate_size": 3072, "num_attention_heads": 16,
                "num_key_value_heads": 8, "head_dim": 128, "num_hidden_layers": 4, "rms_norm_eps": 1e-6,
                "vocab_size": 151677, "rope_parameters": {"rope_theta": 1e6}, "sliding_window": 2048,
                "use_sliding_window": true, "layer_types": ["sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention"]
            }
        })
    }

    #[test]
    fn ptp2_config_guards_its_target_contract() {
        let parse = |patch: &dyn Fn(&mut serde_json::Value)| {
            let mut value = draft();
            patch(&mut value);
            serde_json::from_value::<Ptp2Config>(value)
                .unwrap()
                .validate(&target())
        };
        let cfg: Ptp2Config = serde_json::from_value(draft()).unwrap();
        assert!(cfg.validate(&target()).is_ok());
        assert_eq!(cfg.layer_window(3), Some(2048));
        let patches: [&dyn Fn(&mut serde_json::Value); 9] = [
            &|v| v["block_size"] = 0.into(),
            &|v| v["sample_from_anchor"] = false.into(),
            &|v| v["aux_hidden_state_layer_ids"] = serde_json::json!([]),
            &|v| v["aux_hidden_state_layer_ids"] = serde_json::json!([29]),
            &|v| v["draft_vocab_size"] = 1000.into(),
            &|v| v["target_hidden_size"] = 2048.into(),
            &|v| v["transformer_layer_config"]["num_key_value_heads"] = 0.into(),
            &|v| v["transformer_layer_config"]["sliding_window"] = 0.into(),
            &|v| {
                v["transformer_layer_config"]["layer_types"] =
                    serde_json::json!(["sliding_attention"])
            },
        ];
        for patch in patches {
            assert!(parse(patch).is_err());
        }
    }
}
