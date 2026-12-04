use crate::backbones::qwen3_5::text::{Qwen35RopeParameters, Qwen35TextConfig};
use crate::backbones::qwen3_5::vlm_config::{VisionConfig, validate_towers};
use crate::error::Error;
#[cfg(test)]
use candle_nn::Activation;
use serde::Deserialize;
use std::path::Path;

/// Minimum image area used by the official OvisOCR2 runtime.
pub const OVIS_OCR2_MIN_PIXELS: u32 = 448 * 448;
/// Maximum image area used by the official OvisOCR2 runtime.
pub const OVIS_OCR2_MAX_PIXELS: u32 = 2880 * 2880;

// The Qwen3.5 text-decoder checkpoint config is shared with Xiaomi-OCR-0 and
// lives on the backbone; these aliases keep the historical OvisOCR2 names.
pub type OvisOcr2RopeParameters = Qwen35RopeParameters;
pub type OvisOcr2TextConfig = Qwen35TextConfig;

use crate::runtime::checkpoint::{default_rescale_factor, default_true};

pub type OvisOcr2VisionConfig = VisionConfig<true>;

#[derive(Debug, Clone, Deserialize)]
pub struct OvisOcr2Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub text_config: OvisOcr2TextConfig,
    pub vision_config: OvisOcr2VisionConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub transformers_version: Option<String>,
}

impl OvisOcr2Config {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        let cfg: Self = crate::utils::load_json_config(path, "OvisOCR2", "config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings || self.text_config.tie_word_embeddings
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.model_type != "qwen3_5" {
            return Err(Error::Config {
                message: format!(
                    "OvisOCR2 expected model_type 'qwen3_5', got '{}'",
                    self.model_type
                ),
            });
        }
        validate_towers(
            "OvisOCR2",
            &self.text_config,
            &self.vision_config,
            self.tie_word_embeddings(),
            [
                ("image_token_id", Some(self.image_token_id)),
                ("video_token_id", Some(self.video_token_id)),
                ("vision_start_token_id", Some(self.vision_start_token_id)),
                ("vision_end_token_id", Some(self.vision_end_token_id)),
            ],
        )
    }
}

pub use crate::backbones::qwen_vl_processing::QwenVlImageSize as OvisOcr2ImageProcessorSize;

#[derive(Debug, Clone, Deserialize)]
pub struct OvisOcr2ImageProcessorConfig {
    pub size: OvisOcr2ImageProcessorSize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub image_mean: Vec<f32>,
    pub image_std: Vec<f32>,
    #[serde(default = "default_true")]
    pub do_resize: bool,
    #[serde(default = "default_true")]
    pub do_rescale: bool,
    #[serde(default = "default_true")]
    pub do_normalize: bool,
    #[serde(default = "default_true")]
    pub do_convert_rgb: bool,
    #[serde(default = "default_rescale_factor")]
    pub rescale_factor: f32,
    #[serde(default)]
    pub resample: Option<u32>,
    #[serde(default)]
    pub processor_class: Option<String>,
    #[serde(default)]
    pub image_processor_type: Option<String>,
}

impl OvisOcr2ImageProcessorConfig {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        let cfg: Self =
            crate::utils::load_json_config(path, "OvisOCR2", "preprocessor_config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Pixel bounds used for OvisOCR2 inference.
    ///
    /// The checkpoint's generic Qwen processor metadata advertises a wider
    /// `256²..4096²` range. OvisOCR2's official inference wrapper overrides it
    /// with `448²..2880²`, which is the range used by this native backend.
    pub const fn runtime_pixel_bounds(&self) -> (u32, u32) {
        (OVIS_OCR2_MIN_PIXELS, OVIS_OCR2_MAX_PIXELS)
    }

    pub fn validate(&self) -> Result<(), Error> {
        crate::utils::validate_image_mean_std("OvisOCR2", &self.image_mean, &self.image_std)?;
        if self
            .image_mean
            .iter()
            .chain(&self.image_std)
            .any(|value| !value.is_finite())
        {
            return Err(Error::Config {
                message: "OvisOCR2 image_mean/std values must be finite".to_string(),
            });
        }
        if self.do_normalize && self.image_std.iter().any(|&value| value <= 0.0) {
            return Err(Error::Config {
                message: "OvisOCR2 image_std values must be positive".to_string(),
            });
        }
        if self.do_rescale && !self.rescale_factor.is_finite() {
            return Err(Error::Config {
                message: format!(
                    "OvisOCR2 rescale_factor must be finite, got {}",
                    self.rescale_factor
                ),
            });
        }
        crate::utils::validate_patch_merge_temporal(
            "OvisOCR2",
            self.patch_size,
            self.merge_size,
            self.temporal_patch_size,
        )?;
        if self.size.shortest_edge == 0 || self.size.longest_edge == 0 {
            return Err(Error::Config {
                message: "OvisOCR2 processor size bounds must be non-zero".to_string(),
            });
        }
        if self.size.shortest_edge > self.size.longest_edge {
            return Err(Error::Config {
                message: format!(
                    "OvisOCR2 shortest_edge {} exceeds longest_edge {}",
                    self.size.shortest_edge, self.size.longest_edge
                ),
            });
        }
        if let Some(resample) = self.resample
            && resample > 5
        {
            return Err(Error::Config {
                message: format!("OvisOCR2 unsupported PIL resample value {resample}"),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"
    {
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "image_token_id": 248056,
      "model_type": "qwen3_5",
      "text_config": {
        "attention_bias": false,
        "attention_dropout": 0.0,
        "attn_output_gate": true,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "initializer_range": 0.02,
        "intermediate_size": 3584,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": false,
        "num_attention_heads": 8,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "use_cache": true,
        "vocab_size": 248320,
        "mamba_ssm_dtype": "float32",
        "rope_parameters": {
          "mrope_interleaved": true,
          "mrope_section": [11, 11, 10],
          "rope_type": "default",
          "rope_theta": 10000000,
          "partial_rotary_factor": 0.25
        }
      },
      "tie_word_embeddings": true,
      "video_token_id": 248057,
      "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 12,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 768,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 3072,
        "model_type": "qwen3_5",
        "num_heads": 12,
        "num_position_embeddings": 2304,
        "out_hidden_size": 1024,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2
      },
      "vision_end_token_id": 248054,
      "vision_start_token_id": 248053
    }
    "#;

    #[test]
    fn parses_local_checkpoint_shape() {
        let cfg: OvisOcr2Config = serde_json::from_str(CONFIG).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.text_config.layer_types.len(), 4);
        assert_eq!(cfg.vision_config.position_grid_size().unwrap(), 48);
        assert_eq!(cfg.vision_config.head_dim().unwrap(), 64);
        assert!(cfg.tie_word_embeddings());
        assert_eq!(cfg.text_config.hidden_act, Activation::Silu);
        assert_eq!(cfg.vision_config.hidden_act, Activation::GeluPytorchTanh);
    }

    #[test]
    fn processor_uses_official_runtime_bounds() {
        let cfg: OvisOcr2ImageProcessorConfig = serde_json::from_str(
            r#"{
              "size": {"shortest_edge": 65536, "longest_edge": 16777216},
              "patch_size": 16,
              "temporal_patch_size": 2,
              "merge_size": 2,
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5]
            }"#,
        )
        .unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.runtime_pixel_bounds(), (448 * 448, 2880 * 2880));
        assert_eq!(cfg.rescale_factor, 1.0 / 255.0);
    }

    #[test]
    fn rejects_untied_checkpoint() {
        let mut cfg: OvisOcr2Config = serde_json::from_str(CONFIG).unwrap();
        cfg.tie_word_embeddings = false;
        cfg.text_config.tie_word_embeddings = false;
        assert!(cfg.validate().unwrap_err().to_string().contains("tied"));
    }
}
