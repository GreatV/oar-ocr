//! LightOnOCR-3-1B: the LightOnOCR-2 architecture of Transformers' `LightOnOcrForConditionalGeneration`.
//!
//! A Pixtral vision encoder, a projector (RMSNorm, learned 2×2 patch merge, two bias-free linears
//! around an exact GELU) and a Qwen3 decoder with one-dimensional rotary positions; the decoder
//! runs on the shared Qwen2-VL text backbone with the same position on all three rotary axes.
//! Images follow `PixtralImageProcessor` (fast): fit inside `longest_edge`, round up to whole
//! patches with torchvision's bicubic, then one fused `f32` normalization.

use super::MODEL_NAME;
use crate::backbones::pixtral::{PixtralVision, PixtralVisionConfig};
use crate::backbones::qwen2_vl::{Qwen2VlTextConfig, Qwen2VlTextModel};
use crate::error::Error;
use crate::runtime::checkpoint::{
    collect_safetensors, load_json_config, load_optional_json_config,
};
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::image::{torch_bicubic_aa_resize, torchvision_normalization};
use crate::runtime::layers::LinearLayer;
use crate::runtime::sampling::argmax_token;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Activation, Linear, Module, RmsNorm, linear_no_bias, rms_norm};
use image::RgbImage;
use serde::Deserialize;
use std::borrow::Cow;
use std::path::Path;
use tokenizers::Tokenizer;

fn err(what: &'static str) -> impl Fn(candle_core::Error) -> Error {
    move |e| candle_to_ocr_inference(MODEL_NAME, what, e)
}

fn config_error(message: impl std::fmt::Display) -> Error {
    Error::config(format!("{MODEL_NAME}: {message}"))
}

#[derive(Debug, Clone, Deserialize)]
struct RopeParameters {
    rope_theta: f64,
    #[serde(default)]
    rope_type: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct TextConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    max_position_embeddings: usize,
    rope_parameters: RopeParameters,
    hidden_act: Activation,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default = "tied")]
    tie_word_embeddings: bool,
}

fn tied() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct VisionConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    num_channels: usize,
    image_size: usize,
    patch_size: usize,
    rope_parameters: RopeParameters,
    hidden_act: Activation,
}

/// `config.json` of the checkpoint (`model_type: "mistral3"`).
#[derive(Debug, Clone, Deserialize)]
struct Config {
    architectures: Vec<String>,
    model_type: String,
    image_token_id: u32,
    eos_token_id: u32,
    spatial_merge_size: usize,
    projector_hidden_act: String,
    #[serde(default)]
    multimodal_projector_bias: bool,
    #[serde(default = "last_layer")]
    vision_feature_layer: i64,
    text_config: TextConfig,
    vision_config: VisionConfig,
}

fn last_layer() -> i64 {
    -1
}

impl Config {
    fn validate(&self) -> Result<(), Error> {
        let (text, vision) = (&self.text_config, &self.vision_config);
        if self.architectures.first().map(String::as_str)
            != Some("LightOnOCRForConditionalGeneration")
            || self.model_type != "mistral3"
            || text.model_type != "qwen3"
            || vision.model_type != "pixtral"
        {
            return Err(config_error(format!(
                "expected a LightOnOCRForConditionalGeneration checkpoint (mistral3 with pixtral vision and qwen3 text), got {:?} {} ({} vision, {} text)",
                self.architectures, self.model_type, vision.model_type, text.model_type
            )));
        }
        if self.projector_hidden_act != "gelu"
            || self.multimodal_projector_bias
            || self.vision_feature_layer != -1
            || text.use_sliding_window
            || text.hidden_act != Activation::Silu
        {
            return Err(config_error(
                "supports the released projector (exact GELU, no bias, last vision layer) and a full-attention SiLU decoder",
            ));
        }
        for rope in [&text.rope_parameters, &vision.rope_parameters] {
            if rope
                .rope_type
                .as_deref()
                .is_some_and(|kind| kind != "default")
            {
                return Err(config_error(format!(
                    "supports default RoPE only, got {:?}",
                    rope.rope_type
                )));
            }
        }
        if [
            text.vocab_size,
            text.hidden_size,
            text.num_hidden_layers,
            text.num_attention_heads,
            text.num_key_value_heads,
            text.head_dim,
            self.spatial_merge_size,
        ]
        .contains(&0)
            || !text
                .num_attention_heads
                .is_multiple_of(text.num_key_value_heads)
            || !text.head_dim.is_multiple_of(2)
        {
            return Err(config_error(
                "text dimensions must be non-zero with whole GQA groups",
            ));
        }
        if vision.head_dim * vision.num_attention_heads != vision.hidden_size {
            return Err(config_error(format!(
                "vision head_dim {} times {} heads must equal hidden_size {}",
                vision.head_dim, vision.num_attention_heads, vision.hidden_size
            )));
        }
        for (name, id) in [
            ("image_token_id", self.image_token_id),
            ("eos_token_id", self.eos_token_id),
        ] {
            if id as usize >= text.vocab_size {
                return Err(config_error(format!(
                    "{name} {id} is outside vocab_size {}",
                    text.vocab_size
                )));
            }
        }
        self.vision().validate()
    }

    fn vision(&self) -> PixtralVisionConfig {
        let vision = &self.vision_config;
        PixtralVisionConfig {
            model_name: MODEL_NAME,
            hidden_size: vision.hidden_size,
            intermediate_size: vision.intermediate_size,
            num_hidden_layers: vision.num_hidden_layers,
            num_attention_heads: vision.num_attention_heads,
            num_channels: vision.num_channels,
            image_size: vision.image_size,
            patch_size: vision.patch_size,
            rope_theta: vision.rope_parameters.rope_theta,
            hidden_act: vision.hidden_act,
        }
    }

    /// The Qwen3 decoder as a Qwen2-VL text model whose three rotary axes always carry the same
    /// position, which is plain 1D RoPE.
    fn text(&self) -> Qwen2VlTextConfig {
        let text = &self.text_config;
        let half = text.head_dim / 2;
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
            mrope_section: vec![half - 2 * (half / 3), half / 3, half / 3],
            attention_bias: text.attention_bias,
            qk_head_norm: true,
            decode_cache_len: text.max_position_embeddings,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct GenerationConfig {
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

/// The fast `PixtralImageProcessor` settings from `processor_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ImageConfig {
    pub(crate) longest_edge: u32,
    pub(crate) patch_size: u32,
    /// `mean / rescale_factor` and `std / rescale_factor`, as the processor fuses them in `f32`.
    pub(crate) mean: [f32; 3],
    pub(crate) std: [f32; 3],
}

impl ImageConfig {
    fn from_json(raw: &serde_json::Value) -> Result<Self, Error> {
        let processor = &raw["image_processor"];
        let flag = |key: &str| processor[key].as_bool().unwrap_or(true);
        if !(flag("do_resize") && flag("do_rescale") && flag("do_normalize")) {
            return Err(config_error(
                "expects do_resize, do_rescale and do_normalize",
            ));
        }
        if processor["resample"]
            .as_u64()
            .is_some_and(|resample| resample != 3)
        {
            return Err(config_error("supports bicubic resampling only"));
        }
        let (mean, std) = torchvision_normalization(processor, MODEL_NAME)?;
        let longest_edge = processor["size"]["longest_edge"]
            .as_u64()
            .and_then(|edge| u32::try_from(edge).ok())
            .filter(|&edge| edge > 0)
            .ok_or_else(|| {
                config_error("processor_config.json needs image_processor.size.longest_edge")
            })?;
        let patch_size = processor["patch_size"]
            .as_u64()
            .or_else(|| processor["patch_size"]["height"].as_u64())
            .and_then(|patch| u32::try_from(patch).ok())
            .filter(|&patch| patch > 0)
            .ok_or_else(|| {
                config_error("processor_config.json needs image_processor.patch_size")
            })?;
        Ok(Self {
            longest_edge,
            patch_size,
            mean,
            std,
        })
    }

    /// `get_resize_output_image_size`: scale down (flooring) to fit `longest_edge`, then round each
    /// side up to whole patches. Returns `(width, height)`.
    pub(crate) fn resized_size(&self, width: u32, height: u32) -> (u32, u32) {
        let (mut w, mut h) = (f64::from(width), f64::from(height));
        let edge = f64::from(self.longest_edge);
        let ratio = (h / edge).max(w / edge);
        if ratio > 1.0 {
            h = (h / ratio).floor();
            w = (w / ratio).floor();
        }
        let patches = |side: f64| ((side as u32).max(1) - 1) / self.patch_size + 1;
        (patches(w) * self.patch_size, patches(h) * self.patch_size)
    }
}

struct Projector {
    norm: RmsNorm,
    merging_layer: Linear,
    linear_1: Linear,
    linear_2: Linear,
    merge: usize,
}

impl Projector {
    /// `(rows * cols, vision_hidden)` patch features to `((rows / 2) * (cols / 2), text_hidden)`
    /// tokens; an odd last row or column is dropped, as `unfold` does.
    fn forward(&self, features: &Tensor, rows: usize, cols: usize) -> candle_core::Result<Tensor> {
        let merge = self.merge;
        let dim = features.dim(1)?;
        let (out_rows, out_cols) = (rows / merge, cols / merge);
        let merged = self
            .norm
            .forward(features)?
            .reshape((rows, cols, dim))?
            .narrow(0, 0, out_rows * merge)?
            .narrow(1, 0, out_cols * merge)?
            .reshape((out_rows, merge, out_cols, merge, dim))?
            // Channel-major within each window: `unfold` lays out `(dim, ki, kj)`.
            .permute((0, 2, 4, 1, 3))?
            .reshape((out_rows * out_cols, dim * merge * merge))?;
        let hidden = self
            .linear_1
            .forward(&self.merging_layer.forward(&merged)?)?;
        self.linear_2.forward(&hidden.gelu_erf()?)
    }
}

pub(crate) struct PixtralQwen3 {
    device: Device,
    dtype: DType,
    image: ImageConfig,
    merge: usize,
    tokenizer: Tokenizer,
    image_token_id: u32,
    stop_token_ids: Vec<u32>,
    max_positions: usize,
    vision: PixtralVision,
    vision_cfg: PixtralVisionConfig,
    projector: Projector,
    text: Qwen2VlTextModel,
    lm_head: LinearLayer,
    // Must stay the last field: the decode graph holds a clone of the tied LM head, so this guard
    // drops last and drains CUDA errors its free may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: crate::runtime::decoder_graph::CudaGraphDrainGuard,
}

impl PixtralQwen3 {
    pub(crate) fn load(model_dir: &Path, runtime: crate::RuntimeConfig) -> Result<Self, Error> {
        let (device, dtype, quant) = runtime.resolve_all();
        let cfg: Config =
            load_json_config(model_dir.join("config.json"), MODEL_NAME, "config.json")?;
        cfg.validate()?;
        let processor: serde_json::Value = load_json_config(
            model_dir.join("processor_config.json"),
            MODEL_NAME,
            "processor_config.json",
        )?;
        let image = ImageConfig::from_json(&processor)?;
        let merge = processor["spatial_merge_size"]
            .as_u64()
            .map_or(cfg.spatial_merge_size, |merge| merge as usize);
        if image.patch_size as usize != cfg.vision_config.patch_size
            || merge != cfg.spatial_merge_size
        {
            return Err(config_error(format!(
                "processor patch {} and merge {merge} must match the model's {} and {}",
                image.patch_size, cfg.vision_config.patch_size, cfg.spatial_merge_size
            )));
        }
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| config_error(format!("failed to load tokenizer.json: {e}")))?;
        for (token, expected) in [
            ("<|image_pad|>", Some(cfg.image_token_id)),
            ("<|im_start|>", None),
        ] {
            let id = tokenizer
                .token_to_id(token)
                .ok_or_else(|| config_error(format!("tokenizer is missing {token}")))?;
            if expected.is_some_and(|expected| expected != id) {
                return Err(config_error(format!(
                    "{token} is {id} in the tokenizer, not {expected:?}"
                )));
            }
        }
        let mut stop_token_ids = vec![cfg.eos_token_id];
        let generation: Option<GenerationConfig> = load_optional_json_config(
            model_dir.join("generation_config.json"),
            MODEL_NAME,
            "generation_config.json",
        )?;
        match generation.and_then(|g| g.eos_token_id) {
            Some(serde_json::Value::Array(ids)) => {
                stop_token_ids.extend(ids.iter().filter_map(|id| id.as_u64()).map(|id| id as u32))
            }
            Some(serde_json::Value::Number(id)) => {
                stop_token_ids.extend(id.as_u64().map(|id| id as u32))
            }
            _ => {}
        }
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();

        let files = collect_safetensors(model_dir, MODEL_NAME)?;
        let vb = crate::runtime::checkpoint::load_safetensors(&files, dtype, &device)
            .map_err(err("load safetensors"))?;
        let vision_cfg = cfg.vision();
        let vision = PixtralVision::load(&vision_cfg, vb.pp("model").pp("vision_encoder"))?;
        let projection = vb.pp("model").pp("vision_projection");
        let (vision_hidden, text_hidden) =
            (cfg.vision_config.hidden_size, cfg.text_config.hidden_size);
        let projector = (|| -> candle_core::Result<Projector> {
            Ok(Projector {
                norm: rms_norm(
                    vision_hidden,
                    cfg.text_config.rms_norm_eps,
                    projection.pp("norm"),
                )?,
                merging_layer: linear_no_bias(
                    vision_hidden * merge * merge,
                    vision_hidden,
                    projection.pp("patch_merger").pp("merging_layer"),
                )?,
                linear_1: linear_no_bias(vision_hidden, text_hidden, projection.pp("linear_1"))?,
                linear_2: linear_no_bias(text_hidden, text_hidden, projection.pp("linear_2"))?,
                merge,
            })
        })()
        .map_err(err("load projector"))?;
        let text = Qwen2VlTextModel::load(&cfg.text(), vb.pp("language_model").pp("model"), quant)?;
        let lm_head = if cfg.text_config.tie_word_embeddings {
            Linear::new(text.token_embedding_weight(), None)
        } else {
            linear_no_bias(
                text_hidden,
                cfg.text_config.vocab_size,
                vb.pp("language_model").pp("lm_head"),
            )
            .map_err(err("load lm_head"))?
        };
        let lm_head = LinearLayer::for_lm_head(lm_head, quant)?;
        #[cfg(feature = "cuda")]
        let drain_guard = crate::runtime::decoder_graph::CudaGraphDrainGuard::new(&device);
        Ok(Self {
            device,
            dtype,
            image,
            merge,
            tokenizer,
            image_token_id: cfg.image_token_id,
            stop_token_ids,
            max_positions: cfg.text_config.max_position_embeddings,
            vision,
            vision_cfg,
            projector,
            text,
            lm_head,
            #[cfg(feature = "cuda")]
            _drain_guard: drain_guard,
        })
    }

    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        self.text.set_cuda_graphs(enabled);
    }

    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Flattened `(channel, row, column)` patches of the processed image, with its patch grid.
    fn pixel_patches(&self, image: &RgbImage) -> Result<(Tensor, usize, usize), Error> {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return Err(Error::invalid_input(format!("{MODEL_NAME}: empty image")));
        }
        let (w, h) = self.image.resized_size(width, height);
        let resized = if (w, h) == (width, height) {
            Cow::Borrowed(image)
        } else {
            Cow::Owned(torch_bicubic_aa_resize(image, w, h)?)
        };
        let patch = self.image.patch_size as usize;
        let (rows, cols) = (h as usize / patch, w as usize / patch);
        let raw = resized.as_raw();
        let stride = w as usize * 3;
        let mut values = Vec::with_capacity(rows * cols * 3 * patch * patch);
        for row in 0..rows {
            for col in 0..cols {
                for c in 0..3 {
                    let (mean, std) = (self.image.mean[c], self.image.std[c]);
                    for y in 0..patch {
                        let start = (row * patch + y) * stride + col * patch * 3 + c;
                        values.extend(
                            (0..patch).map(|x| (f32::from(raw[start + x * 3]) - mean) / std),
                        );
                    }
                }
            }
        }
        let patches = Tensor::from_vec(
            values,
            (rows * cols, self.vision_cfg.patch_dim()),
            &self.device,
        )
        .and_then(|t| t.to_dtype(self.dtype))
        .map_err(err("pixel patches"))?;
        Ok((patches, rows, cols))
    }

    /// The chat prompt of the checkpoint's template: an empty system turn, then the image and the
    /// instruction, which the template follows with a newline.
    fn prompt(instruction: &str, image_tokens: usize) -> String {
        let mut prompt = String::from("<|im_start|>system<|im_end|>\n<|im_start|>user\n");
        prompt.push_str(&"<|image_pad|>".repeat(image_tokens));
        if !instruction.is_empty() {
            prompt.push_str(instruction);
            prompt.push('\n');
        }
        prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");
        prompt
    }

    fn logits(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        self.lm_head.forward(hidden).map_err(err("lm_head"))
    }

    fn greedy(&self, logits: &Tensor) -> Result<u32, Error> {
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() && matches!(logits.dtype(), DType::F32 | DType::BF16) {
            use crate::runtime::cuda::{ArgmaxFirstBf16, ArgmaxFirstF32};
            let logits = logits.contiguous().map_err(err("greedy token"))?;
            let tokens = if logits.dtype() == DType::BF16 {
                logits.apply_op1_no_bwd(&ArgmaxFirstBf16)
            } else {
                logits.apply_op1_no_bwd(&ArgmaxFirstF32)
            };
            return tokens
                .and_then(|t| t.i(0))
                .and_then(|t| t.to_scalar::<u32>())
                .map_err(err("greedy token"));
        }
        let row = logits
            .to_dtype(DType::F32)
            .and_then(|l| l.i(0))
            .and_then(|l| l.to_vec1::<f32>())
            .map_err(err("greedy token"))?;
        Ok(argmax_token(&row))
    }

    fn positions(&self, start: usize, len: usize) -> Result<Tensor, Error> {
        let axis: Vec<i64> = (start..start + len).map(|p| p as i64).collect();
        Tensor::from_vec(axis.repeat(3), (3, 1, len), &self.device).map_err(err("positions"))
    }

    /// Greedy generation for one image and instruction (empty for transcription).
    pub(crate) fn generate(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let (patches, rows, cols) = self.pixel_patches(image)?;
        if rows < self.merge || cols < self.merge {
            return Err(Error::invalid_input(format!(
                "{MODEL_NAME}: a {}x{} image is narrower than one {merge}x{merge} block of {}-pixel patches",
                image.width(),
                image.height(),
                self.image.patch_size,
                merge = self.merge,
            )));
        }
        let features = self.vision.forward(&patches, rows, cols)?;
        let image_embeds = self
            .projector
            .forward(&features, rows, cols)
            .map_err(err("projector"))?;
        let image_tokens = (rows / self.merge) * (cols / self.merge);
        let ids = self
            .tokenizer
            .encode(Self::prompt(instruction, 1), false)
            .map_err(|e| {
                Error::invalid_input(format!("{MODEL_NAME}: tokenizer encode failed: {e}"))
            })?
            .get_ids()
            .to_vec();
        let start = ids
            .iter()
            .position(|&id| id == self.image_token_id)
            .filter(|&start| {
                ids[start..]
                    .iter()
                    .take_while(|&&id| id == self.image_token_id)
                    .count()
                    == 1
            })
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "{MODEL_NAME}: prompt does not hold {image_tokens} image tokens"
                ))
            })?;
        let suffix_len = ids.len() - start - 1;
        let len = start + image_tokens + suffix_len;
        if len.saturating_add(max_new_tokens) > self.max_positions {
            return Err(Error::invalid_input(format!(
                "{MODEL_NAME}: prompt ({len}) plus max_new_tokens ({max_new_tokens}) exceeds the context of {}",
                self.max_positions
            )));
        }
        let mut text_ids = Vec::with_capacity(start + suffix_len);
        text_ids.extend_from_slice(&ids[..start]);
        text_ids.extend_from_slice(&ids[start + 1..]);
        let token_ids = Tensor::new(text_ids.as_slice(), &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(err("prompt ids"))?;
        let embeds = self.text.embed(&token_ids)?;
        let image_embeds = image_embeds
            .to_dtype(embeds.dtype())
            .and_then(|t| t.unsqueeze(0))
            .map_err(err("image embeds"))?;
        let embeds = Tensor::cat(
            &[
                &embeds.narrow(1, 0, start).map_err(err("prefix"))?,
                &image_embeds,
                &embeds.narrow(1, start, suffix_len).map_err(err("suffix"))?,
            ],
            1,
        )
        .map_err(err("merge image embeds"))?;

        self.text.clear_kv_cache();
        self.text
            .prepare_ar_cuda_graph(len, max_new_tokens, &self.lm_head)?;
        let hidden = self.text.forward(&embeds, &self.positions(0, len)?, None)?;
        let last = hidden.i((.., len - 1, ..)).map_err(err("last hidden"))?;
        let mut token = self.greedy(&self.logits(&last)?)?;
        let mut generated = Vec::new();
        for step in 0..max_new_tokens {
            if self.stop_token_ids.contains(&token) {
                break;
            }
            generated.push(token);
            if step + 1 == max_new_tokens {
                break;
            }
            let ids = Tensor::new(&[[token]], &self.device).map_err(err("next token"))?;
            let embeds = self.text.embed(&ids)?;
            let logits = self.text.forward_decode_logits(
                &embeds,
                &self.positions(len + step, 1)?,
                None,
                &self.lm_head,
            )?;
            token = self.greedy(&logits.unsqueeze(0).map_err(err("decode logits"))?)?;
        }
        self.text.clear_kv_cache();
        Ok(generated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processor_settings_follow_the_fast_pixtral_processor() {
        let raw = serde_json::json!({"image_processor": {
            "do_normalize": true, "do_rescale": true, "do_resize": true,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "patch_size": 14, "resample": 3, "rescale_factor": 0.00392156862745098,
            "size": {"longest_edge": 1540}}});
        let image = ImageConfig::from_json(&raw).unwrap();
        // Transformers 5.5.4: `torch.tensor(mean) * (1.0 / rescale_factor)` in `f32`.
        assert_eq!(image.mean[0], 122.770_94);
        assert_eq!(image.std[2], 70.323_16);
        // (width, height): fit inside 1540 by flooring, then round up to whole 14-pixel patches.
        assert_eq!(image.resized_size(60, 30), (70, 42));
        assert_eq!(image.resized_size(1700, 2200), (1190, 1540));
        assert_eq!(image.resized_size(1540, 1155), (1540, 1162));
        assert_eq!(image.resized_size(3000, 1000), (1540, 518));
        assert_eq!(
            PixtralQwen3::prompt("grounding", 2),
            "<|im_start|>system<|im_end|>\n<|im_start|>user\n<|image_pad|><|image_pad|>grounding\n<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            PixtralQwen3::prompt("", 1),
            "<|im_start|>system<|im_end|>\n<|im_start|>user\n<|image_pad|><|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
