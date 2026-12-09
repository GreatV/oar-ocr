//! HunyuanOCR model wrapper (HunYuanVLForConditionalGeneration).

use super::config::{HunyuanOcrConfig, HunyuanOcrImageProcessorConfig, HunyuanOcrVersion};
use super::dflash::DFlashModel;
use super::llm::HunyuanLlm;
use super::processing::{HunyuanOcrImageInputs, preprocess_image};
use super::vision::HunyuanVisionModel;
use crate::attention::{
    combine_masks, create_causal_mask, create_generation_mask_if_needed, create_left_padding_mask,
};
use crate::error::Error;
use crate::runtime::layers::LinearLayer;
#[cfg(feature = "cuda")]
use crate::runtime::sampling::DeviceRepetitionHistory;
#[cfg(test)]
use crate::runtime::sampling::batched_argmax_with_unique_repetition_parts;
use crate::runtime::sampling::{
    HeadOutput, RepetitionHistory, argmax_with_unique_repetition_penalty,
    dflash_argmax_with_host_proposals,
};
use crate::utils::{candle_to_ocr_inference, candle_to_ocr_processing};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

/// Read `generation_config.json::repetition_penalty`, using the checkpoint
/// generation's reference fallback when the field is absent. V1.0 ships 1.03
/// in the file; V1.5 omits it there but specifies 1.08 for its benchmark and
/// client inference paths.
fn load_repetition_penalty(model_dir: &Path, default: f64) -> Result<f64, Error> {
    let path = model_dir.join("generation_config.json");
    let Some(value): Option<serde_json::Value> =
        crate::runtime::checkpoint::load_optional_json_config(
            path,
            "HunyuanOCR",
            "generation_config.json",
        )?
    else {
        return Ok(default);
    };
    Ok(value
        .get("repetition_penalty")
        .and_then(|x| x.as_f64())
        .unwrap_or(default))
}

/// Read `generation_config.json::eos_token_id`. The official config provides
/// a list (e.g. `[120007, 120020]`). Returns `None` if the file is missing
/// or the field is absent.
fn load_generation_eos_ids(model_dir: &Path) -> Result<Option<Vec<u32>>, Error> {
    let Some(value): Option<serde_json::Value> =
        crate::runtime::checkpoint::load_optional_json_config(
            model_dir.join("generation_config.json"),
            "HunyuanOCR",
            "generation_config.json",
        )?
    else {
        return Ok(None);
    };
    let Some(eos) = value.get("eos_token_id") else {
        return Ok(None);
    };
    let ids = if let Some(single) = eos.as_u64() {
        u32::try_from(single).ok().map(|id| vec![id])
    } else {
        eos.as_array().map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_u64().and_then(|v| u32::try_from(v).ok()))
                .collect()
        })
    };
    Ok(ids)
}

/// Apply repetition penalty to one or more rows and return one greedy token per
/// row. CUDA keeps both the sparse penalty update and argmax on-device; only
/// the resulting token ids cross back to the host.
#[cfg(test)]
fn batched_argmax_with_repetition_penalty(
    logits: &Tensor,
    seen_rows: &[&[u32]],
    penalty: f32,
) -> Result<Vec<u32>, Error> {
    let vocab_size = logits
        .dim(D::Minus1)
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "repetition penalty vocab", e))?;
    let rows = logits.elem_count() / vocab_size;
    if seen_rows.len() != rows {
        return Err(Error::Config {
            message: format!(
                "HunyuanOCR: repetition penalty got {} history rows for {rows} logits rows",
                seen_rows.len()
            ),
        });
    }
    let mut unique_rows = Vec::with_capacity(rows);
    for seen in seen_rows {
        let mut unique: Vec<u32> = seen
            .iter()
            .copied()
            .filter(|&token| (token as usize) < vocab_size)
            .collect();
        unique.sort_unstable();
        unique.dedup();
        unique_rows.push(unique);
    }
    let unique_refs: Vec<&[u32]> = unique_rows.iter().map(Vec::as_slice).collect();
    batched_argmax_with_unique_repetition_parts("HunyuanOCR", logits, &[], &unique_refs, penalty)
}

pub struct HunyuanOcr {
    device: Device,
    dtype: DType,
    cfg: HunyuanOcrConfig,
    image_cfg: HunyuanOcrImageProcessorConfig,
    tokenizer: Tokenizer,
    llm: HunyuanLlm,
    quantized_head: Option<LinearLayer>,
    dflash: Option<DFlashModel>,
    vision: HunyuanVisionModel,
    stop_token_ids: Vec<u32>,
    /// `generation_config.json::repetition_penalty`. HuggingFace's
    /// `generate(do_sample=False)` still applies repetition_penalty via the
    /// LogitsProcessor list before the argmax. Without it, large-context chart
    /// inputs can collapse into runaway-repeat loops (e.g. Mermaid node IDs
    /// `A, B, … BZ, BZW, BZWW, BZWWZ …`) that never hit EOS. Default 1.0 means
    /// the value isn't applied.
    repetition_penalty: f64,
    version: HunyuanOcrVersion,
}

impl HunyuanOcr {
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.llm.set_cuda_graphs(enabled);
        if let Some(draft) = &mut self.dflash {
            draft.set_cuda_graphs(enabled);
        }
        self
    }

    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let (device, dtype, quant) = runtime.resolve_all();
        let model_dir = model_dir.as_ref();

        let cfg = HunyuanOcrConfig::from_path(model_dir.join("config.json"))?;
        let version = cfg.version();
        let image_cfg =
            HunyuanOcrImageProcessorConfig::from_path(model_dir.join("preprocessor_config.json"))?;

        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("failed to load HunyuanOCR tokenizer.json: {e}"),
            })?;

        let mut stop_token_ids = Vec::new();
        stop_token_ids.push(cfg.eod_token_id);
        stop_token_ids.push(cfg.eos_token_id);
        if let Some(id) = tokenizer.token_to_id("<｜hy_Assistant｜>") {
            stop_token_ids.push(id);
        }
        // Also include eos_token_ids from generation_config.json — the official
        // config lists [120007, 120020]; missing 120007 can cause the model to
        // overshoot past a valid stop point.
        if let Some(gen_eos) = load_generation_eos_ids(model_dir)? {
            stop_token_ids.extend(gen_eos);
        }
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();

        let weight_files = crate::utils::collect_safetensors(model_dir, "HunyuanOCR")?;
        let vb = crate::runtime::checkpoint::load_safetensors(&weight_files, dtype, &device)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "load safetensors shards", e))?;

        let llm = HunyuanLlm::load(&cfg, vb.pp("model"), quant)?;
        let quantized_head = if quant == crate::Quantization::None {
            None
        } else {
            Some(LinearLayer::for_lm_head(
                candle_nn::Linear::new(llm.token_embedding_weight(), None),
                quant,
            )?)
        };
        let vision = HunyuanVisionModel::load(&cfg.vision_config, version, vb.pp("vit"))?;

        // V1.5's generation_config.json omits the value, while its reference
        // benchmark/client paths use 1.08. V1.0 ships its own value (1.03).
        let default_repetition_penalty = match version {
            HunyuanOcrVersion::V1 => 1.0,
            HunyuanOcrVersion::V1_5 => 1.08,
        };
        let repetition_penalty = load_repetition_penalty(model_dir, default_repetition_penalty)?;

        Ok(Self {
            device,
            dtype,
            cfg,
            image_cfg,
            tokenizer,
            llm,
            quantized_head,
            dflash: None,
            vision,
            stop_token_ids,
            repetition_penalty,
            version,
        })
    }

    /// Expanded image-token count used to form padding-free parser batches.
    pub(crate) fn recognition_batch_key(&self, image: &RgbImage) -> Option<u64> {
        let (height, width) = super::processing::resized_dimensions(
            image.height(),
            image.width(),
            &self.image_cfg,
            &self.cfg.vision_config,
            self.version,
        )
        .ok()?;
        let factor = (self.image_cfg.patch_size * self.image_cfg.merge_size) as u32;
        let merged_h = height.checked_div(factor)? as usize;
        let merged_w = width.checked_div(factor)? as usize;
        merged_h
            .checked_mul(merged_w.checked_add(1)?)?
            .checked_add(2)
            .map(|tokens| tokens as u64)
    }

    /// Load HunyuanOCR together with an explicitly located DFlash draft.
    ///
    /// DFlash is supported by HunyuanOCR 1.5 only. The official checkpoint
    /// places the draft under `<model_dir>/dflash`.
    pub fn from_dirs(
        model_dir: impl AsRef<Path>,
        dflash_dir: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Error> {
        Self::from_dirs_with_runtime(model_dir, dflash_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dirs_with_runtime(
        model_dir: impl AsRef<Path>,
        dflash_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let mut model = Self::from_dir_with_runtime(model_dir, runtime)?;
        if model.version != HunyuanOcrVersion::V1_5 {
            return Err(Error::Config {
                message: "HunyuanOCR: DFlash requires the 1.5 checkpoint".to_string(),
            });
        }
        let dflash = DFlashModel::from_dir(
            dflash_dir,
            model.dtype,
            &model.device,
            &model.llm.token_embedding_weight(),
            model.quantized_head.clone(),
        )?;
        if dflash.config().hidden_size != model.cfg.hidden_size
            || dflash.config().vocab_size != model.cfg.vocab_size
        {
            return Err(Error::Config {
                message: format!(
                    "HunyuanOCR: DFlash target mismatch (hidden/vocab draft={}/{}, target={}/{})",
                    dflash.config().hidden_size,
                    dflash.config().vocab_size,
                    model.cfg.hidden_size,
                    model.cfg.vocab_size
                ),
            });
        }
        if dflash
            .config()
            .dflash_config
            .target_layer_ids
            .iter()
            .any(|&id| id >= model.cfg.num_hidden_layers)
        {
            return Err(Error::Config {
                message: format!(
                    "HunyuanOCR: invalid DFlash target layers {:?} for {}-layer target",
                    dflash.config().dflash_config.target_layer_ids,
                    model.cfg.num_hidden_layers
                ),
            });
        }
        model.dflash = Some(dflash);
        Ok(model)
    }

    /// Load the official `<model_dir>/dflash` draft alongside the target.
    pub fn from_dir_with_dflash(
        model_dir: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Error> {
        Self::from_dir_with_dflash_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_dflash_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        Self::from_dirs_with_runtime(model_dir, model_dir.join("dflash"), runtime)
    }

    pub fn dflash_enabled(&self) -> bool {
        self.dflash.is_some()
    }

    /// Override the checkpoint/reference repetition penalty used by greedy
    /// decoding. A value of `1.0` disables the processor, matching the
    /// official DFlash speed-benchmark configuration.
    pub fn set_repetition_penalty(&mut self, penalty: f64) -> Result<(), Error> {
        if !penalty.is_finite() || penalty < 1.0 {
            return Err(Error::Config {
                message: format!(
                    "HunyuanOCR: repetition penalty must be finite and >= 1.0, got {penalty}"
                ),
            });
        }
        self.repetition_penalty = penalty;
        Ok(())
    }

    pub fn repetition_penalty(&self) -> f64 {
        self.repetition_penalty
    }

    /// Number of parallel draft tokens per DFlash step (15 for the official
    /// 16-position bonus+mask block).
    pub fn dflash_num_speculative_tokens(&self) -> Option<usize> {
        self.dflash
            .as_ref()
            .map(|draft| draft.config().block_size.saturating_sub(1))
    }

    /// The checkpoint generation detected from `config.json`.
    pub fn version(&self) -> HunyuanOcrVersion {
        self.version
    }

    /// Generate OCR output for one or more images with custom instructions.
    ///
    /// Supports true GPU batching when multiple images are provided.
    ///
    /// # Arguments
    /// * `images` - Input images
    /// * `instructions` - Instruction for each image (must match images length)
    /// * `max_new_tokens` - Maximum tokens to generate per image
    ///
    /// # Returns
    /// Vector of results, one per input image.
    pub fn generate(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() != instructions.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "HunyuanOCR: images count ({}) != instructions count ({})",
                    images.len(),
                    instructions.len()
                ),
            });
        }

        let results = self.generate_tokens_internal(images, instructions, max_new_tokens)?;
        Ok(results
            .into_iter()
            .map(|tokens| self.decode_generated_tokens(&tokens))
            .collect())
    }

    /// Generate one response conditioned on several images in input order.
    /// HunyuanOCR 1.5 supports joint multi-image OCR and document questions.
    pub fn generate_joint(
        &self,
        images: &[RgbImage],
        instruction: &str,
        max_new_tokens: usize,
    ) -> Result<String, Error> {
        if images.is_empty() {
            return Err(Error::invalid_input(
                "HunyuanOCR joint requests need at least one image",
            ));
        }
        if images.len() > 1 && self.version != HunyuanOcrVersion::V1_5 {
            return Err(Error::invalid_input(
                "Joint multi-image requests require HunyuanOCR 1.5",
            ));
        }
        let mut outputs = self.generate_requests(&[images], &[instruction], max_new_tokens)?;
        self.decode_generated_tokens(
            &outputs
                .pop()
                .ok_or_else(|| Error::invalid_input("HunyuanOCR returned no joint result"))?,
        )
    }

    /// Generate raw baseline tokens for oracle-draft / tokenizer round-trip
    /// experiments. Tokens are exactly the ids emitted by the decode loop,
    /// excluding stop tokens, before tokenizer decoding or trimming.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() != instructions.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "HunyuanOCR: images count ({}) != instructions count ({})",
                    images.len(),
                    instructions.len()
                ),
            });
        }
        self.generate_tokens_internal(images, instructions, max_new_tokens)
    }

    /// Internal generation implementation supporting batched inference.
    fn generate_tokens_internal(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let groups: Vec<_> = images.iter().map(std::slice::from_ref).collect();
        self.generate_requests(&groups, instructions, max_new_tokens)
    }

    fn generate_requests(
        &self,
        groups: &[&[RgbImage]],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let batch_size = groups.len();
        if max_new_tokens == 0 {
            return Ok(vec![Vec::new(); batch_size]);
        }

        // 1. Preprocess all images and build prompts
        let mut all_input_ids: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
        let mut all_image_inputs: Vec<Vec<HunyuanOcrImageInputs>> = Vec::with_capacity(batch_size);

        for (images, instruction) in groups.iter().zip(instructions.iter()) {
            let instruction = instruction.as_ref();
            let image_inputs = images
                .iter()
                .map(|image| {
                    preprocess_image(
                        image,
                        &self.image_cfg,
                        &self.cfg.vision_config,
                        self.version,
                        &self.device,
                        self.dtype,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let placeholder = "<｜hy_place▁holder▁no▁100｜><｜hy_place▁holder▁no▁102｜><｜hy_place▁holder▁no▁101｜>";
            let prompt = build_prompt(instruction, self.version).replacen(
                placeholder,
                &placeholder.repeat(images.len()),
                1,
            );
            let enc = self
                .tokenizer
                .encode(prompt, false)
                .map_err(|e| Error::InvalidInput {
                    message: format!("HunyuanOCR: tokenizer encode failed: {e}"),
                })?;

            let mut input_ids = enc.get_ids().to_vec();
            for image in &image_inputs {
                expand_image_tokens_in_place(&mut input_ids, &self.cfg, image)?;
            }

            all_input_ids.push(input_ids);
            all_image_inputs.push(image_inputs);
        }

        // 2. Compute vision features and build embeddings for each sample
        let seq_lens: Vec<usize> = all_input_ids.iter().map(|ids| ids.len()).collect();
        let max_seq_len = *seq_lens.iter().max().unwrap();

        let mut batch_embeds: Vec<Tensor> = Vec::with_capacity(batch_size);
        let mut batch_position_ids: Vec<Tensor> = Vec::with_capacity(batch_size);

        for (input_ids, image_inputs) in all_input_ids.iter().zip(all_image_inputs.iter()) {
            let seq_len = input_ids.len();
            let pad_len = max_seq_len - seq_len;

            // Embed tokens
            let input_ids_t = Tensor::new(input_ids.clone(), &self.device)
                .and_then(|t| t.reshape((1, seq_len)))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create input_ids", e))?;
            let token_embeds = self.llm.embed(&input_ids_t)?;

            let spans = find_image_spans(input_ids, &self.cfg)?;
            if spans.len() != image_inputs.len() {
                return Err(Error::invalid_input(
                    "HunyuanOCR image groups do not match inputs",
                ));
            }
            let token_embeds = token_embeds
                .squeeze(0)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "token embeddings", e))?;
            let mut parts = Vec::new();
            let mut cursor = 0;
            for ((start, end), image) in spans.into_iter().zip(image_inputs) {
                let (visual, merged_hw) = self.vision.forward(&image.pixel_values)?;
                if merged_hw != (image.grid_thw_merged.1, image.grid_thw_merged.2)
                    || visual
                        .dim(0)
                        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "visual length", e))?
                        != end - start - 1
                {
                    return Err(Error::invalid_input(
                        "HunyuanOCR visual grid does not match expanded prompt",
                    ));
                }
                parts.push(
                    token_embeds
                        .i((cursor..start + 1, ..))
                        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "prompt prefix", e))?,
                );
                parts.push(visual);
                cursor = end;
            }
            if cursor < seq_len {
                parts.push(
                    token_embeds
                        .i((cursor..seq_len, ..))
                        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "prompt suffix", e))?,
                );
            }
            let mut inputs_embeds = Tensor::cat(&parts, 0)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "joint embeddings", e))?;

            // Left-pad if needed
            if pad_len > 0 {
                let hidden_size = inputs_embeds
                    .dim(2)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "get hidden_size", e))?;
                let pad = Tensor::zeros(
                    (1, pad_len, hidden_size),
                    inputs_embeds.dtype(),
                    &self.device,
                )
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create pad", e))?;
                inputs_embeds = Tensor::cat(&[&pad, &inputs_embeds], 1)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "cat pad", e))?;
            }
            batch_embeds.push(inputs_embeds);

            // Build position IDs
            let pos_ids = build_request_position_ids(input_ids, &self.cfg, image_inputs)?;
            // Left-pad position IDs
            let pos_ids = if pad_len > 0 {
                let pad_pos = Tensor::zeros((4, 1, pad_len), DType::I64, &self.device)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create pad pos", e))?;
                Tensor::cat(&[&pad_pos, &pos_ids], 2)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "cat pad pos", e))?
            } else {
                pos_ids
            };
            batch_position_ids.push(pos_ids);
        }

        // 3. Stack batched tensors
        let batch_refs: Vec<&Tensor> = batch_embeds.iter().collect();
        let inputs_embeds = Tensor::cat(&batch_refs, 0)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "stack embeds", e))?;

        let pos_refs: Vec<&Tensor> = batch_position_ids.iter().collect();
        let position_ids = Tensor::cat(&pos_refs, 1)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "stack pos", e))?;

        // 4. Create attention mask
        let mask = if batch_size == 1 && (self.device.is_cuda() || self.device.is_metal()) {
            None
        } else {
            let causal = create_causal_mask(max_seq_len, max_seq_len, self.dtype, &self.device)
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create causal", e))?;
            let padding =
                create_left_padding_mask(&seq_lens, max_seq_len, self.dtype, &self.device)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create padding", e))?;
            Some(
                combine_masks(&causal, &padding)
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "combine masks", e))?,
            )
        };

        // 5. Prefill
        self.llm.clear_kv_cache();
        let active_dflash = if batch_size == 1 {
            if let Some(dflash) = self.dflash.as_ref() {
                // Capture or reuse the target and draft graphs before prefill.
                dflash.prepare_cuda_graph()?;
                let target_layers: Vec<usize> = dflash
                    .config()
                    .dflash_config
                    .target_layer_ids
                    .iter()
                    .map(|id| id + 1)
                    .collect();
                self.llm
                    .prepare_dflash_cuda_graphs(dflash.config().block_size, &target_layers)?;
            } else {
                self.llm
                    .prepare_ar_cuda_graph(max_seq_len, max_new_tokens)?;
            }
            self.dflash.as_ref()
        } else {
            // Multi-image requests disable DFlash and prefill a batch>1
            // shape, which is incompatible with the batch=1 KV storage a
            // captured target CUDA graph points at. Drop the graph before
            // that reallocation so a later single-image DFlash decode can't
            // replay it against freed memory.
            self.llm.invalidate_target_cuda_graph();
            None
        };
        let hidden = if let Some(dflash) = active_dflash {
            // DFlash stores zero-based target layer indices. HunyuanLlm uses
            // one-based post-layer boundaries, matching vLLM's `i + 1`
            // conversion before auxiliary-state capture.
            let aux_layer_ids: Vec<usize> = dflash
                .config()
                .dflash_config
                .target_layer_ids
                .iter()
                .map(|id| id + 1)
                .collect();
            let output = self.llm.forward_with_aux(
                &inputs_embeds,
                &position_ids,
                mask.as_ref(),
                &aux_layer_ids,
            )?;
            let aux = output.aux_hidden_states.ok_or_else(|| Error::Config {
                message: "HunyuanOCR DFlash: target did not return auxiliary hidden states"
                    .to_string(),
            })?;
            dflash.reset_context(&aux)?;
            output.hidden_states
        } else {
            self.llm
                .forward(&inputs_embeds, &position_ids, mask.as_ref())?
        };

        // 6. Get initial logits per sample
        let mut logits_list: Vec<HeadOutput> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let last = hidden
                .i((i, max_seq_len - 1, ..))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "get last hidden", e))?;
            let logits = self.target_row(&last)?;
            logits_list.push(logits);
        }

        // DFlash currently targets the latency-sensitive single-document path.
        // Multi-image calls retain the existing true-batch autoregressive path.
        if let Some(dflash) = active_dflash {
            let initial_logits = logits_list.pop().ok_or_else(|| Error::Config {
                message: "HunyuanOCR DFlash: missing target prefill logits".to_string(),
            })?;
            let tokens = self.generate_dflash_tokens(
                dflash,
                initial_logits,
                &all_input_ids[0],
                max_new_tokens,
            )?;
            return Ok(vec![tokens]);
        }

        // 7. Autoregressive decode
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); batch_size];
        let mut repetition_histories: Vec<RepetitionHistory> = all_input_ids
            .iter()
            .map(|tokens| RepetitionHistory::from_tokens(self.cfg.vocab_size, tokens))
            .collect();
        #[cfg(feature = "cuda")]
        let repetition_history_device = if batch_size == 1
            && self.device.is_cuda()
            && self.dtype == DType::BF16
            && self.repetition_penalty > 1.0
        {
            let history = DeviceRepetitionHistory::new(
                "HunyuanOCR",
                self.cfg.vocab_size,
                &self.device,
                self.repetition_penalty as f32,
                false,
            )?;
            history.mark_slice("HunyuanOCR", &all_input_ids[0])?;
            Some(history)
        } else {
            None
        };
        let mut finished: Vec<bool> = vec![false; batch_size];
        let mut positions: Vec<i64> = seq_lens.iter().map(|&len| len as i64).collect();

        // Left-padding lengths per row, and current KV-cache length (grows by one
        // each decode step). Used to mask out padding KV during generation so a
        // batch with unequal prompt lengths does not attend to padding positions.
        let pad_lens: Vec<usize> = seq_lens.iter().map(|&len| max_seq_len - len).collect();
        let mut kv_len = max_seq_len;

        for step in 0..max_new_tokens {
            if finished.iter().all(|&f| f) {
                break;
            }

            let mut next_tokens: Vec<u32> = Vec::with_capacity(batch_size);
            for (i, scores) in logits_list.iter().enumerate() {
                if finished[i] {
                    next_tokens.push(0); // Padding token for finished samples
                } else {
                    // Mirror HuggingFace's `generate(do_sample=False)`: even
                    // greedy decoding runs the LogitsProcessor list, so the
                    // `repetition_penalty` from generation_config.json gets
                    // applied to logits before argmax. Without this the model
                    // can spiral into runaway-repeat loops on large-context
                    // inputs (observed on chart_01.jpg, seq≈11584, producing
                    // 33K chars of synthetic Mermaid node IDs `BZ, BZW, …`).
                    let tok = self.select_target_row(
                        scores,
                        &repetition_histories[i],
                        #[cfg(feature = "cuda")]
                        repetition_history_device.as_ref(),
                    )?;

                    if self.stop_token_ids.contains(&tok) {
                        finished[i] = true;
                    } else {
                        generated[i].push(tok);
                        repetition_histories[i].insert(tok);
                        #[cfg(feature = "cuda")]
                        if i == 0
                            && let Some(history) = repetition_history_device.as_ref()
                        {
                            history.mark_slice("HunyuanOCR", &[tok])?;
                        }
                    }
                    next_tokens.push(tok);
                }
            }

            if finished.iter().all(|&f| f) || step + 1 == max_new_tokens {
                break;
            }

            // Batch forward for next tokens
            let tokens = Tensor::new(next_tokens, &self.device)
                .and_then(|t| t.reshape((batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create tokens", e))?;
            let embeds = self.llm.embed(&tokens)?;

            kv_len += 1;
            let (hs, graph_logits) = if batch_size == 1 {
                // There is no left padding and a one-token query cannot see a
                // future key. Reuse the precomputed scalar-position RoPE cache
                // and avoid rebuilding four-axis positions plus an unused
                // generation mask on every decode step.
                let output =
                    self.llm
                        .forward_with_aux_decode(&embeds, positions[0] as usize, None, &[])?;
                (output.hidden_states, output.logits)
            } else {
                // Build 4-axis position IDs for the true-batch decode path.
                let pos_data = crate::attention::decode_position_buffer(&positions, 4);
                let pos = Tensor::new(pos_data, &self.device)
                    .and_then(|t| t.reshape((4, batch_size, 1)))
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create pos", e))?;

                // Mask out left-padding positions in the KV cache for this
                // step when prompt lengths differ across the batch.
                let gen_mask =
                    create_generation_mask_if_needed(&pad_lens, kv_len, self.dtype, &self.device)
                        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "create gen mask", e))?;
                (self.llm.forward(&embeds, &pos, gen_mask.as_ref())?, None)
            };

            logits_list.clear();
            if let Some(logits) = graph_logits {
                let logits = logits
                    .i((0, 0, ..))
                    .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "get graph logits", e))?;
                logits_list.push(HeadOutput::Logits(logits));
            } else {
                for i in 0..batch_size {
                    let h = hs
                        .i((i, 0, ..))
                        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "get hs", e))?;
                    let logits = self.target_row(&h)?;
                    logits_list.push(logits);
                }
            }

            for (i, p) in positions.iter_mut().enumerate() {
                if !finished[i] {
                    *p += 1;
                }
            }
        }

        self.llm.clear_kv_cache();
        Ok(generated)
    }

    /// Greedy DFlash speculative decoding for one document. The target model
    /// remains authoritative: accepted draft prefixes plus the first target
    /// recovery/bonus token are exactly equivalent to autoregressive greedy
    /// decoding, including repetition-penalty processing.
    fn generate_dflash_tokens(
        &self,
        dflash: &DFlashModel,
        initial_scores: HeadOutput,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        if max_new_tokens == 0 {
            self.llm.clear_kv_cache();
            dflash.clear_context();
            return Ok(Vec::new());
        }

        let prompt_len = prompt_tokens.len();
        let mut repetition_history =
            RepetitionHistory::from_tokens(self.cfg.vocab_size, prompt_tokens);
        #[cfg(feature = "cuda")]
        let repetition_history_device = if self.device.is_cuda()
            && self.dtype == DType::BF16
            && self.repetition_penalty > 1.0
        {
            let history = DeviceRepetitionHistory::new(
                "HunyuanOCR DFlash",
                self.cfg.vocab_size,
                &self.device,
                self.repetition_penalty as f32,
                false,
            )?;
            history.mark_slice("HunyuanOCR DFlash", prompt_tokens)?;
            Some(history)
        } else {
            None
        };
        let first = self.select_target_row(
            &initial_scores,
            &repetition_history,
            #[cfg(feature = "cuda")]
            repetition_history_device.as_ref(),
        )?;
        if self.stop_token_ids.contains(&first) {
            self.llm.clear_kv_cache();
            dflash.clear_context();
            return Ok(Vec::new());
        }

        let num_spec = dflash.config().block_size.saturating_sub(1);
        if num_spec == 0 {
            return Err(Error::Config {
                message: "HunyuanOCR DFlash: block_size must include at least one mask position"
                    .to_string(),
            });
        }
        let mask_id = dflash.config().dflash_config.mask_token_id;
        let target_layers: Vec<usize> = dflash
            .config()
            .dflash_config
            .target_layer_ids
            .iter()
            .map(|id| id + 1)
            .collect();
        let mut generated = vec![first];
        repetition_history.insert(first);
        #[cfg(feature = "cuda")]
        if let Some(history) = repetition_history_device.as_ref() {
            history.mark_slice("HunyuanOCR DFlash", &[first])?;
        }
        let mut draft_rounds = 0usize;
        let mut accepted_draft_tokens = 0usize;

        while generated.len() < max_new_tokens {
            draft_rounds += 1;
            let bonus = *generated
                .last()
                .expect("generated contains the bonus token");

            // One bonus query followed by parallel mask queries.
            let mut query_ids = Vec::with_capacity(num_spec + 1);
            query_ids.push(bonus);
            query_ids.resize(num_spec + 1, mask_id);
            let query_ids = Tensor::new(query_ids, &self.device)
                .and_then(|t| t.reshape((1, num_spec + 1)))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR DFlash", "query ids", e))?;
            let query_embeds = self.llm.embed(&query_ids)?;
            // All draft rows are independent. The CUDA graph includes their
            // shared LM head and argmax; target-side processors remain
            // authoritative during verification.
            let proposals = dflash.forward_proposals(&query_embeds)?;

            // The target verifies [bonus, proposal_1, ..., proposal_N] in one
            // causal pass. Row i predicts proposal i+1; the final row predicts
            // the target-only bonus token used when every proposal is accepted.
            let context_len = self.llm.kv_cache_len();
            debug_assert_eq!(context_len, dflash.context_len());
            // Keep proposals on the device while preparing target verification.
            // Reading them here would serialize the CPU after the draft pass;
            // instead, the target pass is queued immediately and the proposal
            // ids are copied back only after target sampling has synchronized
            // the stream.
            let bonus_id = query_ids
                .narrow(1, 0, 1)
                .and_then(|t| t.squeeze(0))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR DFlash", "bonus id view", e))?;
            let verify_ids = Tensor::cat(&[&bonus_id, &proposals], 0)
                .and_then(|t| t.reshape((1, num_spec + 1)))
                .map_err(|e| candle_to_ocr_inference("HunyuanOCR DFlash", "verify ids", e))?;
            let verify_embeds = self.llm.embed(&verify_ids)?;
            let verify_mask = if self.device.is_cuda() || self.device.is_metal() {
                None
            } else {
                Some(
                    create_causal_mask(
                        num_spec + 1,
                        context_len + num_spec + 1,
                        self.dtype,
                        &self.device,
                    )
                    .map_err(|e| {
                        candle_to_ocr_inference("HunyuanOCR DFlash", "verify causal mask", e)
                    })?,
                )
            };
            let output = self.llm.forward_with_aux_decode(
                &verify_embeds,
                context_len,
                verify_mask.as_ref(),
                &target_layers,
            )?;
            let aux = output.aux_hidden_states.ok_or_else(|| Error::Config {
                message: "HunyuanOCR DFlash: target verification did not return auxiliary states"
                    .to_string(),
            })?;
            let target_logits = || -> Result<Tensor, Error> {
                Ok(if let Some(logits) = output.logits.as_ref() {
                    logits.squeeze(0).map_err(|e| {
                        candle_to_ocr_inference("HunyuanOCR DFlash", "graph target logits", e)
                    })?
                } else {
                    let target_rows = output.hidden_states.squeeze(0).map_err(|e| {
                        candle_to_ocr_inference("HunyuanOCR DFlash", "target verify rows", e)
                    })?;
                    self.logits_from_hidden_batch(&target_rows)?
                })
            };
            // CPU backends need proposal values to build each row's history.
            // CUDA keeps them device-resident through target sampling so the
            // target-token transfer is the round's only blocking D2H copy.
            let proposals_host = if self.device.is_cuda()
                && (self.repetition_penalty <= 1.0 || self.dtype == DType::BF16)
            {
                None
            } else {
                Some(proposals.to_vec1::<u32>().map_err(|e| {
                    candle_to_ocr_inference("HunyuanOCR DFlash", "draft proposals", e)
                })?)
            };
            let target_tokens = if self.repetition_penalty <= 1.0 {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                let reduced = self.metal_target_ids(&output.hidden_states)?;
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                let reduced: Option<Tensor> = None;
                if let Some(ids) = reduced {
                    ids.to_vec1::<u32>()?
                } else {
                    target_logits()?
                        .argmax(D::Minus1)
                        .and_then(|t| t.to_vec1::<u32>())
                        .map_err(|e| {
                            candle_to_ocr_inference("HunyuanOCR DFlash", "batched target argmax", e)
                        })?
                }
            } else {
                let target_logits = target_logits()?;
                #[cfg(feature = "cuda")]
                {
                    if self.device.is_cuda() && self.dtype == DType::BF16 {
                        repetition_history_device
                            .as_ref()
                            .ok_or_else(|| Error::Config {
                                message: "HunyuanOCR DFlash: missing CUDA repetition history"
                                    .to_string(),
                            })?
                            .verify_proposals("HunyuanOCR DFlash", &target_logits, &proposals)?
                            .to_vec1::<u32>()
                            .map_err(|e| {
                                candle_to_ocr_inference("HunyuanOCR DFlash", "penalized argmax", e)
                            })?
                    } else {
                        dflash_argmax_with_host_proposals(
                            "HunyuanOCR DFlash",
                            &target_logits,
                            &repetition_history,
                            proposals_host
                                .as_deref()
                                .expect("non-CUDA proposals were copied to the host"),
                            self.repetition_penalty as f32,
                        )?
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    dflash_argmax_with_host_proposals(
                        "HunyuanOCR DFlash",
                        &target_logits,
                        &repetition_history,
                        proposals_host
                            .as_deref()
                            .expect("non-CUDA proposals were copied to the host"),
                        self.repetition_penalty as f32,
                    )?
                }
            };
            // Target sampling above has already synchronized CUDA. This small
            // proposal copy is now ready immediately and does not stall the
            // draft/target pipeline a second time.
            let proposals = match proposals_host {
                Some(proposals) => proposals,
                None => proposals.to_vec1::<u32>().map_err(|e| {
                    candle_to_ocr_inference("HunyuanOCR DFlash", "draft proposals", e)
                })?,
            };

            let mut accepted = 0usize;
            let mut recovery = None;
            for (index, &proposal) in proposals.iter().enumerate() {
                let target_token = target_tokens[index];
                if target_token != proposal {
                    recovery = Some(target_token);
                    break;
                }
                accepted += 1;
            }
            accepted_draft_tokens += accepted;

            let (processed_inputs, next_tokens) = if let Some(recovery) = recovery {
                let mut tokens = proposals[..accepted].to_vec();
                tokens.push(recovery);
                // bonus plus the accepted proposal prefix were actually part
                // of the authoritative history before the recovery token.
                (1 + accepted, tokens)
            } else {
                let target_bonus = target_tokens[num_spec];
                let mut tokens = proposals;
                tokens.push(target_bonus);
                (num_spec + 1, tokens)
            };
            tracing::debug!(
                accepted,
                processed_inputs,
                proposals = ?next_tokens.get(..accepted),
                recovery_or_bonus = ?next_tokens.last(),
                "HunyuanOCR DFlash verification"
            );

            // Verification appended the whole candidate block. Keep only the
            // prefix that precedes the newly emitted recovery/bonus token.
            self.llm.trim_kv_cache(context_len + processed_inputs)?;
            let accepted_aux = aux.narrow(1, 0, processed_inputs).map_err(|e| {
                candle_to_ocr_inference("HunyuanOCR DFlash", "accepted auxiliary states", e)
            })?;
            dflash.append_context(&accepted_aux)?;

            let mut stop = false;
            #[cfg(feature = "cuda")]
            let mut new_history_tokens = Vec::with_capacity(next_tokens.len());
            for token in next_tokens {
                if self.stop_token_ids.contains(&token) {
                    stop = true;
                    break;
                }
                if generated.len() == max_new_tokens {
                    stop = true;
                    break;
                }
                generated.push(token);
                repetition_history.insert(token);
                #[cfg(feature = "cuda")]
                new_history_tokens.push(token);
            }
            if stop {
                break;
            }
            #[cfg(feature = "cuda")]
            if let Some(history) = repetition_history_device.as_ref() {
                history.mark_slice("HunyuanOCR DFlash", &new_history_tokens)?;
            }

            debug_assert_eq!(self.llm.kv_cache_len(), dflash.context_len());
            debug_assert!(self.llm.kv_cache_len() >= prompt_len);
        }

        if draft_rounds > 0 {
            tracing::info!(
                rounds = draft_rounds,
                accepted = accepted_draft_tokens,
                drafted = draft_rounds * num_spec,
                acceptance_rate = accepted_draft_tokens as f64 / (draft_rounds * num_spec) as f64,
                mean_acceptance_length = 1.0 + accepted_draft_tokens as f64 / draft_rounds as f64,
                "HunyuanOCR DFlash metrics"
            );
        }

        self.llm.clear_kv_cache();
        dflash.clear_context();
        Ok(generated)
    }

    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.decode_generated_tokens(tokens)
    }

    /// Decode tokens in the form the model actually emitted. HunyuanOCR's
    /// `decode_tokens` only applies `trim()` post-process, so this is
    /// effectively an alias provided for API symmetry with backends that do
    /// have non-trivial post-process (PaddleOCR-VL / GLM-OCR).
    pub fn decode_tokens_raw(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|e| Error::InvalidInput {
                message: format!("HunyuanOCR: tokenizer decode failed: {e}"),
            })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn decode_generated_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        Ok(self.decode_tokens_raw(tokens)?.trim().to_string())
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_target_ids(&self, hidden: &Tensor) -> Result<Option<Tensor>, Error> {
        if !self.device.is_metal() || self.repetition_penalty > 1. {
            return Ok(None);
        }
        let dense;
        let head = if let Some(head) = &self.quantized_head {
            head
        } else {
            dense = LinearLayer::Dense(candle_nn::Linear::new(
                self.llm.token_embedding_weight(),
                None,
            ));
            &dense
        };
        Ok(head.try_metal_greedy_chunks(&hidden.reshape(((), hidden.dim(D::Minus1)?))?)?)
    }

    fn select_target_row(
        &self,
        scores: &HeadOutput,
        history: &RepetitionHistory,
        #[cfg(feature = "cuda")] device_history: Option<&DeviceRepetitionHistory>,
    ) -> Result<u32, Error> {
        match scores {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            HeadOutput::Greedy(ids) => Ok(ids.reshape(())?.to_scalar()?),
            HeadOutput::Logits(logits) if self.repetition_penalty > 1.0 && !history.is_empty() => {
                #[cfg(feature = "cuda")]
                if let Some(device_history) = device_history {
                    return device_history.select("HunyuanOCR", logits);
                }
                argmax_with_unique_repetition_penalty(
                    "HunyuanOCR",
                    logits,
                    history.ids(),
                    self.repetition_penalty as f32,
                )
            }
            HeadOutput::Logits(logits) => Ok(logits.argmax(D::Minus1)?.to_scalar()?),
        }
    }

    fn target_row(&self, hidden: &Tensor) -> Result<HeadOutput, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ids) = self.metal_target_ids(hidden)? {
            return Ok(HeadOutput::Greedy(ids));
        }
        Ok(HeadOutput::Logits(self.logits_from_hidden(hidden)?))
    }

    fn logits_from_hidden(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        let hidden = hidden.unsqueeze(0).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "HunyuanOCR: unsqueeze hidden failed",
                e,
            )
        })?;
        self.logits_from_hidden_batch(&hidden)?
            .squeeze(0)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "squeeze logits", e))
    }

    fn logits_from_hidden_batch(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        if let Some(head) = &self.quantized_head {
            return Ok(candle_nn::Module::forward(head, hidden)?);
        }
        let w = self.llm.token_embedding_weight();
        let wt = w.transpose(0, 1).map_err(|e| {
            candle_to_ocr_processing(
                crate::error::ProcessingStage::TensorOperation,
                "HunyuanOCR: transpose embedding weight failed",
                e,
            )
        })?;
        hidden
            .matmul(&wt)
            .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "batched matmul logits", e))
    }
}

fn build_prompt(instruction: &str, _version: HunyuanOcrVersion) -> String {
    // Both benchmark recipes supply an empty system turn. The V1.5 minimal
    // HF example omits it, but its benchmark clients include placeholder no.3.
    let system_prefix = "<｜hy_place▁holder▁no▁3｜>";
    format!(
        "<｜hy_begin▁of▁sentence｜>{system_prefix}\
<｜hy_place▁holder▁no▁100｜><｜hy_place▁holder▁no▁102｜><｜hy_place▁holder▁no▁101｜>{instruction}\
<｜hy_User｜>"
    )
}

fn expand_image_tokens_in_place(
    input_ids: &mut Vec<u32>,
    cfg: &HunyuanOcrConfig,
    image_inputs: &HunyuanOcrImageInputs,
) -> Result<(), Error> {
    let (_, hm, wm) = image_inputs.grid_thw_merged;
    // Upstream processor: num_image_tokens = patch_h * (patch_w + 1) + 2
    // (processing_hunyuan_vl.py:62). The `+ 2` covers the perceive step's
    // begin/end markers, whose positions are also replaced by image
    // embeddings. The placeholder run is contiguous `image_token_id` only —
    // no `image_newline_token_id` interleaving.
    let expected_tokens = hm.saturating_mul(wm.saturating_add(1)).saturating_add(2);
    if expected_tokens == 0 {
        return Err(Error::InvalidInput {
            message: "HunyuanOCR: empty merged grid".to_string(),
        });
    }

    let mut placeholder = None;
    for i in 0..input_ids.len().saturating_sub(2) {
        if input_ids[i] == cfg.image_start_token_id
            && input_ids[i + 1] == cfg.image_token_id
            && input_ids[i + 2] == cfg.image_end_token_id
        {
            placeholder = Some(i + 1);
            break;
        }
    }
    let Some(pos) = placeholder else {
        return Err(Error::InvalidInput {
            message: "HunyuanOCR: prompt is missing image placeholder tokens".to_string(),
        });
    };

    let expanded: Vec<u32> = std::iter::repeat_n(cfg.image_token_id, expected_tokens).collect();
    // Replace the single image_token_id placeholder with the expanded run.
    // image_start_token_id and image_end_token_id stay in input_ids on
    // either side; they receive plain text embeddings via embed_tokens.
    input_ids.splice(pos..pos + 1, expanded);
    Ok(())
}

fn find_image_spans(
    input_ids: &[u32],
    cfg: &HunyuanOcrConfig,
) -> Result<Vec<(usize, usize)>, Error> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    while let Some(offset) = input_ids[cursor..]
        .iter()
        .position(|&id| id == cfg.image_start_token_id)
    {
        let start = cursor + offset;
        let end = input_ids[start + 1..]
            .iter()
            .position(|&id| id == cfg.image_end_token_id)
            .map(|i| start + 1 + i)
            .ok_or_else(|| Error::invalid_input("HunyuanOCR image span has no end marker"))?;
        spans.push((start, end));
        cursor = end + 1;
    }
    if spans.is_empty() {
        return Err(Error::invalid_input("HunyuanOCR prompt has no image spans"));
    }
    Ok(spans)
}

fn build_request_position_ids(
    ids: &[u32],
    cfg: &HunyuanOcrConfig,
    images: &[HunyuanOcrImageInputs],
) -> Result<Tensor, Error> {
    let len = ids.len();
    let mut pos: Vec<i64> = (0..4).flat_map(|_| (0..len).map(|i| i as i64)).collect();
    let spans = find_image_spans(ids, cfg)?;
    if spans.len() != images.len() {
        return Err(Error::invalid_input(
            "HunyuanOCR grids do not match image groups",
        ));
    }
    for (image_index, ((start, end), image)) in spans.into_iter().zip(images).enumerate() {
        let (_, h, w) = image.grid_thw_merged;
        let count = (w + 1) * h;
        if end - start - 1 != count + 2 {
            return Err(Error::invalid_input(
                "HunyuanOCR expanded image span does not match grid",
            ));
        }
        for j in 0..count {
            let index = start + 2 + j;
            pos[len + index] = (j % (w + 1)) as i64;
            pos[2 * len + index] = (j / (w + 1)) as i64;
            pos[3 * len + index] = image_index as i64;
        }
    }
    Tensor::from_vec(pos, (4, 1, len), images[0].pixel_values.device())
        .map_err(|e| candle_to_ocr_inference("HunyuanOCR", "multimodal positions", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_images_keep_sequence_positions_and_distinct_image_axes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        std::fs::write(&path, include_str!("fixtures/nested_config.json")).unwrap();
        let cfg = HunyuanOcrConfig::from_path(path).unwrap();
        let image = || HunyuanOcrImageInputs {
            pixel_values: Tensor::zeros((1, 3, 2, 2), DType::F32, &Device::Cpu).unwrap(),
            grid_thw_merged: (1, 1, 1),
        };
        let mut ids = vec![99];
        for _ in 0..2 {
            ids.push(cfg.image_start_token_id);
            ids.extend([cfg.image_token_id; 4]);
            ids.push(cfg.image_end_token_id);
        }
        ids.push(99);
        let pos = build_request_position_ids(&ids, &cfg, &[image(), image()])
            .unwrap()
            .to_vec3::<i64>()
            .unwrap();
        assert_eq!(pos[0][0], (0..14).collect::<Vec<_>>());
        assert_eq!(&pos[1][0][3..5], &[0, 1]);
        assert_eq!(&pos[1][0][9..11], &[0, 1]);
        assert_eq!(&pos[3][0][3..5], &[0, 0]);
        assert_eq!(&pos[3][0][9..11], &[1, 1]);
        assert_eq!(pos[3][0][8], 8); // Perception marker keeps its sequence position.
    }

    fn assert_repetition_penalty_tokens(device: &Device) {
        let logits = Tensor::from_vec(
            vec![
                10.0f32, 9.0, 8.0, -1.0, // duplicate + out-of-range ids
                -1.0, -2.0, 3.0, 2.5, // positive penalized winner
                -1.0, -1.1, -1.2, -1.3, // negative penalized winner
            ],
            (3, 4),
            device,
        )
        .unwrap();
        let row0 = [0u32, 0, 99];
        let row1 = [2u32, 2];
        let row2 = [0u32];
        let histories: [&[u32]; 3] = [&row0, &row1, &row2];
        let tokens = batched_argmax_with_repetition_penalty(&logits, &histories, 2.0).unwrap();
        assert_eq!(tokens, vec![1, 3, 1]);
    }

    #[test]
    fn repetition_penalty_cpu_matches_huggingface_semantics() {
        assert_repetition_penalty_tokens(&Device::Cpu);
    }

    #[test]
    fn prompt_tokens_seed_initial_repetition_penalty() {
        let history = RepetitionHistory::from_tokens(4, &[0, 0, 99]);
        assert_eq!(history.ids(), &[0]);

        let logits = Tensor::new(&[10.0f32, 9.0, 0.0, 0.0], &Device::Cpu).unwrap();
        let token =
            argmax_with_unique_repetition_penalty("HunyuanOCR", &logits, history.ids(), 2.0)
                .unwrap();
        assert_eq!(token, 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn repetition_penalty_cuda_matches_cpu() {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return;
        };
        assert_repetition_penalty_tokens(&device);

        // Candle's generic CUDA argmax can choose index 1024 here because the
        // equal maxima live in different reduction lanes. The reference CPU
        // scan, and our deterministic kernel, must keep the first index.
        let mut tied = vec![0.0f32; 1030];
        tied[1] = 10.0;
        tied[1024] = 10.0;
        let logits = Tensor::from_vec(tied, (1, 1030), &device).unwrap();
        let history = [2u32];
        let tokens = batched_argmax_with_repetition_penalty(&logits, &[&history], 1.08).unwrap();
        assert_eq!(tokens, vec![1]);

        let mut tied = vec![0.0f32; 1030];
        tied[1] = 10.0;
        tied[1024] = 10.0;
        let logits = Tensor::from_vec(tied, (1, 1030), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let history =
            DeviceRepetitionHistory::new("HunyuanOCR", 1030, &device, 1.08, false).unwrap();
        history.mark_slice("HunyuanOCR", &[2]).unwrap();
        let token = history.select("HunyuanOCR", &logits).unwrap();
        assert_eq!(token, 1);

        let logits = Tensor::from_vec(
            vec![10.0f32, 9.0, 0.0, 0.0, 8.0, 7.0, 0.0, 0.0],
            (2, 4),
            &device,
        )
        .unwrap();
        let empty: &[u32] = &[];
        let before = logits.to_vec2::<f32>().unwrap();
        let tokens = batched_argmax_with_unique_repetition_parts(
            "HunyuanOCR",
            &logits,
            &[0],
            &[empty, empty],
            2.0,
        )
        .unwrap();
        assert_eq!(tokens, vec![1, 1]);
        assert_eq!(logits.to_vec2::<f32>().unwrap(), before);

        // Row r sees only proposal ids [0, r), with ids already present in
        // the common history and duplicate proposals penalized exactly once.
        let logits = Tensor::from_vec(
            vec![
                10.0f32, 9.0, 5.2, 0.0, // common history only
                10.0, 9.0, 5.2, 0.0, // common + proposal 1
                10.0, 20.0, 7.0, 0.0, // duplicate proposal 1 stays once
                10.0, 20.0, 7.0, 0.0, // proposal 0 is already common
            ],
            (4, 4),
            &device,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
        let proposals = Tensor::new(&[1u32, 1, 0], &device).unwrap();
        let history =
            DeviceRepetitionHistory::new("HunyuanOCR DFlash", 4, &device, 2.0, false).unwrap();
        history
            .mark_slice("HunyuanOCR DFlash", &[0, 0, 99])
            .unwrap();
        assert_eq!(
            history
                .select("HunyuanOCR DFlash", &logits.i(0).unwrap())
                .unwrap(),
            1
        );
        let tokens = history
            .verify_proposals("HunyuanOCR DFlash", &logits, &proposals)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(tokens, vec![1, 2, 1, 1]);
    }

    #[test]
    fn v15_prompt_keeps_the_benchmark_empty_system_turn() {
        let prompt = build_prompt("read", HunyuanOcrVersion::V1_5);
        assert!(prompt.starts_with("<｜hy_begin▁of▁sentence｜><｜hy_place▁holder▁no▁3｜>"));
        assert!(prompt.ends_with("read<｜hy_User｜>"));
    }

    #[test]
    fn v1_prompt_keeps_empty_system_token() {
        let prompt = build_prompt("read", HunyuanOcrVersion::V1);
        assert!(prompt.starts_with("<｜hy_begin▁of▁sentence｜><｜hy_place▁holder▁no▁3｜>"));
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod metal_dflash_tests {
    use super::super::{
        DFlashConfig, DFlashTargetConfig,
        llm::metal_tests::{config, weights},
    };
    use super::*;
    use candle_nn::VarBuilder;

    #[test]
    fn draft_and_target_match_independent_autoregression() -> Result<(), Error> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            let mut cfg = config()?;
            cfg.vision_config.hidden_size = 16;
            cfg.vision_config.max_image_size = 32;
            cfg.vision_config.num_hidden_layers = 0;
            let version = cfg.version();
            let target =
                HunyuanLlm::load(&cfg, weights(dtype, &device), crate::Quantization::None)?;
            let draft = DFlashModel::load(
                DFlashConfig {
                    hidden_size: cfg.hidden_size,
                    intermediate_size: cfg.intermediate_size,
                    vocab_size: cfg.vocab_size,
                    head_dim: cfg.head_dim,
                    num_attention_heads: cfg.num_attention_heads,
                    num_key_value_heads: cfg.num_key_value_heads,
                    num_hidden_layers: 1,
                    block_size: 16,
                    rms_norm_eps: cfg.rms_norm_eps,
                    rope_theta: cfg.rope_theta,
                    dflash_config: DFlashTargetConfig {
                        mask_token_id: 255,
                        target_layer_ids: vec![0, 1],
                    },
                },
                weights(dtype, &device),
                &target.token_embedding_weight(),
                None,
            )?;
            let vision = HunyuanVisionModel::load(
                &cfg.vision_config,
                version,
                VarBuilder::zeros(dtype, &device),
            )?;
            let mut model = HunyuanOcr {
                cfg,
                device: device.clone(),
                dtype,
                version,
                llm: target,
                vision,
                quantized_head: None,
                tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                stop_token_ids: vec![],
                dflash: None,
                image_cfg: HunyuanOcrImageProcessorConfig {
                    min_pixels: 1,
                    max_pixels: 1024,
                    patch_size: 16,
                    resample: None,
                    temporal_patch_size: 1,
                    merge_size: 2,
                    image_mean: vec![0.; 3],
                    image_std: vec![1.; 3],
                },
                repetition_penalty: 1.,
            };
            let prompt = [11u32, 17, 23, 31];
            let embeds = model
                .llm
                .embed(&Tensor::new(&prompt, &device)?.unsqueeze(0)?)?;
            for penalty in [1., 1.05] {
                model.set_repetition_penalty(penalty)?;
                let mut history = RepetitionHistory::from_tokens(model.cfg.vocab_size, &prompt);
                model.llm.clear_kv_cache();
                let mut last = model
                    .llm
                    .forward_with_aux_decode(&embeds, 0, None, &[])?
                    .hidden_states
                    .i((0, 3, ..))?;
                let mut reference = Vec::new();
                for i in 0..19 {
                    let logits = model.logits_from_hidden(&last)?;
                    let id = if penalty > 1. {
                        argmax_with_unique_repetition_penalty(
                            "test",
                            &logits,
                            history.ids(),
                            penalty as f32,
                        )?
                    } else {
                        logits.argmax(D::Minus1)?.to_scalar()?
                    };
                    reference.push(id);
                    history.insert(id);
                    let row = model.llm.embed(&Tensor::new(&[[id]], &device)?)?;
                    last = model
                        .llm
                        .forward_with_aux_decode(&row, prompt.len() + i, None, &[])?
                        .hidden_states
                        .i((0, 0, ..))?;
                }
                model.llm.clear_kv_cache();
                let prefill = model
                    .llm
                    .forward_with_aux_decode(&embeds, 0, None, &[1, 2])?;
                draft.reset_context(&prefill.aux_hidden_states.unwrap())?;
                let initial = model.target_row(&prefill.hidden_states.i((0, 3, ..))?)?;
                assert_eq!(
                    model.generate_dflash_tokens(&draft, initial, &prompt, 19)?,
                    reference,
                    "{dtype:?} penalty {penalty}"
                );
            }
        }
        Ok(())
    }
}
