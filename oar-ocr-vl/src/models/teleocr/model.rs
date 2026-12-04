//! TeleOCR (Vision-Language) model implementation.
//!
//! TeleOCR is a Qwen2.5-VL checkpoint; generation is greedy with the
//! checkpoint's `repetition_penalty` (1.05) applied as a logits processor,
//! matching `generate(do_sample=False)` in the official quickstart. Prompts
//! use the stock Qwen chat template with the instruction following
//! `<|vision_end|>` directly (no separator).

use super::config::TeleOcrConfig;
use super::vision::TeleOcrVisionModel;
use crate::attention::{
    combine_masks, create_causal_mask, create_generation_mask_if_needed, create_left_padding_mask,
};
use crate::backbones::qwen_vl_processing::{
    QwenVlImageProcessorConfig, build_mrope_position_ids, expand_image_tokens, preprocess_images,
};
use crate::backbones::qwen2_vl::Qwen2VlTextModel;
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::CudaGraphDrainGuard;
use crate::runtime::sampling::{
    GenerationConfig, RepetitionHistory, SamplingParams, select_next_token,
};
pub use crate::runtime::trace::GenerationTrace;
use crate::runtime::trace::top3;
use crate::utils::candle_to_ocr_inference;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias};
use image::RgbImage;
use std::collections::HashSet;
use std::path::Path;
use tokenizers::Tokenizer;

pub struct TeleOcr {
    device: Device,
    dtype: DType,
    cfg: TeleOcrConfig,
    image_cfg: QwenVlImageProcessorConfig,
    tokenizer: Tokenizer,
    text: Qwen2VlTextModel,
    vision: TeleOcrVisionModel,
    lm_head: Linear,
    image_token_id: u32,
    eos_token_ids: Vec<u32>,
    skip_token_ids: HashSet<u32>,
    spatial_merge_size: usize,
    repetition_penalty: f32,
    no_repeat_ngram_size: usize,
    do_sample: bool,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    #[cfg(feature = "cuda")]
    gpu_greedy_sampling: bool,
    // Must stay the last field: the captured decoder graphs read the LM head
    // owned here, so this guard drops last and drains CUDA errors the head's
    // free may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

impl TeleOcr {
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.text.set_cuda_graphs(enabled);
        self
    }

    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let (device, dtype) = runtime.resolve();
        let model_dir = model_dir.as_ref();
        let cfg = TeleOcrConfig::from_path(model_dir.join("config.json"))?;
        cfg.validate()?;
        let image_cfg =
            QwenVlImageProcessorConfig::from_path(model_dir.join("preprocessor_config.json"))?;
        image_cfg.validate()?;

        if image_cfg.merge_size != cfg.vision_config.spatial_merge_size {
            return Err(Error::Config {
                message: format!(
                    "TeleOCR merge_size mismatch: preprocessor {} != vision {}",
                    image_cfg.merge_size, cfg.vision_config.spatial_merge_size
                ),
            });
        }
        if image_cfg.patch_size != cfg.vision_config.patch_size {
            return Err(Error::Config {
                message: format!(
                    "TeleOCR patch_size mismatch: preprocessor {} != vision {}",
                    image_cfg.patch_size, cfg.vision_config.patch_size
                ),
            });
        }

        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("failed to load TeleOCR tokenizer.json: {e}"),
            })?;

        let gen_cfg = load_generation_config(model_dir.join("generation_config.json"))?;
        let repetition_penalty = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.repetition_penalty)
            .unwrap_or(1.0);
        // The official TeleOCR quickstart sets no no_repeat_ngram_size, so
        // unlike MinerU2.5 the default here stays disabled.
        let no_repeat_ngram_size = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.no_repeat_ngram_size)
            .unwrap_or(0);
        let do_sample = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.do_sample)
            .unwrap_or(false);
        let temperature = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.temperature)
            .unwrap_or(1.0);
        let top_p = gen_cfg.as_ref().and_then(|cfg| cfg.top_p).unwrap_or(1.0);
        let top_k = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.top_k)
            .map(|v| v as usize)
            .unwrap_or(0);

        if let Some(tok_image_id) = tokenizer.token_to_id("<|image_pad|>")
            && tok_image_id != cfg.image_token_id
        {
            return Err(Error::Config {
                message: format!(
                    "TeleOCR image_token_id mismatch: tokenizer {tok_image_id} != config {}",
                    cfg.image_token_id
                ),
            });
        }

        let weight_files = crate::utils::collect_safetensors(model_dir, "TeleOCR")?;
        // SAFETY: from_mmaped_safetensors memory-maps the weight files directly;
        // the caller must ensure they are valid and not modified while in use.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&weight_files, dtype, &device)
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "load safetensors", e))?
        };

        let text = Qwen2VlTextModel::load(&cfg.qwen2_vl_text_config()?, vb.pp("model"))?;
        let vision = TeleOcrVisionModel::load(&cfg.vision_config, vb.pp("visual"))?;

        let image_token_id = cfg.image_token_id;
        let mut eos_token_ids = vec![cfg.effective_eos_token_id()];
        if let Some(gen_cfg) = &gen_cfg {
            if let Some(eos) = &gen_cfg.eos_token_id {
                eos.extend_into(&mut eos_token_ids);
            }
            if let Some(pad) = gen_cfg.pad_token_id {
                eos_token_ids.push(pad);
            }
        }
        if let Some(pad) = cfg.effective_pad_token_id() {
            eos_token_ids.push(pad);
        }
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();

        // Build skip_token_ids set (bos, eos, pad) for filtering before decode
        let mut skip_token_ids: HashSet<u32> = HashSet::new();
        skip_token_ids.insert(cfg.bos_token_id);
        skip_token_ids.extend(eos_token_ids.iter().copied());
        if let Some(pad) = cfg.effective_pad_token_id() {
            skip_token_ids.insert(pad);
        }

        let spatial_merge_size = cfg.vision_config.spatial_merge_size;

        // `text_config.tie_word_embeddings` is true, so the LM head shares the
        // input embedding even though the checkpoint also ships `lm_head.weight`.
        let lm_head = if cfg.tie_word_embeddings() {
            Linear::new(text.token_embedding_weight(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "load lm_head", e))?
        };

        #[cfg(feature = "cuda")]
        let _drain_guard = CudaGraphDrainGuard::new(&device);
        Ok(Self {
            device,
            dtype,
            cfg,
            image_cfg,
            tokenizer,
            text,
            vision,
            lm_head,
            image_token_id,
            eos_token_ids,
            skip_token_ids,
            spatial_merge_size,
            repetition_penalty,
            no_repeat_ngram_size,
            do_sample,
            temperature,
            top_p,
            top_k,
            #[cfg(feature = "cuda")]
            gpu_greedy_sampling: true,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    /// Generate text for a batch of images and instructions.
    ///
    /// # Arguments
    /// * `images` - Input images to process
    /// * `instructions` - Text instructions/prompts for each image
    /// * `max_new_tokens` - Maximum number of new tokens to generate
    ///
    /// # Returns
    /// Vector of results, one for each input image-instruction pair
    ///
    /// Unequal prompt lengths are left-padded. Both prefill and incremental
    /// decode mask those padding KV positions, so mixed image sizes remain
    /// correct in the same batch.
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
                    "TeleOCR: images count ({}) != instructions count ({})",
                    images.len(),
                    instructions.len()
                ),
            });
        }

        let results = self.generate_tokens_internal(images, instructions, max_new_tokens, None)?;
        Ok(results
            .into_iter()
            .map(|tokens| self.decode_generated_tokens(&tokens))
            .collect())
    }

    /// Generate raw baseline tokens (excluding stop tokens) before skip-token
    /// filtering and tokenizer decode.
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
                    "TeleOCR: images count ({}) != instructions count ({})",
                    images.len(),
                    instructions.len()
                ),
            });
        }
        self.generate_tokens_internal(images, instructions, max_new_tokens, None)
    }

    /// Greedy generation of one image with per-step top-3 logits, for
    /// numerical alignment against the upstream reference (see the
    /// `teleocr_alignment` test).
    pub fn generate_traced(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        let mut step_top = Vec::new();
        let tokens = self
            .generate_tokens_internal(
                std::slice::from_ref(image),
                &[instruction],
                max_new_tokens,
                Some(&mut step_top),
            )?
            .into_iter()
            .next()
            .unwrap_or_default();
        Ok(GenerationTrace { tokens, step_top })
    }

    fn generate_tokens_internal(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        max_new_tokens: usize,
        mut step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let batch_size = images.len();

        let image_inputs =
            preprocess_images(images, &self.image_cfg, &self.device, self.dtype, "TeleOCR")?;
        let image_token_counts: Vec<usize> = image_inputs
            .image_grid_thw
            .iter()
            .map(|&(t, h, w)| {
                let denom = self.spatial_merge_size * self.spatial_merge_size;
                (t * h * w) / denom
            })
            .collect();

        let mut all_input_ids: Vec<Vec<u32>> = Vec::with_capacity(batch_size);

        for (instruction, &image_token_count) in instructions.iter().zip(image_token_counts.iter())
        {
            let prompt = build_prompt(instruction.as_ref());
            let enc = self
                .tokenizer
                .encode(prompt, false)
                .map_err(|e| Error::InvalidInput {
                    message: format!("TeleOCR: tokenizer encode failed: {e}"),
                })?;

            let input_ids = expand_image_tokens(
                enc.get_ids(),
                self.image_token_id,
                &[image_token_count],
                "TeleOCR",
            )?;
            all_input_ids.push(input_ids);
        }

        let image_embeds_all = self
            .vision
            .forward(&image_inputs.pixel_values, &image_inputs.image_grid_thw)?;
        let expected_embeds: usize = image_token_counts.iter().sum();
        let actual_embeds = image_embeds_all
            .dim(0)
            .map_err(|e| candle_to_ocr_inference("TeleOCR", "image_embeds dim", e))?;
        if actual_embeds != expected_embeds {
            return Err(Error::InvalidInput {
                message: format!(
                    "TeleOCR: image embeds count mismatch: got {actual_embeds}, expected {expected_embeds}"
                ),
            });
        }

        let seq_lens: Vec<usize> = all_input_ids.iter().map(|ids| ids.len()).collect();
        let Some(&max_seq_len) = seq_lens.iter().max() else {
            return Err(Error::InvalidInput {
                message: "TeleOCR: empty batch is not supported".to_string(),
            });
        };

        let mut batch_embeds: Vec<Tensor> = Vec::with_capacity(batch_size);
        let mut rope_deltas: Vec<i64> = Vec::with_capacity(batch_size);
        let mut batch_position_ids: Vec<Tensor> = Vec::with_capacity(batch_size);
        let mut embed_offset = 0usize;
        let mut history_tokens: Vec<Vec<u32>> = all_input_ids.clone();
        let sampling_params = self.sampling_params();
        let mut repetition_histories: Vec<RepetitionHistory> = if sampling_params.is_greedy() {
            all_input_ids
                .iter()
                .map(|tokens| RepetitionHistory::from_tokens(self.cfg.vocab_size, tokens))
                .collect()
        } else {
            Vec::new()
        };

        for (i, input_ids) in all_input_ids.iter().enumerate() {
            let seq_len = input_ids.len();
            let pad_len = max_seq_len - seq_len;
            let image_token_count = image_token_counts[i];

            let image_embeds = image_embeds_all
                .narrow(0, embed_offset, image_token_count)
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "narrow image embeds", e))?;
            embed_offset += image_token_count;

            let input_ids_t = Tensor::new(input_ids.clone(), &self.device)
                .and_then(|t| t.reshape((1, seq_len)))
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "create input_ids", e))?;
            let mut inputs_embeds = self.text.embed(&input_ids_t)?;

            let first_img_pos = input_ids.iter().position(|&id| id == self.image_token_id);
            if let Some(first_pos) = first_img_pos {
                let image_end = first_pos + image_token_count;
                if image_end > seq_len {
                    return Err(Error::InvalidInput {
                        message: format!(
                            "TeleOCR: image token span out of range: {image_end} > {seq_len}"
                        ),
                    });
                }
                let mut parts: Vec<Tensor> = Vec::with_capacity(3);
                if first_pos > 0 {
                    parts.push(
                        inputs_embeds
                            .narrow(1, 0, first_pos)
                            .map_err(|e| candle_to_ocr_inference("TeleOCR", "narrow prefix", e))?,
                    );
                }
                parts.push(
                    image_embeds
                        .unsqueeze(0)
                        .map_err(|e| candle_to_ocr_inference("TeleOCR", "unsqueeze img", e))?,
                );
                if image_end < seq_len {
                    parts.push(
                        inputs_embeds
                            .narrow(1, image_end, seq_len - image_end)
                            .map_err(|e| candle_to_ocr_inference("TeleOCR", "narrow suffix", e))?,
                    );
                }

                let refs: Vec<&Tensor> = parts.iter().collect();
                inputs_embeds = Tensor::cat(&refs, 1)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "cat embeds", e))?;
            }

            if pad_len > 0 {
                let pad = Tensor::zeros(
                    (1, pad_len, self.cfg.hidden_size),
                    inputs_embeds.dtype(),
                    &self.device,
                )
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "create pad", e))?;
                inputs_embeds = Tensor::cat(&[&pad, &inputs_embeds], 1)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "cat pad", e))?;
            }
            batch_embeds.push(inputs_embeds);

            let (pos_ids, delta) = build_mrope_position_ids(
                input_ids,
                &[image_inputs.image_grid_thw[i]],
                self.spatial_merge_size,
                self.cfg.image_token_id,
                Some((
                    self.cfg.vision_start_token_id,
                    Some(self.cfg.video_token_id),
                )),
                false,
                "TeleOCR",
                &self.device,
            )?;
            rope_deltas.push(delta);

            let pos_ids = if pad_len > 0 {
                let pad_pos = Tensor::zeros((3, 1, pad_len), DType::I64, &self.device)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "create pad pos", e))?;
                Tensor::cat(&[&pad_pos, &pos_ids], 2)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "cat pad pos", e))?
            } else {
                pos_ids
            };
            batch_position_ids.push(pos_ids);
        }

        let batch_refs: Vec<&Tensor> = batch_embeds.iter().collect();
        let inputs_embeds = Tensor::cat(&batch_refs, 0)
            .map_err(|e| candle_to_ocr_inference("TeleOCR", "stack embeds", e))?;

        let pos_refs: Vec<&Tensor> = batch_position_ids.iter().collect();
        let position_ids = Tensor::cat(&pos_refs, 1)
            .map_err(|e| candle_to_ocr_inference("TeleOCR", "stack pos", e))?;

        let mask = if batch_size == 1 {
            None
        } else {
            let causal = create_causal_mask(max_seq_len, max_seq_len, self.dtype, &self.device)
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "create causal", e))?;
            let padding =
                create_left_padding_mask(&seq_lens, max_seq_len, self.dtype, &self.device)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "create padding", e))?;
            Some(
                combine_masks(&causal, &padding)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "combine masks", e))?,
            )
        };

        self.text.clear_kv_cache();
        if batch_size == 1 {
            self.text
                .prepare_ar_cuda_graph(max_seq_len, max_new_tokens, &self.lm_head)?;
        } else {
            // Batch-shaped prefill replaces the batch-1 KV backing storage.
            // Drop the captured graph before those raw pointers become stale.
            self.text.invalidate_ar_cuda_graph();
        }
        let hidden = self
            .text
            .forward(&inputs_embeds, &position_ids, mask.as_ref())?;

        let last_hidden = hidden
            .i((.., max_seq_len - 1, ..))
            .and_then(|hidden| hidden.contiguous())
            .map_err(|e| candle_to_ocr_inference("TeleOCR", "get last hidden", e))?;
        let batched_logits = self
            .lm_head
            .forward(&last_hidden)
            .map_err(|e| candle_to_ocr_inference("TeleOCR", "lm_head", e))?;
        let mut logits_list: Vec<Tensor> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            logits_list.push(
                batched_logits
                    .i(i)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "select logits", e))?,
            );
        }

        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); batch_size];
        let mut finished: Vec<bool> = vec![false; batch_size];
        let mut positions: Vec<i64> = seq_lens
            .iter()
            .zip(&rope_deltas)
            .map(|(&len, &d)| (len as i64) + d)
            .collect();

        // Track padding lengths so incremental decode cannot attend to the
        // leading padding KV of shorter prompts.
        let pad_lens: Vec<usize> = seq_lens.iter().map(|&len| max_seq_len - len).collect();
        // Current KV cache length (grows during generation)
        let mut kv_len = max_seq_len;

        for step in 0..max_new_tokens {
            if finished.iter().all(|&f| f) {
                break;
            }
            if let Some(step_top) = step_top.as_deref_mut() {
                step_top.push(
                    top3(&logits_list[0])
                        .map_err(|e| candle_to_ocr_inference("TeleOCR", "trace logits", e))?,
                );
            }
            let mut next_tokens: Vec<u32> = Vec::with_capacity(batch_size);
            for (i, logits) in logits_list.iter().enumerate() {
                if finished[i] {
                    next_tokens.push(0);
                } else {
                    let unique = repetition_histories
                        .get(i)
                        .map_or(&[][..], |history| history.unique.as_slice());
                    let tok = select_next_token(
                        "TeleOCR",
                        logits,
                        &history_tokens[i],
                        Some(unique),
                        &sampling_params,
                    )?;
                    if self.eos_token_ids.contains(&tok) {
                        finished[i] = true;
                    } else {
                        generated[i].push(tok);
                        history_tokens[i].push(tok);
                        if let Some(history) = repetition_histories.get_mut(i) {
                            history.insert(tok);
                        }
                    }
                    next_tokens.push(tok);
                }
            }

            if finished.iter().all(|&f| f) {
                break;
            }
            if step + 1 == max_new_tokens {
                break;
            }

            let tokens = Tensor::new(next_tokens, &self.device)
                .and_then(|t| t.reshape((batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "create tokens", e))?;
            let embeds = self.text.embed(&tokens)?;

            let pos_data = crate::attention::decode_position_buffer(&positions, 3);
            let pos = Tensor::new(pos_data, &self.device)
                .and_then(|t| t.reshape((3, batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference("TeleOCR", "create pos", e))?;

            kv_len += 1;
            let gen_mask = if batch_size == 1 {
                None
            } else {
                create_generation_mask_if_needed(&pad_lens, kv_len, self.dtype, &self.device)
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "create gen mask", e))?
            };

            logits_list.clear();
            if batch_size == 1 {
                logits_list.push(self.text.forward_decode_logits(
                    &embeds,
                    &pos,
                    gen_mask.as_ref(),
                    &self.lm_head,
                )?);
            } else {
                let hs = self.text.forward(&embeds, &pos, gen_mask.as_ref())?;
                let batched_logits = self
                    .lm_head
                    .forward(&hs)
                    .and_then(|t| t.squeeze(1))
                    .map_err(|e| candle_to_ocr_inference("TeleOCR", "lm_head step", e))?;
                for i in 0..batch_size {
                    logits_list.push(batched_logits.i(i).map_err(|e| {
                        candle_to_ocr_inference("TeleOCR", "select step logits", e)
                    })?);
                }
            }

            for (i, p) in positions.iter_mut().enumerate() {
                if !finished[i] {
                    *p += 1;
                }
            }
        }

        Ok(generated)
    }

    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.decode_generated_tokens(tokens)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn sampling_params(&self) -> SamplingParams {
        SamplingParams {
            repetition_penalty: self.repetition_penalty,
            no_repeat_ngram_size: self.no_repeat_ngram_size,
            do_sample: self.do_sample,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            #[cfg(feature = "cuda")]
            gpu_greedy_sampling: self.gpu_greedy_sampling,
        }
    }

    fn decode_generated_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        // Filter out bos/eos/pad tokens before decoding, then decode with
        // skip_special_tokens (the OTSL markers <nl>/<fcel>/... are plain
        // BPE text, not special tokens, so they survive — matching the
        // official quickstart's batch_decode(skip_special_tokens=True)).
        let filtered: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|t| !self.skip_token_ids.contains(t))
            .collect();
        self.tokenizer
            .decode(&filtered, true)
            .map_err(|e| Error::InvalidInput {
                message: format!("decode failed: {e}"),
            })
    }
}

fn build_prompt(instruction: &str) -> String {
    // The chat template places the instruction directly after
    // <|vision_end|>; prompts that need separation carry their own leading
    // whitespace (e.g. the multi-point layout prompt starts with '\n').
    format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{instruction}<|im_end|>\n<|im_start|>assistant\n"
    )
}

fn load_generation_config(path: impl AsRef<Path>) -> Result<Option<GenerationConfig>, Error> {
    crate::runtime::checkpoint::load_optional_json_config(path, "TeleOCR", "generation_config.json")
}

#[cfg(test)]
mod tests {
    use super::build_prompt;

    #[test]
    fn build_prompt_places_instruction_directly_after_vision_end() {
        let prompt = build_prompt("Please output the text content from the image.");
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Please output the text content from the image.<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
