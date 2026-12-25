//! Shared Qwen2-VL / Qwen2.5-VL VLM orchestration (MinerU2.5 and TeleOCR).
//!
//! Both models share identical image preprocessing, prompt tokenization and
//! expansion, multimodal embedding assembly, MRoPE positioning, eager/graphed
//! autoregressive decoding, and CUDA [`SlotGraph`] region scheduling. They
//! differ only in their vision tower ([`Qwen2VlVisionEncoder`]) and a small
//! set of per-model protocol flags captured in [`Qwen2VlVlmSpec`].

use super::{Qwen2VlTextConfig, Qwen2VlTextModel, Qwen2VlVisionModel};
use crate::attention::{
    combine_masks, create_causal_mask, create_generation_mask_if_needed, create_left_padding_mask,
};
use crate::backbones::qwen_vl_processing::{
    QwenVlImageProcessorConfig, build_mrope_position_ids, expand_image_tokens, preprocess_images,
};
use crate::error::Error;
use crate::runtime::checkpoint::{collect_safetensors, load_optional_json_config};
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::CudaGraphDrainGuard;
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::LinearLayer;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::runtime::metal::regions::{self, RegionDecoder};
use crate::runtime::sampling::{
    GenerationConfig, HeadOutput, RepetitionHistory, SamplingParams, select_next_token,
};
use crate::runtime::trace::{GenerationTrace, top3};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, VarBuilder, linear_no_bias};
use image::RgbImage;
use std::collections::HashSet;
use std::path::Path;
use tokenizers::Tokenizer;

#[cfg(feature = "cuda")]
const MAX_REGION_SLOTS: usize = 8;

/// Vision tower plugged into [`Qwen2VlVlm`].
pub(crate) trait Qwen2VlVisionEncoder {
    fn encode_images(
        &self,
        pixel_values: &Tensor,
        image_grid_thw: &[(usize, usize, usize)],
    ) -> Result<Tensor, Error>;
}

impl Qwen2VlVisionEncoder for Qwen2VlVisionModel {
    fn encode_images(
        &self,
        pixel_values: &Tensor,
        image_grid_thw: &[(usize, usize, usize)],
    ) -> Result<Tensor, Error> {
        self.forward(pixel_values, image_grid_thw)
    }
}

/// Per-model configuration and protocol knobs for [`Qwen2VlVlm`].
pub(crate) struct Qwen2VlVlmSpec {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) table_prompt: &'static str,
    pub(crate) model_name: &'static str,
    pub(crate) text_cfg: Qwen2VlTextConfig,
    pub(crate) patch_size: usize,
    pub(crate) spatial_merge_size: usize,
    pub(crate) vocab_size: usize,
    pub(crate) hidden_size: usize,
    pub(crate) tie_word_embeddings: bool,
    pub(crate) bos_token_id: u32,
    pub(crate) eos_token_id: u32,
    pub(crate) pad_token_id: Option<u32>,
    /// Whether `pad_token_id` from `config.json` is also treated as an EOS stop token.
    pub(crate) include_cfg_pad_in_eos: bool,
    pub(crate) image_token_id: u32,
    pub(crate) vision_start_token_id: u32,
    pub(crate) video_token_id: u32,
    /// Insert a separating space after `<|vision_end|>` unless the instruction
    /// starts with `' '` or `'\n'` (MinerU2.5: `true`; TeleOCR: `false`).
    pub(crate) insert_prompt_space: bool,
    /// Passed to [`build_mrope_position_ids`] as `advance_temporal`
    /// (MinerU2.5: `true`; TeleOCR: `false`).
    pub(crate) advance_temporal: bool,
    /// Fallback when `generation_config.json` omits `no_repeat_ngram_size`
    /// (MinerU2.5: `100`; TeleOCR: `0`).
    pub(crate) default_no_repeat_ngram_size: usize,
    /// Passed to `Tokenizer::decode` (MinerU2.5: `false`; TeleOCR: `true`).
    pub(crate) skip_special_tokens: bool,
    /// Whether to run `QwenVlImageProcessorConfig::validate` during load.
    pub(crate) validate_image_cfg: bool,
}

pub(crate) struct Qwen2VlVlm<V> {
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    ngram_speculation: bool,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    table_prompt: &'static str,
    pub(super) model_name: &'static str,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) vocab_size: usize,
    hidden_size: usize,
    image_cfg: QwenVlImageProcessorConfig,
    tokenizer: Tokenizer,
    pub(super) text: Qwen2VlTextModel,
    vision: V,
    pub(super) lm_head: LinearLayer,
    image_token_id: u32,
    pub(super) eos_token_ids: Vec<u32>,
    skip_token_ids: HashSet<u32>,
    vision_start_token_id: u32,
    video_token_id: u32,
    spatial_merge_size: usize,
    insert_prompt_space: bool,
    advance_temporal: bool,
    skip_special_tokens: bool,
    pub(super) repetition_penalty: f32,
    pub(super) no_repeat_ngram_size: usize,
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

impl<V: Qwen2VlVisionEncoder> Qwen2VlVlm<V> {
    pub(crate) fn set_cuda_graphs(&mut self, enabled: bool) {
        self.text.set_cuda_graphs(enabled);
    }

    pub(crate) fn from_dir_with_runtime(
        model_dir: &Path,
        runtime: crate::RuntimeConfig,
        spec: Qwen2VlVlmSpec,
        load_vision: impl FnOnce(VarBuilder) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let model_name = spec.model_name;
        let kv_quant = runtime.kv_cache_quantization;
        let (device, dtype, quant) = runtime.resolve_all();
        let image_cfg =
            QwenVlImageProcessorConfig::from_path(model_dir.join("preprocessor_config.json"))?;
        if spec.validate_image_cfg {
            image_cfg.validate()?;
        }
        if image_cfg.merge_size != spec.spatial_merge_size {
            return Err(Error::Config {
                message: format!(
                    "{model_name} merge_size mismatch: preprocessor {} != vision {}",
                    image_cfg.merge_size, spec.spatial_merge_size
                ),
            });
        }
        if image_cfg.patch_size != spec.patch_size {
            return Err(Error::Config {
                message: format!(
                    "{model_name} patch_size mismatch: preprocessor {} != vision {}",
                    image_cfg.patch_size, spec.patch_size
                ),
            });
        }

        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("failed to load {model_name} tokenizer.json: {e}"),
            })?;

        let gen_cfg: Option<GenerationConfig> = load_optional_json_config(
            model_dir.join("generation_config.json"),
            model_name,
            "generation_config.json",
        )?;
        let repetition_penalty = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.repetition_penalty)
            .unwrap_or(1.0);
        let no_repeat_ngram_size = gen_cfg
            .as_ref()
            .and_then(|cfg| cfg.no_repeat_ngram_size)
            .unwrap_or(spec.default_no_repeat_ngram_size);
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
            && tok_image_id != spec.image_token_id
        {
            return Err(Error::Config {
                message: format!(
                    "{model_name} image_token_id mismatch: tokenizer {tok_image_id} != config {}",
                    spec.image_token_id
                ),
            });
        }

        let weight_files = collect_safetensors(model_dir, model_name)?;
        let vb = crate::runtime::checkpoint::load_safetensors(&weight_files, dtype, &device)
            .map_err(|e| candle_to_ocr_inference(model_name, "load safetensors", e))?;

        let mut text = Qwen2VlTextModel::load(&spec.text_cfg, vb.pp("model"), quant)?;
        text.configure_kv_quantization(kv_quant);
        let vision = load_vision(vb.pp("visual"))?;

        let mut eos_token_ids = vec![spec.eos_token_id];
        if let Some(gen_cfg) = &gen_cfg {
            if let Some(eos) = &gen_cfg.eos_token_id {
                eos.extend_into(&mut eos_token_ids);
            }
            if let Some(pad) = gen_cfg.pad_token_id {
                eos_token_ids.push(pad);
            }
        }
        if spec.include_cfg_pad_in_eos
            && let Some(pad) = spec.pad_token_id
        {
            eos_token_ids.push(pad);
        }
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();

        let mut skip_token_ids: HashSet<u32> = HashSet::new();
        skip_token_ids.insert(spec.bos_token_id);
        skip_token_ids.extend(eos_token_ids.iter().copied());
        if let Some(pad) = spec.pad_token_id {
            skip_token_ids.insert(pad);
        }

        let lm_head = if spec.tie_word_embeddings {
            Linear::new(text.token_embedding_weight(), None)
        } else {
            linear_no_bias(spec.hidden_size, spec.vocab_size, vb.pp("lm_head"))
                .map_err(|e| candle_to_ocr_inference(model_name, "load lm_head", e))?
        };
        let lm_head = LinearLayer::for_lm_head(lm_head, quant)?;

        #[cfg(feature = "cuda")]
        let _drain_guard = CudaGraphDrainGuard::new(&device);
        Ok(Self {
            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            ngram_speculation: crate::runtime::ngram_spec::supported(&device, dtype, quant),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            table_prompt: spec.table_prompt,
            model_name,
            device,
            dtype,
            vocab_size: spec.vocab_size,
            hidden_size: spec.hidden_size,
            image_cfg,
            tokenizer,
            text,
            vision,
            lm_head,
            image_token_id: spec.image_token_id,
            eos_token_ids,
            skip_token_ids,
            vision_start_token_id: spec.vision_start_token_id,
            video_token_id: spec.video_token_id,
            spatial_merge_size: spec.spatial_merge_size,
            insert_prompt_space: spec.insert_prompt_space,
            advance_temporal: spec.advance_temporal,
            skip_special_tokens: spec.skip_special_tokens,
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

    pub(crate) fn generate(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        options: crate::GenerationOptions,
    ) -> crate::error::BatchResult<String> {
        let results = self.generate_tokens(images, instructions, options)?;
        Ok(results
            .into_iter()
            .map(|tokens| self.decode_tokens(&tokens))
            .collect())
    }

    pub(crate) fn generate_tokens(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        options: crate::GenerationOptions,
    ) -> Result<Vec<Vec<u32>>, Error> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() != instructions.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "{}: images count ({}) != instructions count ({})",
                    self.model_name,
                    images.len(),
                    instructions.len()
                ),
            });
        }
        self.generate_tokens_internal(images, instructions, options, None)
    }

    pub(crate) fn generate_traced(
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
                crate::GenerationOptions::new(max_new_tokens),
                Some(&mut step_top),
            )?
            .into_iter()
            .next()
            .unwrap_or_default();
        Ok(GenerationTrace { tokens, step_top })
    }

    pub(crate) fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        let filtered: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|t| !self.skip_token_ids.contains(t))
            .collect();
        self.tokenizer
            .decode(&filtered, self.skip_special_tokens)
            .map_err(|e| Error::InvalidInput {
                message: format!("decode failed: {e}"),
            })
    }

    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(crate) fn mixed_task_batch_limit(&self, slots: usize) -> Option<usize> {
        crate::api::recognition::continuous_batch_limit(
            &self.device,
            self.preferred_batch_size(),
            slots,
        )
    }

    pub(crate) fn preferred_batch_size(&self) -> usize {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.text.supports_regions() && self.sampling_params().is_greedy() {
            return regions::DEFAULT_SLOTS;
        }
        #[cfg(feature = "cuda")]
        if self.text.supports_batch_graph()
            && self.gpu_greedy_sampling
            && self.sampling_params().is_greedy()
            && self.supports_slot_graph_sampling()
        {
            return MAX_REGION_SLOTS;
        }
        1
    }

    pub(super) fn has_active_repetition_penalty(&self) -> bool {
        self.repetition_penalty.is_finite()
            && self.repetition_penalty > 0.0
            && self.repetition_penalty != 1.0
    }

    #[cfg(feature = "cuda")]
    fn supports_slot_graph_sampling(&self) -> bool {
        if !self.has_active_repetition_penalty() {
            true
        } else {
            self.dtype == DType::BF16 && self.no_repeat_ngram_size == 0
        }
    }

    pub(super) fn sampling_params(&self) -> SamplingParams {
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

    fn generate_tokens_internal(
        &self,
        images: &[RgbImage],
        instructions: &[impl AsRef<str>],
        options: crate::GenerationOptions,
        mut step_top: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let max_new_tokens = options.max_new_tokens;
        let model_name = self.model_name;
        let batch_size = images.len();

        let image_inputs = preprocess_images(
            images,
            &self.image_cfg,
            &self.device,
            self.dtype,
            model_name,
        )?;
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
            let prompt = build_qwen2_vl_prompt(instruction.as_ref(), self.insert_prompt_space);
            let enc = self
                .tokenizer
                .encode(prompt, false)
                .map_err(|e| Error::InvalidInput {
                    message: format!("{model_name}: tokenizer encode failed: {e}"),
                })?;

            let input_ids = expand_image_tokens(
                enc.get_ids(),
                self.image_token_id,
                &[image_token_count],
                model_name,
            )?;
            all_input_ids.push(input_ids);
        }

        let image_embeds_all = self
            .vision
            .encode_images(&image_inputs.pixel_values, &image_inputs.image_grid_thw)?;
        let expected_embeds: usize = image_token_counts.iter().sum();
        let actual_embeds = image_embeds_all
            .dim(0)
            .map_err(|e| candle_to_ocr_inference(model_name, "image_embeds dim", e))?;
        if actual_embeds != expected_embeds {
            return Err(Error::InvalidInput {
                message: format!(
                    "{model_name}: image embeds count mismatch: got {actual_embeds}, expected {expected_embeds}"
                ),
            });
        }

        let seq_lens: Vec<usize> = all_input_ids.iter().map(|ids| ids.len()).collect();
        let Some(&max_seq_len) = seq_lens.iter().max() else {
            return Err(Error::InvalidInput {
                message: format!("{model_name}: empty batch is not supported"),
            });
        };

        #[cfg(feature = "cuda")]
        let graph = if batch_size > 1 && step_top.is_none() && self.preferred_batch_size() > 1 {
            self.text.batch_graph(
                batch_size.min(MAX_REGION_SLOTS).next_power_of_two(),
                max_seq_len,
                max_new_tokens,
                &self.lm_head,
            )?
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let ragged = graph.is_some();
        #[cfg(not(feature = "cuda"))]
        let ragged = false;

        #[cfg(all(feature = "metal", target_os = "macos"))]
        let metal_regions = batch_size > 1
            && step_top.is_none()
            && self.text.supports_regions()
            && self.sampling_params().is_greedy();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let ragged = ragged || metal_regions;

        let mut batch_embeds: Vec<Tensor> = Vec::with_capacity(batch_size);
        let mut rope_deltas: Vec<i64> = Vec::with_capacity(batch_size);
        let mut batch_position_ids: Vec<Tensor> = Vec::with_capacity(batch_size);
        let mut embed_offset = 0usize;
        let mut history_tokens = all_input_ids;

        for (i, input_ids) in history_tokens.iter().enumerate() {
            let seq_len = input_ids.len();
            let pad_len = if ragged { 0 } else { max_seq_len - seq_len };
            let image_token_count = image_token_counts[i];

            let image_embeds = image_embeds_all
                .narrow(0, embed_offset, image_token_count)
                .map_err(|e| candle_to_ocr_inference(model_name, "narrow image embeds", e))?;
            embed_offset += image_token_count;

            let input_ids_t = Tensor::new(input_ids.clone(), &self.device)
                .and_then(|t| t.reshape((1, seq_len)))
                .map_err(|e| candle_to_ocr_inference(model_name, "create input_ids", e))?;
            let mut inputs_embeds = self.text.embed(&input_ids_t)?;

            let first_img_pos = input_ids.iter().position(|&id| id == self.image_token_id);
            if let Some(first_pos) = first_img_pos {
                let image_end = first_pos + image_token_count;
                if image_end > seq_len {
                    return Err(Error::InvalidInput {
                        message: format!(
                            "{model_name}: image token span out of range: {image_end} > {seq_len}"
                        ),
                    });
                }
                let mut parts: Vec<Tensor> = Vec::with_capacity(3);
                if first_pos > 0 {
                    parts.push(
                        inputs_embeds
                            .narrow(1, 0, first_pos)
                            .map_err(|e| candle_to_ocr_inference(model_name, "narrow prefix", e))?,
                    );
                }
                parts.push(
                    image_embeds
                        .unsqueeze(0)
                        .map_err(|e| candle_to_ocr_inference(model_name, "unsqueeze img", e))?,
                );
                if image_end < seq_len {
                    parts.push(
                        inputs_embeds
                            .narrow(1, image_end, seq_len - image_end)
                            .map_err(|e| candle_to_ocr_inference(model_name, "narrow suffix", e))?,
                    );
                }

                let refs: Vec<&Tensor> = parts.iter().collect();
                inputs_embeds = Tensor::cat(&refs, 1)
                    .map_err(|e| candle_to_ocr_inference(model_name, "cat embeds", e))?;
            }

            if pad_len > 0 {
                let pad = Tensor::zeros(
                    (1, pad_len, self.hidden_size),
                    inputs_embeds.dtype(),
                    &self.device,
                )
                .map_err(|e| candle_to_ocr_inference(model_name, "create pad", e))?;
                inputs_embeds = Tensor::cat(&[&pad, &inputs_embeds], 1)
                    .map_err(|e| candle_to_ocr_inference(model_name, "cat pad", e))?;
            }
            batch_embeds.push(inputs_embeds);

            let (pos_ids, delta) = build_mrope_position_ids(
                input_ids,
                &[image_inputs.image_grid_thw[i]],
                self.spatial_merge_size,
                self.image_token_id,
                Some((self.vision_start_token_id, Some(self.video_token_id))),
                self.advance_temporal,
                model_name,
                &self.device,
            )?;
            rope_deltas.push(delta);

            let pos_ids = if pad_len > 0 {
                let pad_pos = Tensor::zeros((3, 1, pad_len), DType::I64, &self.device)
                    .map_err(|e| candle_to_ocr_inference(model_name, "create pad pos", e))?;
                Tensor::cat(&[&pad_pos, &pos_ids], 2)
                    .map_err(|e| candle_to_ocr_inference(model_name, "cat pad pos", e))?
            } else {
                pos_ids
            };
            batch_position_ids.push(pos_ids);
        }

        #[cfg(feature = "cuda")]
        if let Some(graph) = graph {
            let prompts = batch_embeds
                .into_iter()
                .zip(batch_position_ids)
                .zip(rope_deltas)
                .zip(history_tokens)
                .map(|(((embeds, positions), delta), history)| {
                    let next_position = history.len() as i64 + delta;
                    super::batch::RegionPrompt {
                        embeds,
                        positions,
                        next_position,
                        history,
                    }
                })
                .collect::<Vec<_>>();
            return self.generate_regions(&graph, prompts, max_new_tokens);
        }

        #[cfg(all(feature = "metal", target_os = "macos"))]
        if metal_regions {
            let prompts = batch_embeds
                .into_iter()
                .zip(batch_position_ids)
                .zip(rope_deltas)
                .zip(history_tokens)
                .zip(instructions)
                .map(
                    |((((embeddings, positions), delta), history), instruction)| {
                        regions::RegionPrompt {
                            is_table: instruction.as_ref().trim() == self.table_prompt.trim(),
                            next_position: history.len() as i64 + delta,
                            embeddings,
                            positions,
                            history,
                        }
                    },
                )
                .collect();
            return regions::generate(
                &self.text,
                &self.lm_head,
                prompts,
                options,
                regions::GreedyRegions {
                    eos: &self.eos_token_ids,
                    penalty: if self.has_active_repetition_penalty() {
                        self.repetition_penalty
                    } else {
                        1.
                    },
                    ngram: self.no_repeat_ngram_size,
                },
            );
        }

        let sampling_params = self.sampling_params();
        let mut repetition_histories: Vec<RepetitionHistory> =
            if sampling_params.is_greedy() && self.has_active_repetition_penalty() {
                history_tokens
                    .iter()
                    .map(|tokens| RepetitionHistory::from_tokens(self.vocab_size, tokens))
                    .collect()
            } else {
                Vec::new()
            };

        let batch_refs: Vec<&Tensor> = batch_embeds.iter().collect();
        let inputs_embeds = Tensor::cat(&batch_refs, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "stack embeds", e))?;

        let pos_refs: Vec<&Tensor> = batch_position_ids.iter().collect();
        let position_ids = Tensor::cat(&pos_refs, 1)
            .map_err(|e| candle_to_ocr_inference(model_name, "stack pos", e))?;

        let mask = if batch_size == 1 {
            None
        } else {
            let causal = create_causal_mask(max_seq_len, max_seq_len, self.dtype, &self.device)
                .map_err(|e| candle_to_ocr_inference(model_name, "create causal", e))?;
            let padding =
                create_left_padding_mask(&seq_lens, max_seq_len, self.dtype, &self.device)
                    .map_err(|e| candle_to_ocr_inference(model_name, "create padding", e))?;
            Some(
                combine_masks(&causal, &padding)
                    .map_err(|e| candle_to_ocr_inference(model_name, "combine masks", e))?,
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
            .map_err(|e| candle_to_ocr_inference(model_name, "get last hidden", e))?;
        let greedy = sampling_params.is_greedy() && step_top.is_none();
        let can_reduce = |histories: &[Vec<u32>]| {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if self.device.is_metal() && greedy {
                return histories.iter().all(|h| {
                    (!self.has_active_repetition_penalty() || h.is_empty())
                        && crate::runtime::sampling::no_repeat_ngram_banned_tokens(
                            h,
                            self.no_repeat_ngram_size,
                        )
                        .is_empty()
                });
            }
            let _ = (greedy, histories);
            false
        };
        let mut scores =
            HeadOutput::project(&self.lm_head, &last_hidden, can_reduce(&history_tokens))?;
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
        let mut kv_len = max_seq_len;

        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let speculate = batch_size == 1
            && self.ngram_speculation
            && greedy
            && !self.has_active_repetition_penalty()
            && self.no_repeat_ngram_size == 0;
        for step in 0..max_new_tokens {
            if finished.iter().all(|&f| f) {
                break;
            }
            let mut next_tokens = match &scores {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                HeadOutput::Greedy(ids) => ids.to_vec1::<u32>()?,
                HeadOutput::Logits(logits) => {
                    let rows = logits.reshape((batch_size, ()))?;
                    if let Some(trace) = step_top.as_deref_mut() {
                        trace.push(top3(&rows.i(0)?)?);
                    }
                    (0..batch_size)
                        .map(|i| {
                            if finished[i] {
                                return Ok(0);
                            }
                            select_next_token(
                                model_name,
                                &rows.i(i)?,
                                &history_tokens[i],
                                repetition_histories.get(i).map(RepetitionHistory::ids),
                                &sampling_params,
                            )
                        })
                        .collect::<Result<Vec<_>, Error>>()?
                }
            };
            for (i, tok) in next_tokens.iter_mut().enumerate() {
                if finished[i] {
                    *tok = 0;
                } else if self.eos_token_ids.contains(tok) {
                    finished[i] = true;
                } else {
                    generated[i].push(*tok);
                    history_tokens[i].push(*tok);
                    if let Some(history) = repetition_histories.get_mut(i) {
                        history.insert(*tok);
                    }
                }
            }

            if finished.iter().all(|&f| f) || step + 1 == max_new_tokens {
                break;
            }

            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            if speculate && crate::runtime::ngram_spec::ready(&generated[0]) {
                use crate::runtime::ngram_spec;
                let (ids, _) = ngram_spec::resume(
                    std::mem::take(&mut generated[0]),
                    max_new_tokens,
                    max_seq_len,
                    |block, offset| {
                        let tokens = Tensor::new(block, &self.device)?.unsqueeze(0)?;
                        let embeds = self.text.embed(&tokens)?;
                        let pos = crate::backbones::qwen_vl_processing::text_position_ids(
                            seq_lens[0] as i64 + rope_deltas[0] + offset as i64,
                            block.len(),
                            model_name,
                            &self.device,
                        )?;
                        #[cfg(feature = "cuda")]
                        if self.device.is_cuda() {
                            if block.len() == 1 {
                                let logits = self.text.forward_decode_logits(
                                    &embeds,
                                    &pos,
                                    None,
                                    &self.lm_head,
                                )?;
                                return crate::runtime::sampling::select_greedy_rows(
                                    &logits,
                                    "ngram decode",
                                );
                            }
                            self.text
                                .prepare_speculative_append(max_seq_len + offset + block.len())?;
                        }
                        let hidden = self.text.forward(&embeds, &pos, None)?;
                        ngram_spec::greedy_rows(&self.lm_head, &hidden)
                    },
                    |len| self.text.trim_kv_cache(len),
                    |ids, token| ngram_spec::emit_until_stop(ids, token, &self.eos_token_ids),
                )?;
                return Ok(vec![ids]);
            }

            let tokens = Tensor::new(next_tokens, &self.device)
                .and_then(|t| t.reshape((batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference(model_name, "create tokens", e))?;
            let embeds = self.text.embed(&tokens)?;

            let pos_data = crate::attention::decode_position_buffer(&positions, 3);
            let pos = Tensor::new(pos_data, &self.device)
                .and_then(|t| t.reshape((3, batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference(model_name, "create pos", e))?;

            kv_len += 1;
            let gen_mask = if batch_size == 1 {
                None
            } else {
                create_generation_mask_if_needed(&pad_lens, kv_len, self.dtype, &self.device)
                    .map_err(|e| candle_to_ocr_inference(model_name, "create gen mask", e))?
            };

            let plain_greedy = can_reduce(&history_tokens);
            let eager = batch_size > 1 || plain_greedy;
            scores = if eager {
                let hs = self.text.forward(&embeds, &pos, gen_mask.as_ref())?;
                HeadOutput::project(&self.lm_head, &hs, plain_greedy)?
            } else {
                HeadOutput::Logits(self.text.forward_decode_logits(
                    &embeds,
                    &pos,
                    gen_mask.as_ref(),
                    &self.lm_head,
                )?)
            };

            for (i, p) in positions.iter_mut().enumerate() {
                if !finished[i] {
                    *p += 1;
                }
            }
        }

        Ok(generated)
    }
}

pub(crate) fn build_qwen2_vl_prompt(instruction: &str, insert_space: bool) -> String {
    let separator =
        if insert_space && !instruction.starts_with(' ') && !instruction.starts_with('\n') {
            " "
        } else {
            ""
        };
    format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{separator}{instruction}<|im_end|>\n<|im_start|>assistant\n"
    )
}
