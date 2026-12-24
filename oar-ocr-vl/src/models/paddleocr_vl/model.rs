//! PaddleOCR-VL (Vision-Language) model implementation.

use super::config::{PaddleOcrVlConfig, PaddleOcrVlImageProcessorConfig};
use super::ernie::Ernie4_5Model;
use super::processing;
use crate::attention::{
    GenerationMask, combine_masks, create_causal_mask, create_left_padding_mask,
};
use crate::backbones::siglip_navit::{SiglipNavitProjector, SiglipNavitVision};
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::CudaGraphDrainGuard;
use crate::runtime::layers::LinearLayer;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::runtime::metal::regions::{self, RegionDecoder};
pub use crate::runtime::trace::GenerationTrace;
use crate::runtime::trace::top3;
use crate::utils::candle_to_ocr_inference;
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::Module;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

// Four-bit QKV can repeat table headers in the explicitly requested Metal F16 mode.
// Auto can independently fall back to F16 if its BF16 device probe fails.
fn qkv_quantization(runtime: &crate::RuntimeConfig) -> crate::Quantization {
    if runtime.quantization == crate::Quantization::Q4
        && runtime.dtype == crate::DTypePolicy::Fixed(DType::F16)
        && runtime.device.is_metal()
    {
        crate::Quantization::Q8
    } else {
        runtime.quantization
    }
}

// Use the same first-index tie break in CUDA AR, slot replay and draft verification.
pub(super) fn greedy_ids(logits: &Tensor) -> Result<Tensor, Error> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda()
        && let Some(ids) = crate::runtime::sampling::device_greedy_rows(logits, "PaddleOCR-VL")?
    {
        return Ok(ids);
    }
    Ok(logits.argmax(D::Minus1)?)
}

fn greedy_batch_tokens(logits: &Tensor, finished: &[bool]) -> Result<Vec<u32>, Error> {
    let mut tokens = greedy_ids(logits)?.to_vec1::<u32>()?;
    for (token, &done) in tokens.iter_mut().zip(finished) {
        if done {
            *token = 0;
        }
    }
    Ok(tokens)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaddleOcrVlTask {
    Ocr,
    Table,
    Chart,
    Formula,
    Spotting,
    Seal,
}

impl PaddleOcrVlTask {
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Ocr => "OCR:",
            Self::Table => "Table Recognition:",
            Self::Chart => "Chart Recognition:",
            Self::Formula => "Formula Recognition:",
            Self::Spotting => "Spotting:",
            Self::Seal => "Seal Recognition:",
        }
    }

    pub fn postprocess(self, text: String) -> String {
        let trimmed = text.trim();
        match self {
            Self::Formula => processing::strip_math_wrappers(trimmed).to_string(),
            Self::Table => processing::postprocess_table_output(trimmed),
            Self::Ocr | Self::Chart | Self::Spotting | Self::Seal => trimmed.to_string(),
        }
    }

    pub(super) fn needs_spotting_preprocess(self) -> bool {
        matches!(self, Self::Spotting)
    }
}

/// One unpadded image turn. The next text position follows the maximum
/// spatial coordinate, which can be much smaller than the token count.
pub(super) struct PreparedPrompt {
    pub embeddings: Tensor,
    pub positions: Tensor,
    pub next_position: i64,
}

pub struct PaddleOcrVl {
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    ngram_speculation: bool,
    device: Device,
    dtype: DType,
    image_cfg: PaddleOcrVlImageProcessorConfig,
    tokenizer: Tokenizer,
    llm: Ernie4_5Model,
    lm_head: LinearLayer,
    vision: SiglipNavitVision,
    projector: SiglipNavitProjector,
    eos_token_id: u32,
    sep_token_id: Option<u32>,
    prefix: Tensor,
    suffixes: std::collections::HashMap<PaddleOcrVlTask, Tensor>,
    pub(super) use_chart_recognition: bool,
    // Must stay the last field: the captured decoder graphs read the LM head
    // owned here, so this guard drops last and drains CUDA errors the head's
    // free may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

impl PaddleOcrVl {
    /// Set whether to use CUDA graphs for decoding. Enabled by default.
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self {
        self.llm.set_cuda_graphs(enabled);
        self
    }

    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let qkv_quant = qkv_quantization(&runtime);
        let (device, dtype, quant) = runtime.resolve_all();
        let model_dir = model_dir.as_ref();
        let cfg = PaddleOcrVlConfig::from_path(model_dir.join("config.json"))?;
        let image_cfg =
            PaddleOcrVlImageProcessorConfig::from_path(model_dir.join("preprocessor_config.json"))?;

        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("failed to load PaddleOCR-VL tokenizer.json: {e}"),
            })?;

        let eos_token_id = tokenizer.token_to_id("</s>").ok_or_else(|| Error::Config {
            message: "PaddleOCR-VL: tokenizer is missing </s> token".to_string(),
        })?;
        let sep_token_id = tokenizer.token_to_id("<|end_of_sentence|>");

        let assistant_prefix = if std::fs::read_to_string(model_dir.join("chat_template.jinja"))
            .map(|t| t.contains("Assistant:\\n"))
            .unwrap_or(false)
        {
            "Assistant:\n".to_string()
        } else {
            "Assistant: ".to_string()
        };

        let weight_files = crate::utils::collect_safetensors(model_dir, "PaddleOCR-VL")?;
        let vb = crate::runtime::checkpoint::load_safetensors(&weight_files, dtype, &device)
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load safetensors", e))?;

        let llm = Ernie4_5Model::load(&cfg, vb.pp("model"), quant, qkv_quant)?;
        let encode = |prompt: &str| {
            tokenizer
                .encode(prompt, false)
                .map_err(|e| Error::invalid_input(format!("PaddleOCR-VL: invalid prompt: {e}")))
        };
        let prefix = encode("<|begin_of_sentence|>User: <|IMAGE_START|>")?;
        if prefix.get_ids().last() != Some(&cfg.vision_start_token_id)
            || tokenizer.token_to_id("<|IMAGE_PLACEHOLDER|>") != Some(cfg.image_token_id)
            || cfg.vision_config.spatial_merge_size != image_cfg.merge_size
        {
            return Err(Error::invalid_input(
                "PaddleOCR-VL: incompatible image prompt or spatial merge size",
            ));
        }
        let prefix = llm.embed(&Tensor::new(prefix.get_ids(), &device)?)?;
        use PaddleOcrVlTask::*;
        let suffixes = [Ocr, Table, Chart, Formula, Spotting, Seal]
            .into_iter()
            .map(|task| {
                let suffix = encode(&format!(
                    "<|IMAGE_END|>{}\n{assistant_prefix}",
                    task.prompt()
                ))?;
                Ok((task, llm.embed(&Tensor::new(suffix.get_ids(), &device)?)?))
            })
            .collect::<Result<_, Error>>()?;

        let lm_head = candle_nn::linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "load lm_head", e))?;
        let lm_head = LinearLayer::for_lm_head(lm_head, quant)?;

        let vision_cfg = cfg.vision_config.siglip_navit();
        let vision = SiglipNavitVision::load(&vision_cfg, vb.pp("visual").pp("vision_model"))?;
        let projector = SiglipNavitProjector::load(cfg.hidden_size, &vision_cfg, vb.pp("mlp_AR"))?;

        #[cfg(feature = "cuda")]
        let _drain_guard = CudaGraphDrainGuard::new(&device);
        Ok(Self {
            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            ngram_speculation: crate::runtime::ngram_spec::supported(&device, dtype, quant),
            device,
            dtype,
            image_cfg,
            tokenizer,
            llm,
            lm_head,
            vision,
            projector,
            eos_token_id,
            sep_token_id,
            use_chart_recognition: false,
            prefix,
            suffixes,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    /// Recognize chart regions in DocParser (default: disabled, matching PaddleX).
    /// Explicit standalone `Chart` generation is always available.
    pub fn with_chart_recognition(mut self, enabled: bool) -> Self {
        self.use_chart_recognition = enabled;
        self
    }

    pub(super) fn generate_pipeline_raw(
        &self,
        images: &[RgbImage],
        tasks: &[PaddleOcrVlTask],
        options: crate::GenerationOptions,
    ) -> crate::error::BatchResult<String> {
        if images.len() != tasks.len() {
            return Err(Error::invalid_input(
                "PaddleOCR-VL image and task counts differ",
            ));
        }
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let mut config = self.image_cfg.clone();
        config.min_pixels = 112_896;
        config.max_pixels = 1_003_520;
        Ok(self
            .generate_tokens_internal(images, tasks, options, None, Some(&config))?
            .into_iter()
            .map(|tokens| self.decode_tokens_raw(&tokens))
            .collect())
    }

    pub(super) fn continuous_batch_limit(&self, slots: usize) -> Option<usize> {
        crate::api::recognition::continuous_batch_limit(
            &self.device,
            self.preferred_batch_size(),
            slots,
        )
    }

    pub(super) fn preferred_batch_size(&self) -> usize {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.llm.supports_regions() {
            return regions::DEFAULT_SLOTS;
        }
        #[cfg(feature = "cuda")]
        if self.llm.supports_batch_graph() {
            return super::ernie::MAX_CONTINUOUS_SLOTS;
        }
        1
    }

    /// Image-token count used to form padding-free document-parser batches.
    pub(crate) fn recognition_batch_key(&self, image: &RgbImage) -> Option<u64> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.llm.supports_regions() {
            return Some(0);
        }
        #[cfg(feature = "cuda")]
        if self.llm.supports_batch_graph() {
            return Some(0);
        }
        let patch = self.image_cfg.patch_size as u32;
        let merge = self.image_cfg.merge_size;
        let factor = patch.checked_mul(merge as u32)?;
        let (height, width) = if self.image_cfg.do_resize {
            processing::reference_smart_resize(
                image.height(),
                image.width(),
                factor,
                self.image_cfg.min_pixels,
                self.image_cfg.max_pixels,
            )
            .ok()?
        } else {
            (image.height(), image.width())
        };
        let grid_h = height.checked_div(patch)? as usize;
        let grid_w = width.checked_div(patch)? as usize;
        grid_h
            .checked_mul(grid_w)?
            .checked_div(merge.checked_mul(merge)?)
            .map(|tokens| tokens as u64)
    }

    /// Generate OCR output for one or more images.
    ///
    /// Supports true GPU batching when multiple images are provided.
    ///
    /// # Arguments
    /// * `images` - Input images
    /// * `tasks` - Task for each image (must match images length)
    /// * `max_new_tokens` - Maximum tokens to generate per image
    ///
    /// # Returns
    /// Vector of results, one per input image.
    pub fn generate(
        &self,
        images: &[RgbImage],
        tasks: &[PaddleOcrVlTask],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_with_raw(images, tasks, max_new_tokens)?
            .into_iter()
            .map(|r| r.map(|(_, processed)| processed))
            .collect())
    }

    /// Generate with both raw and postprocessed output.
    pub fn generate_with_raw(
        &self,
        images: &[RgbImage],
        tasks: &[PaddleOcrVlTask],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<(String, String)> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() != tasks.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "PaddleOCR-VL: images count ({}) != tasks count ({})",
                    images.len(),
                    tasks.len()
                ),
            });
        }

        let results = self.generate_tokens_internal(
            images,
            tasks,
            crate::GenerationOptions::new(max_new_tokens),
            None,
            None,
        )?;
        Ok(results
            .into_iter()
            .enumerate()
            .map(|(i, tokens)| self.decode_generated_tokens(&tokens, tasks[i]))
            .collect())
    }

    /// Generate raw baseline tokens for oracle-draft / tokenizer round-trip
    /// experiments. Tokens are exactly the ids emitted by the decode loop,
    /// excluding EOS / separator stop tokens, before tokenizer decoding or
    /// task postprocessing.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        tasks: &[PaddleOcrVlTask],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() != tasks.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "PaddleOCR-VL: images count ({}) != tasks count ({})",
                    images.len(),
                    tasks.len()
                ),
            });
        }
        self.generate_tokens_internal(
            images,
            tasks,
            crate::GenerationOptions::new(max_new_tokens),
            None,
            None,
        )
    }

    /// Internal generation implementation supporting batched inference.
    /// Greedy generation of one image with per-step top-3 logits, for
    /// numerical alignment against the upstream reference (see the
    /// `paddleocr_vl_alignment` test).
    pub fn generate_traced(
        &self,
        image: &RgbImage,
        task: PaddleOcrVlTask,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        let mut step_top = Vec::new();
        let tokens = self
            .generate_tokens_internal(
                std::slice::from_ref(image),
                &[task],
                crate::GenerationOptions::new(max_new_tokens),
                Some(&mut step_top),
                None,
            )?
            .into_iter()
            .next()
            .unwrap_or_default();
        Ok(GenerationTrace { tokens, step_top })
    }

    fn generate_tokens_internal(
        &self,
        images: &[RgbImage],
        tasks: &[PaddleOcrVlTask],
        options: crate::GenerationOptions,
        mut step_top: Option<&mut Vec<[(u32, f32); 3]>>,
        image_config: Option<&PaddleOcrVlImageProcessorConfig>,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let max_new_tokens = options.max_new_tokens;
        let batch_size = images.len();

        let image_inputs = processing::preprocess_tasks(
            images,
            tasks,
            image_config.unwrap_or(&self.image_cfg),
            &self.device,
            self.dtype,
        )?;

        let vision_feats = self
            .vision
            .forward(&image_inputs.pixel_values, &image_inputs.image_grid_thw)?;
        let image_embeds_all = self
            .projector
            .forward(&vision_feats, &image_inputs.image_grid_thw)?;

        let mut offset = 0;
        let mut prompts = Vec::with_capacity(batch_size);
        for (&task, &(time, height, width)) in tasks.iter().zip(&image_inputs.image_grid_thw) {
            let merge = self.image_cfg.merge_size;
            let grid = (time, height / merge, width / merge);
            let image_tokens = grid.0 * grid.1 * grid.2;
            let visual = image_embeds_all.narrow(0, offset, image_tokens)?;
            offset += image_tokens;
            prompts.push(PreparedPrompt::new(
                &self.prefix,
                &visual,
                &self.suffixes[&task],
                grid,
            )?);
        }
        let seq_lens = prompts
            .iter()
            .map(|p| p.embeddings.dim(1))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let &max_seq_len = seq_lens
            .iter()
            .max()
            .ok_or_else(|| Error::invalid_input("PaddleOCR-VL: empty batch"))?;
        #[cfg(feature = "cuda")]
        if batch_size > 1
            && step_top.is_none()
            && let Some(capacity) = self.llm.batch_capacity(max_seq_len, max_new_tokens)
            && let Some(ids) = self.llm.generate_continuous(
                &prompts,
                max_new_tokens,
                capacity,
                &self.lm_head,
                |token| token == self.eos_token_id || Some(token) == self.sep_token_id,
            )?
        {
            return Ok(ids);
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if batch_size > 1 && step_top.is_none() && self.llm.supports_regions() {
            let prompts = prompts
                .into_iter()
                .zip(tasks)
                .map(|(p, task)| regions::RegionPrompt {
                    is_table: matches!(task, PaddleOcrVlTask::Table),
                    embeddings: p.embeddings,
                    positions: p.positions,
                    next_position: p.next_position,
                    history: Vec::new(),
                })
                .collect();
            let eos = [
                self.eos_token_id,
                self.sep_token_id.unwrap_or(self.eos_token_id),
            ];
            return regions::generate(
                &self.llm,
                &self.lm_head,
                prompts,
                options,
                regions::GreedyRegions {
                    eos: &eos,
                    penalty: 1.,
                    ngram: 0,
                },
            );
        }
        let mut embeddings = Vec::with_capacity(batch_size);
        let mut positions = Vec::with_capacity(batch_size);
        for (prompt, &length) in prompts.iter().zip(&seq_lens) {
            let pad = max_seq_len - length;
            embeddings.push(prompt.embeddings.pad_with_zeros(1, pad, 0)?);
            positions.push(prompt.positions.pad_with_zeros(2, pad, 0)?);
        }
        let inputs_embeds = Tensor::cat(&embeddings, 0)?;
        let position_ids = Tensor::cat(&positions, 1)?;

        // 6. Create attention mask
        let mask = if batch_size == 1 {
            None
        } else {
            let causal = create_causal_mask(max_seq_len, max_seq_len, self.dtype, &self.device)
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "create causal", e))?;
            let padding =
                create_left_padding_mask(&seq_lens, max_seq_len, self.dtype, &self.device)
                    .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "create padding", e))?;
            Some(
                combine_masks(&causal, &padding)
                    .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "combine masks", e))?,
            )
        };

        // 7. Prefill
        self.llm.clear_kv_cache();
        if batch_size == 1 {
            self.llm
                .prepare_ar_cuda_graph(max_seq_len, max_new_tokens, &self.lm_head)?;
        } else {
            // A batch-shaped prefill reallocates the per-layer KV storage. Drop
            // a batch-1 graph before that happens because it owns raw pointers
            // into the previous fixed storage.
            self.llm.invalidate_ar_cuda_graph();
        }
        let hidden = self
            .llm
            .forward(&inputs_embeds, &position_ids, mask.as_ref())?;

        // 8. Get initial logits
        let last_hidden = hidden
            .i((.., max_seq_len - 1, ..))
            .and_then(|hidden| hidden.contiguous())
            .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "get last hidden", e))?;
        // 9. Autoregressive decode
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); batch_size];
        let mut finished: Vec<bool> = vec![false; batch_size];
        let mut positions: Vec<_> = prompts.iter().map(|prompt| prompt.next_position).collect();

        // Left-padding lengths per row, and current KV-cache length (grows by one
        // each decode step). Used to mask out padding KV during generation so a
        // batch with unequal prompt lengths does not attend to padding positions.
        let pad_lens: Vec<usize> = seq_lens.iter().map(|&len| max_seq_len - len).collect();
        let mut generation_mask = GenerationMask::new(pad_lens, self.dtype, &self.device);
        let mut kv_len = max_seq_len;

        if max_new_tokens == 0 {
            return Ok(generated);
        }
        let mut next_tokens =
            self.predict_tokens(&last_hidden, &finished, step_top.as_deref_mut())?;
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let speculate = batch_size == 1 && self.ngram_speculation && step_top.is_none();
        for step in 0..max_new_tokens {
            if finished.iter().all(|&f| f) {
                break;
            }
            for (i, &tok) in next_tokens.iter().enumerate() {
                if !finished[i] {
                    if tok == self.eos_token_id || self.sep_token_id.is_some_and(|id| id == tok) {
                        finished[i] = true;
                    } else {
                        generated[i].push(tok);
                    }
                }
            }

            if finished.iter().all(|&f| f) {
                break;
            }
            if step + 1 == max_new_tokens {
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
                        let embeds = self.llm.embed(&tokens)?;
                        let pos = crate::backbones::qwen_vl_processing::text_position_ids(
                            prompts[0].next_position + offset as i64,
                            block.len(),
                            "PaddleOCR-VL",
                            &self.device,
                        )?;
                        #[cfg(feature = "cuda")]
                        if self.device.is_cuda() {
                            if block.len() == 1 {
                                let logits = self.llm.forward_decode_logits(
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
                            self.llm
                                .prepare_speculative_append(max_seq_len + offset + block.len())?;
                        }
                        let hidden = self.llm.forward(&embeds, &pos, None)?;
                        ngram_spec::greedy_rows(&self.lm_head, &hidden)
                    },
                    |len| self.llm.trim_kv_cache(len),
                    |ids, token| {
                        ngram_spec::emit_until_stop(
                            ids,
                            token,
                            &[
                                self.eos_token_id,
                                self.sep_token_id.unwrap_or(self.eos_token_id),
                            ],
                        )
                    },
                )?;
                return Ok(vec![ids]);
            }

            // Batch forward
            let tokens = Tensor::new(next_tokens, &self.device)
                .and_then(|t| t.reshape((batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "create tokens", e))?;
            let embeds = self.llm.embed(&tokens)?;

            let pos_data = crate::attention::decode_position_buffer(&positions, 3);
            let pos = Tensor::new(pos_data, &self.device)
                .and_then(|t| t.reshape((3, batch_size, 1)))
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "create pos", e))?;

            // Mask out left-padding positions in the KV cache for this step.
            kv_len += 1;
            let gen_mask = generation_mask
                .view(kv_len)
                .map_err(|e| candle_to_ocr_inference("PaddleOCR-VL", "create gen mask", e))?;

            #[cfg(all(feature = "metal", target_os = "macos"))]
            let eager = self.device.is_metal() || batch_size > 1;
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            let eager = batch_size > 1;
            next_tokens = if eager {
                let hs = self.llm.forward(&embeds, &pos, gen_mask.as_ref())?;
                self.predict_tokens(&hs, &finished, step_top.as_deref_mut())?
            } else {
                let logits = self
                    .llm
                    .forward_decode_logits(&embeds, &pos, gen_mask.as_ref(), &self.lm_head)?
                    .unsqueeze(0)?;
                Self::select_tokens(&logits, &finished, step_top.as_deref_mut())?
            };

            for (i, p) in positions.iter_mut().enumerate() {
                if !finished[i] {
                    *p += 1;
                }
            }
        }

        Ok(generated)
    }

    fn predict_tokens(
        &self,
        hidden: &Tensor,
        finished: &[bool],
        trace: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if trace.is_none()
            && let Some(ids) = self.lm_head.try_metal_greedy_argmax(hidden, 1.)?
        {
            let mut ids = ids.to_vec1()?;
            for (id, &done) in ids.iter_mut().zip(finished) {
                if done {
                    *id = 0;
                }
            }
            return Ok(ids);
        }
        let logits = self
            .lm_head
            .forward(hidden)?
            .reshape((finished.len(), ()))?;
        Self::select_tokens(&logits, finished, trace)
    }

    fn select_tokens(
        logits: &Tensor,
        finished: &[bool],
        trace: Option<&mut Vec<[(u32, f32); 3]>>,
    ) -> Result<Vec<u32>, Error> {
        if let Some(trace) = trace {
            trace.push(top3(&logits.i(0)?)?);
        }
        greedy_batch_tokens(logits, finished)
    }

    pub fn decode_tokens(
        &self,
        tokens: &[u32],
        task: PaddleOcrVlTask,
    ) -> Result<(String, String), Error> {
        self.decode_generated_tokens(tokens, task)
    }

    /// Decode tokens **without** applying PaddleOCR-VL's task-specific
    /// post-process (OTSL-to-HTML for tables, `$$..$$` stripping for formulas).
    /// This is the raw pre-postprocess string the model actually emitted —
    /// use this when feeding PaddleOCR-VL output as a draft for another
    /// target VLM. DSV matches at token granularity, so any post-process on
    /// the source side will byte-mismatch the target's natural output.
    pub fn decode_tokens_raw(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|e| Error::InvalidInput {
                message: format!("decode failed: {e}"),
            })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn decode_generated_tokens(
        &self,
        tokens: &[u32],
        task: PaddleOcrVlTask,
    ) -> Result<(String, String), Error> {
        let decoded = self.decode_tokens_raw(tokens)?;
        let processed = task.postprocess(decoded.clone());
        Ok((decoded, processed))
    }
}

impl PreparedPrompt {
    fn new(
        prefix: &Tensor,
        visual: &Tensor,
        suffix: &Tensor,
        (time, height, width): (usize, usize, usize),
    ) -> Result<Self, Error> {
        let embeddings = Tensor::cat(&[prefix, visual, suffix], 0)?.unsqueeze(0)?;
        let seq = embeddings.dim(1)?;
        let prefix_len = prefix.dim(0)? as i64;
        let text_start = prefix_len + height.max(width) as i64;
        let next_position = text_start + suffix.dim(0)? as i64;
        // Image time coordinates are fixed at the start of the visual span.
        // Text uses the same scalar position on all axes.
        let mut ids = Vec::with_capacity(3 * seq);
        for axis in 0..3 {
            ids.extend(0..prefix_len);
            for _ in 0..time {
                for y in 0..height {
                    for x in 0..width {
                        let spatial = match axis {
                            0 => 0,
                            1 => y,
                            _ => x,
                        };
                        ids.push(prefix_len + spatial as i64);
                    }
                }
            }
            ids.extend(text_start..next_position);
        }
        let positions = Tensor::from_vec(ids, (3, 1, seq), prefix.device())?;
        Ok(Self {
            embeddings,
            positions,
            next_position,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn only_explicit_metal_half_protects_four_bit_qkv() {
        use crate::{Quantization, RuntimeConfig};
        let Ok(device) = Device::new_metal(0) else {
            return;
        };
        let metal = RuntimeConfig::new(device).with_quantization(Quantization::Q4);
        assert_eq!(qkv_quantization(&metal), Quantization::Q4);
        assert_eq!(
            qkv_quantization(&metal.with_dtype(DType::F16)),
            Quantization::Q8
        );
        let cpu = RuntimeConfig::new(Device::Cpu)
            .with_dtype(DType::F16)
            .with_quantization(Quantization::Q4);
        assert_eq!(qkv_quantization(&cpu), Quantization::Q4);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and PADDLEOCRVL_MODEL_DIR pointing to a PaddleOCR-VL checkpoint"]
    fn continuous_decode_matches_individual_crops() -> Result<(), Error> {
        let checkpoint =
            std::env::var_os("PADDLEOCRVL_MODEL_DIR").expect("set PADDLEOCRVL_MODEL_DIR");
        let device = crate::runtime::cuda::CudaTestDevice::new()?;
        let model = PaddleOcrVl::from_dir(checkpoint, device.clone())?;
        assert!(model.llm.supports_batch_graph());
        let source = image::load_from_memory(include_bytes!(
            "../../../tests/fixtures/table_figure_160.png"
        ))
        .unwrap()
        .to_rgb8();
        let images: Vec<_> = (0..9)
            .map(|i| {
                image::imageops::resize(
                    &source,
                    336 + 28 * i,
                    336,
                    image::imageops::FilterType::Triangle,
                )
            })
            .collect();
        let tasks: Vec<_> = (0..images.len())
            .map(|i| {
                if i % 2 == 0 {
                    PaddleOcrVlTask::Ocr
                } else {
                    PaddleOcrVlTask::Table
                }
            })
            .collect();
        let expected = images
            .iter()
            .zip(&tasks)
            .map(|(image, task)| {
                Ok(model
                    .generate_tokens(std::slice::from_ref(image), std::slice::from_ref(task), 12)?
                    .remove(0))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        assert_eq!(model.generate_tokens(&images, &tasks, 12)?, expected);
        // Same eight-slot graph, different first owner, and an unused last slot.
        assert_eq!(
            model.generate_tokens(&images[2..], &tasks[2..], 12)?,
            expected[2..]
        );
        Ok(())
    }

    #[test]
    fn image_positions_resume_after_longest_spatial_axis() -> Result<(), Error> {
        let text = Tensor::zeros((2, 4), DType::F32, &Device::Cpu)?;
        let visual = Tensor::zeros((6, 4), DType::F32, &Device::Cpu)?;
        let prompt = PreparedPrompt::new(&text, &visual, &text, (1, 2, 3))?;
        let axes = prompt.positions.squeeze(1)?.to_vec2::<i64>()?;
        assert_eq!(
            axes,
            [
                [0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
                [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
                [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
            ]
        );
        assert_eq!(prompt.next_position, 7);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_decode_and_verification_pick_first_tied_id() -> Result<(), Error> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let mut row = vec![0f32; 2049];
        row[7] = 1.;
        row[1024] = 1.;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let logits = Tensor::from_vec(row.clone(), (1, row.len()), &device)?.to_dtype(dtype)?;
            assert_eq!(greedy_batch_tokens(&logits, &[false])?, [7]);
            let rows = Tensor::cat(&[&logits, &logits], 0)?;
            assert_eq!(
                crate::runtime::sampling::select_greedy_rows(&rows, "PaddleOCR-VL")?,
                [7, 7]
            );
        }
        Ok(())
    }

    #[test]
    fn batched_greedy_matches_row_readbacks() -> Result<(), Error> {
        let width = 1033;
        let mut rows = vec![vec![-2f32; width]; 6];
        for i in [7, 32, 1024] {
            rows[0][i] = f32::INFINITY;
        }
        rows[1].fill(f32::NAN);
        rows[2][0] = f32::NAN;
        rows[2][1026] = 9.0;
        rows[3].fill(-0.0);
        rows[3][1] = 0.0;
        rows[4][4] = 7.0;
        rows[4][17] = f32::NAN;
        rows[4][1028] = 7.0;
        rows[5].fill(f32::NEG_INFINITY);
        rows[5][2] = 5.0;
        let logits = Tensor::from_vec(rows.concat(), (rows.len(), width), &Device::Cpu)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let logits = logits.to_dtype(dtype)?;
            for finished in [[false; 6], [true, false, true, false, false, true]] {
                // The former decode loop: reduce and read back each active row.
                let expected = finished
                    .iter()
                    .enumerate()
                    .map(|(i, &done)| {
                        if done {
                            Ok(0)
                        } else {
                            logits.i(i)?.argmax(D::Minus1)?.to_scalar::<u32>()
                        }
                    })
                    .collect::<candle_core::Result<Vec<_>>>()?;
                assert_eq!(
                    greedy_batch_tokens(&logits, &finished)?,
                    expected,
                    "{dtype:?}"
                );
            }
        }
        Ok(())
    }
}
