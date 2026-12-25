use super::config::{MonkeyOcrV2Config, MonkeyOcrV2ImageProcessorConfig};
use super::processing::{MonkeyOcrV2ImageInputs, prepare_image, preprocess_image};
use super::vision::MonkeyOcrV2VisionModel;
use crate::backbones::sdar::{SdarKvCache, SdarModel};
use crate::error::Error;
use crate::runtime::sampling::select_greedy_token as select_greedy;
use crate::utils::candle_to_ocr_inference;
use candle_core::{DType, Device, IndexOp, Tensor};
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

const MODEL_NAME: &str = "MonkeyOCRv2";

pub const DEFAULT_MAX_NEW_TOKENS: usize = 10_000;
pub const LAYOUT_MIN_PIXELS: u32 = 1_003_520;

/// Official MonkeyOCRv2-S/B-Parsing inference tasks and prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonkeyOcrV2Task {
    /// Detect document elements in reading order, returning normalized boxes and labels.
    Layout,
    /// Parse a full page in one pass, returning labels, boxes, and content.
    EndToEnd,
    /// Recognize ordinary text in an image or cropped document region.
    Text,
    /// Recognize a formula as LaTeX.
    Formula,
    /// Recognize a table in OTSL format.
    Table,
}

impl MonkeyOcrV2Task {
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Layout => {
                "Please output the categories and coordinates of the document elements in reading order."
            }
            Self::EndToEnd => {
                "List the document elements in reading order, including their categories, coordinates, and the content of each element."
            }
            Self::Text => "Please output the text content from the image.",
            Self::Formula => {
                "Please write out the expression of the formula in the image using LaTeX format."
            }
            Self::Table => {
                "Please extract the table from the image and represent it in OTSL format."
            }
        }
    }
}

/// Candle-native MonkeyOCRv2-S/B-Parsing model (Monkey ViT-S/B + Qwen3-0.6B).
pub struct MonkeyOcrV2 {
    #[cfg(feature = "cuda")]
    ar_graph: Option<std::sync::Mutex<crate::runtime::decoder_graph::slots::SyncSlotGraph>>,
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    speculate: bool,
    device: Device,
    dtype: DType,
    cfg: MonkeyOcrV2Config,
    image_cfg: MonkeyOcrV2ImageProcessorConfig,
    tokenizer: Tokenizer,
    vision: MonkeyOcrV2VisionModel,
    text: SdarModel,
    stop_token_ids: Vec<u32>,
    image_token_id: u32,
    pub(super) two_stage_parsing: bool,
    pub(super) dewarp: Option<super::MonkeyOcrV2Dewarp>,
    dewarp_dir: std::path::PathBuf,
    #[cfg(feature = "cuda")]
    _drain_guard: crate::runtime::decoder_graph::CudaGraphDrainGuard,
}

impl MonkeyOcrV2 {
    pub fn from_dir(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let (device, dtype, quant) = runtime.resolve_all();
        let model_dir = model_dir.as_ref();
        let cfg = MonkeyOcrV2Config::from_path(model_dir.join("config.json"))?;
        let image_cfg =
            MonkeyOcrV2ImageProcessorConfig::from_path(model_dir.join("preprocessor_config.json"))?;
        image_cfg.validate_vision(&cfg.vision_config)?;
        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("MonkeyOCRv2 failed to load tokenizer.json: {e}"),
            })?;
        require_token(&tokenizer, "<|image_pad|>", Some(cfg.image_token_id))?;
        require_token(&tokenizer, "<|vision_start|>", None)?;
        require_token(&tokenizer, "<|vision_end|>", None)?;
        require_token(&tokenizer, "<|im_start|>", None)?;
        let im_end = require_token(&tokenizer, "<|im_end|>", None)?;
        let end_of_text = require_token(&tokenizer, "<|endoftext|>", None)?;

        let weight_files = crate::utils::collect_safetensors(model_dir, MODEL_NAME)?;
        let vb = crate::runtime::checkpoint::load_safetensors(&weight_files, dtype, &device)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "load safetensors", e))?;
        let vision = MonkeyOcrV2VisionModel::load(&cfg.vision_config, vb.pp("vision_tower"))?;
        let text = SdarModel::load(&cfg.text_config, vb, dtype, quant)?;
        let mut stop_token_ids = vec![im_end, end_of_text];
        if let Some(eos) = cfg.text_config.eos_token_id {
            stop_token_ids.push(eos);
        }
        if let Some(pad) = cfg.text_config.pad_token_id {
            stop_token_ids.push(pad);
        }
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();
        let image_token_id = cfg.image_token_id;
        let dewarp = if model_dir.join("preprocessor1.pth").is_file()
            && model_dir.join("preprocessor2.pth").is_file()
        {
            Some(super::MonkeyOcrV2Dewarp::from_dir(
                model_dir,
                device.clone(),
            )?)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let ar_graph = device.is_cuda().then(Default::default);
        Ok(Self {
            #[cfg(feature = "cuda")]
            ar_graph,
            #[cfg(feature = "cuda")]
            _drain_guard: crate::runtime::decoder_graph::CudaGraphDrainGuard::new(&device),
            dewarp,
            dewarp_dir: model_dir.to_path_buf(),
            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            speculate: crate::runtime::ngram_spec::supported(&device, dtype, quant),
            device,
            dtype,
            cfg,
            image_cfg,
            tokenizer,
            vision,
            text,
            stop_token_ids,
            image_token_id,
            two_stage_parsing: true,
        })
    }

    /// Enable or disable persistent CUDA graphs for causal text decoding.
    pub fn with_cuda_graphs(self, enabled: bool) -> Self {
        #[cfg(feature = "cuda")]
        {
            let mut model = self;
            if enabled && model.device.is_cuda() {
                model.ar_graph.get_or_insert_with(Default::default);
            } else {
                model.ar_graph = None;
            }
            model
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = enabled;
            self
        }
    }

    /// Enable or disable full-page dewarp. Disabling releases the networks.
    /// Enabling loads both preprocessor files from this model's directory.
    pub fn with_dewarp(mut self, enabled: bool) -> Result<Self, Error> {
        if enabled && self.dewarp.is_none() {
            self.dewarp = Some(super::MonkeyOcrV2Dewarp::from_dir(
                &self.dewarp_dir,
                self.device.clone(),
            )?);
        } else if !enabled {
            self.dewarp = None;
        }
        Ok(self)
    }

    /// Select the native layout-then-recognition page pipeline (default: enabled).
    /// Disable it for one-pass `PageParser` parsing with the `EndToEnd` task.
    /// Explicit `generate` requests always use their requested single task.
    pub fn with_two_stage_parsing(mut self, enabled: bool) -> Self {
        self.two_stage_parsing = enabled;
        self
    }

    /// Run official task prompts for one or more images.
    pub fn generate(
        &self,
        images: &[RgbImage],
        tasks: &[MonkeyOcrV2Task],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_tokens(images, tasks, max_new_tokens)?
            .into_iter()
            .map(|result| result.and_then(|tokens| self.decode_tokens(&tokens)))
            .collect())
    }

    /// Run the model with caller-provided instructions.
    pub fn generate_with_prompts(
        &self,
        images: &[RgbImage],
        prompts: &[impl AsRef<str>],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        if images.len() != prompts.len() {
            return Err(length_mismatch(images.len(), prompts.len()));
        }
        Ok(images
            .iter()
            .zip(prompts)
            .map(|(image, prompt)| {
                self.generate_one(image, prompt.as_ref(), max_new_tokens, None)
                    .and_then(|tokens| self.decode_tokens(&tokens))
            })
            .collect())
    }

    /// Generate raw token ids with official task prompts.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        tasks: &[MonkeyOcrV2Task],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<Vec<u32>> {
        if images.len() != tasks.len() {
            return Err(length_mismatch(images.len(), tasks.len()));
        }
        Ok(images
            .iter()
            .zip(tasks)
            .map(|(image, &task)| {
                let min_pixels = (task == MonkeyOcrV2Task::Layout).then_some(LAYOUT_MIN_PIXELS);
                self.generate_one(image, task.prompt(), max_new_tokens, min_pixels)
            })
            .collect())
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    fn resume_speculation(
        &self,
        generated: Vec<u32>,
        budget: usize,
        prompt_len: usize,
        cache: SdarKvCache,
        #[cfg(feature = "cuda")] graph: Option<&crate::runtime::decoder_graph::slots::SlotGraph>,
    ) -> Result<Vec<u32>, Error> {
        use crate::runtime::ngram_spec;
        let cache = std::cell::RefCell::new(cache);
        let (ids, _) = ngram_spec::resume(
            generated,
            budget,
            prompt_len,
            |block, offset| {
                let start = prompt_len + offset;
                #[cfg(feature = "cuda")]
                if let Some(graph) = graph {
                    if start + block.len() > graph.cache_len {
                        return Err(Error::config(
                            "MonkeyOCRv2 verification exceeds the reserved slot",
                        ));
                    }
                    if block.len() == 1 {
                        let p = start as u32;
                        let logits = graph.decode(&[block[0], p, 0, p + 1])?;
                        cache.borrow_mut().advance_slot(start + 1)?;
                        return crate::runtime::sampling::select_greedy_rows(
                            &logits,
                            "MonkeyOCRv2",
                        );
                    }
                }
                let tokens = Tensor::new(block, &self.device)?.unsqueeze(0)?;
                let positions = (start as i64..(start + block.len()) as i64).collect::<Vec<_>>();
                let hidden = self.text.forward_causal(
                    &self.text.embed(&tokens)?,
                    &positions,
                    &mut cache.borrow_mut(),
                    true,
                )?;
                self.text.greedy_rows(&hidden)
            },
            |len| cache.borrow_mut().trim_to(len),
            |ids, token| ngram_spec::emit_until_stop(ids, token, &self.stop_token_ids),
        )?;
        Ok(ids)
    }

    fn generate_one(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_new_tokens: usize,
        min_pixels_override: Option<u32>,
    ) -> Result<Vec<u32>, Error> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let image = prepare_image(image, min_pixels_override)?;
        let image_inputs = preprocess_image(&image, &self.image_cfg, &self.device, self.dtype)?;
        let prompt = build_prompt(instruction, image_inputs.num_image_tokens);
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Error::InvalidInput {
                message: format!("MonkeyOCRv2 tokenizer encode failed: {e}"),
            })?;
        let input_ids = encoding.get_ids();
        if input_ids.is_empty() {
            return Err(Error::InvalidInput {
                message: "MonkeyOCRv2 prompt tokenization produced no tokens".to_string(),
            });
        }
        validate_generation_length(
            input_ids.len(),
            max_new_tokens,
            self.cfg.text_config.max_position_embeddings,
        )?;
        let inputs_embeds = self.prepare_inputs(input_ids, &image_inputs)?;
        let positions: Vec<i64> = (0..input_ids.len() as i64).collect();
        #[cfg(feature = "cuda")]
        if let Some(graph) = &self.ar_graph {
            let mut guard = graph
                .lock()
                .map_err(|_| Error::config("MonkeyOCRv2 graph mutex poisoned"))?;
            if self
                .text
                .prepare_ar_cuda_graph(&mut guard.0, positions.len(), max_new_tokens)?
            {
                let graph = guard.0.as_ref().expect("graph prepared");
                let pos = Tensor::from_slice(&positions, (1, 1, positions.len()), &self.device)?;
                let mut logits = graph.prefill(&self.text, 0, &inputs_embeds, &pos)?;
                let mut generated = Vec::new();
                for step in 0..max_new_tokens {
                    let token = select_greedy_token(&logits)?;
                    if self.stop_token_ids.contains(&token) {
                        break;
                    }
                    generated.push(token);
                    if generated.len() == max_new_tokens {
                        break;
                    }
                    if self.speculate && crate::runtime::ngram_spec::ready(&generated) {
                        // prepare_ar_cuda_graph reserves prompt + the entire decode budget.
                        let cache = SdarKvCache::from_slot(graph, positions.len() + step)?;
                        return self.resume_speculation(
                            generated,
                            max_new_tokens,
                            positions.len(),
                            cache,
                            Some(graph),
                        );
                    }
                    let position = (positions.len() + step) as u32;
                    logits = graph.decode(&[token, position, 0, position + 1])?.get(0)?;
                }
                return Ok(generated);
            }
        }
        let mut cache = SdarKvCache::new(self.text.num_layers());
        let hidden = self
            .text
            .forward_causal(&inputs_embeds, &positions, &mut cache, true)?;
        let prompt_len = input_ids.len();
        let select = |hidden: &Tensor| -> Result<u32, Error> {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if let Some(ids) = self.text.greedy_ids(hidden)? {
                return Ok(ids.reshape(())?.to_scalar()?);
            }
            select_greedy_token(&self.text.lm_logits(hidden)?.i((0, 0, ..))?)
        };
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut token = select(&hidden.narrow(1, prompt_len - 1, 1)?)?;
        let mut generated = Vec::new();
        generated
            .try_reserve_exact(max_new_tokens)
            .map_err(|e| Error::InvalidInput {
                message: format!(
                    "MonkeyOCRv2 cannot reserve output for {max_new_tokens} tokens: {e}"
                ),
            })?;
        for step in 0..max_new_tokens {
            if self.stop_token_ids.contains(&token) {
                break;
            }
            generated.push(token);
            if step + 1 == max_new_tokens {
                break;
            }
            #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
            if self.speculate && crate::runtime::ngram_spec::ready(&generated) {
                return self.resume_speculation(
                    generated,
                    max_new_tokens,
                    prompt_len,
                    cache,
                    #[cfg(feature = "cuda")]
                    None,
                );
            }
            let token_ids = Tensor::new(&[[token]], &self.device)
                .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "create decode token", e))?;
            let token_embed = self.text.embed(&token_ids)?;
            let hidden = self.text.forward_causal(
                &token_embed,
                &[prompt_len as i64 + step as i64],
                &mut cache,
                true,
            )?;
            token = select(&hidden)?;
        }
        Ok(generated)
    }

    fn prepare_inputs(
        &self,
        input_ids: &[u32],
        image_inputs: &MonkeyOcrV2ImageInputs,
    ) -> Result<Tensor, Error> {
        let seq_len = input_ids.len();
        let token_ids = Tensor::new(input_ids, &self.device)
            .and_then(|tensor| tensor.unsqueeze(0))
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "create prompt token ids", e))?;
        let token_embeds = self.text.embed(&token_ids)?;
        let image_embeds = self
            .vision
            .forward(&image_inputs.pixel_values, image_inputs.grid_thw)?
            .to_dtype(self.dtype)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "cast image embeddings", e))?;
        let positions: Vec<usize> = input_ids
            .iter()
            .enumerate()
            .filter_map(|(index, &token)| (token == self.image_token_id).then_some(index))
            .collect();
        let image_len = image_embeds
            .dim(0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "read image embedding count", e))?;
        if positions.len() != image_len || positions.is_empty() {
            return Err(Error::InvalidInput {
                message: format!(
                    "MonkeyOCRv2 image placeholder count {} != image embedding count {image_len}",
                    positions.len()
                ),
            });
        }
        let start = positions[0];
        if positions
            .iter()
            .enumerate()
            .any(|(offset, &position)| position != start + offset)
        {
            return Err(Error::InvalidInput {
                message: "MonkeyOCRv2 image placeholders must be contiguous".to_string(),
            });
        }
        let end = start + image_len;
        let prefix = token_embeds
            .narrow(1, 0, start)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "select embedding prefix", e))?;
        let image_embeds = image_embeds
            .unsqueeze(0)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "batch image embeddings", e))?;
        let suffix = token_embeds
            .narrow(1, end, seq_len - end)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "select embedding suffix", e))?;
        Tensor::cat(&[&prefix, &image_embeds, &suffix], 1)
            .map_err(|e| candle_to_ocr_inference(MODEL_NAME, "merge multimodal embeddings", e))
    }

    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer
            .decode(tokens, true)
            .map(|text| text.trim().to_string())
            .map_err(|e| Error::InvalidInput {
                message: format!("MonkeyOCRv2 tokenizer decode failed: {e}"),
            })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn config(&self) -> &MonkeyOcrV2Config {
        &self.cfg
    }

    pub fn image_processor_config(&self) -> &MonkeyOcrV2ImageProcessorConfig {
        &self.image_cfg
    }
}

fn build_prompt(instruction: &str, num_image_tokens: usize) -> String {
    let mut prompt = String::with_capacity(instruction.len() + num_image_tokens * 13 + 128);
    prompt.push_str("<|im_start|>user\n<|vision_start|>");
    for _ in 0..num_image_tokens {
        prompt.push_str("<|image_pad|>");
    }
    prompt.push_str("<|vision_end|>");
    prompt.push_str(instruction);
    prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");
    prompt
}

fn require_token(tokenizer: &Tokenizer, token: &str, expected: Option<u32>) -> Result<u32, Error> {
    let id = tokenizer.token_to_id(token).ok_or_else(|| Error::Config {
        message: format!("MonkeyOCRv2 tokenizer is missing {token:?}"),
    })?;
    if let Some(expected) = expected
        && id != expected
    {
        return Err(Error::Config {
            message: format!(
                "MonkeyOCRv2 token {token:?} id mismatch: tokenizer {id} != config {expected}"
            ),
        });
    }
    Ok(id)
}

fn length_mismatch(images: usize, tasks: usize) -> Error {
    Error::InvalidInput {
        message: format!("MonkeyOCRv2 image count {images} != task/prompt count {tasks}"),
    }
}

fn validate_generation_length(
    prompt_len: usize,
    max_new_tokens: usize,
    context_limit: usize,
) -> Result<(), Error> {
    let requested = prompt_len
        .checked_add(max_new_tokens)
        .ok_or_else(|| Error::InvalidInput {
            message: "MonkeyOCRv2 requested sequence length overflows usize".to_string(),
        })?;
    if requested > context_limit {
        return Err(Error::InvalidInput {
            message: format!(
                "MonkeyOCRv2 prompt ({prompt_len}) plus max_new_tokens ({max_new_tokens}) exceeds context limit {context_limit}"
            ),
        });
    }
    Ok(())
}

fn select_greedy_token(logits: &Tensor) -> Result<u32, Error> {
    select_greedy(logits, MODEL_NAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_matches_official_template() {
        assert_eq!(
            build_prompt("Question", 2),
            "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>Question<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn tasks_match_reference_prompts() {
        assert_eq!(
            MonkeyOcrV2Task::Table.prompt(),
            "Please extract the table from the image and represent it in OTSL format."
        );
        assert!(MonkeyOcrV2Task::EndToEnd.prompt().contains("reading order"));
    }

    #[test]
    fn greedy_argmax_prefers_first_tie() {
        let logits = Tensor::from_vec(vec![1f32, 3., 3., 2.], 4, &Device::Cpu).unwrap();
        assert_eq!(select_greedy_token(&logits).unwrap(), 1);
    }
}
