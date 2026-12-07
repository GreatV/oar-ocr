//! VenusOCR generation: greedy decoding like `generate(do_sample=False)` in the checkpoint's Transformers script,
//! optionally accelerated by the PTPv2 draft.

use super::config::{Ptp2Config, VenusOcrConfig, VenusOcrImageConfig};
use super::processing::{preprocess, resized_size};
use super::ptp2::Ptp2Draft;
use super::{MODEL_NAME, VenusOcrTask, greedy_rows};
use crate::backbones::qwen2_vl::Qwen2VlTextModel;
use crate::backbones::siglip_navit::{SiglipNavitProjector, SiglipNavitVision};
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::CudaGraphDrainGuard;
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::LinearLayer;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias};
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

fn err(context: &'static str) -> impl Fn(candle_core::Error) -> Error {
    move |e| candle_to_ocr_inference(MODEL_NAME, context, e)
}

/// VenusOCR 2.0 region recognizer.
pub struct VenusOcr {
    device: Device,
    dtype: DType,
    cfg: VenusOcrConfig,
    image_cfg: VenusOcrImageConfig,
    tokenizer: Tokenizer,
    text: Qwen2VlTextModel,
    vision: SiglipNavitVision,
    projector: SiglipNavitProjector,
    lm_head: LinearLayer,
    eos_token_ids: Vec<u32>,
    ptp2: Option<Ptp2Draft>,
    // Must stay the last field: the captured decoder graphs read the LM head owned here, so this guard drops last
    // and drains CUDA errors the head's free may stash (see CudaGraphDrainGuard).
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}

/// One prompt ready for prefill.
struct Prompt {
    ids: Vec<u32>,
    /// Multimodal RoPE positions per axis (temporal, height, width).
    positions: [Vec<i64>; 3],
    /// Offset from a decoded token's sequence index to its RoPE position.
    rope_delta: i64,
}

impl VenusOcr {
    /// Set whether to use CUDA graphs for single-image decoding. Enabled by default.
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
        let (device, dtype, quant) = runtime.resolve_all();
        let model_dir = model_dir.as_ref();
        let cfg = VenusOcrConfig::from_path(model_dir.join("config.json"))?;
        let image_cfg = VenusOcrImageConfig::from_path(model_dir.join("preprocessor_config.json"))?;
        if image_cfg.patch_size != cfg.vision_config.patch_size
            || image_cfg.merge_size != cfg.vision_config.spatial_merge_size
        {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME}: preprocessor patch/merge {}/{} does not match the vision tower {}/{}",
                    image_cfg.patch_size,
                    image_cfg.merge_size,
                    cfg.vision_config.patch_size,
                    cfg.vision_config.spatial_merge_size
                ),
            });
        }
        let tokenizer =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Config {
                message: format!("{MODEL_NAME}: failed to load tokenizer.json: {e}"),
            })?;
        for (token, id) in [
            ("<|image_pad|>", cfg.image_token_id),
            ("<|vision_start|>", cfg.vision_start_token_id),
            ("<|vision_end|>", cfg.vision_end_token_id),
        ] {
            if tokenizer.token_to_id(token) != Some(id) {
                return Err(Error::Config {
                    message: format!("{MODEL_NAME}: tokenizer {token} is not token {id}"),
                });
            }
        }
        let files = crate::runtime::checkpoint::collect_safetensors(model_dir, MODEL_NAME)?;
        // SAFETY: the memory-mapped weight files must not change while the model is alive.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, &device) }
            .map_err(err("load safetensors"))?;
        let model = vb.pp("model");
        let text = Qwen2VlTextModel::load(&cfg.text(), model.pp("language_model"), quant)?;
        let vision_cfg = cfg.vision();
        let vision = SiglipNavitVision::load(&vision_cfg, model.pp("visual"))?;
        let projector = SiglipNavitProjector::load(
            cfg.text_config.hidden_size,
            &vision_cfg,
            model.pp("projector"),
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(text.token_embedding_weight(), None)
        } else {
            linear_no_bias(
                cfg.text_config.hidden_size,
                cfg.text_config.vocab_size,
                vb.pp("lm_head"),
            )
            .map_err(err("load lm_head"))?
        };
        let lm_head = LinearLayer::for_lm_head(lm_head, quant)?;
        let eos_token_ids = generation_eos(model_dir, cfg.eos_token_id)?;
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
            projector,
            lm_head,
            eos_token_ids,
            ptp2: None,
            #[cfg(feature = "cuda")]
            _drain_guard,
        })
    }

    /// Load VenusOCR together with an explicitly located PTPv2 draft.
    pub fn from_dirs(
        model_dir: impl AsRef<Path>,
        ptp2_dir: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Error> {
        Self::from_dirs_with_runtime(model_dir, ptp2_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dirs_with_runtime(
        model_dir: impl AsRef<Path>,
        ptp2_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let mut model = Self::from_dir_with_runtime(model_dir, runtime)?;
        let ptp2_dir = ptp2_dir.as_ref();
        let cfg = Ptp2Config::from_path(ptp2_dir.join("config.json"))?;
        cfg.validate(&model.cfg.text_config)?;
        model.ptp2 = Some(Ptp2Draft::load(ptp2_dir, cfg, model.dtype, &model.device)?);
        Ok(model)
    }

    /// Load the checkpoint's `<model_dir>/ptp2` draft alongside the target.
    pub fn from_dir_with_ptp2(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_ptp2_runtime(model_dir, crate::RuntimeConfig::new(device))
    }

    pub fn from_dir_with_ptp2_runtime(
        model_dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        Self::from_dirs_with_runtime(model_dir, model_dir.join("ptp2"), runtime)
    }

    pub fn ptp2_enabled(&self) -> bool {
        self.ptp2.is_some()
    }

    /// Number of tokens the PTPv2 draft proposes per step (5 for the official checkpoint).
    pub fn ptp2_num_speculative_tokens(&self) -> Option<usize> {
        self.ptp2.as_ref().map(Ptp2Draft::block_size)
    }

    /// Recognize each image with its task. Generation is greedy and stops at `<|im_end|>` or after
    /// `max_new_tokens` tokens.
    pub fn generate(
        &self,
        images: &[RgbImage],
        tasks: &[VenusOcrTask],
        max_new_tokens: usize,
    ) -> crate::error::BatchResult<String> {
        Ok(self
            .generate_tokens(images, tasks, max_new_tokens)?
            .iter()
            .map(|tokens| self.decode_tokens(tokens))
            .collect())
    }

    /// Generated token ids of each image, without the stop token.
    pub fn generate_tokens(
        &self,
        images: &[RgbImage],
        tasks: &[VenusOcrTask],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let pixels = (self.image_cfg.min_pixels, self.image_cfg.max_pixels);
        self.generate_with_pixels(images, tasks, max_new_tokens, pixels)
    }

    /// Decode generated tokens, skipping special tokens.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Error> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|e| Error::InvalidInput {
                message: format!("{MODEL_NAME}: decode failed: {e}"),
            })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Prefill length of an image's prompt under the given pixel bounds, which batches images without padding.
    pub(super) fn prompt_len(
        &self,
        image: &RgbImage,
        task: VenusOcrTask,
        pixels: (u32, u32),
    ) -> Option<usize> {
        let (height, width) = resized_size(image, &self.image_cfg, pixels).ok()?;
        let side = (self.image_cfg.patch_size * self.image_cfg.merge_size) as u32;
        let tokens = (height / side) as usize * (width / side) as usize;
        let text = self.tokenizer.encode(prompt_text(task), false).ok()?;
        Some(text.len() + tokens - 1)
    }

    /// Generate with the given `(min_pixels, max_pixels)` image bounds. Prompts of equal length decode together;
    /// with the PTPv2 draft every image decodes on its own.
    pub(super) fn generate_with_pixels(
        &self,
        images: &[RgbImage],
        tasks: &[VenusOcrTask],
        max_new_tokens: usize,
        pixels: (u32, u32),
    ) -> Result<Vec<Vec<u32>>, Error> {
        if images.len() != tasks.len() {
            return Err(Error::InvalidInput {
                message: format!(
                    "{MODEL_NAME}: {} images but {} tasks",
                    images.len(),
                    tasks.len()
                ),
            });
        }
        let mut prompts = Vec::with_capacity(images.len());
        let mut embeds = Vec::with_capacity(images.len());
        for (image, &task) in images.iter().zip(tasks) {
            let (prompt, embed) = self.prefill_inputs(image, task, pixels)?;
            prompts.push(prompt);
            embeds.push(embed);
        }
        let mut outputs = vec![Vec::new(); images.len()];
        if max_new_tokens == 0 {
            return Ok(outputs);
        }
        if let Some(draft) = &self.ptp2 {
            for (index, (prompt, embed)) in prompts.iter().zip(&embeds).enumerate() {
                outputs[index] = self.generate_ptp2(draft, prompt, embed, max_new_tokens)?;
            }
            return Ok(outputs);
        }
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (index, prompt) in prompts.iter().enumerate() {
            match groups
                .iter_mut()
                .find(|group| prompts[group[0]].ids.len() == prompt.ids.len())
            {
                Some(group) => group.push(index),
                None => groups.push(vec![index]),
            }
        }
        for group in groups {
            let batch: Vec<_> = group.iter().map(|&i| (&prompts[i], &embeds[i])).collect();
            for (index, tokens) in group
                .iter()
                .zip(self.generate_batch(&batch, max_new_tokens)?)
            {
                outputs[*index] = tokens;
            }
        }
        Ok(outputs)
    }

    /// Tokenize the prompt, encode the image and splice its embeddings over the image placeholders.
    fn prefill_inputs(
        &self,
        image: &RgbImage,
        task: VenusOcrTask,
        pixels: (u32, u32),
    ) -> Result<(Prompt, Tensor), Error> {
        let inputs = preprocess(image, &self.image_cfg, pixels, &self.device, self.dtype)?;
        let (_, grid_h, grid_w) = inputs.grid_thw;
        let merge = self.image_cfg.merge_size;
        let (llm_h, llm_w) = (grid_h / merge, grid_w / merge);
        let encoding = self
            .tokenizer
            .encode(prompt_text(task), false)
            .map_err(|e| Error::InvalidInput {
                message: format!("{MODEL_NAME}: tokenizer encode failed: {e}"),
            })?;
        let image_token = self.cfg.image_token_id;
        let template = encoding.get_ids();
        let Some(start) = template.iter().position(|&id| id == image_token) else {
            return Err(Error::InvalidInput {
                message: format!("{MODEL_NAME}: the prompt has no image placeholder"),
            });
        };
        let mut ids = template[..start].to_vec();
        ids.extend(std::iter::repeat_n(image_token, llm_h * llm_w));
        ids.extend_from_slice(&template[start + 1..]);
        let (positions, rope_delta) = rope_index(ids.len(), start, (llm_h, llm_w));

        let features = self
            .vision
            .forward(&inputs.pixel_values, &[inputs.grid_thw])?;
        let image_embeds = self.projector.forward(&features, &[inputs.grid_thw])?;
        let ids_tensor = Tensor::new(ids.as_slice(), &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(err("input ids"))?;
        let text = self.text.embed(&ids_tensor)?;
        let len = ids.len();
        let count = llm_h * llm_w;
        let mut parts = vec![text.narrow(1, 0, start).map_err(err("prefix embeds"))?];
        parts.push(image_embeds.unsqueeze(0).map_err(err("image embeds"))?);
        if start + count < len {
            parts.push(
                text.narrow(1, start + count, len - start - count)
                    .map_err(err("suffix embeds"))?,
            );
        }
        let embeds = Tensor::cat(&parts, 1).map_err(err("prompt embeds"))?;
        Ok((
            Prompt {
                ids,
                positions,
                rope_delta,
            },
            embeds,
        ))
    }

    /// RoPE positions `(3, rows, len)` for tokens at sequence indices `start..start + len` of each row's text
    /// continuation.
    fn decode_positions(&self, deltas: &[i64], start: usize, len: usize) -> Result<Tensor, Error> {
        let rows = deltas.len();
        let mut data = Vec::with_capacity(3 * rows * len);
        for _ in 0..3 {
            for delta in deltas {
                data.extend((start..start + len).map(|index| index as i64 + delta));
            }
        }
        Tensor::from_vec(data, (3, rows, len), &self.device).map_err(err("decode positions"))
    }

    fn logits(&self, hidden: &Tensor) -> Result<Tensor, Error> {
        self.lm_head.forward(hidden).map_err(err("lm_head"))
    }

    /// Autoregressive greedy decoding of equal-length prompts.
    fn generate_batch(
        &self,
        batch: &[(&Prompt, &Tensor)],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let rows = batch.len();
        let len = batch[0].0.ids.len();
        let embeds: Vec<&Tensor> = batch.iter().map(|(_, embed)| *embed).collect();
        let embeds = Tensor::cat(&embeds, 0).map_err(err("batch embeds"))?;
        let mut positions = Vec::with_capacity(3 * rows * len);
        for axis in 0..3 {
            for (prompt, _) in batch {
                positions.extend_from_slice(&prompt.positions[axis]);
            }
        }
        let positions =
            Tensor::from_vec(positions, (3, rows, len), &self.device).map_err(err("positions"))?;
        let deltas: Vec<i64> = batch.iter().map(|(prompt, _)| prompt.rope_delta).collect();

        self.text.clear_kv_cache();
        if rows == 1 {
            self.text
                .prepare_ar_cuda_graph(len, max_new_tokens, &self.lm_head)?;
        } else {
            self.text.invalidate_ar_cuda_graph();
        }
        let hidden = self.text.forward(&embeds, &positions, None)?;
        let last = hidden
            .narrow(1, len - 1, 1)
            .and_then(|h| h.squeeze(1))
            .map_err(err("last hidden"))?;
        let mut next = greedy_rows(&self.logits(&last)?)?;
        let mut generated = vec![Vec::new(); rows];
        let mut finished = vec![false; rows];
        for step in 0..max_new_tokens {
            for (row, &token) in next.iter().enumerate() {
                if finished[row] {
                    continue;
                }
                if self.eos_token_ids.contains(&token) {
                    finished[row] = true;
                } else {
                    generated[row].push(token);
                }
            }
            if step + 1 == max_new_tokens || finished.iter().all(|&done| done) {
                break;
            }
            let tokens = Tensor::new(next.as_slice(), &self.device)
                .and_then(|t| t.reshape((rows, 1)))
                .map_err(err("next tokens"))?;
            let embeds = self.text.embed(&tokens)?;
            let positions = self.decode_positions(&deltas, len + step, 1)?;
            let logits = if rows == 1 {
                self.text
                    .forward_decode_logits(&embeds, &positions, None, &self.lm_head)?
                    .unsqueeze(0)
                    .map_err(err("decode logits"))?
            } else {
                let hidden = self.text.forward(&embeds, &positions, None)?;
                self.logits(&hidden.squeeze(1).map_err(err("decode hidden"))?)?
            };
            next = greedy_rows(&logits)?;
        }
        Ok(generated)
    }

    /// Greedy decoding of one prompt with PTPv2 drafts verified by the target; the output equals
    /// [`generate_batch`](Self::generate_batch) token for token.
    fn generate_ptp2(
        &self,
        draft: &Ptp2Draft,
        prompt: &Prompt,
        embeds: &Tensor,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        let len = prompt.ids.len();
        let positions = {
            let data = prompt.positions.concat();
            Tensor::from_vec(data, (3, 1, len), &self.device).map_err(err("positions"))?
        };
        let aux_layers = draft.aux_layers();
        self.text.clear_kv_cache();
        self.text.invalidate_ar_cuda_graph();
        draft.reset();
        let (hidden, aux) = self
            .text
            .forward_capturing(embeds, &positions, None, aux_layers)?;
        draft.append_context(&aux)?;
        let last = hidden
            .narrow(1, len - 1, 1)
            .and_then(|h| h.squeeze(1))
            .map_err(err("last hidden"))?;
        let mut bonus = greedy_rows(&self.logits(&last)?)?[0];
        let mut generated = Vec::new();
        let mut verified = len;
        let (mut drafted, mut accepted) = (0usize, 0usize);
        while !self.eos_token_ids.contains(&bonus) && generated.len() < max_new_tokens {
            generated.push(bonus);
            let room = max_new_tokens - generated.len();
            if room == 0 {
                break;
            }
            let mut proposals = draft.propose(bonus)?;
            proposals.truncate(room);
            let mut block = vec![bonus];
            block.extend_from_slice(&proposals);
            let ids = Tensor::new(block.as_slice(), &self.device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(err("verify ids"))?;
            let embeds = self.text.embed(&ids)?;
            let positions = self.decode_positions(&[prompt.rope_delta], verified, block.len())?;
            let (hidden, aux) = self
                .text
                .forward_capturing(&embeds, &positions, None, aux_layers)?;
            let targets = greedy_rows(&self.logits(&hidden.squeeze(0).map_err(err("verify"))?)?)?;
            let matched = proposals
                .iter()
                .zip(&targets)
                .take_while(|(draft, target)| draft == target)
                .count();
            drafted += proposals.len();
            accepted += matched;
            // Keep the bonus and the accepted drafts; the target's next token becomes the new bonus.
            verified += 1 + matched;
            self.text.trim_kv_cache(verified)?;
            let kept: Vec<Tensor> = aux
                .iter()
                .map(|states| states.narrow(1, 0, 1 + matched))
                .collect::<Result<_, _>>()
                .map_err(err("accepted aux"))?;
            draft.append_context(&kept)?;
            if let Some(stop) = proposals[..matched]
                .iter()
                .position(|token| self.eos_token_ids.contains(token))
            {
                generated.extend_from_slice(&proposals[..stop]);
                break;
            }
            generated.extend_from_slice(&proposals[..matched]);
            bonus = targets[matched];
        }
        tracing::debug!(
            "{MODEL_NAME} PTPv2: accepted {accepted} of {drafted} drafted tokens for {} generated",
            generated.len()
        );
        Ok(generated)
    }
}

/// The chat-template prompt for one image and task, with a single image placeholder.
fn prompt_text(task: VenusOcrTask) -> String {
    format!(
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n",
        task.prompt()
    )
}

/// Multimodal RoPE positions of a prompt whose `llm_h x llm_w` image tokens start at `start`: text runs advance
/// on all axes, image tokens take `(start, start + row, start + column)`, and the text after the image resumes at
/// `start + max(llm_h, llm_w)`. Also returns the decode offset `max position + 1 - len`.
fn rope_index(len: usize, start: usize, (llm_h, llm_w): (usize, usize)) -> ([Vec<i64>; 3], i64) {
    let mut axes: [Vec<i64>; 3] = std::array::from_fn(|_| Vec::with_capacity(len));
    let push = |axes: &mut [Vec<i64>; 3], t: usize, h: usize, w: usize| {
        axes[0].push(t as i64);
        axes[1].push(h as i64);
        axes[2].push(w as i64);
    };
    for index in 0..start {
        push(&mut axes, index, index, index);
    }
    for row in 0..llm_h {
        for column in 0..llm_w {
            push(&mut axes, start, start + row, start + column);
        }
    }
    let resume = start + llm_h.max(llm_w);
    for offset in 0..len.saturating_sub(start + llm_h * llm_w) {
        let position = resume + offset;
        push(&mut axes, position, position, position);
    }
    let max = axes.iter().flatten().copied().max().unwrap_or(-1);
    (axes, max + 1 - len as i64)
}

/// Stop tokens: the config's `eos_token_id` plus `generation_config.json`'s.
fn generation_eos(model_dir: &Path, eos: u32) -> Result<Vec<u32>, Error> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Ids {
        One(u32),
        Many(Vec<u32>),
    }
    #[derive(serde::Deserialize)]
    struct Generation {
        #[serde(default)]
        eos_token_id: Option<Ids>,
    }
    let mut ids = vec![eos];
    let generation: Option<Generation> = crate::runtime::checkpoint::load_optional_json_config(
        model_dir.join("generation_config.json"),
        MODEL_NAME,
        "generation_config.json",
    )?;
    match generation.and_then(|g| g.eos_token_id) {
        Some(Ids::One(id)) => ids.push(id),
        Some(Ids::Many(more)) => ids.extend(more),
        None => {}
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_index_follows_the_reference_layout() {
        // Two text tokens, a 2x3 merged image, then three text tokens resuming at 2 + max(2, 3).
        let (axes, delta) = rope_index(11, 2, (2, 3));
        assert_eq!(axes[0], [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7]);
        assert_eq!(axes[1], [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7]);
        assert_eq!(axes[2], [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7]);
        assert_eq!(delta, 8 - 11);
    }
}
