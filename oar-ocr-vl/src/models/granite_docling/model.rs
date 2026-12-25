use super::{
    GenerationTrace, GraniteDoclingLoadOptions, GraniteDoclingTask,
    config::Config,
    mtp::{Chain, Head},
    processing::{self, Processor},
    text::{Rope, Text, greedy_ids},
    vision::Vision,
};
#[cfg(feature = "cuda")]
use crate::runtime::decoder_graph::CudaGraphDrainGuard;
use crate::{
    Error, RuntimeConfig,
    runtime::{
        cache::TrimmableKvCache,
        checkpoint::{collect_safetensors, load_json_config},
        sampling::HeadOutput,
        trace::top3,
    },
};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::Module;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

const NAME: &str = "Granite Docling";

/// Candle implementation of the tiled vision encoder and Granite text decoder.
pub struct GraniteDocling {
    config: Config,
    processor: Processor,
    vision: Vision,
    text: Text,
    heads: Vec<Head>,
    tile_batch: usize,
    kv_quant: crate::KvCacheQuantization,
    tokenizer: Tokenizer,
    device: Device,
    dtype: DType,
    #[cfg(feature = "cuda")]
    cuda_graphs: bool,
    // Drop last to drain errors from freeing graph-referenced weights.
    #[cfg(feature = "cuda")]
    _drain_guard: CudaGraphDrainGuard,
}
impl GraniteDocling {
    pub fn from_dir(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(dir, RuntimeConfig::new(device))
    }
    pub fn from_dir_with_runtime(
        dir: impl AsRef<Path>,
        runtime: RuntimeConfig,
    ) -> Result<Self, Error> {
        Self::from_dir_with_options(dir, runtime, Default::default())
    }
    pub fn from_dir_with_options(
        dir: impl AsRef<Path>,
        runtime: RuntimeConfig,
        options: GraniteDoclingLoadOptions,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let config: Config = load_json_config(dir.join("config.json"), NAME, "config.json")?;
        config.validate()?;
        let processor: Processor = load_json_config(
            dir.join("processor_config.json"),
            NAME,
            "processor_config.json",
        )?;
        if processor.image_seq_len != processing::SEQ {
            return Err(Error::config(
                "unexpected Granite Docling image sequence length",
            ));
        }
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| Error::config(format!("{NAME} tokenizer: {e}")))?;
        processor
            .image_processor
            .validate(config.vision_config.image_size)?;
        for (token, id) in [
            ("<image>", config.image_token_id),
            ("<|end_of_text|>", config.text_config.eos_token_id),
        ] {
            if tokenizer.token_to_id(token) != Some(id) {
                return Err(Error::config(format!("expected {token} at token ID {id}")));
            }
        }
        let require = |token: &str| {
            tokenizer
                .token_to_id(token)
                .map(|_| ())
                .ok_or_else(|| Error::config(format!("missing Granite Docling token {token}")))
        };
        for token in [
            "<|start_of_role|>",
            "<|end_of_role|>",
            "<doclang>",
            "<fake_token_around_image>",
            "<global-img>",
        ] {
            require(token)?;
        }
        for r in 1..=16 {
            for c in 1..=16 {
                require(&format!("<row_{r}_col_{c}>"))?;
            }
        }
        let kv_quant = runtime.kv_cache_quantization;
        let (device, dtype, quant) = runtime.resolve_all();
        let files = collect_safetensors(dir, NAME)?;
        let vb = crate::runtime::checkpoint::load_safetensors(&files, dtype, &device)?;
        let text = Text::load(&config.text_config, vb.clone(), quant)?;
        let vision = Vision::load(&config.vision_config, vb.pp("model.vision_model"))?;
        let mut heads = Vec::new();
        if options.mtp && vb.contains_tensor("mtp.layers.0.eh_proj.weight") {
            for i in 0..config.text_config.num_mtp_layers {
                heads.push(Head::load(
                    &config.text_config,
                    vb.pp("mtp.layers").pp(i),
                    quant,
                )?);
            }
        }
        if device.is_metal() && dtype == DType::F16 {
            // Release the BF16 upload and cast buffers before vision prefill.
            device.synchronize()?;
        }
        Ok(Self {
            config,
            processor,
            kv_quant,
            vision,
            text,
            heads,
            // Vision shares unified memory with the resident text checkpoint and its draft heads.
            tile_batch: if device.is_metal()
                && dtype == DType::F16
                && quant != crate::Quantization::Q8
            {
                // Two dense F16 tiles preserve full-page location tokens.
                2
            } else {
                8
            },
            tokenizer,
            #[cfg(feature = "cuda")]
            _drain_guard: CudaGraphDrainGuard::new(&device),
            device,
            dtype,
            #[cfg(feature = "cuda")]
            cuda_graphs: options.cuda_graphs
                && kv_quant != crate::KvCacheQuantization::Q8
                && quant == crate::Quantization::None,
        })
    }
    /// Generate native DocLang text, retaining the tokenizer's structural tokens.
    pub fn generate(
        &self,
        image: &RgbImage,
        task: &GraniteDoclingTask,
        max_new_tokens: usize,
    ) -> Result<String, Error> {
        self.decode_tokens(&self.generate_tokens(image, task, max_new_tokens)?)
    }
    /// Generate raw target token IDs, including the terminal token when emitted.
    pub fn generate_tokens(
        &self,
        image: &RgbImage,
        task: &GraniteDoclingTask,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        Ok(self.run(image, task, max_new_tokens, false)?.tokens)
    }
    /// Return the target model's greedy tokens and per-step top-three logits.
    pub fn generate_traced(
        &self,
        image: &RgbImage,
        task: &GraniteDoclingTask,
        max_new_tokens: usize,
    ) -> Result<GenerationTrace, Error> {
        self.run(image, task, max_new_tokens, true)
    }
    pub(super) fn finished(&self, ids: &[u32]) -> bool {
        ids.last() == Some(&self.config.text_config.eos_token_id)
    }
    /// Decode raw IDs into native DocLang.
    pub fn decode_tokens(&self, ids: &[u32]) -> Result<String, Error> {
        let raw = self
            .tokenizer
            .decode(ids, false)
            .map_err(|e| Error::config(format!("{NAME} decode: {e}")))?;
        Ok(raw
            .strip_suffix("<|end_of_text|>")
            .unwrap_or(&raw)
            .to_owned())
    }
    pub(super) fn run(
        &self,
        image: &RgbImage,
        task: &GraniteDoclingTask,
        budget: usize,
        traced: bool,
    ) -> Result<GenerationTrace, Error> {
        let mut trace = GenerationTrace {
            tokens: Vec::new(),
            step_top: Vec::new(),
        };
        if budget == 0 {
            return Ok(trace);
        }
        let processor = &self.processor.image_processor;
        let (pixels, expanded) = processor.tiles(image)?;
        let height = processor.size.height as usize;
        let width = processor.size.width as usize;
        let tile_elements = 3 * height * width;
        let num_tiles = pixels.len() / tile_elements;
        let prompt = format!(
            "<|start_of_role|>user<|end_of_role|>{expanded}{}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
            task.prompt()
        );
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Error::config(format!("{NAME} prompt: {e}")))?;
        let ids = expand_tile_image_tokens(
            encoding.get_ids(),
            self.config.image_token_id,
            num_tiles,
            processing::SEQ,
        )?;
        let cfg = &self.config.text_config;
        let capacity = ids
            .len()
            .checked_add(budget)
            .filter(|n| *n <= cfg.max_position_embeddings)
            .ok_or_else(|| {
                Error::invalid_input("Granite Docling prompt and budget exceed context length")
            })?;
        let indices: Vec<_> = ids
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == self.config.image_token_id)
            .map(|(i, _)| i as u32)
            .collect();
        if indices.len() != num_tiles * processing::SEQ {
            return Err(Error::invalid_input(
                "image placeholder count differs from tile features",
            ));
        }
        let positions = Tensor::new(indices.as_slice(), &self.device)?;
        let embeds = self
            .text
            .embed
            .forward(&Tensor::new(ids.as_slice(), &self.device)?)?;
        let mut taps = vec![Vec::new(); self.config.vision_config.deepstack_visual_indexes.len()];
        let mut slots = indices.as_chunks::<{ processing::SEQ }>().0.iter();
        for batch in pixels.chunks(self.tile_batch * tile_elements) {
            let count = batch.len() / tile_elements;
            let batch = Tensor::from_slice(batch, (count, 3, height, width), &self.device)?
                .to_dtype(self.dtype)?;
            let (visual, deep) = self.vision.forward(&batch)?;
            for (i, tile_slots) in slots.by_ref().take(count).enumerate() {
                let start = tile_slots[0] as usize;
                if tile_slots.last().copied() != Some((start + processing::SEQ - 1) as u32) {
                    return Err(Error::invalid_input(
                        "noncontiguous Granite image placeholders",
                    ));
                }
                embeds.slice_set(
                    &visual.narrow(0, i * processing::SEQ, processing::SEQ)?,
                    0,
                    start,
                )?;
            }
            for (dest, src) in taps.iter_mut().zip(deep) {
                dest.push(src);
            }
        }
        drop(pixels);
        if self.device.is_metal() && self.dtype == DType::F16 {
            self.device.synchronize()?;
        }
        let deep = taps
            .into_iter()
            .map(|t| Tensor::cat(&t, 0))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let rope = Rope::new(cfg, capacity, self.dtype, &self.device)?;
        // The request owns the graph and its KV storage. Drain after both have been dropped.
        #[cfg(feature = "cuda")]
        let _drain = (self.cuda_graphs && self.device.is_cuda())
            .then(|| CudaGraphDrainGuard::new(&self.device));
        let mut cache = (0..cfg.num_hidden_layers)
            .map(|_| TrimmableKvCache::new_with_quant(2, capacity, self.kv_quant))
            .collect::<Vec<_>>();
        let mut hidden =
            self.text
                .forward(&embeds.unsqueeze(0)?, &rope, &mut cache, &deep, &positions)?;
        drop(deep);
        drop(embeds);
        let last = hidden.i((.., ids.len() - 1, ..))?;
        let first = match self.text.predictions(&last, traced)? {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            HeadOutput::Greedy(ids) => ids.reshape(())?.to_scalar()?,
            HeadOutput::Logits(logits) => {
                if traced {
                    trace.step_top.push(top3(&logits)?);
                }
                greedy_ids(&logits)?[0]
            }
        };
        trace.tokens.push(first);
        let mut verified = Vec::new();
        if !self.heads.is_empty() {
            verified.extend_from_slice(&ids[1..]);
        }
        verified.push(first);
        let mut chain = Chain::new(self.heads.len(), capacity, self.kv_quant);
        #[cfg(feature = "cuda")]
        let mut graph = super::graph::Graph::default();
        let mut rounds = 0;
        let mut accepted_drafts = 0;
        while trace.tokens.len() < budget && !self.finished(&trace.tokens) {
            let remaining = budget - trace.tokens.len();
            let current = Tensor::new(&[*verified.last().unwrap()], &self.device)?;
            let input = if !self.heads.is_empty() && remaining > 1 {
                let draft = chain.draft(&self.heads, &self.text, &verified, &hidden, &rope)?;
                let count = draft.dim(0)?.min(remaining - 1);
                Tensor::cat(&[current, draft.narrow(0, 0, count)?], 0)?
            } else {
                current
            };
            drop(hidden);
            let start = cache[0].current_seq_len();
            let emb = self.text.embed.forward(&input.unsqueeze(0)?)?;
            #[cfg(feature = "cuda")]
            let captured = if self.cuda_graphs {
                graph.forward(&self.text, &emb, &rope, &mut cache, capacity)?
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let captured: Option<Tensor> = None;
            hidden = match captured {
                Some(h) => h,
                None => self
                    .text
                    .forward(&emb, &rope, &mut cache, &[], &positions)?,
            };
            verified.clear();
            let count = input.dim(0)?;
            let read_ids = |ids: Tensor| {
                if count == 1 {
                    ids.to_vec1::<u32>()
                } else {
                    Tensor::cat(&[ids, input.narrow(0, 1, count - 1)?], 0)?.to_vec1::<u32>()
                }
            };
            let (decisions, logits) = match self.text.predictions(&hidden, traced)? {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                HeadOutput::Greedy(ids) => (read_ids(ids)?, None),
                HeadOutput::Logits(logits) => {
                    let logits = logits.squeeze(0)?;
                    let decisions = if count == 1 {
                        greedy_ids(&logits)?
                    } else if let Some(ids) =
                        crate::runtime::sampling::device_greedy_rows(&logits, NAME)?
                    {
                        read_ids(ids)?
                    } else {
                        let mut ids = greedy_ids(&logits)?;
                        ids.extend(input.narrow(0, 1, count - 1)?.to_vec1::<u32>()?);
                        ids
                    };
                    (decisions, traced.then_some(logits))
                }
            };
            let (winners, draft) = decisions.split_at(count);
            if count > 1 {
                rounds += 1;
            }
            for (i, &token) in winners.iter().enumerate() {
                trace.tokens.push(token);
                if let Some(logits) = &logits {
                    trace.step_top.push(top3(&logits.i(i)?)?);
                }
                verified.push(token);
                let matched = Some(&token) == draft.get(i);
                accepted_drafts += usize::from(matched);
                if token == cfg.eos_token_id || !matched {
                    break;
                }
            }
            for layer in &mut cache {
                layer.trim_to(start + verified.len())?;
            }
            hidden = hidden.narrow(1, 0, verified.len())?;
        }
        if rounds > 0 {
            tracing::debug!(
                rounds,
                accepted_drafts,
                mean_acceptance_length = 1.0 + accepted_drafts as f64 / rounds as f64,
                "Granite-Docling MTP acceptance"
            );
        }
        Ok(trace)
    }
}

/// Expand the leading `num_tiles` occurrences of `image_token_id` to
/// `tokens_per_tile` copies each.
fn expand_tile_image_tokens(
    ids: &[u32],
    image_token_id: u32,
    num_tiles: usize,
    tokens_per_tile: usize,
) -> Result<Vec<u32>, Error> {
    let extra = num_tiles.saturating_mul(tokens_per_tile.saturating_sub(1));
    let mut expanded = Vec::with_capacity(ids.len() + extra);
    let mut seen = 0usize;
    for &id in ids {
        if id == image_token_id && seen < num_tiles {
            expanded.extend(std::iter::repeat_n(image_token_id, tokens_per_tile));
            seen += 1;
        } else {
            expanded.push(id);
        }
    }
    if seen != num_tiles {
        return Err(Error::invalid_input(
            "image placeholder count differs from tile features",
        ));
    }
    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_tile_image_tokens_expands_each_tile_placeholder() {
        let expanded = expand_tile_image_tokens(&[1, 7, 2, 7, 3], 7, 2, 3).unwrap();
        assert_eq!(expanded, vec![1, 7, 7, 7, 2, 7, 7, 7, 3]);
        assert!(expand_tile_image_tokens(&[1, 7, 2], 7, 2, 3).is_err());
    }
}
