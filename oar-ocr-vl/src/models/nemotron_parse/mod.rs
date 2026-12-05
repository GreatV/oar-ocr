//! Native single-pass page parser for Nemotron-3.5-Parse and OpenThai2.0-OCR-Markdown.
mod decoder;
mod dflash2;
mod parser;
mod position;
mod processing;
mod vision;

use crate::{
    AnyPageParserOptions, Error, PageDocument, PageParser,
    runtime::{
        checkpoint::{collect_safetensors, load_json_config},
        sampling::{RepetitionHistory, apply_unique_repetition_penalty, argmax_token},
    },
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use image::RgbImage;
use serde::Deserialize;
use std::path::Path;
use tokenizers::{Decoder as _, Model as _, Tokenizer};

#[cfg(feature = "auto-download")]
pub(crate) const INFERENCE_FILES: &[&str] = &[
    "config.json",
    "model.safetensors",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "processor_config.json",
    "chat_template.jinja",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "TOKENIZER_ATTRIBUTION.md",
];

use crate::document::decoding::NEMOTRON_PROMPT as PROMPT;

#[derive(Deserialize)]
struct ModelConfig {
    legacy_causal_vision_prefix: bool,
    max_sequence_length: usize,
}

#[derive(Deserialize)]
struct Generation {
    max_new_tokens: usize,
    repetition_penalty: f32,
    bos_token_id: u32,
    eos_token_id: u32,
}

fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> Result<String, Error> {
    // The checkpoint decodes added tokens using their original spelling (e.g. Thai sara am).
    // Normalization of those tokens applies when matching the input prompt.
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    let tokens = ids
        .iter()
        .filter_map(|id| {
            added
                .get(id)
                .map(|t| t.content.clone())
                .or_else(|| tokenizer.get_model().id_to_token(*id))
        })
        .collect();
    tokenizer
        .get_decoder()
        .ok_or_else(|| Error::config("Nemotron Parse tokenizer has no decoder"))?
        .decode(tokens)
        .map_err(|e| Error::config(e.to_string()))
}

fn parse_generation(
    tokenizer: &Tokenizer,
    ids: &[u32],
    prompt_len: usize,
    generation: &Generation,
    openthai: bool,
) -> Result<PageDocument, Error> {
    let completion: Vec<_> = ids[prompt_len..]
        .iter()
        .copied()
        .filter(|&id| id != generation.bos_token_id && id != generation.eos_token_id)
        .collect();
    Ok(parser::parse(
        decode(tokenizer, ids)?,
        &decode(tokenizer, &completion)?,
        openthai,
    ))
}

fn infer(error: candle_core::Error) -> Error {
    crate::runtime::errors::candle_to_ocr_inference("Nemotron Parse", "page inference", error)
}

/// The postprocessing conventions of a checkpoint's own package.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum NemotronParseOutput {
    /// NVIDIA's Parse postprocessing, used by Nemotron-3.5-Parse and OpenThai2.0-OCR-Markdown.
    #[default]
    Parse,
    /// The OpenThai 2.1 and later package defaults. Blank pages are returned empty without running the model, page
    /// headers and footers stay out of the Markdown (they remain blocks), Formula blocks are written as `$$...$$`,
    /// sara am is composed into one character, and `rowspan="1"` and `colspan="1"` are dropped.
    OpenThai,
}

/// A page encoder and prefix-causal decoder loaded from a Nemotron Parse family checkpoint.
pub struct NemotronParse {
    device: Device,
    dtype: DType,
    model_config: ModelConfig,
    processor: processing::ProcessorConfig,
    encoder: vision::Encoder,
    decoder: decoder::Decoder,
    tokenizer: Tokenizer,
    prompt: Vec<u32>,
    generation: Generation,
    output: NemotronParseOutput,
    draft: Option<dflash2::Draft>,
}

impl NemotronParse {
    /// Load the visual encoder, tied decoder and tokenizer from a local checkpoint directory.
    pub fn from_dir(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::from_dir_with_runtime(dir, crate::RuntimeConfig::new(device))
    }

    /// Load the visual encoder, tied decoder and tokenizer using an explicit runtime configuration.
    ///
    /// [`crate::DTypePolicy::Auto`] selects `F32` because these checkpoints ship
    /// in F32 and BF16 greedy decoding diverges from the reference on long pages;
    /// [`crate::DTypePolicy::Fixed`] overrides that default explicitly.
    pub fn from_dir_with_runtime(
        dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let device = runtime.device;
        let dtype = match runtime.dtype {
            // The checkpoints are f32, and bf16 greedy decoding diverges from the reference on long pages.
            crate::DTypePolicy::Auto => DType::F32,
            crate::DTypePolicy::Fixed(dtype) => dtype,
        };
        let model_config: ModelConfig =
            load_json_config(dir.join("config.json"), "Nemotron Parse", "config.json")?;
        if !model_config.legacy_causal_vision_prefix {
            return Err(Error::config(
                "Nemotron Parse requires a causal visual prefix",
            ));
        }
        let processor = load_json_config(
            dir.join("preprocessor_config.json"),
            "Nemotron Parse",
            "preprocessor_config.json",
        )?;
        let paths = collect_safetensors(dir, "Nemotron Parse")?;
        // SAFETY: The checkpoint files must remain unchanged while the parser is alive.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&paths, dtype, &device)? };
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| Error::config(e.to_string()))?;
        let prompt = tokenizer
            .encode(PROMPT, false)
            .map_err(|e| Error::config(e.to_string()))?
            .get_ids()
            .to_vec();
        let generation = load_json_config(
            dir.join("generation_config.json"),
            "Nemotron Parse",
            "generation_config.json",
        )?;
        Ok(Self {
            model_config,
            processor,
            encoder: vision::Encoder::load(vb.pp("encoder"))?,
            decoder: decoder::Decoder::load(vb.pp("decoder"))?,
            device,
            dtype,
            tokenizer,
            prompt,
            generation,
            output: NemotronParseOutput::Parse,
            draft: None,
        })
    }

    /// Use the postprocessing conventions of another package for this checkpoint.
    pub fn with_output(mut self, output: NemotronParseOutput) -> Self {
        self.output = output;
        self
    }

    /// The postprocessing conventions in use.
    pub fn output(&self) -> NemotronParseOutput {
        self.output
    }

    /// Load a checkpoint together with a DFlash2 draft from an explicit directory.
    ///
    /// The draft only proposes tokens; the target verifies every one of them, so the output is
    /// the same greedy decoding as [`from_dir`](Self::from_dir). Nemotron-3.5-Parse and checkpoints
    /// derived from it ship the draft in their `dflash2/` subdirectory.
    pub fn from_dirs(
        model_dir: impl AsRef<Path>,
        dflash_dir: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Error> {
        let mut model = Self::from_dir(model_dir, device)?;
        model.draft = Some(dflash2::Draft::load(
            dflash_dir.as_ref(),
            &model.decoder,
            model.dtype,
            &model.device,
        )?);
        Ok(model)
    }

    /// Load a checkpoint with the DFlash2 draft stored in its `dflash2/` subdirectory.
    pub fn from_dir_with_dflash(
        model_dir: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Error> {
        let model_dir = model_dir.as_ref();
        Self::from_dirs(model_dir, model_dir.join("dflash2"), device)
    }

    /// Whether a DFlash2 draft is loaded.
    pub fn dflash_enabled(&self) -> bool {
        self.draft.is_some()
    }

    /// Draft tokens proposed per DFlash2 verification step (32 for the official draft).
    pub fn dflash_num_speculative_tokens(&self) -> Option<usize> {
        self.draft
            .as_ref()
            .map(dflash2::Draft::num_speculative_tokens)
    }

    fn next_token(&self, logits: &Tensor, seen: &[u32]) -> Result<u32, Error> {
        let penalty = self.generation.repetition_penalty;
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            return crate::runtime::sampling::select_penalized_greedy_token_cuda(
                "Nemotron Parse",
                logits,
                seen,
                penalty,
            );
        }
        let mut scores = logits.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        apply_unique_repetition_penalty(&mut scores, seen, penalty);
        Ok(argmax_token(&scores))
    }

    fn generate(&self, image: &RgbImage, max_tokens: usize) -> Result<Vec<u32>, Error> {
        let page = processing::Page::prepare(image, &self.processor, self.dtype, &self.device)?;
        let prefix = self.encoder.forward(&page)?;
        let prefix_len = prefix.dim(1)? + self.prompt.len();
        if max_tokens == 0 || prefix_len > self.model_config.max_sequence_length {
            return Err(Error::invalid_input(
                "Nemotron Parse requires room for the visual prefix and completion",
            ));
        }
        let capacity = prefix_len
            .saturating_add(max_tokens)
            .min(self.model_config.max_sequence_length);
        if let Some(draft) = &self.draft {
            return self.generate_speculative(draft, &prefix, capacity, max_tokens);
        }
        let mut cache = self.decoder.cache(capacity);
        let mut history = self.prompt.clone();
        let ids = Tensor::new(history.as_slice(), &self.device)?.unsqueeze(0)?;
        let mut logits = self.decoder.forward(&ids, Some(&prefix), &mut cache)?;
        let mut seen = RepetitionHistory::from_tokens(logits.elem_count(), &history);
        // The checkpoint forces EOS at the token limit; the single-pass API rejects a length stop.
        for _ in 1..max_tokens {
            let token = self.next_token(&logits, &seen.unique)?;
            seen.insert(token);
            history.push(token);
            if token == self.generation.eos_token_id {
                return Ok(history);
            }
            if cache[0].current_seq_len() == capacity {
                return Err(context_limit());
            }
            let ids = Tensor::new(&[[token]], &self.device)?;
            logits = self.decoder.forward(&ids, None, &mut cache)?;
        }
        Err(generation_limit())
    }

    /// Append one target-chosen token and apply the stops of the autoregressive loop above at
    /// the same point. Returns whether the page is complete.
    fn emit(
        &self,
        token: u32,
        history: &mut Vec<u32>,
        seen: &mut RepetitionHistory,
        prefix_len: usize,
        capacity: usize,
        max_tokens: usize,
    ) -> Result<bool, Error> {
        seen.insert(token);
        history.push(token);
        if token == self.generation.eos_token_id {
            return Ok(true);
        }
        let emitted = history.len() - self.prompt.len();
        // Autoregressive decoding would now feed this token after `prefix_len + emitted - 1` rows.
        if prefix_len + emitted > capacity {
            return Err(context_limit());
        }
        if emitted + 1 >= max_tokens {
            return Err(generation_limit());
        }
        Ok(false)
    }

    /// Greedy decoding with DFlash2 proposals. The target scores every proposal with the same
    /// repetition history autoregressive decoding would use and keeps a proposal only if it is the
    /// target's own choice, so the tokens are those of [`generate`](Self::generate).
    fn generate_speculative(
        &self,
        draft: &dflash2::Draft,
        prefix: &Tensor,
        capacity: usize,
        max_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        // Plain decoding emits at most `max_tokens - 1` tokens before its forced EOS.
        if max_tokens == 1 {
            return Err(generation_limit());
        }
        let prefix_len = prefix.dim(1)? + self.prompt.len();
        let layers = draft.target_layers();
        let mut cache = self.decoder.cache(capacity);
        let mut draft_cache = draft.cache(capacity);
        let mut history = self.prompt.clone();
        let ids = Tensor::new(history.as_slice(), &self.device)?.unsqueeze(0)?;
        let (logits, aux) =
            self.decoder
                .forward_with_aux(&ids, Some(prefix), &mut cache, layers)?;
        let aux = aux.ok_or_else(|| Error::config("Nemotron Parse DFlash2 captured no layers"))?;
        draft.append_context(&aux, 0, &mut draft_cache)?;
        let mut seen = RepetitionHistory::from_tokens(logits.elem_count(), &history);
        let mut token = self.next_token(&logits, &seen.unique)?;
        let (mut rounds, mut proposed, mut accepted_total) = (0usize, 0usize, 0usize);
        let finish = |history: Vec<u32>,
                      rounds: usize,
                      proposed: usize,
                      accepted: usize|
         -> Result<Vec<u32>, Error> {
            tracing::debug!(
                tokens = history.len() - self.prompt.len(),
                rounds,
                proposed,
                accepted,
                "Nemotron Parse DFlash2"
            );
            Ok(history)
        };
        loop {
            if self.emit(
                token,
                &mut history,
                &mut seen,
                prefix_len,
                capacity,
                max_tokens,
            )? {
                return finish(history, rounds, proposed, accepted_total);
            }
            // `token` is not in the cache yet. Verify it with as many proposals as the context
            // and token limits leave room for.
            let processed = cache[0].current_seq_len();
            let emitted = history.len() - self.prompt.len();
            let count = draft
                .num_speculative_tokens()
                .min(capacity.saturating_sub(processed + 1))
                .min(max_tokens.saturating_sub(emitted + 1));
            let mut verify = vec![token];
            if count > 0 {
                let mut proposals = draft.propose(&self.decoder, token, &mut draft_cache)?;
                proposals.truncate(count);
                verify.extend(proposals);
            }
            let ids = Tensor::new(verify.as_slice(), &self.device)?.unsqueeze(0)?;
            let (logits, aux) = self.decoder.forward_rows(&ids, &mut cache, layers)?;
            let aux =
                aux.ok_or_else(|| Error::config("Nemotron Parse DFlash2 captured no layers"))?;
            rounds += 1;
            proposed += verify.len() - 1;
            let mut accepted = 0;
            let next = loop {
                let chosen = self.next_token(&logits.get(accepted)?, &seen.unique)?;
                if accepted + 1 == verify.len() || chosen != verify[accepted + 1] {
                    break chosen;
                }
                accepted += 1;
                if self.emit(
                    chosen,
                    &mut history,
                    &mut seen,
                    prefix_len,
                    capacity,
                    max_tokens,
                )? {
                    return finish(history, rounds, proposed, accepted_total + accepted);
                }
            };
            accepted_total += accepted;
            // Keep the verified token and the accepted proposals; drop the rejected suffix.
            for kv in &mut cache {
                kv.trim_to(processed + 1 + accepted)?;
            }
            draft.append_context(
                &aux.narrow(1, 0, 1 + accepted)?,
                processed,
                &mut draft_cache,
            )?;
            token = next;
        }
    }
}

fn context_limit() -> Error {
    Error::invalid_input("Nemotron Parse reached its context limit before completing the page")
}

fn generation_limit() -> Error {
    Error::invalid_input("Nemotron Parse reached the generation limit before completing the page")
}

impl PageParser for NemotronParse {
    type Options = AnyPageParserOptions;
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let openthai = self.output == NemotronParseOutput::OpenThai;
        if openthai && processing::is_blank_page(image)? {
            return Ok(parser::parse(String::new(), "", true));
        }
        let ids = self.generate(
            image,
            options
                .max_new_tokens
                .unwrap_or(self.generation.max_new_tokens),
        )?;
        parse_generation(
            &self.tokenizer,
            &ids,
            self.prompt.len(),
            &self.generation,
            openthai,
        )
    }
}
