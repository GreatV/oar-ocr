//! Multi-Token Prediction (MTP) draft head for GLM-OCR.
//!
//! GLM-OCR ships a single extra decoder layer (`model.language_model.layers.16`)
//! paired with embedding/hidden fusion norms (`enorm`, `hnorm`, `eh_proj`) and a
//! shared LM head.

use super::config::GlmOcrTextConfig;
use super::text::{GlmOcrTextDecoderLayer, GlmOcrTextRotaryEmbedding};
use crate::error::Error;
use crate::runtime::layers::LinearLayer;
use crate::runtime::mtp::{MtpBlock, MtpDraftHead, load_mtp_fusion_weights};
use crate::utils::candle_to_ocr_inference;
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::Tensor;
use candle_nn::{VarBuilder, embedding, linear_no_bias, rms_norm};

#[derive(Debug)]
pub(super) struct GlmOcrMtpBlock {
    layer: GlmOcrTextDecoderLayer,
    rotary_emb: GlmOcrTextRotaryEmbedding,
}

impl MtpBlock for GlmOcrMtpBlock {
    const MODEL_NAME: &'static str = "GLM-OCR";
    const POST_NORM_FEEDBACK: bool = false;
    #[cfg(feature = "cuda")]
    const POSITION_AXES: usize = 3;
    #[cfg(feature = "cuda")]
    const POSITION_DTYPE: DType = DType::I64;

    fn forward(&self, hidden_states: &Tensor, position_ids: &Tensor) -> Result<Tensor, Error> {
        let (cos, sin) = self.rotary_emb.forward(hidden_states, position_ids)?;
        self.layer.forward(hidden_states, &cos, &sin, None)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self.rotary_emb.forward(hidden_states, position_ids)?;
        self.layer
            .forward_dynamic(hidden_states, &cos, &sin, query_lengths, kv_lengths)
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        self.layer.prepare_dynamic_cache(query_len, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.layer.set_kv_cache_len(len)
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.layer.kv_cache_len()
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.layer.trim_kv_cache(len)
    }

    fn clear_kv_cache(&self) {
        self.layer.clear_kv_cache();
    }
}

pub(super) type GlmOcrMtpModel = MtpDraftHead<GlmOcrMtpBlock>;

impl GlmOcrMtpModel {
    pub(super) fn load(
        cfg: &GlmOcrTextConfig,
        layer_index: usize,
        vb_language_model: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let vb = vb_language_model.pp("layers").pp(layer_index);
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))
            .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load MTP embeddings", e))?;
        let (enorm, hnorm, eh_proj) =
            load_mtp_fusion_weights("GLM-OCR", cfg.hidden_size, cfg.rms_norm_eps, &vb)?;
        let layer = GlmOcrTextDecoderLayer::load(cfg, vb.clone(), quant)?;
        let shared_norm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("shared_head").pp("norm"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load MTP shared norm", e))?;
        let shared_head = linear_no_bias(
            cfg.hidden_size,
            cfg.vocab_size,
            vb.pp("shared_head").pp("head"),
        )
        .map_err(|e| candle_to_ocr_inference("GLM-OCR", "load MTP shared head", e))?;
        let rotary_emb = GlmOcrTextRotaryEmbedding::new(cfg, vb.device())?;

        Self::new(
            embed_tokens,
            enorm,
            hnorm,
            eh_proj,
            GlmOcrMtpBlock { layer, rotary_emb },
            shared_norm,
            LinearLayer::for_lm_head(shared_head, quant)?,
            vb_language_model.device(),
            quant,
        )
    }
}
