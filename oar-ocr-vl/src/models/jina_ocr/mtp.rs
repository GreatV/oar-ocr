//! FastMTP speculative draft head for Jina-OCR.
//!
//! `jinaai/jina-ocr-v1` ships one dense DeepSeek-V2 draft block under
//! `model.mtp_module.heads.0` (`enorm`, `hnorm`, `eh_proj`, `mtp_block`); the
//! embedding table, final norm, and LM head are shared with the target decoder.
//!
//! The head is trained with post-`shared_norm` feedback (each recurrent draft
//! step consumes the normalized output of the preceding step) and targets
//! plain sequential 1-axis RoPE positions.
//!
//! Disabled by default on Jina-OCR (opt-in via
//! [`JinaOcrLoadOptions::with_mtp`](super::JinaOcrLoadOptions::with_mtp)): as
//! measured on the OmniDocBench demo pages (RTX 4090, bf16), adaptive MTP
//! won on no page (median 3.7% slower than graphed plain decoding).

use crate::backbones::deepseek_v2::{DeepSeekV2MtpBlock, DeepSeekV2TextConfig};
use crate::error::Error;
use crate::runtime::attention::RotaryEmbedding;
use crate::runtime::errors::candle_to_ocr_inference;
use crate::runtime::layers::LinearLayer;
use crate::runtime::mtp::{MtpBlock, MtpDraftHead, load_mtp_fusion_weights};
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::Tensor;
use candle_nn::{Embedding, RmsNorm, VarBuilder};

#[derive(Debug)]
pub(crate) struct JinaOcrMtpBlock {
    block: DeepSeekV2MtpBlock,
    rotary: RotaryEmbedding,
}

impl JinaOcrMtpBlock {
    /// `(1, batch, seq, head_dim)` -> `(batch, 1, seq, head_dim)` tables for
    /// broadcasting over heads.
    fn rope_tables(
        &self,
        position_ids: &Tensor,
        hidden_states: &Tensor,
    ) -> Result<(Tensor, Tensor), Error> {
        let (cos, sin) = self
            .rotary
            .forward_multi_axis(position_ids, hidden_states.dtype())?;
        let cos = cos
            .squeeze(0)
            .and_then(|c| c.unsqueeze(1))
            .map_err(|e| candle_to_ocr_inference("JinaOCR", "MTP RoPE cos layout", e))?;
        let sin = sin
            .squeeze(0)
            .and_then(|s| s.unsqueeze(1))
            .map_err(|e| candle_to_ocr_inference("JinaOCR", "MTP RoPE sin layout", e))?;
        Ok((cos, sin))
    }
}

impl MtpBlock for JinaOcrMtpBlock {
    const MODEL_NAME: &'static str = "JinaOCR";
    const POST_NORM_FEEDBACK: bool = true;
    #[cfg(feature = "cuda")]
    const POSITION_AXES: usize = 1;
    #[cfg(feature = "cuda")]
    const POSITION_DTYPE: DType = DType::U32;

    fn forward(&self, hidden_states: &Tensor, position_ids: &Tensor) -> Result<Tensor, Error> {
        let (cos, sin) = self.rope_tables(position_ids, hidden_states)?;
        self.block.forward(hidden_states, &cos, &sin)
    }

    #[cfg(feature = "cuda")]
    fn forward_dynamic(
        &self,
        hidden_states: &Tensor,
        position_ids: &Tensor,
        query_lengths: &Tensor,
        kv_lengths: &Tensor,
    ) -> Result<Tensor, Error> {
        let (cos, sin) = self.rope_tables(position_ids, hidden_states)?;
        self.block
            .forward_dynamic(hidden_states, &cos, &sin, query_lengths, kv_lengths)
    }

    #[cfg(feature = "cuda")]
    fn prepare_dynamic_cache(&self, query_len: usize, cache_len: usize) -> Result<(), Error> {
        self.block.prepare_dynamic_cache(query_len, cache_len)
    }

    #[cfg(feature = "cuda")]
    fn set_kv_cache_len(&self, len: usize) -> Result<(), Error> {
        self.block.set_kv_cache_len(len)
    }

    #[cfg(feature = "cuda")]
    fn kv_cache_len(&self) -> usize {
        self.block.kv_cache_len()
    }

    fn trim_kv_cache(&self, len: usize) -> Result<(), Error> {
        self.block.trim_kv_cache(len)
    }

    fn clear_kv_cache(&self) {
        self.block.clear_kv_cache();
    }
}

pub(crate) type JinaOcrMtp = MtpDraftHead<JinaOcrMtpBlock>;

impl JinaOcrMtp {
    pub(crate) fn with_kv_quantization(mut self, mode: crate::KvCacheQuantization) -> Self {
        if mode == crate::KvCacheQuantization::Q8 {
            self.set_cuda_graphs(false);
        }
        self.block.block.configure_kv_quantization(mode);
        self
    }

    /// Load the FastMTP head. The embedding table, final norm, and LM head
    /// tensors are shared with the target model (zero-copy clones).
    pub(crate) fn load(
        text_cfg: &DeepSeekV2TextConfig,
        embed_weight: Tensor,
        norm_weight: Tensor,
        shared_head: LinearLayer,
        vb: VarBuilder,
        quant: crate::Quantization,
    ) -> Result<Self, Error> {
        let vb = vb.pp("mtp_module").pp("heads").pp(0);
        let embed_tokens = Embedding::new(embed_weight, text_cfg.hidden_size);
        let shared_norm = RmsNorm::new(norm_weight, text_cfg.rms_norm_eps);
        let (enorm, hnorm, eh_proj) =
            load_mtp_fusion_weights("JinaOCR", text_cfg.hidden_size, text_cfg.rms_norm_eps, &vb)?;
        let block = DeepSeekV2MtpBlock::load(text_cfg, vb.pp("mtp_block"), quant)?;
        let rotary =
            RotaryEmbedding::new_dynamic(text_cfg.head_dim()?, text_cfg.rope_theta, vb.device())?;

        Self::new(
            embed_tokens,
            enorm,
            hnorm,
            eh_proj,
            JinaOcrMtpBlock { block, rotary },
            shared_norm,
            shared_head,
            vb.device(),
            quant,
        )
    }
}
