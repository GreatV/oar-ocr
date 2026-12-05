//! Locate the OpenThai2.2-OCR-Text model files for the `openthai22` preset.
use anyhow::Result;
use std::path::{Path, PathBuf};

/// The pinned Hugging Face revision of `iapp/OpenThai2.2-OCR-Text-20261127` (runtime 2.2.1).
#[cfg(feature = "auto-download")]
const MODEL_REVISION: &str = "81237a7e44cee9588ca31bea0f0abdf0653adcb1";

/// The local directory, or the snapshot iApp publishes on Hugging Face.
pub(crate) fn model_dir(local: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = local {
        return Ok(dir.to_path_buf());
    }
    #[cfg(feature = "auto-download")]
    {
        use anyhow::Context;
        oar_ocr::download::download_snapshot(
            oar_ocr::download::DownloadSource::HuggingFace,
            "iapp/OpenThai2.2-OCR-Text-20261127",
            Some(MODEL_REVISION),
        )
        .context("could not download OpenThai2.2-OCR-Text from Hugging Face; check connectivity or provide --model-dir DIR")
    }
    #[cfg(not(feature = "auto-download"))]
    anyhow::bail!(
        "model downloads are disabled; provide --model-dir DIR or reinstall with --features auto-download"
    )
}
