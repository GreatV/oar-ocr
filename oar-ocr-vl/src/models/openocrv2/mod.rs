//! Native F32 inference for [OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2).
//!
//! A page detector and one independently trained line recognizer are loaded
//! directly from the publisher's safetensors. No tokenizer or external layout
//! model is required.
mod decoder;
mod detector;
mod encoder;
mod geometry;

use crate::runtime::checkpoint::{load_json_config, load_safetensors};
use crate::runtime::image::{image_to_chw, pil_bicubic_resize};
use crate::{AnyPageParserOptions, DocumentBlock, Error, PageDocument, PageParser, Result};
use candle_core::{DType, Device, Tensor};
pub use detector::Detector;
pub use geometry::Detection;
use image::RgbImage;
use std::{collections::BTreeMap, path::Path};

#[cfg(feature = "auto-download")]
pub(crate) const RELEASE: &str = "8737eab03a270d2707c0b8ae7ad62b21b55650c7";

#[cfg(feature = "auto-download")]
pub(crate) const INFERENCE_FILES: &[&str] = &[
    "det/model.safetensors",
    "rec_ctc/model.safetensors",
    "rec_ctc/characters.json",
];

/// Which line recognition checkpoint to open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum OpenOcrV2Recognizer {
    /// Parallel greedy decoding from the height-pooled feature map.
    #[default]
    Ctc,
    /// Autoregressive decoding with a per-batch key/value cache.
    Ar,
}

impl std::str::FromStr for OpenOcrV2Recognizer {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "ctc" => Ok(Self::Ctc),
            "ar" => Ok(Self::Ar),
            _ => Err(format!(
                "unknown OpenOCRv2 recognizer {value:?}, expected ctc or ar"
            )),
        }
    }
}

#[cfg(feature = "auto-download")]
impl OpenOcrV2Recognizer {
    pub(crate) fn inference_files(self) -> &'static [&'static str] {
        match self {
            Self::Ctc => INFERENCE_FILES,
            Self::Ar => &[
                "det/model.safetensors",
                "rec_ar/model.safetensors",
                "rec_ar/characters.json",
            ],
        }
    }
}

/// Checkpoint selection for OpenOCRv2 page parsing.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct OpenOcrV2LoadOptions {
    /// Select the CTC (default) or autoregressive line checkpoint.
    pub recognizer: OpenOcrV2Recognizer,
}

impl OpenOcrV2LoadOptions {
    /// Load this recognizer alongside the shared detector.
    pub fn with_recognizer(mut self, recognizer: OpenOcrV2Recognizer) -> Self {
        self.recognizer = recognizer;
        self
    }
}

/// A detected and recognized text line.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Line {
    /// Geometry and detection confidence in original page coordinates.
    pub detection: Detection,
    /// Decoded line.
    pub text: String,
    /// Mean probability of retained tokens.
    pub score: f32,
}

/// OpenOCRv2 text detection and recognition.
pub struct OpenOcrV2 {
    detector: Detector,
    recognizer: LineRecognizer,
}

/// A standalone line recognizer. Loading it does not read the detector weights.
pub struct LineRecognizer {
    encoder: encoder::Encoder,
    decoder: decoder::Decoder,
    chars: Vec<String>,
    device: Device,
}

fn shape(image: &RgbImage) -> (u32, u32) {
    let ratio = (image.width() as f64 / image.height() as f64).round_ties_even() as u32;
    match ratio.clamp(1, 20) {
        1 => (64, 64),
        2 => (96, 48),
        3 => (112, 40),
        n => (n * 32, 32),
    }
}

impl LineRecognizer {
    /// Load the selected recognizer from the OpenOCRv2 repository root.
    pub fn from_dir(
        dir: impl AsRef<Path>,
        device: Device,
        recognizer: OpenOcrV2Recognizer,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let ctc = recognizer == OpenOcrV2Recognizer::Ctc;
        let rec = dir.join(if ctc { "rec_ctc" } else { "rec_ar" });
        let chars: Vec<String> =
            load_json_config(rec.join("characters.json"), "OpenOCRv2", "characters.json")?;
        let v =
            load_safetensors(&[rec.join("model.safetensors")], DType::F32, &device)?.pp("model");
        let decoder = decoder::Decoder::load(v.pp("decoder"), ctc, &chars)?;
        let encoder = encoder::Encoder::load(v.pp("encoder"), ctc)?;
        Ok(Self {
            encoder,
            decoder,
            chars,
            device,
        })
    }

    /// Recognize upright RGB line crops. Returns text and mean confidence in input order.
    pub fn recognize(&self, crops: &[RgbImage]) -> Result<Vec<(String, f32)>> {
        self.recognize_batch(&crops.iter().collect::<Vec<_>>(), 8, None)
    }

    fn recognize_batch(
        &self,
        crops: &[&RgbImage],
        batch_size: usize,
        limit: Option<usize>,
    ) -> Result<Vec<(String, f32)>> {
        let mut buckets = BTreeMap::new();
        for (i, crop) in crops.iter().enumerate() {
            if crop.width() == 0 || crop.height() == 0 {
                return Err(Error::invalid_input("empty OpenOCRv2 crop"));
            }
            buckets.entry(shape(crop)).or_insert_with(Vec::new).push(i);
        }
        let mut results = vec![Default::default(); crops.len()];
        for ((w, h), ids) in buckets {
            for group in ids.chunks(batch_size.max(1)) {
                let mut data = Vec::with_capacity(group.len() * 3 * (w * h) as usize);
                for &i in group {
                    let resized = pil_bicubic_resize(crops[i], w, h)?;
                    data.extend(image_to_chw(
                        &resized,
                        &[0.5; 3],
                        &[0.5; 3],
                        Some(1. / 255.),
                    ));
                }
                let input =
                    Tensor::from_vec(data, (group.len(), 3, h as usize, w as usize), &self.device)?;
                let encoded = self.encoder.forward(&input)?;
                let predictions = self.decoder.run(&encoded, &self.chars, limit)?;
                for (&i, prediction) in group.iter().zip(predictions) {
                    results[i] = prediction;
                }
            }
        }
        Ok(results)
    }
}

#[cfg(feature = "auto-download")]
fn checkpoint(files: &[&str]) -> Result<std::path::PathBuf> {
    crate::api::download::snapshot_with_files(
        crate::DownloadSource::HuggingFace,
        crate::AnyPageParserModel::OpenOcrV2.as_str(),
        Some(RELEASE),
        files,
    )
}

#[cfg(feature = "auto-download")]
impl Detector {
    /// Download just the pinned detector and load it on the requested device.
    pub fn from_pretrained(device: Device) -> Result<Self> {
        Self::from_dir(checkpoint(&INFERENCE_FILES[..1])?, device)
    }
}

#[cfg(feature = "auto-download")]
impl LineRecognizer {
    /// Download just the selected weights and character set.
    pub fn from_pretrained(device: Device, recognizer: OpenOcrV2Recognizer) -> Result<Self> {
        Self::from_dir(
            checkpoint(&recognizer.inference_files()[1..])?,
            device,
            recognizer,
        )
    }
}

impl oar_ocr_core::domain::ocr::TextLineDetector for Detector {
    fn detect_lines(
        &self,
        image: &RgbImage,
    ) -> std::result::Result<Vec<Detection>, oar_ocr_core::core::OCRError> {
        self.detect(image)
            .map_err(|e| oar_ocr_core::core::OCRError::inference_error("OpenOCRv2", "detection", e))
    }

    fn crop_line(
        &self,
        image: &RgbImage,
        quad: [crate::document::geometry::Point; 4],
    ) -> std::result::Result<Option<RgbImage>, oar_ocr_core::core::OCRError> {
        Ok(geometry::crop(image, quad))
    }
}

impl oar_ocr_core::domain::ocr::TextLineRecognizer for LineRecognizer {
    fn recognize_lines(
        &self,
        crops: &[&RgbImage],
        batch_size: usize,
    ) -> std::result::Result<Vec<(String, f32)>, oar_ocr_core::core::OCRError> {
        self.recognize_batch(crops, batch_size, None).map_err(|e| {
            oar_ocr_core::core::OCRError::inference_error("OpenOCRv2", "recognition", e)
        })
    }
}

impl OpenOcrV2 {
    /// Download the pinned detector and only the chosen recognition checkpoint.
    #[cfg(feature = "auto-download")]
    pub fn from_pretrained(device: Device, recognizer: OpenOcrV2Recognizer) -> Result<Self> {
        Self::from_dir_with_recognizer(
            checkpoint(recognizer.inference_files())?,
            device,
            recognizer,
        )
    }

    /// Move the loaded models into a composable OCR pipeline without reloading weights.
    pub fn into_components(self) -> (Detector, LineRecognizer) {
        (self.detector, self.recognizer)
    }

    /// Load the detector and CTC recognizer from the checkpoint root.
    pub fn from_dir(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::from_dir_with_recognizer(dir, device, OpenOcrV2Recognizer::Ctc)
    }

    /// Load the detector and CTC recognizer, checking the requested precision.
    pub fn from_dir_with_runtime(
        dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
    ) -> Result<Self> {
        Self::from_dir_with_options(dir, runtime, OpenOcrV2LoadOptions::default())
    }

    /// Load the selected recognizer and check the requested precision.
    pub fn from_dir_with_options(
        dir: impl AsRef<Path>,
        runtime: crate::RuntimeConfig,
        options: OpenOcrV2LoadOptions,
    ) -> Result<Self> {
        Self::validate_runtime(&runtime)?;
        Self::from_dir_with_recognizer(dir, runtime.device, options.recognizer)
    }

    pub(crate) fn validate_runtime(runtime: &crate::RuntimeConfig) -> Result<()> {
        if !matches!(
            runtime.dtype,
            crate::DTypePolicy::Auto | crate::DTypePolicy::Fixed(candle_core::DType::F32)
        ) || runtime.quantization != crate::Quantization::None
            || runtime.kv_cache_quantization != crate::KvCacheQuantization::None
        {
            return Err(Error::config(
                "OpenOCRv2 requires unquantized F32 weights and cache",
            ));
        }
        Ok(())
    }

    /// Load only the chosen recognizer and the shared detector.
    pub fn from_dir_with_recognizer(
        dir: impl AsRef<Path>,
        device: Device,
        recognizer: OpenOcrV2Recognizer,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        Ok(Self {
            recognizer: LineRecognizer::from_dir(dir, device.clone(), recognizer)?,
            detector: Detector::from_dir(dir, device)?,
        })
    }

    /// Detect text contours in an RGB page.
    pub fn detect(&self, image: &RgbImage) -> Result<Vec<Detection>> {
        self.detector.detect(image)
    }

    /// Recognize line crops with the loaded recognizer.
    pub fn recognize(&self, crops: &[RgbImage]) -> Result<Vec<(String, f32)>> {
        self.recognizer.recognize(crops)
    }

    /// Detect and recognize lines in top-left order, retaining the polygons and both scores.
    pub fn read(&self, image: &RgbImage, options: &AnyPageParserOptions) -> Result<Vec<Line>> {
        let (boxes, crops): (Vec<_>, Vec<_>) = self
            .detect(image)?
            .into_iter()
            .filter_map(|d| geometry::crop(image, d.quad).map(|crop| (d, crop)))
            .unzip();
        let lines = self.recognizer.recognize_batch(
            &crops.iter().collect::<Vec<_>>(),
            options.region_batch_size.unwrap_or(8),
            options.max_new_tokens,
        )?;
        Ok(boxes
            .into_iter()
            .zip(lines)
            .map(|(detection, (text, score))| Line {
                detection,
                text,
                score,
            })
            .collect())
    }
}

impl PageParser for OpenOcrV2 {
    type Options = AnyPageParserOptions;
    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument> {
        let lines = self.read(image, options)?;
        let (w, h) = (image.width() as f32, image.height() as f32);
        let blocks = lines
            .into_iter()
            .filter(|l| !l.text.is_empty())
            .map(|line| {
                let p = line.detection.polygon;
                DocumentBlock {
                    block_type: "text".into(),
                    content: Some(line.text),
                    angle: None,
                    bbox: [p.x_min() / w, p.y_min() / h, p.x_max() / w, p.y_max() / h],
                }
            })
            .collect::<Vec<_>>();
        let markdown = blocks
            .iter()
            .filter_map(|b| b.content.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        Ok(PageDocument {
            blocks,
            markdown: Some(markdown),
            ..Default::default()
        }
        .with_size(image.width(), image.height()))
    }
}
