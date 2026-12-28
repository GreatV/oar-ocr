//! Indra OCR: Datalab's CPU-first page reader on ONNX Runtime.
//!
//! [Indra OCR](https://huggingface.co/datalab-to/indra-ocr) is a set of small
//! ONNX models that turn a page image into lines with boxes, layout blocks
//! in reading order, and Markdown: a page orientation classifier, a line
//! detector, a script classifier that routes each line to the recognizer
//! of its script group (Latin, Cyrillic and Greek; Chinese, Japanese and
//! Korean; Arabic and Hebrew; Indic, Southeast Asian and other scripts),
//! n-gram language models for lines a recognizer is unsure of, a
//! reading-order model with layout heads, and an optional math reader that
//! writes lines with math as inline LaTeX.
//!
//! [`IndraOcr`] loads the models from a local copy of the Hugging Face
//! repository: `det.onnx`, `rec.onnx`, `order.onnx` and `meta.json`, with
//! `orient.onnx`, `script.onnx`, the group recognizers `rec_<group>.onnx`
//! and the language models `lm.npz` and `lm_<group>.npz` used when present.
//! The image pipeline follows `indra-ocr` 1.3.0 with v1.2.0 weights,
//! including optional handwriting and word-level table recognition.
//! Earlier v1.1.0 and v3.1 checkpoints also load. Render PDF pages to
//! images first. The reader does not use a PDF's own text layer.
//!
//! [`IndraOcrBuilder::workers`] enables CPU page concurrency with separate
//! model sessions and shared language models. Select execution providers
//! through [`IndraOcrBuilder::ort_session`]; accelerators require one worker.
//!
//! The model weights use a modified OpenRAIL-M license; see the model
//! repository before using them commercially.
//!
//! ```no_run
//! use oar_ocr::indra::IndraOcrBuilder;
//! use oar_ocr::utils::load_image;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let ocr = IndraOcrBuilder::new("models/datalab-to/indra-ocr").build()?;
//! let page = ocr.predict(&[load_image("page.png")?])?.remove(0);
//! println!("{}", page.markdown);
//! for line in &page.lines {
//!     println!("{:?} {}", line.bbox, line.text);
//! }
//! # Ok(())
//! # }
//! ```

mod ctc;
mod cv;
mod detect;
mod layout;
mod lm;
mod math;
mod order;
mod recognize;
mod rotated;
mod rtl;
mod table;

use crate::core::OCRError;
use crate::core::config::{ModelInferenceConfig, OrtSessionConfig};
use crate::core::inference::OrtInfer;
use image::{GrayImage, RgbImage};
use ort::session::{SessionInputValue, SessionOutputs};
use ort::value::Tensor;
use rayon::prelude::*;
use recognize::{Crop, LineText, Token};
use serde::Serialize;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use unicode_normalization::UnicodeNormalization;

/// A median line height (detector input pixels) under this triggers a
/// second detection pass at a larger scale.
const ADAPTIVE_MIN_H: f32 = 9.0;
const ADAPTIVE_TARGET_H: f32 = 12.0;
const ADAPTIVE_MAX_SIDE: usize = 2048;
/// Cut a detected line at a gap this many line heights wide (between CTC
/// character centers).
const SPLIT_GAP: f64 = 3.0;
/// Cut a table line into cells at a gap this many line heights wide.
const CELL_GAP: f64 = 1.8;
/// `orient.onnx` input side: the page thumbnail, padded square.
const ORIENT_SIDE: usize = 768;
/// A quarter or half turn is applied only above this probability.
const ORIENT_MIN: f32 = 0.95;
/// The `orient.onnx` class (of five) of a page set in vertical columns.
const VERTICAL: u32 = 4;
/// The skew search and the orientation model read the page shrunk to at
/// most this many pixels a side.
const PREVIEW_SIDE: f64 = 1600.0;
/// A recognized line under this mean CTC peak probability gets no text.
const MIN_CONF: f64 = 0.5;
/// Degrees of tilt searched by the deskew (quarter turns cover the rest).
const DESKEW_MAX: f64 = 45.0;
/// Smaller tilts are left alone.
const DESKEW_MIN: f64 = 0.3;
/// Lines per recognizer batch.
const REC_BATCH: usize = 64;
/// A line goes to one group's recognizer when the script classifier is
/// surer than this; otherwise the main recognizer reads it as well and the
/// more confident reading wins.
const ROUTE_SURE: f32 = 0.95;
/// Script groups in `script.onnx`'s class order unless `meta.json` names
/// them (`script_groups`). `base` is `rec.onnx`.
const GROUPS: [&str; 4] = ["base", "cjk", "rtl", "other"];
/// Language-model defaults (`meta.json` `lm_params` overrides them per
/// group): lines under the gate confidence are read by beam search.
const LM_GATE: f64 = 0.9;
const LM_ALPHA: f64 = 0.5;
const LM_BETA: f64 = 1.5;
const LM_BEAM: usize = 8;
/// A class under this probability at a step is not tried by the beam search.
const LM_CAND_FLOOR: f64 = 3e-3;

/// Builder for [`IndraOcr`].
#[derive(Debug, Clone)]
pub struct IndraOcrBuilder {
    rot_gate: bool,
    model_dir: PathBuf,
    math: bool,
    keep_furniture: bool,
    table_heads: bool,
    workers: usize,
    ort_session: Option<OrtSessionConfig>,
}

impl IndraOcrBuilder {
    /// Starts a builder for the models in `model_dir`, a local copy of the
    /// `datalab-to/indra-ocr` Hugging Face repository.
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            math: false,
            rot_gate: false,
            keep_furniture: false,
            table_heads: false,
            workers: 1,
            ort_session: None,
        }
    }

    /// Reads lines that hold math as text with inline LaTeX (off by default;
    /// slower on math pages). Needs `mathcls.onnx`, `math_enc.onnx`,
    /// `math_dec_init.onnx`, `math_meta.json` and `math_dec_step_kv.onnx`
    /// (`math_dec_step.onnx` in older checkpoints).
    pub fn math(mut self, enable: bool) -> Self {
        self.math = enable;
        self
    }

    /// Look for quarter-turned labels left over after upright OCR (off by default).
    /// Uses `rotcls.onnx` when present to filter candidate columns before rereading.
    pub fn rot_gate(mut self, enable: bool) -> Self {
        self.rot_gate = enable;
        self
    }

    /// Keeps page headers and footers in the Markdown (left out by default;
    /// they are always listed in [`IndraPage::blocks`]).
    pub fn keep_furniture(mut self, enable: bool) -> Self {
        self.keep_furniture = enable;
        self
    }

    /// Enables the order model's optional table heads as a fallback for
    /// word-level table recognition (off by default). Tables that neither
    /// model can read use line geometry.
    pub fn table_heads(mut self, enable: bool) -> Self {
        self.table_heads = enable;
        self
    }

    /// Sets the ONNX Runtime session configuration (execution providers,
    /// threads) applied to every model.
    pub fn ort_session(mut self, config: OrtSessionConfig) -> Self {
        self.ort_session = Some(config);
        self
    }

    /// Sets the number of CPU page workers (default: one).
    ///
    /// Each worker owns a copy of every ONNX session; vocabularies and
    /// language models are shared. More workers increase memory use for
    /// sessions and page buffers. With multiple workers, unset ONNX intra-
    /// and inter-op thread counts default to one. Explicit settings are
    /// retained: keep workers times threads within the available CPU cores.
    /// A process-wide ORT thread pool retains its own thread configuration.
    /// Accelerator execution providers currently require one worker.
    /// Zero workers is a configuration error.
    pub fn workers(mut self, workers: usize) -> Self {
        self.workers = workers;
        self
    }

    /// Loads the models.
    pub fn build(self) -> Result<IndraOcr, OCRError> {
        if self.workers == 0 {
            return Err(OCRError::config_error(
                "Indra OCR needs at least one worker",
            ));
        }
        let dir = self.model_dir.as_path();
        let mut common = ModelInferenceConfig::new();
        common.ort_session = self.ort_session.map(OrtSessionConfig::resolve_auto);
        let pool = if self.workers > 1 {
            let config = common.ort_session.get_or_insert_with(OrtSessionConfig::new);
            if config.has_accelerator_provider() {
                return Err(OCRError::config_error(
                    "Indra OCR accelerator execution requires workers(1); multiple workers are CPU-only",
                ));
            }
            config.intra_threads.get_or_insert(1);
            config.inter_threads.get_or_insert(1);
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(self.workers)
                    .thread_name(|i| format!("indra-{i}"))
                    .build()
                    .map_err(|e| OCRError::config_error(format!("Indra OCR worker pool: {e}")))?,
            )
        } else {
            None
        };
        let meta = read_json(&dir.join("meta.json"))?;
        let vocab = |key: &str| -> Result<Vec<String>, OCRError> {
            let inner: serde_json::Value = serde_json::from_str(meta[key].as_str().unwrap_or(""))
                .map_err(|e| {
                OCRError::config_error(format!("meta.json: {key} is not a vocabulary: {e}"))
            })?;
            string_list(&inner["chars"], &format!("meta.json: {key}.chars"))
        };
        let size = |key: &str, default: Option<usize>| {
            match meta.get(key) {
                None => default,
                Some(v) => v.as_u64().filter(|&v| v > 0).map(|v| v as usize),
            }
            .ok_or_else(|| {
                OCRError::config_error(format!("meta.json: {key} must be a positive integer"))
            })
        };
        // A recognizer, with its language model when the folder has one and
        // the recognizer exports the beam search's inputs.
        let recognizer = |name: &str, file: &str, lm_file: &str, vocab: Vec<String>| {
            let model = model(dir, file, &common)?;
            let lm_path = dir.join(lm_file);
            let outputs: Vec<String> = model.output_shapes().into_iter().map(|o| o.0).collect();
            let logits = outputs.iter().any(|name| name == "logits");
            let lm = if lm_path.is_file()
                && (logits
                    || ["blank", "topv", "topi"]
                        .iter()
                        .all(|o| outputs.iter().any(|n| n == o)))
            {
                let params = &meta["lm_params"][name];
                let param = |key: &str, default: f64| params[key].as_f64().unwrap_or(default);
                Some(Arc::new(Lm {
                    model: lm::NgramLm::load(&lm_path)?,
                    gate: param("gate", LM_GATE),
                    weights: lm::Weights {
                        alpha: param("alpha", LM_ALPHA),
                        beta: param("beta", LM_BETA),
                        beam: LM_BEAM,
                        cand_floor: LM_CAND_FLOOR,
                    },
                }))
            } else {
                None
            };
            let scale = meta[format!("rec_xscale_{name}")].as_f64().unwrap_or(1.);
            if !(0.0..=8.0).contains(&scale) || scale == 0.0 {
                return Err(OCRError::config_error(
                    "Invalid Indra recognition width scale",
                ));
            }
            let jamo = vocab.iter().any(|c| c == "\u{1100}");
            Ok::<_, OCRError>(Recognizer {
                model,
                vocab: vocab.into(),
                jamo,
                logits,
                scale,
                lm,
            })
        };
        // A script group is read by its own recognizer when the folder has
        // it; otherwise by rec.onnx.
        let mut groups = Vec::new();
        if let Some(map) = meta.as_object() {
            for name in map.keys().filter_map(|k| k.strip_prefix("vocab_")) {
                let file = format!("rec_{name}.onnx");
                if dir.join(&file).exists() {
                    let rec = recognizer(
                        name,
                        &file,
                        &format!("lm_{name}.npz"),
                        vocab(&format!("vocab_{name}"))?,
                    )?;
                    groups.push((name.to_string(), rec));
                }
            }
        }
        let script = if !groups.is_empty() && dir.join("script.onnx").exists() {
            Some(model(dir, "script.onnx", &common)?)
        } else {
            None
        };
        let script_groups = match &meta["script_groups"] {
            serde_json::Value::Null => GROUPS.map(str::to_string).to_vec(),
            v => string_list(v, "meta.json: script_groups")?,
        };
        let optional = |name: &str| -> Result<Option<OrtInfer>, OCRError> {
            if dir.join(name).exists() {
                model(dir, name, &common).map(Some)
            } else {
                Ok(None)
            }
        };
        let rec_height = size("rec_height", None)?;
        let window = size("rec_window", Some(1))?;
        let base = recognizer("base", "rec.onnx", "lm.npz", vocab("vocab")?)?;
        let handwriting = if dir.join("hw.onnx").is_file() && dir.join("rec_hw.onnx").is_file() {
            let reader = model(dir, "rec_hw.onnx", &common)?;
            let outputs: Vec<String> = reader.output_shapes().into_iter().map(|o| o.0).collect();
            let logits = outputs.iter().any(|name| name == "logits");
            let lm_ready = logits
                || ["blank", "topv", "topi"]
                    .iter()
                    .all(|o| outputs.iter().any(|n| n == o));
            Some(Handwriting {
                classifier: model(dir, "hw.onnx", &common)?,
                reader: Recognizer {
                    logits,
                    model: reader,
                    vocab: base.vocab.clone(),
                    lm: lm_ready.then(|| base.lm.clone()).flatten(),
                    jamo: base.jamo,
                    scale: 1.,
                },
                height: size("rec_hw_height", Some(rec_height))?,
                window: size("rec_hw_window", Some(window))?,
                threshold: meta["hw_route_min"].as_f64().unwrap_or(0.5) as f32,
            })
        } else {
            None
        };
        let first = Engine {
            handwriting,
            rot_gate: self.rot_gate,
            rot_cls: if self.rot_gate {
                optional("rotcls.onnx")?
            } else {
                None
            },
            tables: table::Reader::load(dir, &meta, &common)?,
            linear_thumbs: meta["order_thumbs_interp"] == "linear",
            det: model(dir, "det.onnx", &common)?,
            base,
            order: model(dir, "order.onnx", &common)?,
            orient: optional("orient.onnx")?,
            groups,
            script,
            script_groups,
            math: if self.math {
                math::MathReader::load(dir, &common)?
            } else {
                None
            },
            long_side: size("det_long_side", None)?,
            rec_height,
            window,
            keep_furniture: self.keep_furniture,
            table_heads: self.table_heads,
        };
        let mut engines = Vec::with_capacity(self.workers);
        engines.push(first);
        for _ in 1..self.workers {
            engines.push(engines[0].new_worker(&common)?);
        }
        Ok(IndraOcr { engines, pool })
    }
}

/// A CTC line recognizer and its vocabulary.
#[derive(Debug)]
struct Recognizer {
    model: OrtInfer,
    vocab: Arc<[String]>,
    /// The vocabulary reads Hangul as jamo, composed back into syllables.
    jamo: bool,
    logits: bool,
    scale: f64,
    lm: Option<Arc<Lm>>,
}

impl Recognizer {
    fn new_worker(&self, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
        Ok(Self {
            model: reload_model(&self.model, common)?,
            vocab: Arc::clone(&self.vocab),
            jamo: self.jamo,
            logits: self.logits,
            scale: self.scale,
            lm: self.lm.clone(),
        })
    }
}

/// A recognizer's language model and when to use it.
#[derive(Debug)]
struct Lm {
    model: lm::NgramLm,
    /// Lines under this confidence are read by beam search.
    gate: f64,
    weights: lm::Weights,
}

/// The Indra OCR pipeline. Build it with [`IndraOcrBuilder`].
#[derive(Debug)]
pub struct IndraOcr {
    engines: Vec<Engine>,
    pool: Option<rayon::ThreadPool>,
}

/// One worker's ONNX sessions and shared recognition data.
#[derive(Debug)]
struct Handwriting {
    classifier: OrtInfer,
    reader: Recognizer,
    height: usize,
    window: usize,
    threshold: f32,
}

#[derive(Debug)]
struct Engine {
    rot_gate: bool,
    rot_cls: Option<OrtInfer>,
    handwriting: Option<Handwriting>,
    linear_thumbs: bool,
    tables: table::Reader,
    det: OrtInfer,
    /// `rec.onnx`: Latin, Cyrillic and Greek, and every line no group
    /// recognizer reads.
    base: Recognizer,
    order: OrtInfer,
    orient: Option<OrtInfer>,
    /// The script groups' recognizers.
    groups: Vec<(String, Recognizer)>,
    script: Option<OrtInfer>,
    script_groups: Vec<String>,
    math: Option<math::MathReader>,
    long_side: usize,
    rec_height: usize,
    /// `rec.onnx` reads this many line bands: the line and the page above
    /// and below it.
    window: usize,
    keep_furniture: bool,
    table_heads: bool,
}

/// One recognized line.
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct IndraLine {
    /// `[x0, y0, x1, y1]` in pixels of the upright page.
    pub bbox: [f32; 4],
    /// The line's text; empty when the recognizer was not confident.
    pub text: String,
    /// Mean CTC peak probability (1.0 for a math reading).
    pub confidence: f32,
}

/// One layout block.
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct IndraBlock {
    /// The block class: `Text`, `Section-Header`, `Page-Header`,
    /// `Page-Footer`, `List-Group`, `Table`, `Caption`, `Footnote`,
    /// `Table-Of-Contents` or `Form`.
    pub label: String,
    /// `[x0, y0, x1, y1]` in pixels of the upright page: the union of the
    /// block's lines, or on a straightened page that union's rectangle
    /// mapped back across the skew (as the reference does), which can be
    /// slightly larger than the union of the mapped line boxes.
    pub bbox: [f32; 4],
    /// The block's lines, newline-joined.
    pub text: String,
    /// The table HTML of a table block.
    #[serde(skip)]
    html: Option<String>,
}

/// One page read by [`IndraOcr`].
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct IndraPage {
    /// Position of the page in the [`IndraOcr::predict`] batch.
    pub index: usize,
    /// Width of the upright page the boxes are in.
    pub width: u32,
    /// Height of the upright page the boxes are in.
    pub height: u32,
    /// Degrees counter-clockwise the input was turned (0, 90, 180 or 270);
    /// the page was turned upright before reading.
    pub rotation: u32,
    /// Degrees of tilt straightened before reading; boxes are mapped back
    /// to the page before the straightening.
    pub skew: f32,
    /// The page is set in vertical columns (Chinese, Japanese): it was read
    /// turned a quarter turn, each column a line, and its boxes are on the
    /// page as it is ([`rotation`](Self::rotation) stays 0).
    pub vertical: bool,
    /// Lines in reading order.
    pub lines: Vec<IndraLine>,
    /// Layout blocks in reading order (empty for a page with fewer than two
    /// lines).
    pub blocks: Vec<IndraBlock>,
    /// Headings, paragraphs, lists, and tables as HTML. Page headers and
    /// footers are left out unless [`IndraOcrBuilder::keep_furniture`].
    pub markdown: String,
}

impl IndraBlock {
    fn canonical_label(&self) -> &str {
        match self.label.as_str() {
            "Text" => "text",
            "Section-Header" => "paragraph_title",
            "Page-Header" => "header",
            "Page-Footer" => "footer",
            "List-Group" => "list",
            "Table" => "table",
            "Caption" => "figure_table_chart_title",
            "Footnote" => "footnote",
            "Table-Of-Contents" => "content",
            other => other,
        }
    }
}

impl IndraPage {
    /// Export layout blocks (or individual lines on a sparse page) as DocLang.
    pub fn to_doclang(&self) -> String {
        let mut xml = String::from("<doclang>");
        let mut push = |label: &str, bbox, text: &str| {
            crate::domain::doclang::push_block(
                &mut xml,
                label,
                crate::domain::doclang::normalize(bbox, self.width, self.height),
                text,
            )
        };
        if self.blocks.is_empty() {
            for line in &self.lines {
                push("text", line.bbox, &line.text);
            }
        } else {
            for block in &self.blocks {
                push(
                    block.canonical_label(),
                    block.bbox,
                    block.html.as_deref().unwrap_or(&block.text),
                );
            }
        }
        xml.push_str("</doclang>");
        xml
    }

    /// Exports this page in the shared page JSON format
    /// (`docs/page-format.md`) with `pipeline` `"indra"`.
    ///
    /// Block labels map onto the canonical vocabulary (`Section-Header` →
    /// `paragraph_title`, `Page-Header` → `header`, `Page-Footer` →
    /// `footer`, `List-Group` → `list`, `Caption` →
    /// `figure_table_chart_title`, `Table-Of-Contents` → `content`), with
    /// the original label in `label`; `Form` passes through. Table blocks
    /// carry their HTML. Boxes are in the upright page, whose size is
    /// `page.width` and `page.height`, and `page.angle` is
    /// [`rotation`](Self::rotation) when the page was turned.
    pub fn to_json(&self) -> serde_json::Value {
        let blocks: Vec<_> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(i, block)| {
                let canonical = block.canonical_label();
                let mut value = serde_json::json!({
                    "type": canonical,
                    // Boxes are rounded to 0.1 px; widen without float noise.
                    "bbox": block.bbox.map(|v| (v as f64 * 10.0).round() / 10.0),
                    "order": i + 1,
                    "confidence": null,
                    "angle": null,
                    "content": block.html.as_deref().unwrap_or(&block.text),
                });
                if !block.label.eq_ignore_ascii_case(canonical) {
                    value["label"] = serde_json::Value::String(block.label.clone());
                }
                value
            })
            .collect();
        serde_json::json!({
            "version": 1,
            "pipeline": "indra",
            "page": {
                "index": self.index,
                "width": self.width,
                "height": self.height,
                "angle": (self.rotation != 0).then_some(self.rotation),
            },
            "blocks": blocks,
            "markdown": self.markdown,
            "raw_output": null,
            "diagnostics": [],
        })
    }
}

impl IndraOcr {
    /// Reads pages; one [`IndraPage`] per image, in input order. An empty
    /// image is an [`OCRError::InvalidInput`].
    /// With multiple workers, pages are assigned as engines become free;
    /// results (or the first page error) are returned in input order.
    pub fn predict(&self, images: &[RgbImage]) -> Result<Vec<IndraPage>, OCRError> {
        if let Some(i) = images
            .iter()
            .position(|im| im.width() == 0 || im.height() == 0)
        {
            return Err(OCRError::invalid_input(format!(
                "image {i} has no pixels ({}x{})",
                images[i].width(),
                images[i].height()
            )));
        }
        let read = |engine: &Engine, index: usize| {
            let mut page = engine.read_page(cv::rgb_to_gray(&images[index]))?;
            page.index = index;
            Ok(page)
        };
        let Some(pool) = &self.pool else {
            return (0..images.len())
                .map(|index| read(&self.engines[0], index))
                .collect();
        };
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let next = AtomicUsize::new(self.engines.len());
        // One loop per engine. Nested Rayon image processing stays in this
        // pool, and never creates an additional global preprocessing pool.
        let mut results: Vec<_> = pool
            .broadcast(|worker| {
                let engine = &self.engines[worker.index()];
                let mut results = Vec::new();
                // Give each engine its first page before taking more work.
                // A batch of at least N pages therefore warms every engine.
                let mut index = worker.index();
                while index < images.len() {
                    results.push((index, read(engine, index)));
                    index = next.fetch_add(1, Ordering::Relaxed);
                }
                results
            })
            .into_iter()
            .flatten()
            .collect();
        results.sort_unstable_by_key(|(index, _)| *index);
        results.into_iter().map(|(_, result)| result).collect()
    }
}

impl Engine {
    fn new_worker(&self, common: &ModelInferenceConfig) -> Result<Self, OCRError> {
        let optional =
            |model: &Option<OrtInfer>| model.as_ref().map(|m| reload_model(m, common)).transpose();
        Ok(Self {
            rot_gate: self.rot_gate,
            rot_cls: optional(&self.rot_cls)?,
            handwriting: self
                .handwriting
                .as_ref()
                .map(|hw| {
                    Ok::<_, OCRError>(Handwriting {
                        classifier: reload_model(&hw.classifier, common)?,
                        reader: hw.reader.new_worker(common)?,
                        ..*hw
                    })
                })
                .transpose()?,
            linear_thumbs: self.linear_thumbs,
            tables: self.tables.new_worker(common)?,
            det: reload_model(&self.det, common)?,
            base: self.base.new_worker(common)?,
            order: reload_model(&self.order, common)?,
            orient: optional(&self.orient)?,
            groups: self
                .groups
                .iter()
                .map(|(name, rec)| Ok((name.clone(), rec.new_worker(common)?)))
                .collect::<Result<_, OCRError>>()?,
            script: optional(&self.script)?,
            script_groups: self.script_groups.clone(),
            math: self
                .math
                .as_ref()
                .map(|m| m.new_worker(common))
                .transpose()?,
            long_side: self.long_side,
            rec_height: self.rec_height,
            window: self.window,
            keep_furniture: self.keep_furniture,
            table_heads: self.table_heads,
        })
    }

    fn read_page(&self, gray: GrayImage) -> Result<IndraPage, OCRError> {
        let small = preview(&gray);
        let a = estimate_skew(&small);
        // The orientation model reads the page straightened by its row
        // angle (a tilted page could read as turned).
        let p = if a.abs() >= DESKEW_MIN {
            self.orientation(&cv::rotate(&small, a, true))?
        } else {
            self.orientation(&small)?
        };
        let k = self.choose_turn(&gray, &small, a, &p)?;
        let vertical = k == VERTICAL;
        // Quarter turns clockwise to read the page in: a vertical page
        // turns a quarter counter-clockwise, so its columns become lines,
        // the first (right) column on top.
        let turns = if vertical { 3 } else { k % 4 };
        // A half turn keeps the rows, so the angle stands; after a quarter
        // turn the rows were columns, so it is measured again.
        let mut skew = if turns % 2 == 1 {
            estimate_skew(&cv::rot90_cw(&small, turns))
        } else {
            a
        };
        let gray = if turns == 0 {
            gray
        } else {
            cv::rot90_cw(&gray, turns)
        };
        let gray = if skew.abs() >= DESKEW_MIN {
            cv::rotate(&gray, skew, true)
        } else {
            skew = 0.0;
            gray
        };
        let mut detection = self.detect(&gray)?;
        let mut boxes = std::mem::take(&mut detection.boxes);
        let mut lines = self.recognize(&gray, &boxes, vertical)?;
        if self.rot_gate && !vertical && !boxes.is_empty() {
            rotated::read(self, &gray, &mut boxes, &mut lines, &detection)?;
        }
        let mut page = self.assemble(&gray, boxes, lines, vertical)?;
        page.rotation = if vertical { 0 } else { 90 * turns };
        page.skew = ((skew * 100.0).round_ties_even() / 100.0) as f32;
        if skew == 0.0 && !vertical {
            return Ok(page);
        }
        let (w, h) = gray.dimensions();
        let inverse = (skew != 0.0)
            .then(|| cv::rotation_matrix(f64::from(w) / 2.0, f64::from(h) / 2.0, -skew));
        let boxes = page
            .lines
            .iter_mut()
            .map(|l| &mut l.bbox)
            .chain(page.blocks.iter_mut().map(|b| &mut b.bbox));
        for bbox in boxes {
            if let Some(m) = &inverse {
                *bbox = unrotate_box(*bbox, m, (w, h));
            }
            if vertical {
                // Undo the quarter turn: (x, y) -> (H - y, x) in the reading frame.
                let [x0, y0, x1, y1] = *bbox;
                let width = f64::from(h);
                *bbox = [
                    (width - f64::from(y1)) as f32,
                    x0,
                    (width - f64::from(y0)) as f32,
                    x1,
                ];
            }
        }
        if vertical {
            (page.width, page.height) = (gray.height(), gray.width());
            page.vertical = true;
        }
        Ok(page)
    }

    /// Quarter turns (counter-clockwise) the page content is turned by, or
    /// [`VERTICAL`] for a page set in vertical columns.
    fn orientation(&self, gray: &GrayImage) -> Result<Vec<f32>, OCRError> {
        let Some(orient) = &self.orient else {
            return Ok(Vec::new());
        };
        let small = thumbnail(gray, ORIENT_SIDE as f64);
        let sw = small.width() as usize;
        let mut x = vec![0f32; ORIENT_SIDE * ORIENT_SIDE];
        for (y, row) in small.as_raw().chunks_exact(sw).enumerate() {
            for (o, &v) in x[y * ORIENT_SIDE..].iter_mut().zip(row) {
                *o = 1.0 - v as f32 / 255.0;
            }
        }
        let p = run(
            orient,
            ort::inputs!["x" => Tensor::from_array(([1, 1, ORIENT_SIDE, ORIENT_SIDE], x)).map_err(input_error)?],
            |o| Ok(o["p"].try_extract_tensor::<f32>()?.1.to_vec()),
        )?;
        Ok(p)
    }

    /// Check uncertain sideways pages and predicted half turns against
    /// recognition confidence on up to eight long lines per direction.
    fn choose_turn(
        &self,
        gray: &GrayImage,
        small: &GrayImage,
        a: f64,
        p: &[f32],
    ) -> Result<u32, OCRError> {
        if p.is_empty() {
            return Ok(0);
        }
        let k = argmax(p);
        let confident = p[k] > ORIENT_MIN;
        if confident && k != 2 {
            return Ok(k as u32);
        }
        let prob = |i: usize| p.get(i).copied().unwrap_or_default();
        if !confident && prob(1) + prob(3) + prob(4) < 0.8 {
            return Ok(0);
        }
        fn deskew(g: &GrayImage, angle: f64) -> Cow<'_, GrayImage> {
            if angle.abs() >= DESKEW_MIN {
                Cow::Owned(cv::rotate(g, angle, true))
            } else {
                Cow::Borrowed(g)
            }
        }
        let longest = |img: &GrayImage| -> Result<_, OCRError> {
            let mut boxes = self.detect(img)?.boxes;
            boxes.sort_by(|a, b| (b[2] - b[0]).total_cmp(&(a[2] - a[0])));
            boxes.truncate(8);
            Ok(boxes)
        };
        let score = |img: &GrayImage, b: &[[f32; 5]]| -> Result<f64, OCRError> {
            Ok(self
                .recognize(img, b, false)?
                .iter()
                .map(|l| l.conf)
                .sum::<f64>()
                / b.len().max(1) as f64)
        };
        let up = deskew(gray, a);
        let initial = score(&up, &longest(&up)?)?;
        if confident {
            let down = cv::rot90_cw(gray, 2);
            let down = deskew(&down, a);
            return Ok(if score(&down, &longest(&down)?)? > initial {
                2
            } else {
                0
            });
        }
        let ccw = cv::rot90_cw(gray, 3);
        let ccw = deskew(&ccw, estimate_skew(&cv::rot90_cw(small, 3)));
        let mut b = longest(&ccw)?;
        let left = score(&ccw, &b)?;
        let (w, h) = (ccw.width() as f32, ccw.height() as f32);
        for r in &mut b {
            *r = [w - r[2], h - r[3], w - r[0], h - r[1], r[4]];
        }
        let right = score(&cv::rot90_cw(&ccw, 2), &b)?;
        Ok([0, 1, if prob(4) > prob(3) { VERTICAL } else { 3 }][argmax(&[initial, right, left])])
    }

    fn detect_at(&self, gray: &GrayImage, long_side: usize) -> Result<detect::Pass, OCRError> {
        let (x, h, w, scale) = detect::page_to_input(gray, long_side);
        let preview = self.rot_gate.then(|| {
            let [nw, nh] = [gray.width(), gray.height()]
                .map(|d| (d as f64 * scale).round_ties_even().max(1.) as u32);
            GrayImage::from_fn(nw, nh, |i, j| {
                image::Luma([(255. * (1. - x[j as usize * w + i as usize])) as u8])
            })
        });
        run(
            &self.det,
            ort::inputs!["x" => Tensor::from_array(([1, 1, h, w], x)).map_err(input_error)?],
            |o| {
                let (shape, out) = o["out"].try_extract_tensor::<f32>()?;
                let (h, w) = (shape[2] as usize, shape[3] as usize);
                let region = (gray.width().max(gray.height()) > 4096).then(|| {
                    GrayImage::from_fn(w as u32, h as u32, |x, y| {
                        image::Luma([u8::from(
                            out[y as usize * w + x as usize] > (0.15f32 / 0.85).ln(),
                        )])
                    })
                });
                Ok(detect::Pass {
                    boxes: detect::decode(out, h, w),
                    scale,
                    region,
                    preview,
                })
            },
        )
    }

    /// Line boxes `[x0, y0, x1, y1, score]` in page pixels.
    fn detect(&self, gray: &GrayImage) -> Result<detect::Pass, OCRError> {
        let mut pass = self.detect_at(gray, self.long_side)?;
        let boxes = &pass.boxes;
        if boxes.len() >= 8 {
            let mut heights: Vec<f32> = boxes.iter().map(|b| b[3] - b[1]).collect();
            let med_h = order::median_f32(&mut heights);
            if med_h < ADAPTIVE_MIN_H {
                let target = (self.long_side as f32 * ADAPTIVE_TARGET_H / med_h.max(1.0)) as f64;
                let ls = (target.min(ADAPTIVE_MAX_SIDE as f64) as usize) / 32 * 32;
                if ls > self.long_side {
                    pass = self.detect_at(gray, ls)?;
                }
            }
        }
        let (w, h) = (gray.width() as f32, gray.height() as f32);
        let scale = pass.scale;
        let boxes = &mut pass.boxes;
        let mut s = scale as f32;
        if let Some(region) = pass.region.take()
            && boxes.len() >= 8
            && order::median_f32(&mut boxes.iter().map(|b| b[3] - b[1]).collect::<Vec<_>>())
                < ADAPTIVE_MIN_H
        {
            *boxes = detect::tiles(self, gray, &region, scale)?;
            s = 1.;
        }
        for b in boxes {
            b[0] = (b[0] / s).clamp(0.0, w);
            b[1] = (b[1] / s).clamp(0.0, h);
            b[2] = (b[2] / s).clamp(0.0, w);
            b[3] = (b[3] / s).clamp(0.0, h);
        }
        Ok(pass)
    }

    /// Text, confidence and tokens per line; each token's x is its CTC peak
    /// mapped back through the crop. Each line goes to the recognizer of
    /// its script group (every line of a vertical page to the CJK one); a
    /// line the script classifier is unsure of is also read by `rec.onnx`,
    /// and the more confident reading wins. A line under `MIN_CONF` comes
    /// back empty.
    fn recognize(
        &self,
        gray: &GrayImage,
        boxes: &[[f32; 5]],
        vertical: bool,
    ) -> Result<Vec<LineText>, OCRError> {
        let height = self.rec_height;
        let b4 = |b: &[f32; 5]| [b[0], b[1], b[2], b[3]];
        // Light-on-dark is decided once per line box, for every crop.
        let crops: Vec<_> = boxes
            .par_iter()
            .map(|b| {
                let b = b4(b);
                recognize::crop_line(gray, b, height, 1, recognize::is_dark_line(gray, b))
            })
            .collect();
        let n = crops.len();
        let cjk = self.groups.iter().find(|(name, _)| name == "cjk");
        let mut routes: Vec<(&Recognizer, Vec<usize>)> = if vertical && let Some((_, rec)) = cjk {
            vec![(rec, (0..n).collect())]
        } else if let Some(script) = &self.script
            && n > 0
        {
            let (route, sure) = self.line_groups(script, &crops)?;
            let base = (0..n).filter(|&j| route[j].is_none() || !sure[j]).collect();
            let mut routes = vec![(&self.base, base)];
            for (g, (_, rec)) in self.groups.iter().enumerate() {
                routes.push((rec, (0..n).filter(|&j| route[j] == Some(g)).collect()));
            }
            routes
        } else {
            vec![(&self.base, (0..n).collect())]
        };
        if let Some(hw) = &self.handwriting
            && !vertical
            && !routes[0].1.is_empty()
        {
            // classify scatters width-batched probabilities back to original crop indices.
            let probs = recognize::classify(&hw.classifier, &crops, &routes[0].1, height)?;
            let (moved, printed) = routes[0]
                .1
                .iter()
                .copied()
                .partition(|&j| probs[j] >= hw.threshold);
            routes[0].1 = printed;
            routes.push((&hw.reader, moved));
        }
        let mut out = vec![LineText::default(); n];
        let mut best_conf = vec![-1.0; n];
        for (rec, sel) in routes {
            let hw = self
                .handwriting
                .as_ref()
                .filter(|hw| std::ptr::eq(rec, &hw.reader));
            let char_tokens = hw.is_none() && !std::ptr::eq(rec, &self.base);
            let height = hw.map_or(height, |h| h.height);
            let window = hw.map_or(if char_tokens { 1 } else { self.window }, |h| h.window);
            let widths: Vec<usize> = sel
                .iter()
                .map(|&j| {
                    if height != self.rec_height {
                        recognize::line_width(b4(&boxes[j]), height)
                    } else {
                        crops[j].width
                    }
                })
                .collect();
            for part in recognize::width_batches(&widths, REC_BATCH, 1.3, 64 * 640) {
                let idx: Vec<usize> = part.iter().map(|&i| sel[i]).collect();
                // A taller window changes both crop bounds and resize rounding.
                let tall = (window > 1 || height != self.rec_height).then(|| {
                    idx.par_iter()
                        .map(|&j| {
                            recognize::crop_line(gray, b4(&boxes[j]), height, window, crops[j].dark)
                        })
                        .collect::<Vec<_>>()
                });
                let batch: Vec<_> = match &tall {
                    Some(crops) => crops.iter().collect(),
                    None => idx.iter().map(|&j| &crops[j]).collect(),
                };
                let (wm, inputs) = recognize::scaled_inputs(&batch, height * window, rec.scale)?;
                let (t_len, reads) = ctc::read(rec, inputs)?;
                let stride = wm as f64 / t_len.max(1) as f64;
                for (k, (((line_ids, keep, line_conf), &j), crop)) in
                    reads.into_iter().zip(&idx).zip(batch).enumerate()
                {
                    let [x0, y0, x1, _] =
                        [boxes[j][0], boxes[j][1], boxes[j][2], boxes[j][3]].map(f64::from);
                    let h = (boxes[j][3] as f64 - y0).max(1.0);
                    let ix0 = (x0 - recognize::PAD_X * h).floor();
                    let cw = (x1 + recognize::PAD_X * h).ceil() - ix0;
                    // Match the single-band positions used by the new table reader.
                    // Preserve the tall-window correction for legacy graphs.
                    let f = if rec.logits {
                        cw / (widths[part[k]] as f64 * rec.scale)
                    } else {
                        cw / crop.width as f64
                    };
                    if line_conf <= best_conf[j] {
                        continue;
                    }
                    best_conf[j] = line_conf;
                    // An id past the vocabulary means meta.json does not
                    // belong to this recognizer.
                    let tokens: Vec<Token> = line_ids
                        .iter()
                        .zip(&keep)
                        .map(|(&id, &t)| {
                            let text = usize::try_from(id - 1)
                                .ok()
                                .and_then(|i| rec.vocab.get(i))
                                .ok_or_else(|| {
                                    OCRError::config_error(format!(
                                        "{}: token id {id} is outside its {}-entry vocabulary",
                                        rec.model.model_name(),
                                        rec.vocab.len()
                                    ))
                                })?;
                            Ok(Token {
                                original: None,
                                text: text.clone(),
                                x: ix0 + (t as f64 + 0.5) * stride * f,
                            })
                        })
                        .collect::<Result<_, OCRError>>()?;
                    out[j] = if line_conf >= MIN_CONF {
                        let text = if char_tokens {
                            let text: String = tokens.iter().map(|t| t.text.as_str()).collect();
                            if rec.jamo { text.nfc().collect() } else { text }
                        } else {
                            recognize::join_tokens(
                                &tokens.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(),
                            )
                        };
                        LineText {
                            text,
                            draft: None,
                            conf: line_conf,
                            tokens,
                            char_tokens,
                        }
                    } else {
                        LineText {
                            conf: line_conf,
                            char_tokens,
                            ..LineText::default()
                        }
                    };
                }
            }
        }
        if let Some(math) = &self.math
            && !crops.is_empty()
        {
            math.apply(gray, boxes, &mut out, &crops, height, vertical)?;
        }
        Ok(out)
    }

    /// Per line crop, the script group whose recognizer reads it (`None`:
    /// `rec.onnx`), and whether the script classifier is sure of it. An
    /// older `script.onnx` has one output: the chance of Chinese characters.
    fn line_groups(
        &self,
        script: &OrtInfer,
        crops: &[Crop],
    ) -> Result<(Vec<Option<usize>>, Vec<bool>), OCRError> {
        let height = self.rec_height;
        let mut route = vec![None; crops.len()];
        let mut sure = vec![true; crops.len()];
        for idx in recognize::line_batches(crops) {
            let batch: Vec<&Crop> = idx.iter().map(|&j| &crops[j]).collect();
            let (_, inputs) = recognize::batch_inputs(&batch, height)?;
            let (p, classes) = run(script, inputs, |o| {
                let (shape, p) = o["p"].try_extract_tensor::<f32>()?;
                Ok((p.to_vec(), shape.get(1).map(|&c| c as usize)))
            })?;
            for (k, &j) in idx.iter().enumerate() {
                let (name, pk) = match classes {
                    None => {
                        let pc = p[k];
                        (if pc > 0.5 { "cjk" } else { "base" }, pc.max(1.0 - pc))
                    }
                    Some(c) => {
                        let row = &p[k * c..(k + 1) * c];
                        let g = argmax(row);
                        let name = self.script_groups.get(g).ok_or_else(|| {
                            OCRError::config_error(format!(
                                "script.onnx has {c} classes; meta.json script_groups names {}",
                                self.script_groups.len()
                            ))
                        })?;
                        (name.as_str(), row[g])
                    }
                };
                route[j] = self.groups.iter().position(|(g, _)| g == name);
                sure[j] = pk > ROUTE_SURE;
            }
        }
        Ok((route, sure))
    }

    /// Lines split at wide gaps, tidied, reading order, layout blocks and
    /// Markdown. A right-to-left page reads its lines right to left, and
    /// its reading order and Markdown work on the page mirrored left to
    /// right, so the first column is the right one.
    fn assemble(
        &self,
        gray: &GrayImage,
        boxes: Vec<[f32; 5]>,
        lines: Vec<LineText>,
        vertical: bool,
    ) -> Result<IndraPage, OCRError> {
        let (pw, ph) = gray.dimensions();
        let boxes: Vec<[f32; 4]> = boxes.iter().map(|b| [b[0], b[1], b[2], b[3]]).collect();
        let (letters, n_rtl) = lines
            .iter()
            .flat_map(|l| l.text.chars())
            .filter(|&c| rtl::is_letter(c))
            .fold((0, 0), |(n, r), c| (n + 1, r + rtl::is_rtl(c) as usize));
        let page_rtl = n_rtl > letters - n_rtl;
        let width = pw as f32;
        let geo = |b: [f32; 4]| {
            if page_rtl {
                [width - b[2], b[1], width - b[0], b[3]]
            } else {
                b
            }
        };
        let cuts = recognize::gutter_cuts(&boxes, &lines);
        let (nb, nl) = boxes
            .iter()
            .zip(&lines)
            .zip(&cuts)
            .flat_map(|((&b, line), at)| recognize::split_line(b, line, SPLIT_GAP, at, page_rtl))
            .unzip();
        let space = self.base.vocab.iter().any(|c| c == " ");
        let (mut boxes, mut lines) = recognize::tidy_lines(nb, nl, page_rtl, space);
        let mut texts: Vec<String> = lines.iter().map(|l| l.order_text(page_rtl)).collect();
        let round1 = |v: f32| ((v as f64 * 10.0).round_ties_even() / 10.0) as f32;
        let page_line = |bbox: [f32; 4], line: &LineText| IndraLine {
            bbox: bbox.map(round1),
            text: line.text.clone(),
            confidence: ((line.conf * 1e4).round_ties_even() / 1e4) as f32,
        };
        let mut page = IndraPage {
            index: 0,
            width: pw,
            height: ph,
            rotation: 0,
            skew: 0.0,
            vertical: false,
            lines: Vec::new(),
            blocks: Vec::new(),
            markdown: String::new(),
        };
        if boxes.len() < 2 {
            page.lines = boxes
                .iter()
                .zip(&lines)
                .map(|(&b, line)| page_line(b, line))
                .collect();
            page.markdown = page
                .lines
                .iter()
                .map(|l| l.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            return Ok(page);
        }
        let mut geo_boxes: Vec<[f32; 4]> = boxes.iter().map(|&b| geo(b)).collect();
        let decode_order = !vertical;
        let mut layout = self.layout(&geo_boxes, &texts, gray, &boxes, decode_order)?;
        // Some accepted math readings no longer pass the gate inside a table.
        let mut restored = false;
        for (line, row) in lines
            .iter_mut()
            .zip(layout.cls.as_chunks::<{ order::BLOCK_CLASSES.len() }>().0)
        {
            if argmax(row) == layout::TABLE
                && let Some(original) = line.draft.take()
            {
                *line = *original;
                restored = true;
            }
        }
        if restored {
            texts = lines.iter().map(|l| l.order_text(page_rtl)).collect();
            drop(layout);
            layout = self.layout(&geo_boxes, &texts, gray, &boxes, decode_order)?;
        }
        let n = boxes.len();
        let blocks = if vertical {
            // The order model saw no vertical pages: turned, their columns
            // of short lines look like one table read row by row. Blocks and
            // order come from XY-cut instead, without grid classes.
            let blocks = order::xycut_blocks(&boxes);
            let nc = order::BLOCK_CLASSES.len();
            for row in layout.cls.chunks_exact_mut(nc) {
                for c in order::GRID_CLASSES {
                    row[c] = -1e4;
                }
            }
            layout.order = blocks.concat();
            layout.tab = None;
            blocks
        } else {
            if layout.tab.is_some() {
                // The table heads learned one line per cell, but the detector
                // can join cells: split table lines into cells, then run the
                // order model again.
                let nc = order::BLOCK_CLASSES.len();
                let is_table: Vec<bool> = layout
                    .cls
                    .chunks_exact(nc)
                    .map(|row| argmax(row) == layout::TABLE)
                    .collect();
                if is_table.contains(&true) {
                    let (nb, nl): (Vec<_>, Vec<_>) = boxes
                        .iter()
                        .zip(&lines)
                        .zip(is_table)
                        .flat_map(|((&b, line), table)| {
                            if table {
                                recognize::split_line(b, line, CELL_GAP, &[], page_rtl)
                            } else {
                                vec![(b, line.clone())]
                            }
                        })
                        .unzip();
                    if nb.len() != n {
                        (boxes, lines) = (nb, nl);
                        texts = lines.iter().map(|l| l.order_text(page_rtl)).collect();
                        geo_boxes = boxes.iter().map(|&b| geo(b)).collect();
                        drop(layout);
                        layout = self.layout(&geo_boxes, &texts, gray, &boxes, true)?;
                    }
                }
            }
            layout::split_blocks(
                &layout.order,
                &order::Square {
                    n: boxes.len(),
                    data: &layout.same,
                },
            )
        };
        page.lines = layout
            .order
            .iter()
            .map(|&i| page_line(boxes[i], &lines[i]))
            .collect();
        let order_texts = texts;
        // Only spliced formulas need a separate set of display strings.
        let texts: Cow<'_, [String]> = if lines.iter().zip(&order_texts).any(|(l, t)| l.text != *t)
        {
            Cow::Owned(lines.iter().map(|l| l.text.clone()).collect())
        } else {
            Cow::Borrowed(&order_texts)
        };
        // Inside tables, cells split at smaller gaps.
        let cells = |i: usize| {
            recognize::split_line(boxes[i], &lines[i], CELL_GAP, &[], page_rtl)
                .into_iter()
                .map(|(bx, line)| (geo(bx), line.text))
                .collect()
        };
        let mut blocks = layout::page_blocks(
            &geo_boxes,
            &texts,
            &layout,
            blocks,
            self.keep_furniture,
            cells,
        );
        let table_count = blocks.iter().filter(|b| b.class == layout::TABLE).count();
        for block in blocks.iter_mut().filter(|b| b.class == layout::TABLE) {
            let ids = &block.lines;
            let learned = self.tables.read(gray, &boxes, &lines, ids, page_rtl)?;
            if let Some(verifier) = &self.tables.verifier
                && verifier.reject(&table::Candidate {
                    gray,
                    boxes: &geo_boxes,
                    img_bbox: layout::bounds(ids, &boxes),
                    ids,
                    texts: &order_texts,
                    layout: &layout,
                    table_count,
                    html: learned
                        .as_deref()
                        .or(block.markdown.as_deref())
                        .unwrap_or_default(),
                    learned: learned.is_some(),
                })
            {
                for &i in ids {
                    layout.cls[i * order::BLOCK_CLASSES.len() + layout::TABLE] = -1e4;
                }
                *block = layout::page_blocks(
                    &geo_boxes,
                    &texts,
                    &layout,
                    vec![ids.clone()],
                    self.keep_furniture,
                    cells,
                )
                .remove(0);
            } else if let Some(html) = learned {
                block.markdown = Some(html.clone());
                block.html = Some(html);
            }
        }
        page.markdown = layout::page_markdown(&blocks);
        let round = |v: f32| (v as f64 * 10.0).round_ties_even() / 10.0;
        page.blocks = blocks
            .into_iter()
            .map(|block| {
                let mut bbox = layout::bounds(&block.lines, &geo_boxes).map(round);
                if page_rtl {
                    let w = pw as f64;
                    (bbox[0], bbox[2]) = (w - bbox[2], w - bbox[0]);
                }
                IndraBlock {
                    label: layout::label(block.class).to_string(),
                    bbox: bbox.map(|v| round1(v as f32)),
                    text: block
                        .lines
                        .iter()
                        .map(|&i| texts[i].as_str())
                        .collect::<Vec<_>>()
                        .join("\n"),
                    html: block.html,
                }
            })
            .collect();
        Ok(page)
    }
}

/// The order model's reading of a page's lines.
struct Layout {
    order: Vec<usize>,
    /// Block class logits, `[n, classes]`.
    cls: Vec<f32>,
    /// Same-block logits, `[n, n]`.
    same: Vec<f32>,
    /// Same row, column and cell logits, `[3, n, n]`, with the table heads.
    tab: Option<Vec<f32>>,
}

impl Engine {
    /// Runs the order model on line boxes (two or more) and decodes the
    /// reading order: blocks from the same-block head, lines inside a block
    /// by geometry, blocks by the order head.
    ///
    /// When `decode_order` is false (vertical pages whose block order comes
    /// from XY-cut), skips copying the unused `a`/`same`/`tab` heads and running
    /// `decode_blocks_order`, while still returning `cls`.
    fn layout(
        &self,
        boxes: &[[f32; 4]],
        texts: &[String],
        gray: &GrayImage,
        img_boxes: &[[f32; 4]],
        decode_order: bool,
    ) -> Result<Layout, OCRError> {
        let n = boxes.len();
        let feats = order::line_features(boxes, gray.dimensions(), texts);
        let mut inputs = ort::inputs![
            "feats" => Tensor::from_array(([1, n, order::N_FEATS], feats)).map_err(input_error)?,
            "mask" => Tensor::from_array(([1, n], vec![true; n])).map_err(input_error)?,
        ];
        if self
            .order
            .input_names_from_model()
            .iter()
            .any(|s| s == "thumbs")
        {
            let thumbs = order::thumbnails(gray, img_boxes, self.linear_thumbs);
            inputs.extend(ort::inputs![
                "thumbs"=>Tensor::from_array(([1,n,1,12,48],thumbs)).map_err(input_error)?,
                "has_img"=>Tensor::from_array(([1,n],vec![1f32;n])).map_err(input_error)?,
            ]);
        }
        let (a_val, cls_val, same_val, tab_val) = run(&self.order, inputs, |mut o| {
            let [cls] = outputs(&mut o, ["cls"])?;
            let (a, same, tab) = if decode_order {
                let [a, same] = outputs(&mut o, ["a", "same"])?;
                let tab = if self.table_heads {
                    o.remove("tab")
                } else {
                    None
                };
                (Some(a), Some(same), tab)
            } else {
                (None, None, None)
            };
            Ok((a, cls, same, tab))
        })?;
        let extract = |v: ort::value::DynValue| -> Result<Vec<f32>, OCRError> {
            v.try_extract_tensor::<f32>()
                .map(|(_, data)| data.to_vec())
                .map_err(|e| {
                    OCRError::inference_error(self.order.model_name(), "reading outputs", e)
                })
        };
        let cls = extract(cls_val)?;
        let a = a_val.map(extract).transpose()?;
        let same = same_val.map(extract).transpose()?.unwrap_or_default();
        let tab = tab_val.map(extract).transpose()?;
        if a.as_ref().is_some_and(|v| v.len() != n * n)
            || (decode_order && same.len() != n * n)
            || cls.len() != n * order::BLOCK_CLASSES.len()
            || tab.as_ref().is_some_and(|t| t.len() != 3 * n * n)
        {
            return Err(OCRError::inference_error(
                self.order.model_name(),
                "reading outputs",
                ort::Error::new("Inconsistent Indra order output shapes"),
            ));
        }
        let order = match a {
            Some(ref a) => order::decode_blocks_order(
                &order::Square { n, data: a },
                &order::Square { n, data: &same },
                boxes,
                &cls,
            ),
            None => Vec::new(),
        };
        Ok(Layout {
            order,
            cls,
            same,
            tab,
        })
    }
}

/// The first index of the largest value.
fn argmax<T: PartialOrd>(values: &[T]) -> usize {
    let mut k = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[k] {
            k = i;
        }
    }
    k
}

/// NumPy-style pairwise float32 sum for confidence and softmax.
fn pairwise(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        a.iter().fold(0.0, |s, &v| s + v)
    } else if n <= 128 {
        let mut r: [f32; 8] = a[..8].try_into().expect("8 values");
        let full = n - n % 8;
        for chunk in a[8..full].as_chunks::<8>().0 {
            for (r, v) in r.iter_mut().zip(chunk) {
                *r += v;
            }
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in &a[full..] {
            res += v;
        }
        res
    } else {
        let half = n / 2;
        let half = half - half % 8;
        pairwise(&a[..half]) + pairwise(&a[half..])
    }
}

fn mean_f32(values: &[f32]) -> f64 {
    (pairwise(values) / values.len() as f32) as f64
}

/// The page shrunk once to at most `PREVIEW_SIDE` pixels a side (area
/// averaging): the skew search and the orientation model read it instead
/// of the full scan.
fn preview(gray: &GrayImage) -> Cow<'_, GrayImage> {
    if f64::from(gray.width().max(gray.height())) <= PREVIEW_SIDE {
        Cow::Borrowed(gray)
    } else {
        Cow::Owned(thumbnail(gray, PREVIEW_SIDE))
    }
}

fn thumbnail(gray: &GrayImage, side: f64) -> GrayImage {
    let scale = side / f64::from(gray.width().max(gray.height()));
    let scaled = |v| ((f64::from(v) * scale).round_ties_even() as u32).max(1);
    cv::resize(
        gray,
        scaled(gray.width()),
        scaled(gray.height()),
        cv::Interp::Area,
    )
}

/// The ink map (255 = ink) of the page shrunk to `side` pixels a side.
fn ink_thumb(gray: &GrayImage, side: f64) -> GrayImage {
    let mut small = thumbnail(gray, side);
    for v in small.iter_mut() {
        *v = 255 - *v;
    }
    small
}

/// How sharply the horizontal ink profile changes row to row with the page
/// turned by `a` degrees: highest when the text rows are level. Integer row
/// sums keep the score exact.
fn row_sharpness(ink: &GrayImage, a: f64) -> f64 {
    let rows = cv::rotated_row_sums(ink, a);
    rows.windows(2).map(|p| (p[1] - p[0]).pow(2)).sum::<i64>() as f64
}

/// Degrees (counter-clockwise) that straighten the text rows of a page:
/// the angle whose horizontal ink profile changes most sharply row to row.
/// Searched over ±`DESKEW_MAX` in 2 degree steps on a 400 px thumbnail;
/// the two best angles and 0 are then refined in 0.5 and 0.1 degree steps
/// on an 800 px thumbnail, where small text rows are still resolved.
fn estimate_skew(gray: &GrayImage) -> f64 {
    let fine = ink_thumb(gray, 800.0);
    // A one-row thumbnail has no row profile, and a blank or flat page has
    // no rows to straighten.
    let raw = fine.as_raw();
    let mean = raw.iter().map(|&v| v as u64).sum::<u64>() as f64 / raw.len() as f64;
    if fine.height() < 2 || mean < 0.003 * 255.0 || raw.iter().all(|&v| v == raw[0]) {
        return 0.0;
    }
    // Resize the original again: the intermediate 8-bit rounding changes the coarse profile.
    let coarse = ink_thumb(gray, 400.0);
    let grid = arange(-DESKEW_MAX, DESKEW_MAX + 1e-6, 2.0);
    let scores: Vec<f64> = grid
        .par_iter()
        .map(|&a| row_sharpness(&coarse, a))
        .collect();
    let mut best: Vec<usize> = (0..grid.len()).collect();
    best.sort_by(|&i, &j| scores[i].total_cmp(&scores[j]));
    let starts = [0.0, grid[best[best.len() - 2]], grid[best[best.len() - 1]]];
    let near: Vec<f64> = starts
        .iter()
        .flat_map(|&a0| arange(a0 - 2.0, a0 + 2.0 + 1e-6, 0.5))
        .collect();
    // The 0.5 degree ranges of nearby starts overlap: each angle is scored
    // once.
    let mut angles: Vec<f64> = Vec::new();
    for &a in &near {
        if !angles.contains(&a) {
            angles.push(a);
        }
    }
    let fine_scores: Vec<f64> = angles
        .par_iter()
        .map(|&a| row_sharpness(&fine, a))
        .collect();
    let a1 = angles[argmax(&fine_scores)];
    let last = arange(a1 - 0.5, a1 + 0.5 + 1e-6, 0.1);
    let last_scores: Vec<_> = last
        .par_iter()
        .map(|&a| {
            angles
                .iter()
                .position(|&b| b == a)
                .map_or_else(|| row_sharpness(&fine, a), |i| fine_scores[i])
        })
        .collect();
    last[argmax(&last_scores)]
}

/// `numpy.arange`: values `start + i * delta` with `delta` taken from the
/// first two values, so the angles (and the deskew threshold test on them)
/// match the reference to the last bit.
fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    let delta = (start + step) - start;
    (0..n).map(|i| start + i as f64 * delta).collect()
}

/// A box on the straightened page, mapped back to the page
/// before it: the bounding box of the four mapped corners, clipped to it.
fn unrotate_box(b: [f32; 4], m: &[f64; 6], (w, h): (u32, u32)) -> [f32; 4] {
    let (w, h) = (w as f64, h as f64);
    let [x0, y0, x1, y1] = b.map(f64::from);
    let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
    let xs = corners.map(|(x, y)| m[0] * x + m[1] * y + m[2]);
    let ys = corners.map(|(x, y)| m[3] * x + m[4] * y + m[5]);
    let min = |v: [f64; 4]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |v: [f64; 4]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let r = |v: f64, hi: f64| ((v.clamp(0.0, hi) * 10.0).round_ties_even() / 10.0) as f32;
    [r(min(xs), w), r(min(ys), h), r(max(xs), w), r(max(ys), h)]
}

/// Loads one model of the folder.
fn model(dir: &Path, name: &str, common: &ModelInferenceConfig) -> Result<OrtInfer, OCRError> {
    let mut common = common.clone();
    common.model_name = Some(format!("indra {name}"));
    OrtInfer::from_config(&common, dir.join(name), None)
}

/// Creates a separate session for another worker without reloading metadata.
fn reload_model(original: &OrtInfer, common: &ModelInferenceConfig) -> Result<OrtInfer, OCRError> {
    let mut common = common.clone();
    common.model_name = Some(original.model_name().to_owned());
    OrtInfer::from_config(&common, original.model_path(), Some(original.input_name()))
}

/// A non-empty JSON array of non-empty strings (a vocabulary).
fn string_list(value: &serde_json::Value, what: &str) -> Result<Vec<String>, OCRError> {
    let list: Option<Vec<String>> = value.as_array().filter(|a| !a.is_empty()).and_then(|a| {
        a.iter()
            .map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect()
    });
    list.ok_or_else(|| {
        OCRError::config_error(format!(
            "{what} must be a non-empty list of non-empty strings"
        ))
    })
}

fn read_json(path: &Path) -> Result<serde_json::Value, OCRError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        OCRError::model_load_error(path, "cannot read", Some("check the model folder"), Some(e))
    })?;
    serde_json::from_str(&text)
        .map_err(|e| OCRError::config_error(format!("{}: {e}", path.display())))
}

type Inputs<'a> = Vec<(Cow<'a, str>, SessionInputValue<'a>)>;

/// Runs a model on named inputs and reads its outputs while the session is
/// held.
fn run<R>(
    model: &OrtInfer,
    inputs: Inputs<'_>,
    read: impl FnOnce(SessionOutputs<'_>) -> ort::Result<R>,
) -> Result<R, OCRError> {
    let mut session = model.get_session()?;
    // Keep the run options (CUDA arena shrinkage) that `OrtInfer` applies.
    let outputs = match model.run_options() {
        Some(options) => session.run_with_options(inputs, options),
        None => session.run(inputs),
    }
    .map_err(|e| OCRError::inference_error(model.model_name(), "forward pass", e))?;
    read(outputs).map_err(|e| OCRError::inference_error(model.model_name(), "reading outputs", e))
}

/// Retain named ORT buffers beyond the session lock, without copying tensor data.
fn outputs<const N: usize>(
    o: &mut SessionOutputs<'_>,
    names: [&str; N],
) -> ort::Result<[ort::value::DynValue; N]> {
    let values = names.map(|name| o.remove(name));
    if let Some(i) = values.iter().position(Option::is_none) {
        return Err(ort::Error::new(format!("missing output {}", names[i])));
    }
    Ok(values.map(|v| v.expect("all outputs present")))
}

/// Maps an input tensor that ONNX Runtime rejects to an error.
fn input_error(e: ort::Error) -> OCRError {
    OCRError::invalid_input(format!("Indra OCR model input: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doclang_uses_upright_dimensions_for_sparse_pages() {
        let page = IndraPage {
            index: 0,
            width: 100,
            height: 200,
            rotation: 90,
            skew: 0.,
            vertical: false,
            blocks: Vec::new(),
            lines: vec![IndraLine {
                bbox: [0., 0., 50., 50.],
                text: "A & B".into(),
                confidence: 1.,
            }],
            markdown: String::new(),
        };
        assert_eq!(
            page.to_doclang(),
            r#"<doclang><text><location value="0"/><location value="0"/><location value="256"/><location value="128"/>A &amp; B</text></doclang>"#
        );
    }

    /// numpy's arange makes the third fine angle around 0 read
    /// -0.30000000000000004, which passes the deskew threshold; `-0.5 + 0.2`
    /// would not.
    #[test]
    fn deskew_angles_follow_numpy_arange() {
        let angles = arange(-0.5, 0.5 + 1e-6, 0.1);
        assert_eq!(angles.len(), 11);
        assert!(angles[2].abs() >= DESKEW_MIN);
    }

    #[test]
    fn parallel_pages_match_sequential() {
        use crate::core::config::OrtExecutionProvider;

        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/datalab-to/indra-ocr-v1.1.0");
        if !dir.join("meta.json").is_file() {
            eprintln!("skipping Indra page concurrency test: local models are absent");
            return;
        }
        // A small raster page spelling TEST twice; no font or image fixture
        // dependency. Unequal sizes, rotation, a blank and a repeated page
        // make misplaced or lost results visible in a five-page batch.
        let glyphs = [
            [31u8, 4, 4, 4, 4, 4, 4],
            [31, 16, 16, 30, 16, 16, 31],
            [15, 16, 16, 14, 1, 1, 30],
            [31, 4, 4, 4, 4, 4, 4],
        ];
        let mut page = RgbImage::from_pixel(256, 160, image::Rgb([255; 3]));
        for y0 in [30, 90] {
            for (letter, rows) in glyphs.iter().enumerate() {
                for (row, bits) in rows.iter().enumerate() {
                    for col in 0..5 {
                        if bits & (1 << (4 - col)) != 0 {
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    page.put_pixel(
                                        24 + letter as u32 * 28 + col * 4 + dx,
                                        y0 + row as u32 * 4 + dy,
                                        image::Rgb([0; 3]),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let images = vec![
            page.clone(),
            image::imageops::rotate90(&page),
            RgbImage::from_pixel(192, 128, image::Rgb([255; 3])),
            page.clone(),
            image::imageops::rotate180(&page),
        ];
        let cpu = OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU]);
        let serial = IndraOcrBuilder::new(&dir)
            .ort_session(cpu.clone().with_intra_threads(1).with_inter_threads(1))
            .build()
            .unwrap();
        let expected = serial.predict(&images).unwrap();
        drop(serial);
        let parallel = IndraOcrBuilder::new(&dir)
            .workers(3)
            .ort_session(cpu)
            .build()
            .unwrap();
        for _ in 0..2 {
            let actual = parallel.predict(&images).unwrap();
            // Serialize all public fields, including lines and confidences;
            // the shared export additionally checks the private table HTML.
            assert_eq!(
                serde_json::to_value(&actual).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
            for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.index, index);
                assert_eq!(a.to_json(), e.to_json());
            }
        }
    }
}
