//! PP-DocLayoutV4: the V3 detector trunk without the mask branch, regressing
//! quadrilaterals, ordering regions with successor and relative-order heads
//! (D²RO), and predicting page deformation.
//!
//! Ported from PaddleX 3.8 `object_detection/modeling/pp_doclayout_v4.py` and
//! `layout_analysis/processors.py` (Copyright PaddlePaddle Authors,
//! Apache-2.0), cross-checked with `transformers`' `modeling_pp_doclayout_v4.py`.

use super::config::PpDocLayoutV4Config;
use super::d2ro::reading_order_ranks;
use super::dw_conv2d::FastConv2d;
use super::err::infer_err;
use super::model::{Detection, Detector, TrunkOutput};
use super::processing::{PreprocessedImage, preprocess};
use crate::error::Error;
use crate::geometry::{BoundingBox, Point};
use crate::pipeline::geometry::layout_filter::{LayoutCandidate, Quad, filter_candidates};
use crate::pipeline::layout::{
    LayoutDetectionElement, LayoutDetections, LayoutPostprocessOptions, LayoutPrediction,
    LayoutShapeMode, LayoutSource, PageDeformation, ScoreComparison,
};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Conv2dConfig, Linear, Module, VarBuilder, conv2d, linear};
use image::RgbImage;
use std::path::Path;

const MODEL_NAME: &str = "PP-DocLayoutV4";

/// Pairwise scorer of the reading-order heads.
///
/// `antisymmetric` (relative order) returns `l - lᵀ`, so a positive entry
/// reads "`i` before `j`"; otherwise (successor) only the diagonal is
/// suppressed, and a positive entry reads "`j` directly follows `i`".
#[derive(Debug)]
struct GlobalPointer {
    q_proj: Linear,
    k_proj: Linear,
    head_size: usize,
    antisymmetric: bool,
    /// `1e4 * I` for `num_queries`, subtracted from successor logits.
    diagonal: Option<Tensor>,
}

impl GlobalPointer {
    fn load(cfg: &PpDocLayoutV4Config, antisymmetric: bool, vb: VarBuilder) -> Result<Self, Error> {
        let head_size = cfg.global_pointer_head_size;
        let load = |name: &str| {
            linear(cfg.hidden_size, head_size, vb.pp(name))
                .map_err(|e| infer_err("load v4 global pointer", e))
        };
        let diagonal = (!antisymmetric)
            .then(|| scaled_eye(cfg.num_queries, 1e4, vb.dtype(), vb.device()))
            .transpose()?;
        Ok(Self {
            q_proj: load("q_proj")?,
            k_proj: load("k_proj")?,
            head_size,
            antisymmetric,
            diagonal,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let err = |e| infer_err("v4 global pointer", e);
        let queries = self.q_proj.forward(x).map_err(err)?;
        let keys = self.k_proj.forward(x).map_err(err)?;
        let logits = queries
            .matmul(
                &keys
                    .transpose(1, 2)
                    .and_then(|t| t.contiguous())
                    .map_err(err)?,
            )
            .and_then(|t| t * (self.head_size as f64).powf(-0.5))
            .map_err(err)?;
        let transposed = logits
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(err)?;
        if self.antisymmetric {
            return (logits - transposed).map_err(err);
        }
        let n = logits.dim(1).map_err(err)?;
        let eye = match &self.diagonal {
            Some(eye) if eye.dim(0).map_err(err)? == n && eye.dtype() == logits.dtype() => {
                eye.clone()
            }
            _ => scaled_eye(n, 1e4, logits.dtype(), logits.device())?,
        };
        logits.broadcast_sub(&eye).map_err(err)
    }
}

/// `scale * I_n`.
fn scaled_eye(n: usize, scale: f64, dtype: DType, device: &Device) -> Result<Tensor, Error> {
    (Tensor::eye(n, dtype, device).map_err(|e| infer_err("identity matrix", e))? * scale)
        .map_err(|e| infer_err("identity matrix", e))
}

/// `1 - I_n`.
fn off_diagonal(n: usize, dtype: DType, device: &Device) -> Result<Tensor, Error> {
    (1.0 - scaled_eye(n, 1.0, dtype, device)?).map_err(|e| infer_err("off-diagonal mask", e))
}

/// Fuses the successor matrix's soft transitive closure into the relative
/// order: `a * (C - Cᵀ) + b * relative`, `C = Σₖ damping^(k-1) Aᵏ`.
#[derive(Debug)]
struct S2rFusion {
    a: f64,
    b: f64,
    steps: usize,
    damping: f64,
    /// `1 - I` for `num_queries`.
    off_diagonal: Tensor,
}

impl S2rFusion {
    fn load(cfg: &PpDocLayoutV4Config, vb: VarBuilder) -> Result<Self, Error> {
        let scalar = |name: &str, fallback: f64| -> Result<f64, Error> {
            if !vb.contains_tensor(name) {
                return Ok(fallback);
            }
            // Cast on the host: Metal has no F64.
            vb.get(1, name)
                .and_then(|t| t.to_device(&Device::Cpu))
                .and_then(|t| t.to_dtype(DType::F64))
                .and_then(|t| t.to_vec1::<f64>())
                .map(|v| v[0])
                .map_err(|e| infer_err("load v4 s2r fusion", e))
        };
        Ok(Self {
            a: scalar("a", cfg.s2r_a_init)?,
            b: if cfg.s2r_learnable_b {
                scalar("b", cfg.s2r_b_init)?
            } else {
                cfg.s2r_b_init
            },
            steps: cfg.s2r_steps,
            damping: cfg.s2r_damping,
            off_diagonal: off_diagonal(cfg.num_queries, vb.dtype(), vb.device())?,
        })
    }

    fn forward(&self, relative: &Tensor, successor: &Tensor) -> Result<Tensor, Error> {
        let err = |e| infer_err("v4 s2r fusion", e);
        let n = successor.dim(1).map_err(err)?;
        let off_diagonal = if self.off_diagonal.dim(0).map_err(err)? == n
            && self.off_diagonal.dtype() == successor.dtype()
        {
            self.off_diagonal.clone()
        } else {
            off_diagonal(n, successor.dtype(), successor.device())?
        };
        let adjacency = candle_nn::ops::sigmoid(successor)
            .and_then(|t| t.broadcast_mul(&off_diagonal))
            .map_err(err)?;
        // Row sums are clamped from below at 1: dense rows are damped, weak
        // edges and terminal nodes are not amplified.
        let rows = adjacency
            .sum_keepdim(D::Minus1)
            .and_then(|t| t.clamp(1f64, f64::INFINITY))
            .map_err(err)?;
        let adjacency = adjacency.broadcast_div(&rows).map_err(err)?;
        let mut closure = adjacency.clone();
        let mut power = adjacency.clone();
        for _ in 1..self.steps {
            power = (adjacency.matmul(&power).map_err(err)? * self.damping).map_err(err)?;
            closure = (closure + &power).map_err(err)?;
        }
        let antisymmetric = (&closure
            - closure
                .transpose(1, 2)
                .and_then(|t| t.contiguous())
                .map_err(err)?)
        .map_err(err)?;
        ((antisymmetric * self.a).map_err(err)? + (relative * self.b).map_err(err)?).map_err(err)
    }
}

/// Coordinate-aware dilated convolutions over one encoder level, pooled with
/// spatial attention into the page deformation.
#[derive(Debug)]
struct DeformHead {
    body: [FastConv2d; 4],
    bin_centers: Vec<f32>,
    /// Normalized `(gx, gy)` grid `(1, 2, side, side)` for the fixed input.
    cached_coords: Option<(usize, Tensor)>,
}

impl DeformHead {
    fn load(cfg: &PpDocLayoutV4Config, vb: VarBuilder) -> Result<Self, Error> {
        let width = cfg.deform_conv_width;
        let bins = cfg.deform_kbins;
        let body_vb = vb.pp("body");
        let conv = |index: usize, input: usize, output: usize, kernel: usize, dilation: usize| {
            conv2d(
                input,
                output,
                kernel,
                Conv2dConfig {
                    padding: dilation * (kernel / 2),
                    dilation,
                    ..Default::default()
                },
                body_vb.pp(index),
            )
            .map_err(|e| infer_err("load v4 deformation head", e))
            .and_then(FastConv2d::new)
        };
        // One attention logit, four quadrant logits, roll and shear
        // residuals, and the two perspective distributions.
        let channels = 1 + 4 + 2 + 2 * bins;
        let body = [
            conv(0, cfg.encoder_hidden_dim + 2, width, 3, 1)?,
            conv(2, width, width, 3, 2)?,
            conv(4, width, width, 3, 4)?,
            conv(6, width, channels, 1, 1)?,
        ];
        let read_centers = |vb: &VarBuilder, name: &str| -> Option<Result<Vec<f32>, Error>> {
            vb.contains_tensor(name).then(|| {
                vb.get(bins, name)
                    .and_then(|t| t.to_device(&Device::Cpu))
                    .and_then(|t| t.to_dtype(DType::F32))
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| infer_err("load v4 deformation bins", e))
            })
        };
        let bin_centers = read_centers(&vb, "bin_centers")
            .transpose()?
            .unwrap_or_else(|| linspace(-cfg.deform_krange as f32, cfg.deform_krange as f32, bins));
        let side = super::processing::INPUT_SIZE as usize
            / cfg
                .feat_strides
                .get(cfg.deform_level)
                .copied()
                .unwrap_or(16);
        let cached_coords = Some((side, coordinate_grid(side, side, vb.dtype(), vb.device())?));
        Ok(Self {
            body,
            bin_centers,
            cached_coords,
        })
    }

    fn forward(&self, features: &Tensor) -> Result<PageDeformation, Error> {
        let err = |e| infer_err("v4 deformation head", e);
        let (batch, _, height, width) = features.dims4().map_err(err)?;
        let coords = match &self.cached_coords {
            Some((side, coords))
                if *side == height && *side == width && coords.dtype() == features.dtype() =>
            {
                coords.clone()
            }
            _ => coordinate_grid(height, width, features.dtype(), features.device())?,
        };
        let coords = coords
            .broadcast_as((batch, 2, height, width))
            .map_err(err)?;
        let mut hidden = Tensor::cat(&[features, &coords], 1).map_err(err)?;
        let last = self.body.len() - 1;
        for (index, conv) in self.body.iter().enumerate() {
            hidden = conv.forward(&hidden).map_err(err)?;
            if index != last {
                hidden = hidden.relu().map_err(err)?;
            }
        }
        // Spatial-softmax pooling runs on the device in f32 (as upstream
        // does for half precision); only the pooled logits reach the host.
        let output = hidden
            .narrow(0, 0, 1)
            .and_then(|t| t.flatten_from(2))
            .and_then(|t| t.to_dtype(DType::F32))
            .map_err(err)?;
        let channels = output.dim(1).map_err(err)?;
        let attention = output
            .narrow(1, 0, 1)
            .and_then(|t| candle_nn::ops::softmax_last_dim(&t))
            .map_err(err)?;
        let pooled = output
            .narrow(1, 1, channels - 1)
            .and_then(|t| t.broadcast_mul(&attention))
            .and_then(|t| t.sum(D::Minus1))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(err)?;
        Ok(decode_deformation(&pooled, &self.bin_centers))
    }
}

/// The `(gx, gy)` channels in `[-1, 1]`, `(1, 2, height, width)`.
fn coordinate_grid(
    height: usize,
    width: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor, Error> {
    let (xs, ys) = (linspace(-1.0, 1.0, width), linspace(-1.0, 1.0, height));
    let mut coords = Vec::with_capacity(2 * height * width);
    coords.extend((0..height).flat_map(|_| xs.iter().copied()));
    coords.extend(ys.iter().flat_map(|&y| std::iter::repeat_n(y, width)));
    Tensor::from_vec(coords, (1, 2, height, width), &Device::Cpu)
        .and_then(|t| t.to_dtype(dtype))
        .and_then(|t| t.to_device(device))
        .map_err(|e| infer_err("deformation coordinate grid", e))
}

/// Decodes pooled deformation logits `[quadrant x4, roll, shear, kx bins,
/// ky bins]` into the rectifying page geometry.
fn decode_deformation(pooled: &[f32], bin_centers: &[f32]) -> PageDeformation {
    let bins = bin_centers.len();
    let quadrant = softmax(&pooled[..4]);
    let (turn, confidence) =
        quadrant
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &p)| {
                if p > best.1 { (i, p) } else { best }
            });
    let roll = 90.0 * turn as f32 + 45.0 * pooled[4];
    let expectation = |logits: &[f32]| -> f32 {
        softmax(logits)
            .iter()
            .zip(bin_centers)
            .map(|(p, c)| p * c)
            .sum()
    };
    PageDeformation::new(
        // Python's `%` is a floored modulo, which `rem_euclid` matches for a
        // positive divisor.
        (roll + 180.0).rem_euclid(360.0) - 180.0,
        confidence,
        45.0 * pooled[5],
        expectation(&pooled[6..6 + bins]),
        expectation(&pooled[6 + bins..6 + 2 * bins]),
    )
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = values.iter().map(|v| (v - max).exp()).collect();
    let total: f32 = exp.iter().sum();
    exp.into_iter().map(|e| e / total).collect()
}

/// `torch.linspace`, which steps from the start for the first half and from
/// the end for the second.
fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps)
        .map(|i| {
            if i < half {
                start + step * i as f32
            } else {
                end - step * (steps - 1 - i) as f32
            }
        })
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Page-pixel corners (TL, TR, BR, BL) of a normalized 10-value quad:
/// `centre + (offset - 0.5)`, scaled by the page size.
fn quad_to_corners(quad: &[f32], width: f32, height: f32) -> [[f32; 2]; 4] {
    let (cx, cy) = (quad[0] * width, quad[1] * height);
    std::array::from_fn(|k| {
        [
            cx + (quad[2 + 2 * k] - 0.5) * width,
            cy + (quad[3 + 2 * k] - 0.5) * height,
        ]
    })
}

/// Native PP-DocLayoutV4 layout detector.
///
/// Implements [`LayoutSource`]: detections come back in D²RO reading order
/// with page-pixel rectangles; outside [`LayoutShapeMode::Rect`] the
/// prediction also carries the detector quadrilaterals as crop polygons, and
/// checkpoints with a deformation head report a [`PageDeformation`].
///
/// ```no_run
/// use oar_ocr_vl::pp_doclayout::PpDocLayoutV4;
/// use oar_ocr_vl::utils::parse_device;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let layout = PpDocLayoutV4::from_dir(
///     "PaddlePaddle/PP-DocLayoutV4_safetensors",
///     parse_device("cpu")?,
/// )?;
/// # let _ = layout;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct PpDocLayoutV4 {
    detector: Detector,
    successor_proj: Linear,
    successor_pointer: GlobalPointer,
    relative_proj: Linear,
    relative_pointer: GlobalPointer,
    s2r: Option<S2rFusion>,
    deform_head: Option<DeformHead>,
    config: PpDocLayoutV4Config,
    device: Device,
    dtype: DType,
    score_threshold: f32,
    max_elements: usize,
    postprocess_options: LayoutPostprocessOptions,
}

impl PpDocLayoutV4 {
    /// Default cap on returned regions, as for [`PpDocLayout`](super::PpDocLayout).
    pub const DEFAULT_MAX_ELEMENTS: usize = 100;

    /// Default score threshold, PaddleOCR-VL-1.8's `threshold: 0.3`.
    pub const DEFAULT_SCORE_THRESHOLD: f32 = 0.3;

    /// Loads a checkpoint directory containing `config.json` and
    /// `model.safetensors`.
    pub fn from_dir(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let config = PpDocLayoutV4Config::from_path(dir.join("config.json"))?;
        let weights = dir.join("model.safetensors");
        if !weights.exists() {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME}: {} does not contain model.safetensors",
                    dir.display()
                ),
            });
        }
        // Float32 checkpoint; the detector is sensitive to precision.
        let dtype = DType::F32;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights], dtype, &device)
                .map_err(|e| infer_err("map safetensors", e))?
        };

        let trunk = config.detector_config();
        let detector = Detector::load(&trunk, false, false, config.num_coords, vb.clone())?;
        let model_vb = vb.pp("model");
        // Inference scores only the last decoder layer's order projections.
        let last = config.decoder_layers - 1;
        let projection = |name: &str| {
            linear(
                config.hidden_size,
                config.hidden_size,
                model_vb.pp(name).pp(last),
            )
            .map_err(|e| infer_err("load v4 order projection", e))
        };
        let deform_head = if config.deform_pred {
            let head_vb = model_vb.pp("deform_head");
            let mut head = DeformHead::load(&config, head_vb)?;
            // Older exports store the bin centres next to the head.
            if !model_vb.contains_tensor("deform_head.bin_centers")
                && model_vb.contains_tensor("deform_bin_centers")
            {
                head.bin_centers = model_vb
                    .get(config.deform_kbins, "deform_bin_centers")
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| infer_err("load v4 deformation bins", e))?;
            }
            Some(head)
        } else {
            None
        };
        Ok(Self {
            detector,
            successor_proj: projection("decoder_roor_order_head")?,
            successor_pointer: GlobalPointer::load(
                &config,
                false,
                model_vb.pp("decoder_roor_global_pointer"),
            )?,
            relative_proj: projection("decoder_order_head")?,
            relative_pointer: GlobalPointer::load(
                &config,
                true,
                model_vb.pp("decoder_global_pointer"),
            )?,
            s2r: config
                .use_s2r
                .then(|| S2rFusion::load(&config, model_vb.pp("s2r_fusion")))
                .transpose()?,
            deform_head,
            config,
            device,
            dtype,
            score_threshold: Self::DEFAULT_SCORE_THRESHOLD,
            max_elements: Self::DEFAULT_MAX_ELEMENTS,
            postprocess_options: LayoutPostprocessOptions::paddlex(),
        })
    }

    /// Overrides the score threshold.
    pub fn with_score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = threshold;
        self
    }

    /// Caps how many regions are returned; the lowest-scoring ones go first
    /// and the survivors keep their reading order. `usize::MAX` disables the
    /// cap.
    pub fn with_max_elements(mut self, max_elements: usize) -> Self {
        self.max_elements = max_elements;
        self
    }

    /// Sets the suppression, containment, and crop-geometry parameters used
    /// by [`LayoutSource::detect`] and [`detect`](Self::detect).
    pub fn with_postprocess_options(mut self, options: LayoutPostprocessOptions) -> Self {
        self.postprocess_options = options;
        self
    }

    /// The model configuration.
    pub fn config(&self) -> &PpDocLayoutV4Config {
        &self.config
    }

    /// Detects layout regions, returning them in predicted reading order with
    /// the enclosing rectangles of the detector quads.
    pub fn detect(&self, image: &RgbImage) -> Result<Vec<Detection>, Error> {
        let prediction = self.predict(image, &self.postprocess_options)?;
        Ok(prediction
            .candidates
            .into_iter()
            .map(|candidate| Detection {
                bbox: candidate.bbox,
                class_id: candidate.class_id,
                score: candidate.score,
            })
            .collect())
    }

    fn predict(
        &self,
        image: &RgbImage,
        options: &LayoutPostprocessOptions,
    ) -> Result<V4Prediction, Error> {
        let prepared = preprocess(image, &self.device, self.dtype)?;
        let output = self.forward(&prepared)?;
        let candidates = self.postprocess(&output, &prepared, options)?;
        let mut candidates = filter_candidates(candidates, image.width(), image.height(), options);
        if options.clip_boxes {
            let (width, height) = (image.width() as f32, image.height() as f32);
            candidates.retain_mut(|candidate| {
                let b = candidate.bbox;
                candidate.bbox = [
                    b[0].clamp(0., width).trunc(),
                    b[1].clamp(0., height).trunc(),
                    b[2].clamp(0., width).trunc(),
                    b[3].clamp(0., height).trunc(),
                ];
                candidate.bbox[2] > candidate.bbox[0] && candidate.bbox[3] > candidate.bbox[1]
            });
        }
        if candidates.len() > self.max_elements {
            candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            candidates.truncate(self.max_elements);
            candidates.sort_by_key(|candidate| candidate.rank);
        }
        Ok(V4Prediction {
            candidates,
            deformation: output.deformation,
        })
    }

    fn forward(&self, prepared: &PreprocessedImage) -> Result<V4Output, Error> {
        let TrunkOutput {
            encoded,
            source,
            shapes,
            queries,
            reference_points,
            ..
        } = self.detector.forward_trunk(&prepared.pixel_values)?;
        let decoded =
            self.detector
                .decoder
                .forward(&queries, &source, &reference_points, &shapes, None)?;
        let hidden = &decoded.last_hidden_state;
        let project = |proj: &Linear| {
            proj.forward(hidden)
                .map_err(|e| infer_err("v4 order projection", e))
        };
        let successor = self
            .successor_pointer
            .forward(&project(&self.successor_proj)?)?;
        let relative = self
            .relative_pointer
            .forward(&project(&self.relative_proj)?)?;
        let relative = match &self.s2r {
            Some(s2r) => s2r.forward(&relative, &successor)?,
            None => relative,
        };
        let deformation = match &self.deform_head {
            Some(head) if self.config.deform_out => {
                Some(head.forward(&encoded[self.config.deform_level])?)
            }
            _ => None,
        };
        let host = |t: &Tensor, what: &'static str| {
            t.flatten_all()
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| infer_err(what, e))
        };
        Ok(V4Output {
            logits: host(&decoded.logits, "v4 logits to host")?,
            quads: host(&decoded.reference_points, "v4 quads to host")?,
            relative: host(&relative, "v4 relative order to host")?,
            successor: host(&successor, "v4 successor order to host")?,
            deformation,
        })
    }

    /// Flattened top-k over `(query, class)` scores, thresholding, quad
    /// corners and D²RO ranks, as PaddleX `PPDocLayoutV4PostProcess` and
    /// `LayoutAnalysisProcess` before their suppression stages.
    fn postprocess(
        &self,
        output: &V4Output,
        prepared: &PreprocessedImage,
        options: &LayoutPostprocessOptions,
    ) -> Result<Vec<LayoutCandidate>, Error> {
        let num_labels = self.config.num_labels();
        let num_queries = self.config.num_queries;
        let scores: Vec<f32> = output.logits.iter().map(|&l| sigmoid(l)).collect();
        if scores.len() != num_queries * num_labels {
            return Err(Error::Config {
                message: format!(
                    "{MODEL_NAME}: expected {num_queries}x{num_labels} logits, got {}",
                    scores.len()
                ),
            });
        }
        let mut order: Vec<usize> = (0..scores.len()).collect();
        let by_score = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
        // Partial selection, then a full order over the winners only; the
        // comparator is total, so this equals a full sort's prefix.
        if num_queries < order.len() {
            order.select_nth_unstable_by(num_queries, by_score);
            order.truncate(num_queries);
        }
        order.sort_unstable_by(by_score);
        let threshold = self.score_threshold;
        order.retain(|&flat| match options.score_comparison {
            ScoreComparison::Inclusive => scores[flat] >= threshold,
            ScoreComparison::Strict => scores[flat] > threshold,
        });

        let (width, height) = (
            prepared.original_width as f32,
            prepared.original_height as f32,
        );
        let queries: Vec<usize> = order.iter().map(|&flat| flat / num_labels).collect();
        let ranks = reading_order_ranks(&queries, &output.relative, &output.successor, num_queries);
        let keep_quads = options.shape_mode != LayoutShapeMode::Rect;
        Ok(order
            .iter()
            .zip(queries)
            .zip(ranks)
            .map(|((&flat, query), rank)| {
                let class_id = flat % num_labels;
                let corners =
                    quad_to_corners(&output.quads[query * 10..query * 10 + 10], width, height);
                let xs = corners.map(|c| c[0]);
                let ys = corners.map(|c| c[1]);
                let bbox = [
                    xs.into_iter().fold(f32::INFINITY, f32::min),
                    ys.into_iter().fold(f32::INFINITY, f32::min),
                    xs.into_iter().fold(f32::NEG_INFINITY, f32::max),
                    ys.into_iter().fold(f32::NEG_INFINITY, f32::max),
                ];
                LayoutCandidate {
                    bbox,
                    label: self.config.label(class_id).to_string(),
                    class_id,
                    score: scores[flat],
                    query,
                    rank,
                    quad: keep_quads.then(|| -> Quad { corners.map(|c| c.map(f64::from)) }),
                }
            })
            .collect())
    }
}

struct V4Output {
    logits: Vec<f32>,
    quads: Vec<f32>,
    relative: Vec<f32>,
    successor: Vec<f32>,
    deformation: Option<PageDeformation>,
}

struct V4Prediction {
    candidates: Vec<LayoutCandidate>,
    deformation: Option<PageDeformation>,
}

impl LayoutSource for PpDocLayoutV4 {
    fn detect(&self, image: &RgbImage) -> Result<LayoutDetections, Error> {
        self.predict(image, &self.postprocess_options)
            .map(|p| layout_prediction(p, false).detections)
    }

    fn detect_with_options(
        &self,
        image: &RgbImage,
        options: &LayoutPostprocessOptions,
    ) -> Result<LayoutPrediction, Error> {
        self.predict(image, options)
            .map(|p| layout_prediction(p, options.shape_mode != LayoutShapeMode::Rect))
    }

    fn detect_prediction(&self, image: &RgbImage) -> Result<LayoutPrediction, Error> {
        self.detect_with_options(image, &self.postprocess_options)
    }
}

fn layout_prediction(prediction: V4Prediction, quads: bool) -> LayoutPrediction {
    let polygons = if quads {
        prediction
            .candidates
            .iter()
            .map(|c| {
                c.quad.map(|quad| {
                    BoundingBox::new(
                        quad.iter()
                            .map(|p| Point::new(p[0] as f32, p[1] as f32))
                            .collect(),
                    )
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    let elements = prediction
        .candidates
        .into_iter()
        .map(|c| LayoutDetectionElement {
            bbox: BoundingBox::from_coords(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3]),
            element_type: c.label,
            score: c.score,
        })
        .collect();
    LayoutPrediction {
        detections: LayoutDetections::new(elements),
        polygons,
        quad_polygons: quads,
        page_deformation: prediction.deformation,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Corners are `centre + (offset - 0.5)` in page pixels, TL first.
    #[test]
    fn quad_corners_follow_the_predicted_centre() {
        let quad = [0.5, 0.25, 0.4, 0.45, 0.6, 0.45, 0.6, 0.55, 0.4, 0.55];
        let corners = quad_to_corners(&quad, 200.0, 100.0);
        let expected = [[80.0, 20.0], [120.0, 20.0], [120.0, 30.0], [80.0, 30.0]];
        for (got, want) in corners.iter().zip(expected) {
            assert!((got[0] - want[0]).abs() < 1e-4 && (got[1] - want[1]).abs() < 1e-4);
        }
    }

    /// Roll wraps into [-180, 180) with a floored modulo, the confidence is
    /// the winning quadrant probability, and kx/ky are bin expectations.
    #[test]
    fn decodes_the_page_deformation() {
        let centers = linspace(-1.5, 1.5, 3);
        assert_eq!(centers, vec![-1.5, 0.0, 1.5]);
        // Quadrant 3 (270 deg) with a +0.5 residual: 292.5 -> -67.5.
        let pooled = [
            0.0, 0.0, 0.0, 10.0, 0.5, -0.1, 0.0, 0.0, 30.0, 30.0, 0.0, 0.0,
        ];
        let d = decode_deformation(&pooled, &centers);
        assert!((d.roll + 67.5).abs() < 1e-4, "{d:?}");
        assert!(d.quadrant_conf > 0.99);
        assert!((d.shear + 4.5).abs() < 1e-4);
        assert!((d.kx - 1.5).abs() < 1e-4 && (d.ky + 1.5).abs() < 1e-4);
    }

    /// Loads the published checkpoint on CPU and prints one page's
    /// detections.
    ///
    /// Ignored by default: it needs the checkpoint and a page image. Run it with
    ///
    /// ```text
    /// OAR_PP_DOCLAYOUT_DIR=$PWD/PP-DocLayoutV4_safetensors \
    /// OAR_PP_DOCLAYOUT_IMAGE=$PWD/page.jpg \
    ///     cargo test --release -p oar-ocr-vl -- --ignored loads_the_published_checkpoint
    /// ```
    #[test]
    #[ignore = "requires a local checkpoint and a page image"]
    fn loads_the_published_checkpoint() {
        let dir = std::env::var("OAR_PP_DOCLAYOUT_DIR").expect("checkpoint directory");
        let image = std::env::var("OAR_PP_DOCLAYOUT_IMAGE").expect("page image");
        let image = image::open(image).expect("open image").to_rgb8();
        let model = PpDocLayoutV4::from_dir(dir, Device::Cpu).expect("load checkpoint");
        let prediction = model
            .detect_with_options(&image, &LayoutPostprocessOptions::paddlex())
            .expect("detect");
        for (element, polygon) in prediction
            .detections
            .elements
            .iter()
            .zip(&prediction.polygons)
        {
            println!(
                "{:<18} {:.3} {:?} {:?}",
                element.element_type,
                element.score,
                [
                    element.bbox.x_min(),
                    element.bbox.y_min(),
                    element.bbox.x_max(),
                    element.bbox.y_max()
                ],
                polygon.as_ref().map(|p| p.points.len())
            );
        }
        println!("deformation: {:?}", prediction.page_deformation);
        assert!(!prediction.detections.elements.is_empty());
        assert_eq!(
            prediction.polygons.len(),
            prediction.detections.elements.len()
        );
    }
}
