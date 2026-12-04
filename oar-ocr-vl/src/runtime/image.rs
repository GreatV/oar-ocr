use crate::api::error::Error;
use image::RgbImage;
use image::imageops::{self, FilterType};
use rayon::prelude::*;

/// Convert an RGB image to a CHW tensor buffer with normalization and parallel processing.
///
/// Output layout: [R0...Rn, G0...Gn, B0...Bn]
pub fn image_to_chw(
    image: &RgbImage,
    mean: &[f32],
    std: &[f32],
    rescale_factor: Option<f32>,
) -> Vec<f32> {
    // RGB layout of the source buffer: 3 interleaved channels per pixel.
    const RGB_CHANNELS: usize = 3;
    const R: usize = 0;
    const G: usize = 1;
    const B: usize = 2;

    let width = image.width() as usize;
    let height = image.height() as usize;
    let num_pixels = width * height;
    let scale = rescale_factor.unwrap_or(1.0);

    let mut output = vec![0.0f32; num_pixels * RGB_CHANNELS];
    let raw_pixels = image.as_raw();

    // Split the output into the three contiguous channel planes. Each plane is
    // a disjoint `&mut [f32]`, so writing them concurrently is safe — no raw
    // pointers or `UnsafeSlice` needed.
    let (r_plane, rest) = output.split_at_mut(num_pixels);
    let (g_plane, b_plane) = rest.split_at_mut(num_pixels);

    // Parallel iteration over pixels: each iteration writes one element in each
    // plane at the same index, and the three planes are non-overlapping.
    // `par_chunks_exact` walks `raw_pixels` in `RGB_CHANNELS`-sized strides so
    // the compiler can elide bounds checks on the source indexing.
    raw_pixels
        .par_chunks_exact(RGB_CHANNELS)
        .zip(r_plane.par_iter_mut())
        .zip(g_plane.par_iter_mut())
        .zip(b_plane.par_iter_mut())
        .for_each(|(((chunk, r_out), g_out), b_out)| {
            let r = chunk[R] as f32 * scale;
            let g = chunk[G] as f32 * scale;
            let b = chunk[B] as f32 * scale;

            *r_out = (r - mean[0]) / std[0];
            *g_out = (g - mean[1]) / std[1];
            *b_out = (b - mean[2]) / std[2];
        });

    output
}

/// Rearrange CHW frame buffers into Qwen2-VL style merge-grouped flat patches.
///
/// This is the shared "patchify" used by GLM-OCR and MinerU2.5 preprocessing:
/// it flattens per-frame CHW pixel buffers into the `pixel_values` layout
/// `(num_patches, patch_dim)` expected by the vision encoder, where
/// `patch_dim = channel * temporal_patch * patch_size * patch_size`.
///
/// Patch ordering follows the spatial-merge convention: iterate
/// `(temporal, h-block, w-block, h-in-block, w-in-block)`, and each patch is
/// laid out as `[channel][temporal][ph][pw]`.
///
/// # Arguments
///
/// * `frames` - `grid_t * temporal_patch` CHW buffers, each of length
///   `channel * height * width`. Frame `t * temporal_patch + tp` is the `tp`-th
///   temporal sample of grid-time `t`.
/// * `channel`, `height`, `width` - dimensions of each CHW frame buffer.
/// * `grid_t`, `grid_h`, `grid_w` - patch grid dimensions. `grid_h` and
///   `grid_w` must be multiples of `merge_size` (callers validate this).
/// * `patch_size`, `merge_size`, `temporal_patch` - patch/merge configuration.
///
/// # Returns
///
/// A flat `Vec<f32>` of length `grid_t * grid_h * grid_w * patch_dim`, ready to
/// be wrapped as a `(num_patches, patch_dim)` tensor.
#[allow(clippy::too_many_arguments)]
pub fn patchify_merge_grouped(
    frames: &[&[f32]],
    channel: usize,
    height: usize,
    width: usize,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
    merge_size: usize,
    temporal_patch: usize,
) -> Vec<f32> {
    debug_assert_eq!(
        frames.len(),
        grid_t * temporal_patch,
        "patchify_merge_grouped: expected {} frames (grid_t * temporal_patch), got {}",
        grid_t * temporal_patch,
        frames.len()
    );
    debug_assert!(
        frames.iter().all(|f| f.len() == channel * height * width),
        "patchify_merge_grouped: every frame must have length channel * height * width"
    );

    let patch_dim = channel * temporal_patch * patch_size * patch_size;
    let num_patches = grid_t * grid_h * grid_w;
    let mut flat = Vec::with_capacity(num_patches * patch_dim);

    let channel_stride = height * width;
    let grid_h_blocks = grid_h / merge_size;
    let grid_w_blocks = grid_w / merge_size;

    for t in 0..grid_t {
        for hb in 0..grid_h_blocks {
            for wb in 0..grid_w_blocks {
                for hm in 0..merge_size {
                    for wm in 0..merge_size {
                        let patch_row = hb * merge_size + hm;
                        let patch_col = wb * merge_size + wm;
                        for c in 0..channel {
                            for tp in 0..temporal_patch {
                                let frame = frames[t * temporal_patch + tp];
                                let base = c * channel_stride;
                                for ph in 0..patch_size {
                                    let h_idx = patch_row * patch_size + ph;
                                    let row_base = base + h_idx * width;
                                    for pw in 0..patch_size {
                                        let w_idx = patch_col * patch_size + pw;
                                        flat.push(frame[row_base + w_idx]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    flat
}

/// Normalize a static RGB frame directly into merge-grouped patches.
///
/// Geometry is validated by the caller. Ordering matches
/// [`patchify_merge_grouped`], with each channel's normalized patch copied
/// across the temporal samples instead of normalizing the same pixels again.
pub(crate) fn image_to_merge_grouped_patches(
    image: &RgbImage,
    mean: &[f32],
    std: &[f32],
    rescale_factor: Option<f32>,
    patch_size: usize,
    merge_size: usize,
    temporal_patch: usize,
) -> Vec<f32> {
    let width = image.width() as usize;
    let height = image.height() as usize;
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    debug_assert_eq!(height % patch_size, 0);
    debug_assert_eq!(width % patch_size, 0);
    debug_assert_eq!(grid_h % merge_size, 0);
    debug_assert_eq!(grid_w % merge_size, 0);

    let patch_area = patch_size * patch_size;
    let channel_len = temporal_patch * patch_area;
    let patch_dim = 3 * channel_len;
    let merge_area = merge_size * merge_size;
    let grid_w_blocks = grid_w / merge_size;
    let scale = rescale_factor.unwrap_or(1.0);
    let rgb = image.as_raw();
    let mut flat = vec![0.0; grid_h * grid_w * patch_dim];
    flat.par_chunks_exact_mut(patch_dim)
        .enumerate()
        .for_each(|(index, patch)| {
            let block = index / merge_area;
            let within_block = index % merge_area;
            let y = (block / grid_w_blocks * merge_size + within_block / merge_size) * patch_size;
            let x = (block % grid_w_blocks * merge_size + within_block % merge_size) * patch_size;
            for (c, channel) in patch.chunks_exact_mut(channel_len).enumerate() {
                let (first, repeated) = channel.split_at_mut(patch_area);
                for (ph, out_row) in first.chunks_exact_mut(patch_size).enumerate() {
                    let row_start = ((y + ph) * width + x) * 3;
                    for (pw, out) in out_row.iter_mut().enumerate() {
                        let scaled = rgb[row_start + pw * 3 + c] as f32 * scale;
                        *out = (scaled - mean[c]) / std[c];
                    }
                }
                for frame in repeated.chunks_exact_mut(patch_area) {
                    frame.copy_from_slice(first);
                }
            }
        });
    flat
}

/// Convert PIL/Transformers integer resampling constants to `image::FilterType`.
///
/// Mappings:
/// 0 => Nearest
/// 1 => Lanczos3
/// 2 => Triangle (Bilinear)
/// 3 => CatmullRom (Bicubic)
/// 4 => Box
/// 5 => Hamming
pub fn pil_resample_to_filter_type(resample: u32) -> Option<FilterType> {
    match resample {
        0 => Some(FilterType::Nearest),
        1 => Some(FilterType::Lanczos3),
        2 => Some(FilterType::Triangle),
        3 => Some(FilterType::CatmullRom),
        4 => Some(FilterType::Triangle), // Box map to Triangle as approx or specific if available
        5 => Some(FilterType::CatmullRom), // Hamming map to CatmullRom as approx
        _ => None,
    }
}

/// Fractional bits of PIL's 8-bit-per-channel resampling coefficients
/// (`PRECISION_BITS = 32 - 8 - 2` in `Resample.c`).
const PIL_RESAMPLE_PRECISION_BITS: u32 = 22;

/// A Pillow resampling filter: kernel support (in source pixels at unit
/// scale), the kernel itself, and how its weights are quantized.
#[derive(Clone, Copy)]
struct PilFilter {
    support: f64,
    kernel: fn(f64) -> f64,
    /// Pick the weight precision per axis the way torch's uint8 antialiased
    /// resize does, instead of Pillow's fixed precision.
    torch_precision: bool,
}

const PIL_BICUBIC: PilFilter = PilFilter {
    support: 2.0,
    kernel: pil_bicubic_kernel,
    torch_precision: false,
};

const PIL_BILINEAR: PilFilter = PilFilter {
    support: 1.0,
    kernel: |t| (1.0 - t.abs()).max(0.0),
    torch_precision: false,
};

const PIL_BOX: PilFilter = PilFilter {
    support: 0.5,
    kernel: |t| if t > -0.5 && t <= 0.5 { 1.0 } else { 0.0 },
    torch_precision: false,
};

const PIL_LANCZOS: PilFilter = PilFilter {
    support: 3.0,
    kernel: pil_lanczos_kernel,
    torch_precision: false,
};

/// torch's uint8 antialiased bicubic (`_upsample_bicubic2d_aa`), which torchvision's `resize` runs for uint8 CPU
/// tensors: Pillow's separable passes with int16 weights whose precision each axis derives from its largest weight.
const TORCH_BICUBIC_AA: PilFilter = PilFilter {
    support: 2.0,
    kernel: torch_bicubic_aa_kernel,
    torch_precision: true,
};

/// torch's `aa_filter` for bicubic: Keys a = -0.5 in `cubic_convolution1/2` form.
fn torch_bicubic_aa_kernel(t: f64) -> f64 {
    const A: f64 = -0.5;
    let t = t.abs();
    if t < 1.0 {
        ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        ((A * t - 5.0 * A) * t + 8.0 * A) * t - 4.0 * A
    } else {
        0.0
    }
}

/// PIL's `bicubic` filter kernel: Keys a = -0.5 with support 2.
fn pil_bicubic_kernel(t: f64) -> f64 {
    const A: f64 = -0.5;
    let t = t.abs();
    if t < 1.0 {
        ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        (((t - 5.0) * t + 8.0) * t - 4.0) * A
    } else {
        0.0
    }
}

fn pil_sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

/// PIL's `lanczos` filter kernel: sinc windowed by sinc over `[-3, 3)`.
fn pil_lanczos_kernel(t: f64) -> f64 {
    if (-3.0..3.0).contains(&t) {
        pil_sinc(t) * pil_sinc(t / 3.0)
    } else {
        0.0
    }
}

/// Fixed-point tap weights of one resampling axis, per output sample.
struct PilResampleAxis {
    /// First source index per output sample.
    bases: Vec<usize>,
    /// Quantized weights for output sample `i` (PIL's clamped window).
    weights: Vec<Vec<i32>>,
    /// Fractional bits of `weights`.
    precision: u32,
}

impl PilResampleAxis {
    /// Reproduce PIL's coefficient construction for one axis: the tap window
    /// spans `int(center - support + 0.5)` .. `int(center + support + 0.5)`
    /// clamped to the source, weights are the filter kernel normalized to
    /// unit sum and quantized with C `(int)` truncation at
    /// [`PIL_RESAMPLE_PRECISION_BITS`] fractional bits.
    fn new(in_dim: u32, out_dim: u32, filter: PilFilter) -> Self {
        let scale = in_dim as f64 / out_dim as f64;
        let filterscale = scale.max(1.0);
        let support = filter.support * filterscale;
        let ksize = (support.ceil() as usize) * 2 + 1;
        let ss = 1.0 / filterscale;
        let mut bases = Vec::with_capacity(out_dim as usize);
        let mut rows = Vec::with_capacity(out_dim as usize);
        for index in 0..out_dim as i64 {
            let center = (index as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).trunc() as i64).max(0) as usize;
            let xmax = ((center + support + 0.5).trunc() as i64).min(in_dim as i64) as usize;
            let count = (xmax - xmin).min(ksize);
            let mut row = vec![0f64; count];
            for (tap, weight) in row.iter_mut().enumerate() {
                let distance = (xmin + tap) as f64 - center + 0.5;
                *weight = (filter.kernel)(distance * ss);
            }
            let sum: f64 = row.iter().sum();
            if sum != 0.0 {
                for weight in &mut row {
                    *weight /= sum;
                }
            }
            bases.push(xmin);
            rows.push(row);
        }
        let precision = if filter.torch_precision {
            // `compute_index_ranges_int16_weights`: the most bits keeping the largest weight within int16.
            let max = rows.iter().flatten().fold(0f64, |max, &w| max.max(w));
            (0..22)
                .find(|bits| (0.5 + max * f64::from(1u32 << (bits + 1))) as i64 >= 1 << 15)
                .unwrap_or(22)
        } else {
            PIL_RESAMPLE_PRECISION_BITS
        };
        let quantize = |weight: f64| -> i32 {
            let scaled = weight * (1u64 << precision) as f64;
            // C `(int)(value ± 0.5)` truncates toward zero.
            let rounded = if scaled >= 0.0 {
                scaled + 0.5
            } else {
                scaled - 0.5
            };
            rounded as i64 as i32
        };
        let weights = rows
            .iter()
            .map(|row| row.iter().map(|&w| quantize(w)).collect())
            .collect();
        Self {
            bases,
            weights,
            precision,
        }
    }
}

/// Shift a fixed-point accumulator with `precision` fractional bits back to 8
/// bits with PIL's rounding bias and clamp, mirroring `clip8`.
fn pil_fixed_to_u8(value: i64, precision: u32) -> u8 {
    let bias = if precision == 0 {
        0
    } else {
        1i64 << (precision - 1)
    };
    ((value + bias) >> precision).clamp(0, 255) as u8
}

/// Resize using the Pillow implementation of the Qwen-VL resampling filter.
/// Bicubic is the default (`resample=3`). Transformers' torchvision fast
/// processors round differently and can differ by one intensity level.
pub fn qwen_vl_resize(
    image: &RgbImage,
    width: u32,
    height: u32,
    resample: Option<u32>,
) -> Result<RgbImage, Error> {
    match resample {
        None | Some(3) => pil_bicubic_resize(image, width, height),
        Some(1) => pil_lanczos_resize(image, width, height),
        Some(2) => pil_bilinear_resize(image, width, height),
        Some(other) => {
            let filter = pil_resample_to_filter_type(other).unwrap_or(FilterType::CatmullRom);
            Ok(imageops::resize(image, width, height, filter))
        }
    }
}

/// PIL-exact bicubic resize of an RGB image, reproducing Pillow's
/// `Resample.c` 8-bit pipeline: two passes with the fixed-point coefficients
/// and a rounded uint8 intermediate, horizontal first unless the height
/// shrinks by more than twice as many pixels as the width (Pillow 13).
/// The `image` crate's `CatmullRom` is a close but different kernel
/// discipline — it differs from PIL's output by up to ~24/255 at sharp
/// edges, enough to shift vision-model logits — while this variant matches
/// Pillow bit-for-bit.
pub fn pil_bicubic_resize(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage, Error> {
    pil_resize(image, width, height, PIL_BICUBIC)
}

/// OpenCV's generic uint8 `INTER_CUBIC` path, without antialiasing.
/// Optimized OpenCV SIMD/IPP paths can round some pixels differently.
#[cfg(test)]
pub(crate) fn cv2_cubic_resize(
    image: &RgbImage,
    width: u32,
    height: u32,
) -> Result<RgbImage, Error> {
    if image.dimensions() == (width, height) && width > 0 && height > 0 {
        return Ok(image.clone());
    }
    let pass = Cv2CubicPass::new(image, width, height)?;
    let stride = width as usize * 3;
    let mut output = RgbImage::new(width, height);
    output
        .as_mut()
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(y, row)| {
            for (index, value) in row.iter_mut().enumerate() {
                *value = pass.value(y, index);
            }
        });
    Ok(output)
}

/// [`cv2_cubic_resize`] written straight into planar RGB `f32` values,
/// `[R plane, G plane, B plane]`, each pixel mapped through `lut`, so no
/// intermediate image is allocated.
pub(crate) fn cv2_cubic_resize_to_chw_f32(
    image: &RgbImage,
    width: u32,
    height: u32,
    lut: &[f32; 256],
) -> Result<Vec<f32>, Error> {
    let (w, h) = (width as usize, height as usize);
    let mut data = vec![0f32; 3 * w * h];
    let (red, rest) = data.split_at_mut(w * h);
    let (green, blue) = rest.split_at_mut(w * h);
    if image.dimensions() == (width, height) && w > 0 && h > 0 {
        const CHUNK: usize = 8192;
        red.par_chunks_mut(CHUNK)
            .zip(green.par_chunks_mut(CHUNK))
            .zip(blue.par_chunks_mut(CHUNK))
            .zip(image.as_raw().par_chunks(3 * CHUNK))
            .for_each(|(((r, g), b), pixels)| {
                for (i, pixel) in pixels.as_chunks::<3>().0.iter().enumerate() {
                    r[i] = lut[pixel[0] as usize];
                    g[i] = lut[pixel[1] as usize];
                    b[i] = lut[pixel[2] as usize];
                }
            });
        return Ok(data);
    }
    let pass = Cv2CubicPass::new(image, width, height)?;
    red.par_chunks_mut(w)
        .zip(green.par_chunks_mut(w))
        .zip(blue.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((r, g), b))| {
            for x in 0..w {
                r[x] = lut[pass.value(y, x * 3) as usize];
                g[x] = lut[pass.value(y, x * 3 + 1) as usize];
                b[x] = lut[pass.value(y, x * 3 + 2) as usize];
            }
        });
    Ok(data)
}

/// The horizontal pass of OpenCV's separable cubic resize over the source
/// rows the vertical taps reference, plus those taps.
struct Cv2CubicPass {
    rows: Vec<i32>,
    stride: usize,
    vertical: Vec<Cv2CubicTap>,
}

impl Cv2CubicPass {
    fn new(image: &RgbImage, width: u32, height: u32) -> Result<Self, Error> {
        if image.width() == 0 || image.height() == 0 || width == 0 || height == 0 {
            return Err(Error::invalid_input(
                "Cubic resize requires nonempty images",
            ));
        }
        let horizontal = cv2_cubic_taps(image.width(), width);
        let vertical = cv2_cubic_taps(image.height(), height);
        let stride = width as usize * 3;
        let source_stride = image.width() as usize * 3;
        let raw = image.as_raw();
        let mut used = vec![false; image.height() as usize];
        for tap in &vertical {
            for &sy in &tap.indices {
                used[sy] = true;
            }
        }
        let mut rows = vec![0i32; stride * image.height() as usize];
        rows.par_chunks_mut(stride)
            .enumerate()
            .filter(|(y, _)| used[*y])
            .for_each(|(y, row)| {
                let source = &raw[y * source_stride..(y + 1) * source_stride];
                for (x, tap) in horizontal.iter().enumerate() {
                    let [i0, i1, i2, i3] = tap.indices.map(|sx| sx * 3);
                    let [w0, w1, w2, w3] = tap.weights;
                    for channel in 0..3 {
                        row[x * 3 + channel] = source[i0 + channel] as i32 * w0
                            + source[i1 + channel] as i32 * w1
                            + source[i2 + channel] as i32 * w2
                            + source[i3 + channel] as i32 * w3;
                    }
                }
            });
        Ok(Self {
            rows,
            stride,
            vertical,
        })
    }

    /// Output byte `index` (`x * 3 + channel`) of output row `y`.
    #[inline]
    fn value(&self, y: usize, index: usize) -> u8 {
        let tap = &self.vertical[y];
        let [s0, s1, s2, s3] = tap.indices.map(|sy| sy * self.stride + index);
        let [w0, w1, w2, w3] = tap.weights;
        let sum = self.rows[s0] * w0 + self.rows[s1] * w1 + self.rows[s2] * w2 + self.rows[s3] * w3;
        ((sum + (1 << 21)) >> 22).clamp(0, 255) as u8
    }
}

struct Cv2CubicTap {
    indices: [usize; 4],
    weights: [i32; 4],
}

fn cv2_cubic_taps(input: u32, output: u32) -> Vec<Cv2CubicTap> {
    // Adapted from OpenCV 4.13.0 imgproc/src/resize.cpp (Apache-2.0):
    // interpolateCubic, HResizeCubic and FixedPtCast. Coefficients are f32,
    // quantized to 11 bits with cvRound's ties-to-even; pixels round at 22 bits.
    let scale = 1. / (output as f64 / input as f64);
    (0..output)
        .map(|position| {
            let center = ((position as f64 + 0.5) * scale - 0.5) as f32;
            let base = center.floor() as i64;
            let x = center - base as f32;
            let a = -0.75f32;
            let c0 = ((a * (x + 1.) - 5. * a) * (x + 1.) + 8. * a) * (x + 1.) - 4. * a;
            let c1 = ((a + 2.) * x - (a + 3.)) * x * x + 1.;
            let c2 = ((a + 2.) * (1. - x) - (a + 3.)) * (1. - x) * (1. - x) + 1.;
            Cv2CubicTap {
                indices: std::array::from_fn(|k| {
                    (base + k as i64 - 1).clamp(0, input as i64 - 1) as usize
                }),
                weights: [c0, c1, c2, 1. - c0 - c1 - c2]
                    .map(|weight| (weight * 2048.).round_ties_even() as i32),
            }
        })
        .collect()
}

/// Normalization constants of Transformers' fast (torchvision) image processors, read from an
/// `image_processor` JSON object: `image_mean` and `image_std` divided by `rescale_factor` the way
/// `torch.tensor(values) * (1.0 / rescale_factor)` computes them, an `f32` product of the `f32`
/// values and the `f64` quotient rounded to `f32`. The processor then normalizes the raw
/// `0..=255` values as `(x - mean) / std` in `f32`. The values are read as `f64` from the JSON
/// because an `f32` rescale factor no longer divides 1 into exactly 255.
pub(crate) fn torchvision_normalization(
    processor: &serde_json::Value,
    model: &str,
) -> Result<([f32; 3], [f32; 3]), Error> {
    let triple = |key: &str| -> Result<[f64; 3], Error> {
        processor[key]
            .as_array()
            .and_then(|values| {
                let values: Option<Vec<f64>> = values.iter().map(|v| v.as_f64()).collect();
                <[f64; 3]>::try_from(values?).ok()
            })
            .filter(|values| values.iter().all(|v| v.is_finite()))
            .ok_or_else(|| {
                Error::config(format!(
                    "{model}: the image processor needs three finite {key} values"
                ))
            })
    };
    let (mean, std) = (triple("image_mean")?, triple("image_std")?);
    if std.contains(&0.0) {
        return Err(Error::config(format!(
            "{model}: image_std must be non-zero, got {std:?}"
        )));
    }
    let rescale_factor = match &processor["rescale_factor"] {
        serde_json::Value::Null => 1.0 / 255.0,
        value => value
            .as_f64()
            .filter(|factor| factor.is_finite() && *factor > 0.0)
            .ok_or_else(|| {
                Error::config(format!(
                    "{model}: rescale_factor must be a positive number, got {value}"
                ))
            })?,
    };
    Ok(fused_normalization(mean, std, rescale_factor))
}

fn fused_normalization(mean: [f64; 3], std: [f64; 3], rescale_factor: f64) -> ([f32; 3], [f32; 3]) {
    let inverse = (1.0 / rescale_factor) as f32;
    (
        mean.map(|value| value as f32 * inverse),
        std.map(|value| value as f32 * inverse),
    )
}

/// Bicubic resize matching torchvision's `resize(..., BICUBIC, antialias=True)` on a uint8 CPU tensor, which
/// Transformers' torchvision image processors run. It differs from [`pil_bicubic_resize`] by at most a few levels.
pub(crate) fn torch_bicubic_aa_resize(
    image: &RgbImage,
    width: u32,
    height: u32,
) -> Result<RgbImage, Error> {
    pil_resize(image, width, height, TORCH_BICUBIC_AA)
}

/// Pillow-exact bilinear RGB resize, including the rounded uint8 intermediate.
pub(crate) fn pil_bilinear_resize(
    image: &RgbImage,
    width: u32,
    height: u32,
) -> Result<RgbImage, Error> {
    pil_resize(image, width, height, PIL_BILINEAR)
}

/// Pillow-exact `Image.BOX` RGB resize.
pub(crate) fn pil_box_resize(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage, Error> {
    pil_resize(image, width, height, PIL_BOX)
}

/// PIL-exact `Image.LANCZOS` resize of an RGB image; see
/// [`pil_bicubic_resize`].
pub(crate) fn pil_lanczos_resize(
    image: &RgbImage,
    width: u32,
    height: u32,
) -> Result<RgbImage, Error> {
    pil_resize(image, width, height, PIL_LANCZOS)
}

/// Pillow `ImageOps.pad` for a square RGB canvas, including ties-to-even
/// rounding of both the contained size and the centered paste offset.
pub(crate) fn pil_pad_to_square(
    image: &RgbImage,
    size: u32,
    color: [u8; 3],
) -> Result<RgbImage, Error> {
    if image.width() == 0 || image.height() == 0 || size == 0 {
        return Err(Error::invalid_input(
            "square padding requires nonzero dimensions",
        ));
    }
    let (width, height) = image.dimensions();
    let round = |value: f64| (value.round_ties_even() as u32).max(1);
    let (new_width, new_height) = match width.cmp(&height) {
        std::cmp::Ordering::Equal => (size, size),
        std::cmp::Ordering::Greater => (
            size,
            round(f64::from(height) / f64::from(width) * f64::from(size)),
        ),
        std::cmp::Ordering::Less => (
            round(f64::from(width) / f64::from(height) * f64::from(size)),
            size,
        ),
    };
    let resized = pil_bicubic_resize(image, new_width, new_height)?;
    if (new_width, new_height) == (size, size) {
        return Ok(resized);
    }
    let mut canvas = RgbImage::from_pixel(size, size, image::Rgb(color));
    let offset = |free: u32| (f64::from(free) * 0.5).round_ties_even() as i64;
    if new_width != size {
        imageops::overlay(&mut canvas, &resized, offset(size - new_width), 0);
    } else {
        imageops::overlay(&mut canvas, &resized, 0, offset(size - new_height));
    }
    Ok(canvas)
}

fn pil_resize(
    image: &RgbImage,
    width: u32,
    height: u32,
    filter: PilFilter,
) -> Result<RgbImage, Error> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidInput {
            message: format!("pil_resize: invalid target {width}x{height}"),
        });
    }
    let (in_w, in_h) = image.dimensions();
    if width == in_w && height == in_h {
        return Ok(image.clone());
    }
    // Two passes with a rounded uint8 intermediate. Pillow (since 13.0) runs the vertical pass
    // first when the height shrinks by more than twice as many pixels as the width; torch always
    // starts with the horizontal pass.
    let shrink_h = i64::from(in_h) - i64::from(height);
    let shrink_w = i64::from(in_w) - i64::from(width);
    if !filter.torch_precision && shrink_h > 0 && shrink_h > 2 * shrink_w {
        let mid = pil_resample_vertical(image, height, filter)?;
        return if width == in_w {
            Ok(mid)
        } else {
            pil_resample_horizontal(&mid, width, filter)
        };
    }
    if width == in_w {
        return pil_resample_vertical(image, height, filter);
    }
    let mid = pil_resample_horizontal(image, width, filter)?;
    if height == in_h {
        Ok(mid)
    } else {
        pil_resample_vertical(&mid, height, filter)
    }
}

/// One horizontal resampling pass of [`pil_resize`].
fn pil_resample_horizontal(
    image: &RgbImage,
    width: u32,
    filter: PilFilter,
) -> Result<RgbImage, Error> {
    let (in_w, in_h) = image.dimensions();
    let axis = PilResampleAxis::new(in_w, width, filter);
    let src = image.as_raw();
    let src_stride = in_w as usize * 3;
    let out_stride = width as usize * 3;
    let mut buffer = vec![0u8; out_stride * in_h as usize];
    buffer
        .par_chunks_exact_mut(out_stride)
        .enumerate()
        .for_each(|(y, out_row)| {
            let src_row = &src[y * src_stride..(y + 1) * src_stride];
            for x in 0..width as usize {
                let base = axis.bases[x];
                let weights = &axis.weights[x];
                let mut acc = [0i64; 3];
                for (tap, weight) in weights.iter().enumerate() {
                    let weight = *weight as i64;
                    let pixel = &src_row[(base + tap) * 3..(base + tap) * 3 + 3];
                    for channel in 0..3 {
                        acc[channel] += weight * pixel[channel] as i64;
                    }
                }
                for channel in 0..3 {
                    out_row[x * 3 + channel] = pil_fixed_to_u8(acc[channel], axis.precision);
                }
            }
        });
    RgbImage::from_raw(width, in_h, buffer).ok_or_else(|| Error::InvalidInput {
        message: "pil_resize: horizontal pass buffer size mismatch".to_string(),
    })
}

/// One vertical resampling pass of [`pil_resize`].
fn pil_resample_vertical(
    image: &RgbImage,
    height: u32,
    filter: PilFilter,
) -> Result<RgbImage, Error> {
    let (width, in_h) = image.dimensions();
    let axis = PilResampleAxis::new(in_h, height, filter);
    let src = image.as_raw();
    let stride = width as usize * 3;
    let mut buffer = vec![0u8; stride * height as usize];
    buffer
        .par_chunks_exact_mut(stride)
        .enumerate()
        .for_each_init(
            || vec![0i64; stride],
            |acc, (y, out_row)| {
                let base = axis.bases[y];
                let weights = &axis.weights[y];
                acc.fill(0);
                for (tap, weight) in weights.iter().enumerate() {
                    let weight = *weight as i64;
                    let src_row = &src[(base + tap) * stride..(base + tap + 1) * stride];
                    for (accumulator, sample) in acc.iter_mut().zip(src_row) {
                        *accumulator += weight * *sample as i64;
                    }
                }
                for (sample, &accumulator) in out_row.iter_mut().zip(acc.iter()) {
                    *sample = pil_fixed_to_u8(accumulator, axis.precision);
                }
            },
        );
    RgbImage::from_raw(width, height, buffer).ok_or_else(|| Error::InvalidInput {
        message: "pil_resize: vertical pass buffer size mismatch".to_string(),
    })
}

/// Round up a value to the next multiple of a factor.
pub fn round_up_to_multiple(value: u32, multiple: u32) -> u32 {
    if multiple == 0 {
        return value;
    }
    value.div_ceil(multiple) * multiple
}

/// Smart resize calculating new dimensions based on pixel constraints and factor alignment.
///
/// Mirrors the Qwen2-VL-family `smart_resize` in transformers, including
/// Python's `round` (halves round to even).
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32), Error> {
    if factor == 0 {
        return Err(Error::InvalidInput {
            message: "smart_resize: factor must be > 0".to_string(),
        });
    }

    let height = height as f64;
    let width = width as f64;
    let factor_f = factor as f64;

    let max_dim = height.max(width);
    let min_dim = height.min(width);
    if min_dim > 0.0 && (max_dim / min_dim) > 200.0 {
        return Err(Error::InvalidInput {
            message: format!(
                "smart_resize: absolute aspect ratio must be <= 200, got {:.3}",
                max_dim / min_dim
            ),
        });
    }

    let mut h_bar = (height / factor_f).round_ties_even() * factor_f;
    let mut w_bar = (width / factor_f).round_ties_even() * factor_f;

    let area = h_bar * w_bar;
    if area > max_pixels as f64 {
        let beta = ((height * width) / max_pixels as f64).sqrt();
        h_bar = ((height / beta) / factor_f).floor() * factor_f;
        w_bar = ((width / beta) / factor_f).floor() * factor_f;
        if h_bar < factor_f {
            h_bar = factor_f;
        }
        if w_bar < factor_f {
            w_bar = factor_f;
        }
        // After scaling down, ensure we don't violate min_pixels due to quantization
        if (h_bar * w_bar) < min_pixels as f64 {
            return Err(Error::InvalidInput {
                message: format!(
                    "smart_resize: cannot satisfy both min_pixels={} and max_pixels={} constraints after quantization",
                    min_pixels, max_pixels
                ),
            });
        }
    } else if area < min_pixels as f64 {
        let beta = (min_pixels as f64 / (height * width)).sqrt();
        h_bar = ((height * beta) / factor_f).ceil() * factor_f;
        w_bar = ((width * beta) / factor_f).ceil() * factor_f;
        // Ensure minimum dimensions are at least factor_f
        if h_bar < factor_f {
            h_bar = factor_f;
        }
        if w_bar < factor_f {
            w_bar = factor_f;
        }
        // After scaling up, ensure we don't violate max_pixels due to quantization
        if (h_bar * w_bar) > max_pixels as f64 {
            return Err(Error::InvalidInput {
                message: format!(
                    "smart_resize: cannot satisfy both min_pixels={} and max_pixels={} constraints after quantization",
                    min_pixels, max_pixels
                ),
            });
        }
    }

    Ok((h_bar as u32, w_bar as u32))
}

/// Clamp dimensions to a maximum image size while maintaining aspect ratio and factor divisibility.
///
/// Used by HunyuanOCR.
pub fn clamp_to_max_image_size(
    height: u32,
    width: u32,
    factor: u32,
    max_image_size: usize,
) -> Result<(u32, u32), Error> {
    if factor == 0 {
        return Err(Error::InvalidInput {
            message: "clamp_to_max_image_size: factor must be > 0".to_string(),
        });
    }
    let max_image_size = u32::try_from(max_image_size).map_err(|_| Error::Config {
        message: format!("max_image_size too large: {max_image_size}"),
    })?;
    if max_image_size == 0 {
        return Err(Error::Config {
            message: "max_image_size must be > 0".to_string(),
        });
    }
    if max_image_size < factor {
        return Err(Error::Config {
            message: format!("max_image_size {max_image_size} must be >= factor={factor}"),
        });
    }

    let max_dim = height.max(width);
    if max_dim <= max_image_size {
        return Ok((height, width));
    }

    let scale = max_image_size as f64 / max_dim as f64;
    let factor_f = factor as f64;

    let mut h = (((height as f64) * scale) / factor_f).floor() * factor_f;
    let mut w = (((width as f64) * scale) / factor_f).floor() * factor_f;

    // Ensure non-zero dims and factor divisibility.
    if h < factor_f {
        h = factor_f;
    }
    if w < factor_f {
        w = factor_f;
    }

    let h = h as u32;
    let w = w as u32;

    Ok((h, w))
}

/// Resize an image for MinerU2.5 inference.
///
/// Handles two cases:
/// 1. If the aspect ratio exceeds `max_aspect_ratio`, the image is padded with
///    white to bring it within bounds.
/// 2. If the minimum edge is below `min_edge`, the image is scaled up.
///
/// Empty images are returned unchanged.
pub fn resize_for_mineru(image: &RgbImage, min_edge: u32, max_aspect_ratio: f32) -> RgbImage {
    resize_padded(image, min_edge, max_aspect_ratio, ResizeRounding::Up)
        .unwrap_or_else(|_| image.clone())
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ResizeRounding {
    Up,
    Nearest,
}

pub(crate) fn resize_padded(
    image: &RgbImage,
    min_edge: u32,
    max_aspect_ratio: f32,
    rounding: ResizeRounding,
) -> Result<RgbImage, Error> {
    use std::borrow::Cow;
    let (mut w, mut h) = image.dimensions();
    if w == 0 || h == 0 || !max_aspect_ratio.is_finite() || max_aspect_ratio <= 0. {
        return Err(Error::invalid_input(
            "resize requires a nonempty image and a positive aspect bound",
        ));
    }
    let mut out = Cow::Borrowed(image);
    if f64::from(w.max(h)) / f64::from(w.min(h)) > f64::from(max_aspect_ratio) {
        let (new_w, new_h) = if w > h {
            (
                w,
                (f64::from(w) / f64::from(max_aspect_ratio)).ceil() as u32,
            )
        } else {
            (
                (f64::from(h) / f64::from(max_aspect_ratio)).ceil() as u32,
                h,
            )
        };
        let mut canvas = RgbImage::from_pixel(new_w, new_h, image::Rgb([255; 3]));
        imageops::overlay(
            &mut canvas,
            image,
            ((new_w - w) / 2) as i64,
            ((new_h - h) / 2) as i64,
        );
        out = Cow::Owned(canvas);
        (w, h) = out.dimensions();
    }
    if w.min(h) < min_edge {
        let scale = f64::from(min_edge) / f64::from(w.min(h));
        let round = |value: f64| {
            match rounding {
                ResizeRounding::Up => value.ceil(),
                ResizeRounding::Nearest => value.round_ties_even(),
            }
            .max(1.) as u32
        };
        out = Cow::Owned(pil_bicubic_resize(
            &out,
            round(f64::from(w) * scale),
            round(f64::from(h) * scale),
        )?);
    }
    Ok(out.into_owned())
}

/// Loads an image from disk and converts it to RGB.
///
/// The format comes from the file's contents, not its name, so extensionless
/// and mislabelled files load. `image::open` would pick the decoder from the
/// path suffix and reject both.
pub fn load_image(path: impl AsRef<std::path::Path>) -> Result<RgbImage, crate::Error> {
    let file = std::io::BufReader::new(std::fs::File::open(path.as_ref())?);
    let decoded = image::ImageReader::new(file)
        .with_guessed_format()?
        .decode()?;
    Ok(decoded.to_rgb8())
}

/// Decodes an image from memory and converts it to RGB.
pub fn load_image_from_memory(bytes: &[u8]) -> Result<RgbImage, crate::Error> {
    Ok(image::load_from_memory(bytes)?.to_rgb8())
}

#[cfg(test)]
mod tests {

    #[test]
    fn torchvision_normalization_matches_torch_rounding() {
        // `torch.tensor(mean) * (1.0 / 0.00392156862745098)` in Transformers 5.5.4: the CLIP constants
        // differ from the `f64` products in the last bit, the 0.5 ones are exact.
        let clip = serde_json::json!({
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "rescale_factor": 0.00392156862745098,
        });
        let (mean, std) = torchvision_normalization(&clip, "test").unwrap();
        assert_eq!(mean, [122.770_94, 116.746_02, 104.093_735]);
        assert_eq!(std, [68.500_534, 66.632_164, 70.323_16]);
        let half = serde_json::json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]});
        assert_eq!(
            torchvision_normalization(&half, "test").unwrap(),
            ([127.5; 3], [127.5; 3])
        );
        for bad in [
            serde_json::json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.0, 0.5]}),
            serde_json::json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "rescale_factor": 0}),
            serde_json::json!({"image_mean": [0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}),
        ] {
            assert!(torchvision_normalization(&bad, "test").is_err(), "{bad}");
        }
    }
    use super::*;

    #[test]
    fn mineru_resize_preserves_empty_images() {
        for (width, height) in [(0, 0), (0, 10)] {
            let image = RgbImage::new(width, height);
            assert_eq!(resize_for_mineru(&image, 28, 50.0), image);
        }
    }

    #[test]
    fn square_padding_matches_pillow_size_and_offset_rounding() {
        let white = image::Rgb([255; 3]);
        let gray = image::Rgb([127; 3]);
        let source = RgbImage::from_pixel(2048, 1025, white);
        let out = pil_pad_to_square(&source, 1024, [127; 3]).unwrap();
        assert_eq!(out.get_pixel(512, 255), &gray);
        assert_eq!(out.get_pixel(512, 256), &white);
        assert_eq!(out.get_pixel(512, 767), &white);
        assert_eq!(out.get_pixel(512, 768), &gray);
        // Three free rows center at round(1.5) = 2, rather than floor(1.5).
        let out = pil_pad_to_square(&RgbImage::from_pixel(2, 1, white), 6, [127; 3]).unwrap();
        assert_eq!(out.get_pixel(3, 1), &gray);
        assert_eq!(out.get_pixel(3, 2), &white);
        assert_eq!(out.get_pixel(3, 4), &white);
        assert_eq!(out.get_pixel(3, 5), &gray);
    }

    /// Bit-exactness against Pillow is the entire point of the PIL resize:
    /// the golden pairs below were produced with Pillow 12.1.0
    /// (`Image.resize(..., Image.BICUBIC)`) from a deterministic 12x9 RGB
    /// pattern, covering a downscale (7x5) and an upscale (13x10) of both
    /// axes.
    #[test]
    fn pil_bicubic_resize_matches_pillow() {
        let src = [
            0, 0, 0, 23, 11, 3, 46, 22, 6, 69, 33, 9, 92, 44, 12, 115, 55, 15, 138, 66, 18, 161,
            77, 21, 184, 88, 24, 207, 99, 27, 230, 110, 30, 253, 121, 33, 5, 29, 61, 28, 40, 64,
            51, 51, 67, 74, 62, 70, 97, 73, 73, 120, 84, 76, 143, 95, 79, 166, 106, 82, 189, 117,
            85, 212, 128, 88, 235, 139, 91, 2, 150, 94, 10, 58, 122, 33, 69, 125, 56, 80, 128, 79,
            91, 131, 102, 102, 134, 125, 113, 137, 148, 124, 140, 171, 135, 143, 194, 146, 146,
            217, 157, 149, 240, 168, 152, 7, 179, 155, 15, 87, 183, 38, 98, 186, 61, 109, 189, 84,
            120, 192, 107, 131, 195, 130, 142, 198, 153, 153, 201, 176, 164, 204, 199, 175, 207,
            222, 186, 210, 245, 197, 213, 12, 208, 216, 20, 116, 244, 43, 127, 247, 66, 138, 250,
            89, 149, 253, 112, 160, 0, 135, 171, 3, 158, 182, 6, 181, 193, 9, 204, 204, 12, 227,
            215, 15, 250, 226, 18, 17, 237, 21, 25, 145, 49, 48, 156, 52, 71, 167, 55, 94, 178, 58,
            117, 189, 61, 140, 200, 64, 163, 211, 67, 186, 222, 70, 209, 233, 73, 232, 244, 76,
            255, 255, 79, 22, 10, 82, 30, 174, 110, 53, 185, 113, 76, 196, 116, 99, 207, 119, 122,
            218, 122, 145, 229, 125, 168, 240, 128, 191, 251, 131, 214, 6, 134, 237, 17, 137, 4,
            28, 140, 27, 39, 143, 35, 203, 171, 58, 214, 174, 81, 225, 177, 104, 236, 180, 127,
            247, 183, 150, 2, 186, 173, 13, 189, 196, 24, 192, 219, 35, 195, 242, 46, 198, 9, 57,
            201, 32, 68, 204, 40, 232, 232, 63, 243, 235, 86, 254, 238, 109, 9, 241, 132, 20, 244,
            155, 31, 247, 178, 42, 250, 201, 53, 253, 224, 64, 0, 247, 75, 3, 14, 86, 6, 37, 97, 9,
        ];
        let expected = [
            11, 17, 27, 49, 35, 32, 89, 55, 37, 129, 74, 43, 168, 92, 48, 213, 112, 53, 178, 130,
            58, 20, 66, 140, 58, 84, 145, 98, 104, 150, 138, 123, 156, 177, 141, 161, 227, 161,
            166, 104, 184, 171, 29, 120, 188, 67, 138, 196, 107, 159, 102, 147, 182, 59, 186, 202,
            67, 239, 229, 72, 124, 206, 77, 38, 173, 94, 76, 195, 99, 116, 216, 104, 156, 199, 110,
            199, 167, 118, 207, 91, 130, 49, 62, 135, 47, 228, 207, 85, 211, 212, 125, 106, 217,
            165, 28, 226, 210, 40, 183, 195, 51, 95, 16, 76, 102,
        ];
        let src = RgbImage::from_raw(12, 9, src.to_vec()).expect("source buffer");
        let out = pil_bicubic_resize(&src, 7, 5).expect("resize");
        assert_eq!(out.dimensions(), (7, 5));
        assert_eq!(out.as_raw(), &expected[..], "must match Pillow bit-for-bit");
        // Upscale golden from the same source, also Pillow 12.1.0.
        let expected_up = [
            0, 0, 0, 20, 9, 2, 42, 19, 4, 63, 29, 7, 84, 39, 10, 105, 49, 13, 127, 60, 16, 148, 70,
            18, 169, 80, 21, 190, 90, 24, 211, 100, 27, 233, 110, 29, 255, 120, 32, 4, 24, 51, 24,
            34, 54, 46, 44, 56, 67, 54, 59, 88, 64, 62, 109, 74, 65, 131, 85, 68, 152, 95, 70, 173,
            105, 73, 194, 115, 76, 219, 125, 79, 219, 135, 81, 29, 145, 84, 9, 51, 107, 29, 61,
            110, 51, 71, 112, 72, 81, 115, 93, 91, 118, 114, 101, 121, 136, 112, 124, 157, 122,
            126, 178, 132, 129, 199, 142, 132, 224, 152, 135, 220, 162, 137, 0, 172, 140, 13, 77,
            162, 33, 87, 165, 55, 97, 167, 76, 107, 169, 97, 117, 186, 118, 127, 195, 140, 138,
            198, 161, 148, 200, 182, 158, 203, 203, 168, 206, 228, 178, 209, 225, 188, 211, 6, 198,
            214, 18, 103, 234, 38, 113, 237, 60, 123, 239, 81, 133, 244, 102, 143, 134, 123, 153,
            85, 145, 164, 90, 166, 174, 92, 187, 184, 95, 208, 194, 98, 233, 204, 101, 230, 215,
            103, 11, 242, 106, 22, 129, 159, 42, 139, 162, 64, 149, 164, 85, 159, 169, 106, 169,
            59, 127, 179, 11, 149, 190, 15, 170, 199, 17, 191, 215, 20, 212, 235, 23, 240, 246, 26,
            248, 244, 28, 15, 136, 31, 27, 155, 51, 47, 165, 54, 69, 175, 56, 90, 185, 59, 111,
            195, 75, 132, 211, 84, 154, 227, 87, 175, 240, 89, 196, 218, 92, 219, 162, 95, 229,
            178, 98, 163, 170, 100, 21, 0, 103, 31, 181, 125, 51, 191, 128, 73, 201, 130, 94, 216,
            133, 115, 230, 136, 136, 203, 139, 158, 188, 142, 179, 209, 144, 200, 141, 149, 229, 0,
            156, 202, 8, 159, 0, 20, 161, 29, 47, 164, 36, 208, 181, 56, 218, 184, 78, 228, 186,
            99, 215, 189, 120, 229, 192, 141, 86, 195, 163, 0, 198, 184, 9, 201, 205, 23, 194, 233,
            43, 177, 210, 53, 180, 1, 63, 182, 33, 73, 185, 40, 233, 233, 60, 243, 236, 82, 255,
            238, 103, 59, 241, 124, 0, 244, 145, 24, 247, 167, 38, 250, 188, 48, 255, 209, 58, 174,
            237, 68, 0, 214, 78, 0, 5, 88, 1, 37, 98, 4,
        ];
        let up = pil_bicubic_resize(&src, 13, 10).expect("upscale");
        assert_eq!(up.dimensions(), (13, 10));
        assert_eq!(
            up.as_raw(),
            &expected_up[..],
            "upscale must match Pillow too"
        );
        let identity = pil_bicubic_resize(&src, 12, 9).expect("identity");
        assert_eq!(identity.as_raw(), src.as_raw());
    }

    /// Pillow 13 runs the vertical pass first when the height shrinks by more than twice as many
    /// pixels as the width (6x9 -> 7x3 here); the golden is Pillow 13.0.0
    /// `Image.resize((7, 3), Image.BICUBIC)`, which a horizontal-first resize misses by one level
    /// at several pixels.
    #[test]
    fn pil_resize_runs_a_dominant_vertical_shrink_first() {
        let src: Vec<u8> = (0..9u32)
            .flat_map(|y| {
                (0..6u32).flat_map(move |x| {
                    [
                        (x * 37 + y * 11) % 256,
                        (x * x * 13 + y * 29) % 256,
                        ((x ^ y) * 41) % 256,
                    ]
                    .map(|v| v as u8)
                })
            })
            .collect();
        let src = RgbImage::from_raw(6, 9, src).expect("source buffer");
        let expected = [
            11, 31, 44, 40, 39, 49, 73, 65, 64, 105, 124, 61, 136, 162, 108, 169, 138, 191, 198,
            98, 152, 43, 116, 171, 72, 124, 149, 105, 162, 121, 137, 169, 101, 168, 112, 73, 202,
            80, 49, 236, 195, 88, 75, 201, 119, 104, 214, 139, 137, 202, 157, 169, 108, 188, 207,
            77, 184, 203, 151, 117, 93, 104, 61,
        ];
        assert_eq!(
            pil_bicubic_resize(&src, 7, 3).unwrap().as_raw(),
            &expected[..]
        );
    }

    /// torchvision 0.28 `resize(..., BICUBIC, antialias=True)` of a uint8 7x6 pattern: a downscale to 4x3 and a
    /// mixed resize to 5x9, where Pillow's fixed-precision weights round differently.
    #[test]
    fn torch_bicubic_aa_resize_matches_torchvision() {
        let src: Vec<u8> = (0..42u32)
            .flat_map(|i| (0..3u32).map(move |c| ((i * 37 + c * 91) % 256) as u8))
            .collect();
        let src = RgbImage::from_raw(7, 6, src).expect("source buffer");
        let down = [
            17, 108, 201, 79, 176, 48, 147, 195, 67, 209, 42, 135, 23, 114, 207, 85, 182, 54, 153,
            201, 73, 215, 48, 141, 28, 119, 212, 90, 187, 59, 158, 206, 78, 220, 53, 146,
        ];
        assert_eq!(
            torch_bicubic_aa_resize(&src, 4, 3).unwrap().as_raw(),
            &down[..]
        );
        let mixed = [
            9, 100, 205, 58, 149, 94, 111, 215, 24, 164, 145, 90, 213, 34, 139, 10, 101, 206, 59,
            150, 95, 112, 216, 25, 165, 146, 91, 214, 35, 140, 12, 103, 208, 61, 152, 97, 114, 218,
            27, 167, 148, 93, 216, 37, 142, 15, 106, 211, 64, 155, 100, 117, 221, 30, 170, 151, 96,
            219, 40, 145, 17, 108, 213, 66, 157, 102, 119, 223, 32, 172, 153, 98, 221, 42, 147, 18,
            109, 214, 67, 158, 103, 120, 224, 33, 173, 154, 99, 222, 43, 148, 21, 112, 217, 70,
            161, 106, 123, 227, 36, 176, 157, 102, 225, 46, 151, 23, 114, 219, 72, 163, 108, 125,
            229, 38, 178, 159, 104, 227, 48, 153, 24, 115, 220, 73, 164, 109, 126, 230, 39, 179,
            160, 105, 228, 49, 154,
        ];
        assert_eq!(
            torch_bicubic_aa_resize(&src, 5, 9).unwrap().as_raw(),
            &mixed[..]
        );
    }

    /// PaddleOCR-VL's spotting upscale: Pillow 12.1.0
    /// `Image.resize((10, 8), Image.LANCZOS)` of the 5x4 pattern below.
    #[test]
    fn pil_lanczos_resize_matches_pillow() {
        let src: Vec<u8> = (0..4u32)
            .flat_map(|y| (0..5u32).flat_map(move |x| (0..3u32).map(move |c| (x, y, c))))
            .map(|(x, y, c)| ((x * 67 + y * 131 + c * 29) * 53 % 256) as u8)
            .collect();
        let expected = [
            3, 3, 0, 39, 40, 51, 157, 158, 193, 240, 241, 255, 209, 210, 222, 173, 174, 169, 163,
            164, 162, 143, 144, 146, 126, 127, 128, 118, 119, 120, 0, 0, 7, 52, 53, 39, 184, 185,
            137, 255, 255, 209, 221, 222, 206, 177, 178, 188, 168, 169, 174, 151, 152, 151, 134,
            135, 135, 125, 126, 127, 0, 0, 32, 72, 73, 20, 211, 212, 44, 255, 255, 94, 235, 236,
            179, 188, 189, 220, 182, 183, 199, 168, 169, 164, 151, 152, 151, 142, 143, 144, 15, 16,
            57, 69, 70, 13, 160, 161, 0, 221, 221, 27, 255, 255, 193, 234, 234, 255, 214, 215, 232,
            183, 184, 178, 167, 168, 167, 161, 162, 163, 57, 58, 71, 45, 46, 30, 47, 48, 0, 119,
            120, 62, 245, 246, 227, 255, 255, 255, 243, 244, 250, 191, 192, 191, 179, 180, 180,
            176, 177, 178, 88, 89, 84, 51, 52, 61, 12, 13, 40, 47, 48, 75, 151, 152, 162, 212, 212,
            208, 238, 239, 238, 216, 217, 219, 203, 204, 205, 191, 192, 193, 96, 97, 95, 79, 80,
            85, 56, 57, 70, 32, 33, 47, 43, 44, 49, 109, 110, 109, 214, 215, 215, 246, 246, 247,
            228, 229, 231, 201, 202, 203, 96, 97, 100, 97, 98, 97, 93, 94, 88, 36, 36, 29, 0, 0, 0,
            46, 47, 50, 197, 198, 199, 255, 255, 255, 241, 242, 243, 206, 207, 208,
        ];
        let src = RgbImage::from_raw(5, 4, src).expect("source buffer");
        let out = pil_lanczos_resize(&src, 10, 8).expect("resize");
        assert_eq!(out.as_raw(), &expected[..], "must match Pillow bit-for-bit");
    }

    #[test]
    fn pil_bilinear_resize_matches_pillow() {
        // Pillow Image.resize(..., Image.Resampling.BILINEAR), RGB uint8.
        let src = RgbImage::from_fn(5, 4, |x, y| {
            image::Rgb([
                ((x * 71 + y * 13) % 256) as u8,
                ((x * 31 + y * 83) % 256) as u8,
                ((x * 109 + y * 47) % 256) as u8,
            ])
        });
        let down = pil_bilinear_resize(&src, 3, 2).unwrap();
        assert_eq!(
            down.as_raw(),
            &[
                39, 72, 81, 151, 113, 113, 116, 134, 146, 60, 156, 154, 172, 118, 126, 137, 81,
                115,
            ]
        );
        let up = pil_bilinear_resize(&src, 7, 6).unwrap();
        assert_eq!(
            up.as_raw(),
            &[
                0, 0, 0, 41, 18, 62, 91, 40, 140, 142, 62, 218, 193, 84, 113, 134, 106, 118, 28,
                124, 180, 7, 42, 24, 48, 60, 86, 98, 82, 127, 149, 104, 114, 200, 126, 100, 141,
                148, 142, 35, 166, 204, 15, 97, 55, 56, 115, 117, 106, 137, 122, 157, 159, 17, 208,
                150, 95, 149, 160, 154, 43, 178, 192, 24, 152, 86, 65, 170, 148, 115, 192, 153,
                166, 214, 48, 217, 84, 126, 158, 45, 113, 52, 63, 53, 33, 208, 118, 74, 152, 180,
                124, 120, 185, 175, 142, 80, 226, 72, 158, 167, 58, 126, 61, 76, 42, 39, 249, 141,
                80, 120, 203, 130, 33, 208, 181, 55, 103, 232, 77, 181, 173, 99, 149, 67, 117, 65,
            ]
        );
    }

    /// Callers pass paths straight from a CLI, where an extensionless or
    /// mislabelled file is ordinary. The format must come from the bytes.
    #[test]
    fn loads_images_whose_name_does_not_match_their_format() {
        let dir = std::env::temp_dir().join("oar_vl_load_image_by_content");
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let mut png = Vec::new();
        RgbImage::from_pixel(3, 2, ::image::Rgb([1, 2, 3]))
            .write_with_encoder(::image::codecs::png::PngEncoder::new(&mut png))
            .expect("encode png");

        for name in ["no_extension", "actually_a_png.jpg"] {
            let path = dir.join(name);
            std::fs::write(&path, &png).expect("write fixture");
            let loaded = load_image(&path).expect("load by content");
            assert_eq!(loaded.dimensions(), (3, 2));
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn test_patchify_merge_grouped_ordering() {
        // channel=2, height=width=4, patch_size=2, merge_size=2 => one 2x2
        // merge block of 2x2-pixel patches, temporal=1, grid_t=1.
        let channel = 2usize;
        let (height, width) = (4usize, 4usize);
        let (patch_size, merge_size, temporal) = (2usize, 2usize, 1usize);
        let (grid_t, grid_h, grid_w) = (1usize, 2usize, 2usize);

        // frame[c*16 + y*4 + x] = c*100 + y*10 + x
        let mut frame = vec![0.0f32; channel * height * width];
        for c in 0..channel {
            for y in 0..height {
                for x in 0..width {
                    frame[c * height * width + y * width + x] = (c * 100 + y * 10 + x) as f32;
                }
            }
        }
        let frames: Vec<&[f32]> = vec![frame.as_slice()];

        let flat = patchify_merge_grouped(
            &frames, channel, height, width, grid_t, grid_h, grid_w, patch_size, merge_size,
            temporal,
        );

        // Expected order: (hm, wm) over the merge block, then channel, then the
        // 2x2 pixels of each patch laid out row-major.
        let expected: Vec<f32> = vec![
            0., 1., 10., 11., 100., 101., 110., 111., // hm0,wm0: c0 then c1
            2., 3., 12., 13., 102., 103., 112., 113., // hm0,wm1
            20., 21., 30., 31., 120., 121., 130., 131., // hm1,wm0
            22., 23., 32., 33., 122., 123., 132., 133., // hm1,wm1
        ];
        assert_eq!(flat, expected);
        // num_patches * patch_dim = (1*2*2) * (2*1*2*2) = 4 * 8 = 32
        assert_eq!(flat.len(), 32);
    }

    #[test]
    fn test_patchify_merge_grouped_merge1_is_raster() {
        // merge_size=1 => patches are emitted in raster (gh, gw) order, each
        // patch being a contiguous channel-major block.
        let channel = 1usize;
        let (height, width) = (2usize, 4usize);
        let (patch_size, merge_size, temporal) = (2usize, 1usize, 1usize);
        let (grid_t, grid_h, grid_w) = (1usize, 1usize, 2usize);

        let mut frame = vec![0.0f32; channel * height * width];
        for y in 0..height {
            for x in 0..width {
                frame[y * width + x] = (y * width + x) as f32;
            }
        }
        let frames: Vec<&[f32]> = vec![frame.as_slice()];

        let flat = patchify_merge_grouped(
            &frames, channel, height, width, grid_t, grid_h, grid_w, patch_size, merge_size,
            temporal,
        );

        // Patch (0,0): x in {0,1}; patch (0,1): x in {2,3}
        let expected: Vec<f32> = vec![
            0., 1., 4., 5., // first patch
            2., 3., 6., 7., // second patch
        ];
        assert_eq!(flat, expected);
    }

    #[test]
    fn test_smart_resize_matches_the_python_reference() -> Result<(), Error> {
        // 70 / 28 = 2.5 rounds to 2 like Python's `round`.
        assert_eq!(smart_resize(70, 210, 28, 3_136, 12_845_056)?, (56, 224));
        assert_eq!(smart_resize(350, 630, 28, 3_136, 12_845_056)?, (336, 616));
        Ok(())
    }

    #[test]
    fn test_clamp_to_max_image_size_keeps_factor_divisible() -> Result<(), Error> {
        let factor = 32;
        let (h, w) = clamp_to_max_image_size(3008, 512, factor, 2048)?;
        assert!(h <= 2048);
        assert!(w <= 2048);
        assert_eq!(h % factor, 0);
        assert_eq!(w % factor, 0);
        Ok(())
    }
}
