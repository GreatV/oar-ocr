//! Formula preprocessing utilities for formula recognition models.
//!
//! This module provides reusable preprocessing pipelines for formula recognition,
//! including image normalization, margin cropping, and tensor formatting.

use crate::core::OCRError;
use image::imageops::{FilterType, overlay, resize};
use image::{DynamicImage, Rgb, RgbImage};
use ndarray::{Array2, Array3, Array4};
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

// Static regex patterns for LaTeX normalization
static CHINESE_TEXT_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\text\s*\{([^{}]*[\u{4e00}-\u{9fff}]+[^{}]*)\}")
        .expect("static regex: Chinese text pattern")
});

static TEXT_COMMAND_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\\(operatorname|mathrm|text|mathbf)\s?\*?\s*\{.*?\})")
        .expect("static regex: text command pattern")
});

static LETTER_TO_NONLETTER_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([a-zA-Z])\s+([^a-zA-Z])").expect("static regex: letter to nonletter pattern")
});

/// Configuration parameters for formula preprocessing pipeline.
#[derive(Debug, Clone, Copy)]
pub struct FormulaPreprocessParams {
    /// Target image size (width, height) after preprocessing
    pub target_size: (u32, u32),
    /// Threshold for binarizing image during margin cropping (0-255)
    pub crop_threshold: u8,
    /// Padding alignment requirement for output tensor dimensions
    pub padding_multiple: usize,
    /// Mean values for channel-wise normalization in HWC order
    pub normalize_mean: [f32; 3],
    /// Standard deviation for channel-wise normalization in HWC order
    pub normalize_std: [f32; 3],
}

/// Formula recognition preprocessor with margin cropping, resize-and-pad,
/// normalization and grayscale conversion, followed by 4D tensor formatting.
#[derive(Debug, Clone)]
pub struct FormulaPreprocessor {
    params: FormulaPreprocessParams,
}

// DynamicImage::to_luma8 uses the image's CICP primaries, unlike Pixel::to_luma.
// Convert the RGB basis once to get image's exact coefficients, including its
// fallback for unspecified primaries, without allocating a grayscale page.
fn luma8(img: &RgbImage) -> impl Fn(&Rgb<u8>) -> u8 + use<> {
    let mut basis = RgbImage::from_fn(3, 1, |x, _| {
        let mut rgb = [0; 3];
        rgb[x as usize] = 255;
        Rgb(rgb)
    });
    basis.set_rgb_primaries(img.color_space().primaries);
    let weights = DynamicImage::ImageRgb8(basis).to_luma32f();
    let [r, g, b] = [
        weights.as_raw()[0],
        weights.as_raw()[1],
        weights.as_raw()[2],
    ];
    // Match image 0.25.10's expand_rgb, multiply_accumulate and clamp_from_f32.
    let add = |acc: f32, channel: u8, weight: f32| {
        let value = channel as f32 * (1. / 255.);
        if cfg!(any(
            all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "fma"
            ),
            all(target_arch = "aarch64", target_feature = "neon")
        )) {
            value.mul_add(weight, acc)
        } else {
            acc + value * weight
        }
    };
    move |p| (add(add(add(0., p[0], r), p[1], g), p[2], b) * 255.).round() as u8
}

impl FormulaPreprocessor {
    /// Creates a new preprocessor with the specified parameters.
    pub fn new(params: FormulaPreprocessParams) -> Self {
        Self { params }
    }

    /// Preprocesses a batch of images through the complete pipeline.
    ///
    /// # Arguments
    /// * `images` - Input images as RGB8 format
    ///
    /// # Returns
    /// A 4D tensor of shape [batch, channels, height, width] ready for model inference
    pub fn preprocess_batch(&self, images: &[RgbImage]) -> Result<ndarray::Array4<f32>, OCRError> {
        let mut normalized = Vec::with_capacity(images.len());

        for image in images {
            let cropped = self.crop_margin(image);
            let resized = self.resize_and_pad(&cropped);
            let normalized_image = self.normalize_and_to_grayscale(&resized);
            normalized.push(normalized_image);
        }

        self.format_to_tensor(normalized)
    }

    /// Removes background margins: binarizes (grayscale, normalized, thresholded)
    /// and crops to the foreground bounding box.
    fn crop_margin<'a>(&self, img: &'a RgbImage) -> Cow<'a, RgbImage> {
        let luma = luma8(img);
        let (mut min, mut max) = (u8::MAX, u8::MIN);
        for pixel in img.pixels() {
            let val = luma(pixel);
            min = min.min(val);
            max = max.max(val);
        }
        if min >= max {
            return Cow::Borrowed(img);
        }

        // Preserve the original floating-point normalization and u8 truncation.
        let mut foreground = [false; 256];
        for val in min..=max {
            let normalized = ((val - min) as f32 / (max - min) as f32 * 255.) as u8;
            foreground[val as usize] = normalized < self.params.crop_threshold;
        }
        let (width, height) = img.dimensions();
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (width, height, 0, 0);
        for (x, y, pixel) in img.enumerate_pixels() {
            if foreground[luma(pixel) as usize] {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        if min_x >= max_x
            || min_y >= max_y
            || (min_x, min_y, max_x + 1, max_y + 1) == (0, 0, width, height)
        {
            return Cow::Borrowed(img);
        }
        Cow::Owned(
            image::imageops::crop_imm(img, min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
                .to_image(),
        )
    }

    fn resize_and_pad(&self, img: &RgbImage) -> RgbImage {
        resize_and_pad_formula(img, self.params.target_size, Rgb([0; 3]))
    }

    /// Normalizes and converts to grayscale, following UniMERNet's preprocessing:
    /// per-channel normalize (BGR order, for OpenCV compatibility), luminance
    /// grayscale (0.299R + 0.587G + 0.114B), then replicate to 3 channels.
    fn normalize_and_to_grayscale(&self, img: &RgbImage) -> Array3<f32> {
        let (width, height) = img.dimensions();

        const SCALE: f32 = 1.0 / 255.0;
        let mean = self.params.normalize_mean;
        let std = self.params.normalize_std;

        // Normalize RGB channels (BGR order for OpenCV compatibility)
        let mut normalized = Array3::<f32>::zeros((height as usize, width as usize, 3));
        for (x, y, pixel) in img.enumerate_pixels() {
            let r = pixel[0] as f32;
            let g = pixel[1] as f32;
            let b = pixel[2] as f32;

            // BGR order to match OpenCV convention
            normalized[[y as usize, x as usize, 0]] =
                (b * SCALE - mean[0]) / std[0].max(f32::EPSILON);
            normalized[[y as usize, x as usize, 1]] =
                (g * SCALE - mean[1]) / std[1].max(f32::EPSILON);
            normalized[[y as usize, x as usize, 2]] =
                (r * SCALE - mean[2]) / std[2].max(f32::EPSILON);
        }

        // Convert to grayscale using standard luminance formula
        // Y = 0.299*R + 0.587*G + 0.114*B (in RGB order)
        // In BGR order: Y = 0.114*B + 0.587*G + 0.299*R
        let mut grayscale = Array2::<f32>::zeros((height as usize, width as usize));
        for y in 0..height as usize {
            for x in 0..width as usize {
                let b = normalized[[y, x, 0]];
                let g = normalized[[y, x, 1]];
                let r = normalized[[y, x, 2]];
                grayscale[[y, x]] = 0.114 * b + 0.587 * g + 0.299 * r;
            }
        }

        // Replicate grayscale channel to 3 channels
        let mut result = Array3::<f32>::zeros((height as usize, width as usize, 3));
        for y in 0..height as usize {
            for x in 0..width as usize {
                let gray_val = grayscale[[y, x]];
                result[[y, x, 0]] = gray_val;
                result[[y, x, 1]] = gray_val;
                result[[y, x, 2]] = gray_val;
            }
        }

        result
    }

    /// Formats preprocessed images into a properly padded 4D tensor.
    ///
    /// Creates a tensor with dimensions padded to multiples of the configured value,
    /// which is required by some models for efficient computation.
    fn format_to_tensor(&self, images: Vec<Array3<f32>>) -> Result<ndarray::Array4<f32>, OCRError> {
        let (target_width, target_height) = self.params.target_size;
        let batch_size = images.len();

        // Pad dimensions to multiples of padding_multiple
        let padded_height = ((target_height as f32 / self.params.padding_multiple as f32).ceil()
            * self.params.padding_multiple as f32) as usize;
        let padded_width = ((target_width as f32 / self.params.padding_multiple as f32).ceil()
            * self.params.padding_multiple as f32) as usize;

        // Use 1.0 as padding value after normalization
        let padding_value = 1.0_f32;

        // Create output tensor [batch, channels=1, height, width]
        let mut tensor =
            Array4::<f32>::from_elem((batch_size, 1, padded_height, padded_width), padding_value);

        // Copy first channel of each image to tensor
        for (batch_idx, img) in images.iter().enumerate() {
            for y in 0..target_height as usize {
                for x in 0..target_width as usize {
                    tensor[[batch_idx, 0, y, x]] = img[[y, x, 0]];
                }
            }
        }

        Ok(tensor)
    }
}

/// Compute the short-edge resize without allocating an oversized intermediate image.
fn short_edge_size((width, height): (u32, u32), short: u32) -> Option<(u32, u32)> {
    const MAX_INTERMEDIATE_PIXELS: u64 = 32_000_000;

    // PaddleX truncates the long edge before applying the thumbnail step.
    let long = u64::from(short) * u64::from(width.max(height)) / u64::from(width.min(height));
    let long = u32::try_from(long).ok()?;
    if u64::from(long) * u64::from(short) > MAX_INTERMEDIATE_PIXELS {
        return None;
    }
    Some(if width >= height {
        (long, short)
    } else {
        (short, long)
    })
}

/// Match UniMERNetImgDecode's short-edge resize, thumbnail and centered padding.
pub(super) fn resize_and_pad_formula(
    img: &RgbImage,
    (target_w, target_h): (u32, u32),
    background: Rgb<u8>,
) -> RgbImage {
    let mut padded = RgbImage::from_pixel(target_w, target_h, background);
    let short = target_w.min(target_h);
    if short == 0 || img.width() == 0 || img.height() == 0 {
        return padded;
    }

    let fit = |image: &RgbImage| {
        let scale = (f64::from(target_w) / f64::from(image.width()))
            .min(f64::from(target_h) / f64::from(image.height()));
        let width = ((f64::from(image.width()) * scale).round() as u32).clamp(1, target_w);
        let height = ((f64::from(image.height()) * scale).round() as u32).clamp(1, target_h);
        resize(image, width, height, FilterType::Triangle)
    };

    let resized = match short_edge_size(img.dimensions(), short) {
        Some((width, height)) => {
            let first = resize(img, width, height, FilterType::Triangle);
            if width > target_w || height > target_h {
                fit(&first)
            } else {
                first
            }
        }
        // Extreme aspect ratios can make the short-edge resize prohibitively large.
        None => fit(img),
    };

    let left = (target_w - resized.width()) / 2;
    let top = (target_h - resized.height()) / 2;
    overlay(&mut padded, &resized, i64::from(left), i64::from(top));
    padded
}

/// Normalizes decoded LaTeX text to match standard output format.
///
/// This is a direct port of the Python implementation:
/// formula_recognition/processors.py
///
/// # Arguments
/// * `latex` - Raw LaTeX string from model output
///
/// # Returns
/// Normalized LaTeX string suitable for rendering
pub fn normalize_latex(latex: &str) -> String {
    let mut result = latex.to_string();

    // Step 1: Remove Chinese text wrapping (from UniMERNetDecode.remove_chinese_text_wrapping)
    result = CHINESE_TEXT_PATTERN.replace_all(&result, "$1").to_string();
    result = result.replace('"', "");

    // Step 2: Implement LaTeXOCRDecode.post_process logic
    // First, handle special LaTeX commands by removing spaces inside them

    // Extract all matches and remove spaces from them
    let mut names = Vec::new();
    for mat in TEXT_COMMAND_PATTERN.find_iter(&result) {
        let text = mat.as_str();
        // Remove spaces after the command name inside braces
        let cleaned = text.replace(" ", "");
        names.push(cleaned);
    }

    // Replace each match with its space-removed version
    if !names.is_empty() {
        let mut names_iter = names.into_iter();
        result = TEXT_COMMAND_PATTERN
            .replace_all(&result, |_: &regex::Captures| {
                names_iter.next().unwrap_or_default()
            })
            .to_string();
    }

    // Step 3: Remove unnecessary spaces using Python's exact patterns
    // The Python patterns are:
    // noletter = r"[\W_^\d]" which means: non-word chars, underscore, caret, digits
    // letter = r"[a-zA-Z]"

    let mut prev_result = String::new();
    let max_iterations = 10;
    let mut iterations = 0;

    while prev_result != result && iterations < max_iterations {
        prev_result = result.clone();

        // Python pattern 1: r"(?!\\ )(%s)\s+?(%s)" % (noletter, noletter)
        // In Python's raw regex, `\\ ` matches a literal `\` followed by space —
        // i.e. the LaTeX thin-space token `\ `. The negative lookahead therefore
        // refuses to match `(noletter)` when it would start with `\ `, leaving
        // LaTeX thin spaces untouched. The earlier Rust port checked for `\\ `
        // (two literal backslashes + space, i.e. LaTeX line break) which is the
        // wrong token; that bug let `\ \ ` collapse to `\\` and dropped both
        // thin spaces.
        let mut temp = String::new();
        let chars: Vec<char> = result.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if i + 1 < chars.len() && chars[i] == '\\' && chars[i + 1] == ' ' {
                // Python's lookahead refuses to *start* a match at this `\`,
                // but the following space is still a normal-space candidate for
                // matches that begin at the next character. Mirror that by only
                // emitting the backslash here and letting the next iteration
                // decide what to do with the space.
                temp.push(chars[i]);
                i += 1;
            } else if i + 1 < chars.len() && chars[i + 1].is_whitespace() {
                // Check if current char is noletter
                let is_noletter_current = !chars[i].is_ascii_alphabetic();
                // Check what comes after the space(s)
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() {
                    let is_noletter_next = !chars[j].is_ascii_alphabetic();
                    if is_noletter_current && is_noletter_next {
                        // Remove the spaces between two non-letters
                        temp.push(chars[i]);
                        i = j;
                    } else if is_noletter_current && chars[j].is_ascii_alphabetic() {
                        // Remove spaces between non-letter and letter
                        temp.push(chars[i]);
                        i = j;
                    } else {
                        temp.push(chars[i]);
                        i += 1;
                    }
                } else {
                    temp.push(chars[i]);
                    i += 1;
                }
            } else {
                temp.push(chars[i]);
                i += 1;
            }
        }
        result = temp;

        // Python pattern 3: r"(%s)\s+?(%s)" % (letter, noletter)
        // Remove spaces between letter and non-letter
        result = LETTER_TO_NONLETTER_PATTERN
            .replace_all(&result, "$1$2")
            .to_string();

        iterations += 1;
    }

    result.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processors::UniMERNetPreprocessor;

    fn preprocessor(target_size: (u32, u32)) -> FormulaPreprocessor {
        FormulaPreprocessor::new(FormulaPreprocessParams {
            target_size,
            crop_threshold: 200,
            padding_multiple: 32,
            normalize_mean: [0.0; 3],
            normalize_std: [1.0; 3],
        })
    }

    #[test]
    fn crop_margin_matches_grayscale_thresholds() {
        let mut proc = preprocessor((384, 384));
        let input = RgbImage::from_fn(29, 17, |x, y| {
            if (3..27).contains(&x) && (2..14).contains(&y) {
                Rgb([(x * 7) as u8, (y * 17) as u8, (x * y) as u8])
            } else {
                Rgb([247; 3])
            }
        });
        for primaries in [
            image::metadata::CicpColorPrimaries::SRgb,
            image::metadata::CicpColorPrimaries::Rgb2020,
            image::metadata::CicpColorPrimaries::Unspecified,
        ] {
            let mut rgb = input.clone();
            rgb.set_rgb_primaries(primaries);
            let actual: Vec<u8> = rgb.pixels().map(luma8(&rgb)).collect();
            assert_eq!(actual, DynamicImage::ImageRgb8(rgb).to_luma8().into_raw());
        }
        let gray = DynamicImage::ImageRgb8(input.clone()).to_luma8();
        let min = *gray.as_raw().iter().min().unwrap() as f32;
        let max = *gray.as_raw().iter().max().unwrap() as f32;
        for threshold in 0..=255 {
            proc.params.crop_threshold = threshold;
            let (l, t, r, b) = gray
                .enumerate_pixels()
                .filter(|(_, _, p)| (((p[0] as f32 - min) / (max - min) * 255.) as u8) < threshold)
                .fold((29, 17, 0, 0), |(l, t, r, b), (x, y, _)| {
                    (l.min(x), t.min(y), r.max(x), b.max(y))
                });
            if l < r && t < b {
                let expected =
                    image::imageops::crop_imm(&input, l, t, r - l + 1, b - t + 1).to_image();
                assert_eq!(*proc.crop_margin(&input), expected);
            } else {
                assert!(matches!(proc.crop_margin(&input), Cow::Borrowed(_)));
            }
        }
        for img in [RgbImage::new(0, 0), RgbImage::new(9, 9)] {
            assert!(matches!(proc.crop_margin(&img), Cow::Borrowed(_)));
        }
    }

    #[test]
    fn formula_content_fills_width_and_is_centered_on_black() {
        let img = RgbImage::from_pixel(419, 46, Rgb([255; 3]));
        for (target, first_width, height, top) in [
            ((384, 384), 3497, 42, 171),
            ((768, 768), 6995, 84, 342),
            ((672, 192), 1748, 74, 59),
        ] {
            let short = target.1;
            assert_eq!(
                short_edge_size(img.dimensions(), short),
                Some((first_width, short))
            );
            let padded = preprocessor(target).resize_and_pad(&img);
            assert_eq!(padded.dimensions(), target);
            for (x, y, pixel) in padded.enumerate_pixels() {
                let value = if (top..top + height).contains(&y) {
                    255
                } else {
                    0
                };
                assert_eq!(*pixel, Rgb([value; 3]), "{target:?} at ({x}, {y})");
            }
        }
    }

    #[test]
    fn formula_resamples_pixels_in_two_passes() {
        // A single resize can give the same dimensions but different stroke intensities.
        let img = RgbImage::from_fn(9, 4, |x, _| Rgb([if x == 4 { 255 } else { 0 }; 3]));
        let first = resize(&img, 18, 8, FilterType::Triangle);
        let expected = resize(&first, 8, 4, FilterType::Triangle);
        let padded = preprocessor((8, 8)).resize_and_pad(&img);
        assert_eq!(
            image::imageops::crop_imm(&padded, 0, 2, 8, 4).to_image(),
            expected
        );
    }

    #[test]
    fn extreme_aspect_ratios_fit_directly_with_one_pixel_short_edge() {
        assert_eq!(short_edge_size((u32::MAX, 1), 384), None);
        for (width, height) in [(20_000, 1), (1, 20_000)] {
            assert_eq!(short_edge_size((width, height), 384), None);
            let img = RgbImage::from_pixel(width, height, Rgb([255; 3]));
            let padded = preprocessor((384, 384)).resize_and_pad(&img);
            assert_eq!(padded.dimensions(), (384, 384));
            for (x, y, pixel) in padded.enumerate_pixels() {
                let offset = if width > height { y } else { x };
                assert_eq!(*pixel != Rgb([0; 3]), offset == 191);
            }
        }
    }

    #[test]
    fn unimernet_centers_on_white_when_first_resize_fits() {
        let img = RgbImage::new(4, 2);
        let padded = UniMERNetPreprocessor::new(Default::default())
            .preprocess_single(&img)
            .unwrap();
        assert_eq!(padded.dimensions(), (672, 192));
        for (x, _, pixel) in padded.enumerate_pixels() {
            let value = if (144..528).contains(&x) { 0 } else { 255 };
            assert_eq!(*pixel, Rgb([value; 3]));
        }
    }
}
