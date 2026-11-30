//! ๕/๙ classifier for Thai digits read from typewriter and old letterpress pages.
//!
//! Those faces draw ๙ with a long tail bent over to the right, and Thai recognizers read it as ๕. The classifier looks
//! at a window of the line around each character read as ๕ and gives the probability that it is ๙. The window follows
//! iApp's OpenThai2.2-OCR-Text runtime (Apache-2.0). See `processors/NOTICE`.
use crate::core::OCRError;
use crate::core::config::{ModelInferenceConfig, OrtSessionConfig};
use crate::core::inference::{ModelSource, OrtInfer, TensorInput};
use crate::processors::raster::{self, Interp};
use image::{GrayImage, RgbImage, imageops};

const HEIGHT: u32 = 48;
const WIDTH: u32 = 80;
const BATCH: usize = 64;

/// A classifier that tells ๙ from ๕ in windows of a text line.
#[derive(Debug)]
pub struct ThaiNineModel {
    inference: OrtInfer,
}

impl ThaiNineModel {
    /// Load the classifier, which takes `[N, 1, 48, 80]` grey windows and returns the probability of ๙ for each.
    pub fn new(
        model: impl Into<ModelSource>,
        ort_config: Option<OrtSessionConfig>,
    ) -> Result<Self, OCRError> {
        let inference = if ort_config.is_some() {
            let common = ModelInferenceConfig {
                ort_session: ort_config,
                ..Default::default()
            };
            OrtInfer::from_config(&common, model, None)?
        } else {
            OrtInfer::new(model, None)?
        };
        Ok(Self { inference })
    }

    /// The 48x80 grey window centred on the character read from `left` to `right` (shares of the line width).
    ///
    /// The window is twice the line height wide, padded by repeating the edge columns, scaled to 96x48 and trimmed
    /// by 8 columns on each side. `None` when the character lies outside the line.
    pub fn window(line: &RgbImage, left: f64, right: f64) -> Option<GrayImage> {
        if line.width() == 0 || line.height() == 0 || !left.is_finite() || !right.is_finite() {
            return None;
        }
        let grey = raster::grayscale(line);
        let (w, h) = (i64::from(grey.width()), i64::from(grey.height()));
        let center = (left + right) / 2. * w as f64;
        let half = h as f64;
        let (a, b) = (
            (center - half).round_ties_even() as i64,
            (center + half).round_ties_even() as i64,
        );
        let (from, to) = (a.max(0), b.min(w));
        if to <= from {
            return None;
        }
        // The cut, with its edge columns repeated where the window passes the line's ends.
        let padded = GrayImage::from_fn((b - a) as u32, h as u32, |x, y| {
            grey[((a + i64::from(x)).clamp(from, to - 1) as u32, y)]
        });
        let interp = if h > i64::from(HEIGHT) {
            Interp::Area
        } else {
            Interp::Linear
        };
        let scaled = raster::resize(&padded, 2 * HEIGHT, HEIGHT, interp);
        Some(imageops::crop_imm(&scaled, 8, 0, WIDTH, HEIGHT).to_image())
    }

    /// The probability of ๙ for each window from [`window`](Self::window).
    pub fn probabilities(&self, windows: &[GrayImage]) -> Result<Vec<f32>, OCRError> {
        let mut out = Vec::with_capacity(windows.len());
        for part in windows.chunks(BATCH) {
            let mut input =
                ndarray::Array4::zeros((part.len(), 1, HEIGHT as usize, WIDTH as usize));
            for (n, window) in part.iter().enumerate() {
                if window.dimensions() != (WIDTH, HEIGHT) {
                    return Err(OCRError::invalid_input(format!(
                        "a ๙ window must be {WIDTH}x{HEIGHT}, got {:?}",
                        window.dimensions()
                    )));
                }
                for (x, y, v) in window.enumerate_pixels() {
                    input[[n, 0, y as usize, x as usize]] = f32::from(v[0]) / 127.5 - 1.0;
                }
            }
            let model = &self.inference;
            model.infer_first_output_f32(
                &[(model.input_name(), TensorInput::Array4(&input))],
                |shape, data| {
                    if data.len() != part.len() {
                        return Err(OCRError::invalid_input(format!(
                            "unexpected ๙ classifier output {shape:?} for {} windows",
                            part.len()
                        )));
                    }
                    out.extend_from_slice(data);
                    Ok(())
                },
            )?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_is_centred_and_edge_padded() {
        // A 20 px line with a dark column at 10% of its width: the window is 40 columns around it.
        let line = RgbImage::from_fn(200, 20, |x, _| {
            image::Rgb(if x == 20 {
                [0; 3]
            } else {
                [200 + (x % 3) as u8; 3]
            })
        });
        let window = ThaiNineModel::window(&line, 0.09, 0.11).unwrap();
        assert_eq!(window.dimensions(), (WIDTH, HEIGHT));
        // The dark column sits at the window centre: 2.4 scaled columns per source column, minus the 8 trimmed.
        let darkest = (0..WIDTH).min_by_key(|&x| window[(x, 24)][0]).unwrap();
        assert!((38..=42).contains(&darkest), "darkest column {darkest}");
        assert!(ThaiNineModel::window(&line, 2.0, 2.1).is_none());
    }
}
