//! UniMERNet-specific preprocessing functions
//!
//! This module implements the specific preprocessing logic for UniMERNet model,
//! which differs significantly from PP-FormulaNet's preprocessing.

use super::formula_preprocess::{crop_formula_margin, formula_tensor, resize_and_pad_formula};
use crate::core::OCRError;
use image::{Pixel, Rgb, RgbImage};
use ndarray::Array4;
use std::borrow::Borrow;

/// Parameters for UniMERNet preprocessing
#[derive(Debug, Clone)]
pub struct UniMERNetPreprocessParams {
    /// Target size (width, height) - typically (672, 192) for UniMERNet
    pub target_size: (u32, u32),
    /// Threshold for cropping margins
    pub crop_threshold: u8,
    /// Padding multiple (32 for UniMERNet)
    pub padding_multiple: usize,
    /// Mean for normalization
    pub normalize_mean: [f32; 3],
    /// Std for normalization
    pub normalize_std: [f32; 3],
}

impl Default for UniMERNetPreprocessParams {
    fn default() -> Self {
        Self {
            target_size: (672, 192),
            crop_threshold: 200,
            padding_multiple: 32,
            normalize_mean: [0.7931, 0.7931, 0.7931],
            normalize_std: [0.1738, 0.1738, 0.1738],
        }
    }
}

/// UniMERNet preprocessor that matches Python's UniMERNetImgDecode logic
#[derive(Debug)]
pub struct UniMERNetPreprocessor {
    params: UniMERNetPreprocessParams,
}

impl UniMERNetPreprocessor {
    pub fn new(params: UniMERNetPreprocessParams) -> Self {
        Self { params }
    }

    /// Crop margins, resize and center the formula on a white background.
    pub fn preprocess_single(&self, img: &RgbImage) -> Result<RgbImage, OCRError> {
        // Match imageops::grayscale, which uses Pixel::to_luma regardless of primaries.
        let cropped = crop_formula_margin(img, self.params.crop_threshold, 1, |p| p.to_luma()[0]);
        Ok(resize_and_pad_formula(
            &cropped,
            self.params.target_size,
            Rgb([255; 3]),
        ))
    }

    /// Process a batch of images
    pub fn preprocess_batch(&self, images: &[RgbImage]) -> Result<Array4<f32>, OCRError> {
        self.preprocess_images(images)
    }

    pub(crate) fn preprocess_images(
        &self,
        images: &[impl Borrow<RgbImage> + Sync],
    ) -> Result<Array4<f32>, OCRError> {
        if images.is_empty() {
            return Err(OCRError::InvalidInput {
                message: "Empty image batch".to_string(),
            });
        }
        let mean = self.params.normalize_mean[0];
        let std = self.params.normalize_std[0];
        formula_tensor(
            images,
            self.params.target_size,
            self.params.padding_multiple,
            (1.0 - mean) / std,
            |img| self.preprocess_single(img),
            |[r, g, b]| {
                let gray = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
                (gray - mean) / std
            },
        )
    }
}
