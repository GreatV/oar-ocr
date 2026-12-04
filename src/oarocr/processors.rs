//! Text-region cropping for the OCR and structure pipelines.

use image::RgbImage;
use oar_ocr_core::core::OCRError;
use oar_ocr_core::processors::BoundingBox;
use oar_ocr_core::utils::{BBoxCrop, get_rotate_crop_image};
use rayon::prelude::*;
use std::fmt::Debug;
use std::sync::Arc;

/// Trait for processors that transform data between task nodes.
pub trait EdgeProcessor: Debug + Send + Sync {
    /// Input type for this processor
    type Input;

    /// Output type for this processor
    type Output;

    /// Process the input data and produce output
    fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError>;
}

/// Processor that crops text regions from an image based on bounding boxes.
#[derive(Debug)]
pub struct TextCroppingProcessor {
    pub(crate) handle_rotation: bool,
}

// Avoid paying Rayon scheduling overhead on the common small-page case. Pages
// with many detections have enough independent crop work to amortize it.
const PARALLEL_CROP_MIN_REGIONS: usize = 16;

impl TextCroppingProcessor {
    pub fn new(handle_rotation: bool) -> Self {
        Self { handle_rotation }
    }

    /// Crop a single bounding box from an image
    fn crop_single(&self, image: &RgbImage, bbox: &BoundingBox) -> Result<RgbImage, OCRError> {
        if self.handle_rotation && bbox.points.len() == 4 {
            get_rotate_crop_image(image, &bbox.points)
        } else {
            // Regular axis-aligned bounding box
            BBoxCrop::crop_bounding_box(image, bbox)
        }
    }

    fn crop_optional(&self, image: &RgbImage, bbox: &BoundingBox) -> Option<Arc<RgbImage>> {
        self.crop_single(image, bbox).ok().map(Arc::new)
    }
}

impl EdgeProcessor for TextCroppingProcessor {
    type Input = (Arc<RgbImage>, Vec<BoundingBox>);
    type Output = Vec<Option<Arc<RgbImage>>>;

    fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError> {
        let (image, bboxes) = input;

        let cropped_images = if bboxes.len() >= PARALLEL_CROP_MIN_REGIONS {
            // Indexed parallel iterators preserve the input order on collect,
            // which keeps crops aligned with their detection boxes.
            bboxes
                .par_iter()
                .map(|bbox| self.crop_optional(&image, bbox))
                .collect()
        } else {
            bboxes
                .iter()
                .map(|bbox| self.crop_optional(&image, bbox))
                .collect()
        };

        Ok(cropped_images)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_parallel_text_cropping_preserves_detection_order() -> Result<(), OCRError> {
        let processor = TextCroppingProcessor::new(true);
        let image = Arc::new(RgbImage::from_fn(64, 4, |x, _| Rgb([(x / 4) as u8, 0, 0])));
        let bboxes = (0..PARALLEL_CROP_MIN_REGIONS)
            .map(|index| {
                let x = (index * 4) as f32;
                BoundingBox::from_coords(x, 0.0, x + 4.0, 4.0)
            })
            .collect();

        let crops = processor.process((image, bboxes))?;

        assert_eq!(crops.len(), PARALLEL_CROP_MIN_REGIONS);
        for (index, crop) in crops.iter().enumerate() {
            let crop = crop.as_ref().expect("crop should succeed");
            assert_eq!(crop.dimensions(), (4, 4));
            assert_eq!(crop.get_pixel(0, 0), &Rgb([index as u8, 0, 0]));
        }
        Ok(())
    }
}

pub(crate) mod scripts;
pub(crate) mod thai;
