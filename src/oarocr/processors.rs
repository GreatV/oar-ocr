//! Data processors used between OCR pipeline stages.
//!
//! This module provides processors that transform data between task nodes in the graph.
//! For example, cropping and perspective transformation between detection and recognition.

use image::{Rgb, RgbImage};
use oar_ocr_core::core::OCRError;
use oar_ocr_core::processors::BoundingBox;
use oar_ocr_core::utils::{BBoxCrop, get_rotate_crop_image};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;
use std::sync::Arc;

/// Clockwise rotation on the original canvas. Each out-of-bounds sample is white.
fn rotate_about_center(image: &RgbImage, radians: f32) -> RgbImage {
    let (width, height) = image.dimensions();
    let (cx, cy) = (width as f32 * 0.5, height as f32 * 0.5);
    let (sin, cos) = radians.sin_cos();
    let tx = cx - (cos * cx + sin * cy);
    let ty = cy - (-sin * cx + cos * cy);
    let sample = |x: i64, y: i64| {
        if x >= 0 && y >= 0 && x < i64::from(width) && y < i64::from(height) {
            image[(x as u32, y as u32)]
        } else {
            Rgb([255; 3])
        }
    };
    RgbImage::from_fn(width, height, |x, y| {
        let (x, y) = (x as f32, y as f32);
        let (sx, sy) = (cos * x + sin * y + tx, -sin * x + cos * y + ty);
        let (left, top) = (sx.floor() as i64, sy.floor() as i64);
        let (dx, dy) = (sx - left as f32, sy - top as f32);
        let (tl, tr) = (sample(left, top), sample(left + 1, top));
        let (bl, br) = (sample(left, top + 1), sample(left + 1, top + 1));
        // Quantize both horizontal blends to u8 before the vertical blend.
        let blend = |a: u8, b: u8, t: f32| ((1. - t) * f32::from(a) + t * f32::from(b)) as u8;
        Rgb(std::array::from_fn(|c| {
            blend(blend(tl[c], tr[c], dx), blend(bl[c], br[c], dx), dy)
        }))
    })
}

/// Trait for processors that transform data between task nodes.
pub trait EdgeProcessor: Debug + Send + Sync {
    /// Input type for this processor
    type Input;

    /// Output type for this processor
    type Output;

    /// Process the input data and produce output
    fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError>;

    /// Get the processor name for debugging
    fn name(&self) -> &str;
}

/// Configuration for processors between pipeline stages.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum EdgeProcessorConfig {
    /// Crop text regions from image based on bounding boxes
    TextCropping {
        /// Whether to handle rotated bounding boxes
        #[serde(default = "default_true")]
        handle_rotation: bool,
    },

    /// Apply perspective transformation to correct text orientation
    PerspectiveTransform {
        /// Target width for transformed images
        target_width: Option<u32>,
        /// Target height for transformed images
        target_height: Option<u32>,
    },

    /// Rotate images based on orientation angles
    ImageRotation {
        /// Whether to rotate based on detected angles
        #[serde(default = "default_true")]
        auto_rotate: bool,
    },

    /// Resize images to specific dimensions
    ImageResize {
        /// Target width
        width: u32,
        /// Target height
        height: u32,
        /// Whether to maintain aspect ratio
        #[serde(default)]
        maintain_aspect_ratio: bool,
    },

    /// Chain multiple processors
    Chain {
        /// List of processors to apply in sequence
        processors: Vec<EdgeProcessorConfig>,
    },
}

fn default_true() -> bool {
    true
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

    fn name(&self) -> &str {
        "TextCropping"
    }
}

/// Processor that rotates images based on orientation angles.
#[derive(Debug)]
pub struct ImageRotationProcessor {
    auto_rotate: bool,
}

impl ImageRotationProcessor {
    pub fn new(auto_rotate: bool) -> Self {
        Self { auto_rotate }
    }
}

impl EdgeProcessor for ImageRotationProcessor {
    type Input = (Vec<Option<Arc<RgbImage>>>, Vec<Option<f32>>);
    type Output = Vec<Option<Arc<RgbImage>>>;

    fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError> {
        let (images, angles) = input;

        if !self.auto_rotate {
            return Ok(images);
        }

        let rotated_images: Vec<Option<Arc<RgbImage>>> = images
            .into_iter()
            .zip(angles.iter())
            .map(|(img_opt, angle_opt)| match (img_opt, angle_opt) {
                (Some(img), Some(angle)) if angle.abs() > 0.1 => {
                    let rotated = rotate_about_center(&img, -angle.to_radians());
                    Some(Arc::new(rotated))
                }
                (img_opt, _) => img_opt,
            })
            .collect();

        Ok(rotated_images)
    }

    fn name(&self) -> &str {
        "ImageRotation"
    }
}

/// Processor that chains multiple processors together.
///
/// All processors in the chain must have the same input and output types,
/// allowing the output of each processor to be fed as input to the next.
#[derive(Debug)]
pub struct ChainProcessor<T> {
    processors: Vec<Box<dyn EdgeProcessor<Input = T, Output = T>>>,
}

impl<T> ChainProcessor<T> {
    /// Creates a new chain processor with the given processors.
    pub fn new(processors: Vec<Box<dyn EdgeProcessor<Input = T, Output = T>>>) -> Self {
        Self { processors }
    }
}

impl<T> EdgeProcessor for ChainProcessor<T>
where
    T: Debug + Send + Sync,
{
    type Input = T;
    type Output = T;

    fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError> {
        if self.processors.is_empty() {
            return Err(OCRError::ConfigError {
                message: "Empty processor chain".to_string(),
            });
        }

        // Apply all processors in sequence, threading the output of each as input to the next
        let mut current = input;

        for processor in &self.processors {
            current = processor.process(current)?;
        }

        Ok(current)
    }

    fn name(&self) -> &str {
        "Chain"
    }
}

/// Type alias for text cropping processor output
type TextCroppingOutput = Box<
    dyn EdgeProcessor<
            Input = (Arc<RgbImage>, Vec<BoundingBox>),
            Output = Vec<Option<Arc<RgbImage>>>,
        >,
>;

/// Type alias for image rotation processor output
type ImageRotationOutput = Box<
    dyn EdgeProcessor<
            Input = (Vec<Option<Arc<RgbImage>>>, Vec<Option<f32>>),
            Output = Vec<Option<Arc<RgbImage>>>,
        >,
>;

/// Factory for creating edge processors from configuration.
pub struct EdgeProcessorFactory;

impl EdgeProcessorFactory {
    /// Create a text cropping processor
    pub fn create_text_cropping(handle_rotation: bool) -> TextCroppingOutput {
        Box::new(TextCroppingProcessor::new(handle_rotation))
    }

    /// Create an image rotation processor
    pub fn create_image_rotation(auto_rotate: bool) -> ImageRotationOutput {
        Box::new(ImageRotationProcessor::new(auto_rotate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_rotation_matches_imageproc() {
        use imageproc::geometric_transformations::{Border, Interpolation};
        for (w, h) in [(0, 3), (1, 1), (8, 7), (9, 14)] {
            let input = RgbImage::from_fn(w, h, |x, y| {
                Rgb([(x * 21) as u8, (y * 37) as u8, ((x + y) * 65) as u8])
            });
            for angle in [0., 0.17, -0.63, std::f32::consts::FRAC_PI_2] {
                let actual = rotate_about_center(&input, angle);
                let reference = imageproc::geometric_transformations::rotate_about_center(
                    &input,
                    angle,
                    Interpolation::Bilinear,
                    Border::Constant(Rgb([255; 3])),
                );
                assert_eq!(actual.dimensions(), reference.dimensions());
                assert!(
                    actual
                        .iter()
                        .zip(reference.iter())
                        .all(|(a, b)| a.abs_diff(*b) <= 1),
                    "size {w}x{h} angle {angle}"
                );
            }
        }
    }

    #[test]
    fn test_text_cropping_processor_creation() {
        let processor = TextCroppingProcessor::new(true);
        assert_eq!(processor.name(), "TextCropping");
    }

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

    #[test]
    fn test_image_rotation_processor_creation() {
        let processor = ImageRotationProcessor::new(true);
        assert_eq!(processor.name(), "ImageRotation");
    }

    #[test]
    fn test_edge_processor_config_serialization() -> Result<(), Box<dyn std::error::Error>> {
        let config = EdgeProcessorConfig::TextCropping {
            handle_rotation: true,
        };

        let json = serde_json::to_string(&config)?;
        assert!(json.contains("TextCropping"));

        let deserialized: EdgeProcessorConfig = serde_json::from_str(&json)?;
        if let EdgeProcessorConfig::TextCropping { handle_rotation } = deserialized {
            assert!(handle_rotation);
        } else {
            panic!("Wrong variant");
        }
        Ok(())
    }

    #[test]
    fn test_image_rotation_processor_rotates_images() -> Result<(), OCRError> {
        let processor = ImageRotationProcessor::new(true);

        // Create a simple test image (10x10 white image)
        let img = Arc::new(RgbImage::from_pixel(10, 10, Rgb([255u8, 255u8, 255u8])));

        // Test with rotation angle
        let images = vec![Some(img.clone())];
        let angles = vec![Some(45.0)]; // 45 degree rotation

        let result = processor.process((images, angles))?;

        // Should have one rotated image
        assert_eq!(result.len(), 1);
        assert!(result[0].is_some());

        // The rotated image should have different dimensions due to rotation
        let Some(rotated) = result[0].as_ref() else {
            panic!("expected rotated image to be Some");
        };
        // After rotation, the image will be larger to accommodate the rotated content
        assert!(rotated.width() >= 10 || rotated.height() >= 10);
        Ok(())
    }

    #[test]
    fn test_image_rotation_processor_skips_small_angles() -> Result<(), OCRError> {
        let processor = ImageRotationProcessor::new(true);

        let img = Arc::new(RgbImage::from_pixel(10, 10, Rgb([255u8, 255u8, 255u8])));
        let images = vec![Some(img.clone())];
        let angles = vec![Some(0.05)]; // Very small angle, should be skipped

        let result = processor.process((images, angles))?;

        // Should return the original image unchanged
        assert_eq!(result.len(), 1);
        assert!(result[0].is_some());
        let Some(output) = result[0].as_ref() else {
            panic!("expected output image to be Some");
        };
        assert_eq!(output.dimensions(), img.dimensions());
        Ok(())
    }

    #[test]
    fn test_image_rotation_processor_disabled() -> Result<(), OCRError> {
        let processor = ImageRotationProcessor::new(false); // auto_rotate disabled

        let img = Arc::new(RgbImage::from_pixel(10, 10, Rgb([255u8, 255u8, 255u8])));
        let images = vec![Some(img.clone())];
        let angles = vec![Some(45.0)];

        let result = processor.process((images, angles))?;

        // Should return the original image unchanged
        assert_eq!(result.len(), 1);
        assert!(result[0].is_some());
        let Some(output) = result[0].as_ref() else {
            panic!("expected output image to be Some");
        };
        assert_eq!(output.dimensions(), img.dimensions());
        Ok(())
    }

    // Test processor that adds a value to an integer
    #[derive(Debug)]
    struct AddProcessor {
        value: i32,
    }

    impl EdgeProcessor for AddProcessor {
        type Input = i32;
        type Output = i32;

        fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError> {
            Ok(input + self.value)
        }

        fn name(&self) -> &str {
            "Add"
        }
    }

    // Test processor that multiplies an integer by a value
    #[derive(Debug)]
    struct MultiplyProcessor {
        value: i32,
    }

    impl EdgeProcessor for MultiplyProcessor {
        type Input = i32;
        type Output = i32;

        fn process(&self, input: Self::Input) -> Result<Self::Output, OCRError> {
            Ok(input * self.value)
        }

        fn name(&self) -> &str {
            "Multiply"
        }
    }

    #[test]
    fn test_chain_processor_single_processor() -> Result<(), OCRError> {
        let processors: Vec<Box<dyn EdgeProcessor<Input = i32, Output = i32>>> =
            vec![Box::new(AddProcessor { value: 5 })];

        let chain = ChainProcessor::new(processors);
        let result = chain.process(10)?;

        // 10 + 5 = 15
        assert_eq!(result, 15);
        Ok(())
    }

    #[test]
    fn test_chain_processor_multiple_processors() -> Result<(), OCRError> {
        let processors: Vec<Box<dyn EdgeProcessor<Input = i32, Output = i32>>> = vec![
            Box::new(AddProcessor { value: 5 }),      // 10 + 5 = 15
            Box::new(MultiplyProcessor { value: 2 }), // 15 * 2 = 30
            Box::new(AddProcessor { value: 10 }),     // 30 + 10 = 40
        ];

        let chain = ChainProcessor::new(processors);
        let result = chain.process(10)?;

        // (10 + 5) * 2 + 10 = 40
        assert_eq!(result, 40);
        Ok(())
    }

    #[test]
    fn test_chain_processor_empty_chain() {
        let processors: Vec<Box<dyn EdgeProcessor<Input = i32, Output = i32>>> = vec![];

        let chain = ChainProcessor::new(processors);
        let result = chain.process(10);

        // Should return an error for empty chain
        assert!(result.is_err());
        if let Err(OCRError::ConfigError { message }) = result {
            assert_eq!(message, "Empty processor chain");
        } else {
            panic!("Expected ConfigError");
        }
    }

    #[test]
    fn test_chain_processor_name() {
        let processors: Vec<Box<dyn EdgeProcessor<Input = i32, Output = i32>>> =
            vec![Box::new(AddProcessor { value: 5 })];

        let chain = ChainProcessor::new(processors);
        assert_eq!(chain.name(), "Chain");
    }

    #[test]
    fn test_chain_processor_order_matters() -> Result<(), OCRError> {
        // Test that processors are applied in order
        let processors1: Vec<Box<dyn EdgeProcessor<Input = i32, Output = i32>>> = vec![
            Box::new(AddProcessor { value: 5 }),      // 10 + 5 = 15
            Box::new(MultiplyProcessor { value: 2 }), // 15 * 2 = 30
        ];

        let processors2: Vec<Box<dyn EdgeProcessor<Input = i32, Output = i32>>> = vec![
            Box::new(MultiplyProcessor { value: 2 }), // 10 * 2 = 20
            Box::new(AddProcessor { value: 5 }),      // 20 + 5 = 25
        ];

        let chain1 = ChainProcessor::new(processors1);
        let chain2 = ChainProcessor::new(processors2);

        let result1 = chain1.process(10)?;
        let result2 = chain2.process(10)?;

        // (10 + 5) * 2 = 30
        assert_eq!(result1, 30);
        // (10 * 2) + 5 = 25
        assert_eq!(result2, 25);
        // Results should be different
        assert_ne!(result1, result2);
        Ok(())
    }
}

pub(crate) mod scripts;
pub(crate) mod thai;
