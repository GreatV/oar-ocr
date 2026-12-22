//! Image loading, OCR resizing and region masking.

use crate::core::OCRError;
use crate::core::errors::ImageProcessError;
use image::{DynamicImage, ImageBuffer, ImageError, ImageReader, RgbImage};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Converts a DynamicImage to an RgbImage.
///
/// This function takes a DynamicImage (which can be in any format) and converts
/// it to an RgbImage (8-bit RGB format).
///
/// # Arguments
///
/// * `img` - The DynamicImage to convert
///
/// # Returns
///
/// * `RgbImage` - The converted RGB image
pub fn dynamic_to_rgb(img: DynamicImage) -> RgbImage {
    img.into_rgb8()
}

/// Loads an image from a file path and converts it to RgbImage.
///
/// This function opens an image from the specified file path and converts it
/// to an RgbImage. It handles any image format supported by the image crate.
///
/// # Arguments
///
/// * `path` - A reference to the path of the image file to load
///
/// # Returns
///
/// * `Ok(RgbImage)` - The loaded and converted RGB image
/// * `Err(OCRError)` - An error if the image could not be loaded or converted
///
/// # Errors
///
/// Returns `OCRError::ImageFile`, which names the path, if the file cannot be
/// opened or decoded.
pub fn load_image<P: AsRef<Path>>(path: P) -> Result<RgbImage, OCRError> {
    let path = path.as_ref();
    let img = open_image_any_format(path).map_err(|source| OCRError::ImageFile {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(dynamic_to_rgb(img))
}

/// Decodes an image from in-memory bytes and converts it to `RgbImage`.
pub fn load_image_from_memory(bytes: &[u8]) -> Result<RgbImage, OCRError> {
    let img = image::load_from_memory(bytes).map_err(OCRError::ImageLoad)?;
    Ok(dynamic_to_rgb(img))
}

/// Loads multiple images from file paths and converts them to `RgbImage`.
pub fn load_images<P: AsRef<Path> + Send + Sync>(paths: &[P]) -> Result<Vec<RgbImage>, OCRError> {
    const PARALLEL_THRESHOLD: usize = 4;
    if paths.len() > PARALLEL_THRESHOLD {
        use rayon::prelude::*;
        paths.par_iter().map(load_image).collect()
    } else {
        paths.iter().map(load_image).collect()
    }
}

/// Opens and decodes an image from disk by sniffing its content format rather
/// than relying on the filename extension.
pub fn open_image_any_format(path: &Path) -> Result<DynamicImage, ImageError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let reader = ImageReader::new(reader).with_guessed_format()?;
    reader.decode()
}

/// Padding strategy for resize-and-pad operations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PaddingStrategy {
    /// Pad with a solid color
    SolidColor([u8; 3]),
    /// Pad with black (equivalent to SolidColor([0, 0, 0]))
    #[default]
    Black,
    /// Left-align the resized image (no centering)
    LeftAlign([u8; 3]),
}

/// Configuration for OCR-style resize-and-pad operations with width constraints.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OCRResizePadConfig {
    /// Target height
    pub target_height: u32,
    /// Maximum allowed width
    pub max_width: u32,
    /// Padding strategy to use
    pub padding_strategy: PaddingStrategy,
    /// Filter type for resizing
    pub filter_type: image::imageops::FilterType,
}

impl OCRResizePadConfig {
    /// Create a new OCR resize-pad configuration.
    ///
    /// Uses Triangle (bilinear) interpolation to match OpenCV's cv2.resize default behavior.
    pub fn new(target_height: u32, max_width: u32) -> Self {
        Self {
            target_height,
            max_width,
            padding_strategy: PaddingStrategy::default(),
            // Use Triangle (bilinear) to match cv2.resize INTER_LINEAR
            filter_type: image::imageops::FilterType::Triangle,
        }
    }
}

/// Resize an image for OCR processing with width constraints and padding.
///
/// This function handles the specific resize-and-pad logic used in OCR processing,
/// where images are resized to a fixed height while maintaining aspect ratio,
/// with a maximum width constraint, and then padded to a target width.
///
/// # Arguments
///
/// * `image` - The input RGB image to resize and pad
/// * `config` - Configuration for the OCR resize-and-pad operation
/// * `target_width_ratio` - Optional ratio to calculate target width from height.
///   If None, uses the image's original aspect ratio.
///
/// # Returns
///
/// A tuple containing:
/// - The resized and padded RGB image
/// - The actual width used for the padded image
///
/// # Errors
///
/// Returns `ImageProcessError::InvalidCropSize` if target height is 0.
pub fn ocr_resize_and_pad(
    image: &RgbImage,
    config: &OCRResizePadConfig,
    target_width_ratio: Option<f32>,
) -> Result<(RgbImage, u32), ImageProcessError> {
    if config.target_height == 0 {
        return Err(ImageProcessError::InvalidCropSize);
    }

    let (original_w, original_h) = image.dimensions();
    if original_w == 0 || original_h == 0 {
        return Err(ImageProcessError::InvalidCropSize);
    }
    let original_ratio = original_w as f32 / original_h as f32;

    // Calculate target width based on ratio or original aspect ratio
    let mut target_w = if let Some(ratio) = target_width_ratio {
        (config.target_height as f32 * ratio) as u32
    } else {
        (config.target_height as f32 * original_ratio).ceil() as u32
    };

    // Apply maximum width constraint
    let resized_w = if target_w > config.max_width {
        target_w = config.max_width;
        config.max_width
    } else {
        // Calculate actual resized width based on aspect ratio
        let ratio = original_w as f32 / original_h as f32;
        if (config.target_height as f32 * ratio).ceil() as u32 > target_w {
            target_w
        } else {
            (config.target_height as f32 * ratio).ceil() as u32
        }
    };

    // Resize the image. When no right-side padding is needed, return the resized
    // buffer directly (preserving its pixel values and color-space metadata).
    let resized_image =
        image::imageops::resize(image, resized_w, config.target_height, config.filter_type);
    if resized_w == target_w {
        return Ok((resized_image, target_w));
    }

    // Create padded image with target dimensions
    let padding_color = match config.padding_strategy {
        PaddingStrategy::SolidColor(color) => color,
        PaddingStrategy::Black => [0, 0, 0],
        PaddingStrategy::LeftAlign(color) => color,
    };
    let padding_rgb = image::Rgb(padding_color);
    let mut padded_image = ImageBuffer::from_pixel(target_w, config.target_height, padding_rgb);

    // Copy resized image to padded image (left-aligned for OCR)
    image::imageops::overlay(&mut padded_image, &resized_image, 0, 0);

    Ok((padded_image, target_w))
}

/// Masks a rectangular region in an RGB image with a solid color.
///
/// This function fills the specified rectangular region with a solid color,
/// which is useful for masking formula regions before text detection to prevent
/// formulas from being incorrectly detected as text (as done in PP-StructureV3).
///
/// # Arguments
///
/// * `image` - A mutable reference to the RGB image to mask
/// * `x1` - Left coordinate of the region
/// * `y1` - Top coordinate of the region
/// * `x2` - Right coordinate of the region
/// * `y2` - Bottom coordinate of the region
/// * `fill_color` - The color to fill the masked region with (default: white [255, 255, 255])
///
/// # Returns
///
/// Returns `Ok(())` if masking succeeds, or an error if coordinates are invalid.
///
/// # Example
///
/// ```rust,no_run
/// use oar_ocr_core::utils::mask_region;
/// use image::RgbImage;
///
/// # fn main() -> Result<(), oar_ocr_core::core::errors::ImageProcessError> {
/// let mut image = RgbImage::new(100, 100);
/// // Mask a formula region from (10, 10) to (50, 30) with white
/// mask_region(&mut image, 10, 10, 50, 30, [255, 255, 255])?;
/// # Ok(())
/// # }
/// ```
pub fn mask_region(
    image: &mut RgbImage,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    fill_color: [u8; 3],
) -> Result<(), ImageProcessError> {
    let (img_width, img_height) = image.dimensions();

    // Clamp coordinates to image bounds
    let x1 = x1.min(img_width);
    let y1 = y1.min(img_height);
    let x2 = x2.min(img_width);
    let y2 = y2.min(img_height);

    if x1 >= x2 || y1 >= y2 {
        return Err(ImageProcessError::InvalidCropCoordinates);
    }

    let rgb = image::Rgb(fill_color);
    for y in y1..y2 {
        for x in x1..x2 {
            image.put_pixel(x, y, rgb);
        }
    }

    Ok(())
}

/// Masks multiple bounding box regions in an RGB image.
///
/// This function masks multiple regions by filling them with a solid color.
/// It is useful for batch masking multiple formula or other regions before
/// text detection (as done in PP-StructureV3).
///
/// # Arguments
///
/// * `image` - A mutable reference to the RGB image to mask
/// * `bboxes` - A slice of bounding boxes to mask. Each bbox should provide
///   `x_min()`, `y_min()`, `x_max()`, `y_max()` methods.
/// * `fill_color` - The color to fill the masked regions with
///
/// # Example
///
/// ```rust,no_run
/// use oar_ocr_core::utils::mask_regions;
/// use oar_ocr_core::processors::BoundingBox;
/// use image::RgbImage;
///
/// let mut image = RgbImage::new(100, 100);
/// let bboxes = vec![
///     BoundingBox::from_coords(10.0, 10.0, 30.0, 30.0),
///     BoundingBox::from_coords(50.0, 50.0, 70.0, 70.0),
/// ];
/// mask_regions(&mut image, &bboxes, [255, 255, 255]);
/// ```
pub fn mask_regions(
    image: &mut RgbImage,
    bboxes: &[crate::processors::BoundingBox],
    fill_color: [u8; 3],
) {
    for bbox in bboxes {
        let x1 = bbox.x_min() as u32;
        let y1 = bbox.y_min() as u32;
        let x2 = bbox.x_max() as u32;
        let y2 = bbox.y_max() as u32;

        // Ignore errors for individual regions (they might be out of bounds)
        let _ = mask_region(image, x1, y1, x2, y2, fill_color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::image::{ImageBuffer, Rgb, RgbImage};

    fn create_test_image(width: u32, height: u32, color: [u8; 3]) -> RgbImage {
        ImageBuffer::from_pixel(width, height, Rgb(color))
    }

    #[test]
    fn test_ocr_resize_and_pad_with_max_width_constraint() -> Result<(), ImageProcessError> {
        let image = create_test_image(400, 100, [200, 100, 50]); // 4:1 aspect ratio
        let config = OCRResizePadConfig::new(32, 100); // Height 32, max width 100

        let (result, actual_width) = ocr_resize_and_pad(&image, &config, None)?;

        assert_eq!(result.height(), 32);
        assert_eq!(actual_width, 100); // Should be constrained to max width
        assert_eq!(result.width(), 100);

        // Check that the image is left-aligned
        let left_pixel = result.get_pixel(0, 16); // Left edge, middle height
        assert_eq!(*left_pixel, Rgb([200, 100, 50])); // Should be original color
        Ok(())
    }

    #[test]
    fn test_ocr_resize_and_pad_with_target_ratio() -> Result<(), ImageProcessError> {
        let image = create_test_image(100, 50, [255, 128, 64]); // 2:1 aspect ratio
        let config = OCRResizePadConfig::new(32, 200); // Height 32, max width 200
        let target_ratio = 3.0; // Force 3:1 ratio

        let (result, actual_width) = ocr_resize_and_pad(&image, &config, Some(target_ratio))?;

        assert_eq!(result.height(), 32);
        assert_eq!(actual_width, 96); // 32 * 3.0 = 96
        assert_eq!(result.width(), 96);
        Ok(())
    }
}
