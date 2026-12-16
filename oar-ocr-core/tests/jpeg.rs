//! Check the public loading paths against a fixed OpenCV reference, without
//! requiring OpenCV or external model files at test time.

use image::{DynamicImage, ImageError, ImageFormat};
use oar_ocr_core::core::OCRError;
use oar_ocr_core::utils::{load_image, load_image_from_memory, load_images, open_image_any_format};
use std::io::Cursor;

// 9x7, JPEG quality 87, 4:2:0. The odd dimensions exercise chroma upsampling
// at both edges. Reference bytes are cv2.imread(path)[:, :, ::-1].tobytes()
// from OpenCV 4.10.0 (BGR to RGB).
const JPEG: &[u8] = include_bytes!("fixtures/subsampled.jpg");
const RGB: &[u8] = include_bytes!("fixtures/subsampled.rgb");

#[test]
fn jpeg_matches_opencv_even_with_a_png_extension() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page.png");
    std::fs::write(&path, JPEG).unwrap();

    let image = load_image_from_memory(JPEG).unwrap();
    assert_eq!(image.dimensions(), (9, 7));
    assert_eq!(image.as_raw(), RGB);
    assert_eq!(load_image(&path).unwrap(), image);
    assert_eq!(open_image_any_format(&path).unwrap().into_rgb8(), image);
    for page in load_images(&[&path; 5]).unwrap() {
        assert_eq!(page, image);
    }
}

#[test]
fn grayscale_jpeg_preserves_luma_until_rgb_conversion() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gray");
    DynamicImage::ImageLuma8(image::GrayImage::from_pixel(11, 5, image::Luma([128])))
        .save_with_format(&path, ImageFormat::Jpeg)
        .unwrap();
    let decoded = open_image_any_format(&path).unwrap();
    assert!(decoded.as_luma8().is_some());
    assert_eq!(load_image(&path).unwrap().as_raw(), &[128; 11 * 5 * 3]);
}

#[test]
fn png_with_jpeg_extension_keeps_alpha() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page.jpg");
    let original = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
        2,
        3,
        image::Rgba([1, 2, 3, 4]),
    ));
    let mut bytes = Cursor::new(Vec::new());
    original.write_to(&mut bytes, ImageFormat::Png).unwrap();
    std::fs::write(&path, bytes.get_ref()).unwrap();
    assert_eq!(open_image_any_format(&path).unwrap(), original);
    assert_eq!(
        load_image_from_memory(bytes.get_ref()).unwrap(),
        original.into_rgb8()
    );
}

#[test]
fn broken_jpeg_preserves_file_and_memory_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("broken.jpg");
    let truncated = &JPEG[..16];
    std::fs::write(&path, truncated).unwrap();
    assert!(matches!(load_image(&path), Err(OCRError::ImageFile {path: p, ..}) if p == path));
    assert!(matches!(
        load_image_from_memory(truncated),
        Err(OCRError::ImageLoad(_))
    ));
}

#[test]
fn oversized_jpeg_respects_image_allocation_limit() {
    let mut bytes = JPEG.to_vec();
    let sof = bytes.windows(2).position(|p| p == [0xff, 0xc0]).unwrap();
    // 16384 x 16384 RGB exceeds the default 512 MiB output limit.
    bytes[sof + 5..sof + 9].copy_from_slice(&[0x40, 0, 0x40, 0]);
    assert!(matches!(
        load_image_from_memory(&bytes),
        Err(OCRError::ImageLoad(ImageError::Limits(_)))
    ));
}
