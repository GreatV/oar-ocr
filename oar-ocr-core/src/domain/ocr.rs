//! Interfaces shared by OCR models and the page reading pipeline.
use crate::{
    core::OCRError,
    processors::{BoundingBox, Point},
};
use image::RgbImage;

/// A text contour and its recognition crop in input pixels.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LineDetection {
    /// Original detector contour.
    pub polygon: BoundingBox,
    /// Top left, top right, bottom right and bottom left of the line crop.
    pub quad: [Point; 4],
    /// Detector confidence, independent of recognition confidence.
    pub score: f32,
}

impl LineDetection {
    /// Keep a detector's native contour and crop geometry together.
    pub fn new(polygon: BoundingBox, quad: [Point; 4], score: f32) -> Self {
        Self {
            polygon,
            quad,
            score,
        }
    }
}

/// A page detector that also defines how its quadrilaterals are rectified.
pub trait TextLineDetector: Send + Sync {
    /// Detect lines in page coordinates.
    fn detect_lines(&self, image: &RgbImage) -> Result<Vec<LineDetection>, OCRError>;

    /// Rectify a line. Return `None` if the crop is degenerate.
    fn crop_line(&self, image: &RgbImage, quad: [Point; 4]) -> Result<Option<RgbImage>, OCRError>;
}

/// A line reader that can batch upright crops from multiple pages.
pub trait TextLineRecognizer: Send + Sync {
    /// Return one text and confidence pair per input, in the same order.
    /// The batch size limits the number of crops in one inference call.
    fn recognize_lines(
        &self,
        crops: &[&RgbImage],
        batch_size: usize,
    ) -> Result<Vec<(String, f32)>, OCRError>;
}
