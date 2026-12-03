//! Backend-agnostic layout detection interface used by [`DocParser`].
//!
//! [`DocParser`] only needs a per-page list of boxes, already in reading order.
//! Expressing that as the [`LayoutSource`] trait keeps the parser independent
//! of *how* layout is produced.
//!
//! [`PpDocLayout`](crate::PpDocLayout) (V2/V3) and
//! [`PpDocLayoutV4`](crate::PpDocLayoutV4) are the built-in implementations. To run
//! layout detection somewhere else — an ONNX model, a remote service, a cached
//! run — implement the trait over it:
//!
//! ```no_run
//! use image::RgbImage;
//! use oar_ocr_vl::Error;
//! use oar_ocr_vl::{LayoutDetections, LayoutSource};
//!
//! struct MyDetector;
//!
//! impl LayoutSource for MyDetector {
//!     fn detect(&self, image: &RgbImage) -> Result<LayoutDetections, Error> {
//!         let _ = image;
//!         Ok(LayoutDetections::new(Vec::new()))
//!     }
//! }
//! ```
//!
//! [`DocParser`]: crate::DocParser

use crate::api::error::Error;
use crate::document::geometry::BoundingBox;
use image::RgbImage;
use serde::{Deserialize, Serialize};

pub use super::layout_options::{
    ContainmentMode, ContainmentRule, LayoutDeformOptions, LayoutPostprocessOptions,
    LayoutShapeMode, ScoreComparison,
};

/// One region reported by a detector, before it becomes a
/// [`LayoutElement`](crate::LayoutElement).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutDetectionElement {
    /// Region bounds in page pixels.
    pub bbox: BoundingBox,
    /// Raw label emitted by the model.
    pub element_type: String,
    /// Confidence in `[0, 1]`.
    pub score: f32,
}

/// Layout detections for a single page, in reading order.
#[derive(Debug, Clone, Default)]
pub struct LayoutDetections {
    /// Detected regions, in reading order.
    pub elements: Vec<LayoutDetectionElement>,
}

impl LayoutDetections {
    /// Wraps regions that are already in reading order.
    pub fn new(elements: Vec<LayoutDetectionElement>) -> Self {
        Self { elements }
    }
}

/// Layout regions with aligned crop geometry and parser trace.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LayoutPrediction {
    /// Regions in reading order, with page-pixel rectangles.
    pub detections: LayoutDetections,
    /// Optional page-pixel crop polygons aligned with the regions.
    /// An empty vector selects rectangular geometry for every region.
    pub polygons: Vec<Option<BoundingBox>>,
    /// Raw generation from a generative layout source.
    pub raw_output: Option<String>,
    /// Diagnostics produced during layout parsing.
    pub diagnostics: Vec<crate::document::page::ParseDiagnostic>,
    /// The polygons are four-corner quadrilaterals predicted by the detector
    /// (PP-DocLayoutV4). Document overlap filtering then compares the
    /// quadrilaterals rather than the rectangles.
    pub quad_polygons: bool,
    /// Page geometry predicted by the detector, used by
    /// [`LayoutDeformOptions`] to rectify region crops.
    pub page_deformation: Option<PageDeformation>,
}

/// Rectifying page geometry predicted by a layout detector (PP-DocLayoutV4
/// `warp_params`).
///
/// The angles are in degrees and, like `kx`/`ky`, describe the correction
/// for the page squashed to the detector's square input.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PageDeformation {
    /// Rotation that uprights the page, in `[-180, 180)`.
    pub roll: f32,
    /// Confidence of the predicted quarter turn.
    pub quadrant_conf: f32,
    /// Horizontal shear angle.
    pub shear: f32,
    /// Horizontal keystone (perspective) coefficient.
    pub kx: f32,
    /// Vertical keystone (perspective) coefficient.
    pub ky: f32,
}

impl PageDeformation {
    /// Creates a deformation from `(roll, quadrant_conf, shear, kx, ky)`.
    pub fn new(roll: f32, quadrant_conf: f32, shear: f32, kx: f32, ky: f32) -> Self {
        Self {
            roll,
            quadrant_conf,
            shear,
            kx,
            ky,
        }
    }
}

impl From<LayoutDetections> for LayoutPrediction {
    fn from(detections: LayoutDetections) -> Self {
        Self {
            detections,
            ..Default::default()
        }
    }
}

/// A source of layout detections for a page image.
///
/// Implement this to plug a custom detector into
/// [`DocParser::parse`](crate::DocParser::parse).
pub trait LayoutSource {
    /// Detects layout regions in a single page image.
    ///
    /// Elements must come back in reading order: [`DocParser`] numbers them as
    /// given and never reorders them. PP-DocLayoutV2/V3/V4 predict reading order
    /// directly; a detector that does not must sort before returning.
    ///
    /// [`DocParser`]: crate::DocParser
    fn detect(&self, image: &RgbImage) -> Result<LayoutDetections, Error>;

    /// Detect regions with configured suppression and crop geometry.
    fn detect_with_options(
        &self,
        image: &RgbImage,
        _options: &LayoutPostprocessOptions,
    ) -> Result<LayoutPrediction, Error> {
        self.detect(image).map(Into::into)
    }

    /// Detect regions with the source's own post-processing, keeping the
    /// crop geometry and page deformation it reports.
    ///
    /// [`DocParser`](crate::DocParser) uses this when its profile sets no
    /// layout options but needs more than the rectangles, such as the page
    /// deformation for [`LayoutDeformOptions`]. The default runs
    /// [`detect_with_options`](Self::detect_with_options) with default
    /// options.
    fn detect_prediction(&self, image: &RgbImage) -> Result<LayoutPrediction, Error> {
        self.detect_with_options(image, &LayoutPostprocessOptions::default())
    }
}

impl<T: LayoutSource + ?Sized> LayoutSource for &T {
    fn detect(&self, image: &RgbImage) -> Result<LayoutDetections, Error> {
        (**self).detect(image)
    }

    fn detect_with_options(
        &self,
        image: &RgbImage,
        options: &LayoutPostprocessOptions,
    ) -> Result<LayoutPrediction, Error> {
        (**self).detect_with_options(image, options)
    }

    fn detect_prediction(&self, image: &RgbImage) -> Result<LayoutPrediction, Error> {
        (**self).detect_prediction(image)
    }
}

/// A [`LayoutSource`] backed by a precomputed detection list.
///
/// Useful for testing and for callers that obtain layout from an external
/// service or a cached run.
#[derive(Debug, Clone, Default)]
pub struct StaticLayout {
    detections: LayoutDetections,
}

impl StaticLayout {
    /// Wraps regions that are already in reading order.
    pub fn new(elements: Vec<LayoutDetectionElement>) -> Self {
        Self {
            detections: LayoutDetections::new(elements),
        }
    }
}

impl LayoutSource for StaticLayout {
    fn detect(&self, _image: &RgbImage) -> Result<LayoutDetections, Error> {
        Ok(self.detections.clone())
    }
}
