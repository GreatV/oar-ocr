//! Model-independent adapters for composing detection and line recognition.
pub use crate::domain::ocr::{LineDetection, TextLineDetector, TextLineRecognizer};
use crate::{
    core::OCRError,
    predictors::{TextDetectionPredictor, TextRecognitionPredictor},
    processors::Point,
};
use image::RgbImage;
use std::fmt;

pub(super) enum Backend<T, E: ?Sized> {
    Onnx(T),
    External(Box<E>),
}

impl<T: fmt::Debug, E: ?Sized> fmt::Debug for Backend<T, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Onnx(value) => value.fmt(f),
            Self::External(_) => f.write_str("External"),
        }
    }
}

impl<T, E: ?Sized> Backend<T, E> {
    pub(super) fn onnx(&self) -> Option<&T> {
        match self {
            Self::Onnx(value) => Some(value),
            Self::External(_) => None,
        }
    }
}

impl TextLineDetector for TextDetectionPredictor {
    fn detect_lines(&self, image: &RgbImage) -> Result<Vec<LineDetection>, OCRError> {
        Ok(self
            .predict_refs(&[image])?
            .detections
            .into_iter()
            .flatten()
            .map(|d| {
                let quad = d.bbox.points.as_slice().try_into().unwrap_or_else(|_| {
                    d.bbox
                        .get_min_area_rect()
                        .get_box_points()
                        .try_into()
                        .expect("a rectangle has four corners")
                });
                LineDetection::new(d.bbox, quad, d.score)
            })
            .collect())
    }

    fn crop_line(&self, image: &RgbImage, quad: [Point; 4]) -> Result<Option<RgbImage>, OCRError> {
        crate::utils::get_rotate_crop_image(image, &quad).map(Some)
    }
}

impl TextLineRecognizer for TextRecognitionPredictor {
    fn recognize_lines(
        &self,
        crops: &[&RgbImage],
        batch_size: usize,
    ) -> Result<Vec<(String, f32)>, OCRError> {
        let mut lines = Vec::with_capacity(crops.len());
        for batch in crops.chunks(self.effective_batch_limit(batch_size)) {
            let result = self.predict_refs(batch)?;
            lines.extend(result.texts.into_iter().zip(result.scores));
        }
        Ok(lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        oarocr::{OAROCRBuilder, ReadingOrder},
        processors::BoundingBox,
    };
    use image::Rgb;

    struct Detector;

    impl TextLineDetector for Detector {
        fn detect_lines(&self, _: &RgbImage) -> Result<Vec<LineDetection>, OCRError> {
            Ok([60., 10.]
                .into_iter()
                .map(|y| {
                    let crop = BoundingBox::from_coords(0., y, 35., y + 10.);
                    let mut contour = crop.clone();
                    contour.points.push(Point::new(0., y + 5.));
                    LineDetection::new(contour, crop.points.try_into().unwrap(), y / 100.)
                })
                .collect())
        }

        fn crop_line(
            &self,
            image: &RgbImage,
            quad: [Point; 4],
        ) -> Result<Option<RgbImage>, OCRError> {
            Ok(Some(RgbImage::from_pixel(
                2,
                1,
                Rgb([quad[0].y as u8, image[(0, 0)][0], 0]),
            )))
        }
    }

    struct Reader;
    impl TextLineRecognizer for Reader {
        fn recognize_lines(
            &self,
            crops: &[&RgbImage],
            batch_size: usize,
        ) -> Result<Vec<(String, f32)>, OCRError> {
            assert_eq!(batch_size, 2);
            Ok(crops
                .iter()
                .map(|crop| {
                    let [y, page, _] = crop[(0, 0)].0;
                    (format!("{page}/{y}"), 0.9)
                })
                .collect())
        }
    }

    #[test]
    fn composed_pipeline_preserves_line_metadata_across_pages_and_sorting() {
        let model = OAROCRBuilder::from_components(Detector, Reader)
            .reading_order(ReadingOrder::Standard)
            .region_batch_size(2)
            .build()
            .unwrap();
        let pages = [1, 2].map(|n| RgbImage::from_pixel(100, 100, Rgb([n; 3])));
        let results = model.predict_with_rows(&pages).unwrap();
        assert_eq!(results.len(), 2);
        for (page, result) in (1..).zip(results) {
            assert_eq!(result.detection_scores, [Some(0.1), Some(0.6)]);
            assert_eq!(
                result.page.text_by_rows(&result.row_ids).unwrap(),
                format!("{page}/10\n{page}/60")
            );
            let top = &result.page.text_regions[0];
            assert_eq!(top.confidence, Some(0.9));
            assert_eq!(top.dt_poly.as_ref().unwrap().points.len(), 5);
            assert_eq!(top.dt_poly.as_ref().unwrap().y_min(), 10.);
            assert_eq!(top.rec_poly.as_ref().unwrap().points.len(), 4);
        }
    }
}
