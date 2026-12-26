//! Page-level OCR stages that use recognition evidence for orientation, rereads, and reading order.
mod geometry;
mod lines;
mod marks;
pub(super) mod options;
mod order;
mod pool;
mod recognition;
pub(super) mod scripts;
use super::{
    CropStrategy, CtcDecoding, DbGeometry, OAROCR, PageOrientation, ReadingOrder,
    RecognitionPreprocessing, SecondaryRouting, TextPostprocessing,
};
use crate::models::classification::ThaiNineModel;
use crate::oarocr::ocr::{DetectionInfo, PageBoxes};
use crate::oarocr::{TextRegion, processors::scripts::is_junk, processors::thai as text};
use crate::{
    core::OCRError,
    processors::{BoundingBox, CtcFrame, Point as BoxPoint},
};
use geometry::{Quad, Transform};
use image::{RgbImage, imageops};
use std::{collections::HashMap, sync::Arc};

/// The rows of text lines in the reading order of [`ReadingOrder::TextColumns`], from the lines' boxes and the text read in each.
///
/// For a caller that detects the lines (for example with [`TextDetectionPredictor`](crate::predictors::TextDetectionPredictor)), reads them with its own recognizer and keeps the results in its own structures: the pipeline is not built, and the lines are read once. Each row lists indices into `boxes` and `texts`, left to right; the rows follow the columns the text separates, top to bottom in each. Every index appears once.
///
/// # Errors
///
/// When `boxes` and `texts` do not have the same length.
///
/// ```
/// use oar_ocr::oarocr::text_column_rows;
/// use oar_ocr::processors::BoundingBox;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let boxes = [
///     BoundingBox::from_coords(120., 10., 200., 30.),
///     BoundingBox::from_coords(10., 50., 200., 70.),
///     BoundingBox::from_coords(10., 10., 100., 30.),
/// ];
/// let rows = text_column_rows(&boxes, &["world", "second line", "hello"])?;
/// assert_eq!(rows, [vec![2, 0], vec![1]]);
/// # Ok(())
/// # }
/// ```
pub fn text_column_rows<S: AsRef<str>>(
    boxes: &[BoundingBox],
    texts: &[S],
) -> Result<Vec<Vec<usize>>, OCRError> {
    if boxes.len() != texts.len() {
        return Err(OCRError::invalid_input(format!(
            "text_column_rows: {} boxes but {} texts",
            boxes.len(),
            texts.len()
        )));
    }
    let quads: Vec<Quad> = boxes.iter().map(pool::quad).collect();
    let reads: Vec<Reading> = texts
        .iter()
        .map(|t| Reading {
            text: t.as_ref().to_owned(),
            available: true,
            ..Default::default()
        })
        .collect();
    Ok(order::rows(&quads, &reads, geometry::skew(&quads)))
}

pub(super) const IDENTITY: Transform = [1., 0., 0., 0., 1., 0., 0., 0., 1.];

/// Label of a region read from a faint short-token candidate.
pub(in crate::oarocr) const FAINT_LABEL: &str = "faint";

fn box_from_pixels(points: [[f64; 2]; 4]) -> BoundingBox {
    BoundingBox::new(
        points
            .map(|[x, y]| BoxPoint::new(x as f32, y as f32))
            .to_vec(),
    )
}
fn as_bbox(q: &Quad) -> BoundingBox {
    BoundingBox::new(q.map(|p| BoxPoint::new(p.x, p.y)).to_vec())
}
#[derive(Clone)]
struct WordPositions {
    columns: Vec<usize>,
    positions: Vec<f32>,
    steps: usize,
    ratio: f32,
    max_ratio: f32,
}
#[derive(Clone, Default)]
struct Reading {
    source: Option<usize>,
    available: bool,
    positions: Option<WordPositions>,
    text: String,
    confidence: f64,
    frames: Option<Vec<CtcFrame>>,
    orientation: Option<f32>,
    /// Read from a region the detector scored under its threshold.
    faint: bool,
}
pub(super) struct FinishedPage {
    pub(super) text_regions: Vec<TextRegion>,
    pub(super) rows: Vec<usize>,
    pub(super) detection_scores: Vec<Option<f32>>,
}

pub(super) struct PageRead {
    polygons: Vec<BoundingBox>,
    boxes: Vec<Quad>,
    reads: Vec<Reading>,
    rows: Vec<Vec<usize>>,
}
fn axis(q: &Quad) -> i8 {
    let w = (q[1] - q[0]).norm();
    let h = (q[3] - q[0]).norm();
    if h >= 2. * w.max(1.) {
        1
    } else if w >= 2. * h.max(1.) {
        -1
    } else {
        0
    }
}
impl OAROCR {
    fn sideways(&self, img: &RgbImage, boxes: &[Quad]) -> Result<u16, OCRError> {
        let mut vert: Vec<_> = boxes.iter().filter(|q| axis(q) == 1).collect();
        if vert.len() < 3 || vert.len() <= boxes.iter().filter(|q| axis(q) == -1).count() {
            return Ok(0);
        }
        vert.sort_by(|a, b| (b[0] - b[3]).norm().total_cmp(&(a[0] - a[3]).norm()));
        let crops: Vec<_> = vert
            .into_iter()
            .take(8)
            .map(|q| self.crop_line(img, q))
            .collect::<Result<_, _>>()?;
        let turned: Vec<_> = crops
            .iter()
            .map(|c| Arc::new(imageops::rotate270(c)))
            .chain(crops.iter().map(|c| Arc::new(imageops::rotate90(c))))
            .collect();
        let r = self.recognize_primary(&turned)?;
        let score = |rs: &[Reading]| rs.iter().map(|r| r.confidence).sum::<f64>();
        Ok(if score(&r[..crops.len()]) > score(&r[crops.len()..]) {
            270
        } else {
            90
        })
    }
    fn upside_down(&self, img: &RgbImage, page: &PageRead) -> Result<bool, OCRError> {
        let mut scores: Vec<_> = page
            .reads
            .iter()
            .filter(|r| r.text.chars().count() >= 2)
            .map(|r| r.confidence)
            .collect();
        if scores.len() < 3 || crate::utils::math::median_f64(&mut scores) >= 0.8 {
            return Ok(false);
        }
        let mut ids: Vec<_> = (0..page.boxes.len())
            .filter(|&i| axis(&page.boxes[i]) == -1)
            .collect();
        let width = |i: usize| (page.boxes[i][0] - page.boxes[i][1]).norm();
        ids.sort_by(|&a, &b| width(b).total_cmp(&width(a)));
        ids.truncate(8);
        if ids.len() < 3 {
            return Ok(false);
        }
        let crops: Vec<_> = ids
            .iter()
            .map(|&i| {
                self.crop_line(img, &page.boxes[i])
                    .map(|crop| Arc::new(imageops::rotate180(&crop)))
            })
            .collect::<Result<_, _>>()?;
        let score: f64 = self
            .recognize_primary(&crops)?
            .iter()
            .map(|r| r.confidence)
            .sum();
        Ok(score
            > ids.iter().map(|&i| page.reads[i].confidence).sum::<f64>() + 0.15 * ids.len() as f64)
    }
    fn read_page(
        &self,
        img: &Arc<RgbImage>,
        boxes: Vec<BoundingBox>,
    ) -> Result<PageRead, OCRError> {
        Ok(self
            .read_batch(&[(
                img,
                PageBoxes {
                    lines: boxes,
                    ..Default::default()
                },
            )])?
            .pop()
            .expect("one input page"))
    }
    pub(super) fn read_working_page(
        &self,
        original: &Arc<RgbImage>,
        initial: PageBoxes,
    ) -> Result<(FinishedPage, u16), OCRError> {
        let mut img = original.clone();
        let (width, height) = img.dimensions();
        let PageBoxes {
            lines: mut boxes,
            mut metadata,
            mut faint,
        } = initial;
        let quads = |boxes: &[BoundingBox]| boxes.iter().map(pool::quad).collect::<Vec<_>>();
        let vote = self.stages.page_orientation == PageOrientation::RecognitionVote;
        let mut rotation = if vote {
            self.sideways(&img, &quads(&boxes))?
        } else {
            0
        };
        let mut forward = IDENTITY;
        if rotation != 0 {
            if rotation == 90 {
                forward = [0., -1., (height - 1) as f64, 1., 0., 0., 0., 0., 1.];
                img = Arc::new(imageops::rotate90(img.as_ref()));
            } else {
                forward = [0., 1., 0., -1., 0., (width - 1) as f64, 0., 0., 1.];
                img = Arc::new(imageops::rotate270(img.as_ref()));
            }
            PageBoxes {
                lines: boxes,
                metadata,
                ..
            } = self.detect_text_boxes(&img)?;
            // Faint candidates belong to the image they were detected in.
            faint.clear();
        }
        if self.stages.page_orientation == PageOrientation::LineShapes
            && lines::looks_sideways(&quads(&boxes))
        {
            let turned = Arc::new(imageops::rotate270(img.as_ref()));
            let turned_boxes = self.detect_text_boxes(&turned)?;
            if lines::long_lines(&quads(&turned_boxes.lines))
                > 2 * lines::long_lines(&quads(&boxes)) + 5
            {
                forward = [0., 1., 0., -1., 0., (width - 1) as f64, 0., 0., 1.];
                img = turned;
                boxes = turned_boxes.lines;
                metadata = turned_boxes.metadata;
                faint.clear();
                rotation = 270;
            }
        }
        let skew = geometry::skew(&quads(&boxes));
        if self
            .stages
            .deskew_threshold
            .is_some_and(|v| skew.abs() >= v)
        {
            let (upright, m) = geometry::deskew(&img, skew);
            img = Arc::new(upright);
            forward = geometry::compose(m, forward);
            PageBoxes {
                lines: boxes,
                metadata,
                ..
            } = self.detect_text_boxes(&img)?;
            faint.clear();
        }
        if self.stages.split_column_gutters {
            metadata.clear();
            boxes = lines::split_gutters(&img, &quads(&boxes))
                .iter()
                .map(as_bbox)
                .collect();
        }
        let mut page = if let Some(scripts) = &self.pipeline.scripts {
            let (mut page, upside_down) = self.read_script_page(scripts, &img, boxes, faint)?;
            if upside_down {
                // Corners run in reading order, so an upside-down line starts at its bottom-right.
                for (polygon, q) in page.polygons.iter_mut().zip(&mut page.boxes) {
                    if polygon.points.len() == 4 {
                        polygon.points.rotate_left(2);
                    }
                    q.rotate_left(2);
                }
                rotation = (rotation + 180) % 360;
            }
            page
        } else {
            self.read_page(&img, boxes)?
        };
        if vote && rotation == 0 && self.upside_down(&img, &page)? {
            forward = geometry::compose(
                [
                    -1.,
                    0.,
                    (img.width() - 1) as f64,
                    0.,
                    -1.,
                    (img.height() - 1) as f64,
                    0.,
                    0.,
                    1.,
                ],
                forward,
            );
            img = Arc::new(imageops::rotate180(img.as_ref()));
            rotation = 180;
            let detected = self.detect_text_boxes(&img)?;
            metadata = detected.metadata;
            page = self.read_page(&img, detected.lines)?;
        }
        let back = crate::processors::raster::scalar::invert_homography(&forward)
            .expect("page rotations are invertible");
        Ok((self.finish_page(&img, page, &back, &metadata)?, rotation))
    }
    pub(super) fn finish_page(
        &self,
        img: &RgbImage,
        mut page: PageRead,
        back: &Transform,
        metadata: &[DetectionInfo],
    ) -> Result<FinishedPage, OCRError> {
        let rules = self.stages.text_postprocessing;
        let thai = matches!(
            rules,
            TextPostprocessing::ThaiPrinted | TextPostprocessing::ThaiPrinted2_2
        );
        let v2_2 = rules == TextPostprocessing::ThaiPrinted2_2;
        let frag = if self.stages.reattach_marks || thai {
            self.attach_marks(img, &mut page.boxes, &mut page.reads)?
        } else {
            vec![false; page.boxes.len()]
        };
        let nines = if thai {
            self.nine_pass(img, &page, &frag)?
        } else {
            HashMap::new()
        };
        let clean = |raw: &str| {
            let value = text::canonical(raw);
            if v2_2 {
                text::decimal_commas(&value)
            } else {
                value
            }
        };
        let normal = geometry::line_height(&page.boxes);
        // Script-routed pages drop detector false positives instead of returning them empty.
        let drop_junk = self.pipeline.scripts.is_some();
        let mut regions = Vec::new();
        let mut row_ids = Vec::new();
        let mut detection_scores = Vec::new();
        for (row, ids) in page.rows.into_iter().enumerate() {
            for i in ids {
                if frag[i] {
                    continue;
                }
                let (r, q) = (&page.reads[i], &page.boxes[i]);
                let mut value = if thai {
                    clean(&r.text)
                } else if r.confidence < f64::from(self.rec_score_threshold) {
                    String::new()
                } else {
                    r.text.clone()
                };
                if thai
                    && text::drop_reason(
                        &value,
                        r.confidence,
                        self.rec_score_threshold,
                        Some((q[0] - q[3]).norm() / normal),
                        v2_2,
                    )
                    .is_some()
                {
                    continue;
                }
                if let Some(raw) = nines.get(&i) {
                    let read_again = clean(raw);
                    if text::only_nines(&value, &read_again) {
                        value = read_again;
                    }
                }
                if drop_junk && (value.trim().is_empty() || is_junk(&value, r.confidence as f32)) {
                    continue;
                }
                let polygon = &page.polygons[i];
                let bbox = if polygon.points.len() == 4
                    && (self.stages.db_geometry == DbGeometry::OpenCv || self.stages.reattach_marks)
                {
                    box_from_pixels(geometry::back_quad(q.map(|p| p.map(f64::from)), back))
                } else {
                    map_polygon(polygon, back)
                };
                let mut region = r.region(bbox, value);
                let detection = r.source.and_then(|id| metadata.get(id));
                if let Some(contour) = detection.and_then(|d| d.polygon.as_ref()) {
                    region.dt_poly = Some(map_polygon(contour, back));
                }
                detection_scores.push(detection.map(|d| d.score));
                if r.available && self.return_word_box {
                    region.word_boxes = if let Some(pos) = &r.positions {
                        let words = if !pos.columns.is_empty() && pos.steps > 0 {
                            Some(Self::ctc_word_boxes(
                                polygon,
                                &r.text,
                                &pos.columns,
                                pos.steps,
                                pos.ratio,
                                pos.max_ratio,
                            ))
                        } else if !pos.positions.is_empty() {
                            Some(Self::char_positions_to_word_boxes(
                                polygon,
                                &pos.positions,
                                r.text.chars().count(),
                            ))
                        } else {
                            None
                        };
                        words.map(|ws| ws.iter().map(|w| map_polygon(w, back)).collect())
                    } else {
                        Some(recognition::words(r, q, back, thai))
                    };
                }
                regions.push(region);
                row_ids.push(match self.stages.reading_order {
                    ReadingOrder::Standard | ReadingOrder::Detector => row_ids.len(),
                    ReadingOrder::TextColumns => row,
                });
            }
        }
        Ok(FinishedPage {
            text_regions: regions,
            rows: row_ids,
            detection_scores,
        })
    }
}

impl OAROCR {
    /// The raw readings of lines in which the ๕/๙ classifier takes some ๕ for ๙, with those characters changed.
    ///
    /// Only kept horizontal lines whose frames spell their text are checked, each ๕ in a window of the line cut as
    /// it was read.
    fn nine_pass(
        &self,
        img: &RgbImage,
        page: &PageRead,
        frag: &[bool],
    ) -> Result<HashMap<usize, String>, OCRError> {
        // The script router may read a page turned without recording it per line.
        let Some(model) = self
            .pipeline
            .thai_nine
            .as_ref()
            .filter(|_| self.pipeline.scripts.is_none())
        else {
            return Ok(HashMap::new());
        };
        let (mut at, mut windows) = (Vec::new(), Vec::new());
        for (i, read) in page.reads.iter().enumerate() {
            let Some(frames) = read.frames.as_deref() else {
                continue;
            };
            if frag[i]
                || !read.text.contains('๕')
                || frames.is_empty()
                || frames.iter().map(|f| f.ch).ne(read.text.chars())
            {
                continue;
            }
            // The frames index the crop as it was recognized: cut by the crop strategy and turned by the line
            // orientation classifier. A vertical run is read turned another way, so its frames do not index it.
            let Some(line) = oriented(self.crop_line(img, &page.boxes[i])?, read.orientation)
            else {
                continue;
            };
            if f64::from(line.height()) >= 1.5 * f64::from(line.width()) {
                continue;
            }
            for (k, frame) in frames.iter().enumerate().filter(|(_, f)| f.ch == '๕') {
                if let Some(window) = ThaiNineModel::window(&line, frame.left, frame.right) {
                    at.push((i, k));
                    windows.push(window);
                }
            }
        }
        let mut lines: HashMap<usize, Vec<char>> = HashMap::new();
        for ((i, k), p) in at.into_iter().zip(model.probabilities(&windows)?) {
            if f64::from(p) >= NINE_THRESHOLD {
                lines
                    .entry(i)
                    .or_insert_with(|| page.reads[i].text.chars().collect())[k] = '๙';
            }
        }
        Ok(lines
            .into_iter()
            .map(|(i, chars)| (i, chars.into_iter().collect()))
            .collect())
    }
}

/// The line crop turned as the line orientation classifier recorded, or `None` for a turn it cannot reproduce.
fn oriented(line: RgbImage, orientation: Option<f32>) -> Option<RgbImage> {
    match orientation {
        None | Some(0.) => Some(line),
        Some(180.) => Some(imageops::rotate180(&line)),
        Some(_) => None,
    }
}

/// OpenThai 2.2's `judge9.threshold`.
const NINE_THRESHOLD: f64 = 0.95;

fn map_polygon(bbox: &BoundingBox, back: &Transform) -> BoundingBox {
    if *back == IDENTITY {
        return bbox.clone();
    }
    BoundingBox::new(
        bbox.points
            .iter()
            .map(|p| {
                let [x, y] = geometry::affine_point(back, f64::from(p.x), f64::from(p.y));
                BoxPoint::new(x as f32, y as f32)
            })
            .collect(),
    )
}

impl Reading {
    fn region(&self, bbox: BoundingBox, value: String) -> TextRegion {
        let mut region = TextRegion::new(bbox.clone());
        region.dt_poly = Some(bbox.clone());
        if self.available {
            region.text = Some(Arc::from(value));
            region.confidence = Some(self.confidence as f32);
            region.rec_poly = Some(bbox);
            region.orientation_angle = self.orientation;
            if self.faint {
                region.label = Some(FAINT_LABEL.into());
            }
        }
        region
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nine_windows_follow_the_recorded_line_turn() {
        let line = RgbImage::from_fn(4, 1, |x, _| image::Rgb([x as u8; 3]));
        let column = |img: &RgbImage| img[(0, 0)][0];
        assert_eq!(oriented(line.clone(), None).map(|l| column(&l)), Some(0));
        assert_eq!(
            oriented(line.clone(), Some(0.)).map(|l| column(&l)),
            Some(0)
        );
        assert_eq!(
            oriented(line.clone(), Some(180.)).map(|l| column(&l)),
            Some(3)
        );
        assert!(oriented(line, Some(90.)).is_none());
    }
    #[test]
    fn text_column_rows_orders_as_the_pipeline_does() {
        // Two columns of three lines, the right one lower by a third of a line; a title over both; boxes out of order.
        let line = |x: f32, y: f32, w: f32| BoundingBox::from_coords(x, y, x + w, y + 20.);
        let boxes = [
            line(420., 107., 300.),
            line(40., 100., 300.),
            line(40., 160., 300.),
            line(420., 137., 300.),
            line(40., 40., 680.),
            line(40., 130., 300.),
            line(420., 167., 300.),
        ];
        let texts = [
            "1. the right column starts here",
            "the left column reads first and",
            "its last line ends the column.",
            "2. and goes on with a second",
            "A title over the two columns",
            "goes on over a second line;",
            "3. and a third numbered line.",
        ];
        let rows = text_column_rows(&boxes, &texts).unwrap();
        // What `ReadingOrder::TextColumns` computes in the pipeline (`pool.rs`) from the same boxes and readings.
        let quads: Vec<Quad> = boxes.iter().map(pool::quad).collect();
        let reads: Vec<Reading> = texts
            .iter()
            .map(|t| Reading {
                text: t.to_string(),
                available: true,
                ..Default::default()
            })
            .collect();
        assert_eq!(rows, order::rows(&quads, &reads, geometry::skew(&quads)));
        let mut seen: Vec<usize> = rows.iter().flatten().copied().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..boxes.len()).collect::<Vec<_>>());
        assert_eq!(rows.first(), Some(&vec![4]));
        // `String`s are taken as well as `&str`s; nothing to order gives no row.
        let owned: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
        assert_eq!(text_column_rows(&boxes, &owned).unwrap(), rows);
        assert!(text_column_rows::<&str>(&[], &[]).unwrap().is_empty());
    }
    #[test]
    fn text_column_rows_refuses_boxes_and_texts_of_different_lengths() {
        let boxes = [BoundingBox::from_coords(0., 0., 10., 5.)];
        let err = text_column_rows(&boxes, &["a", "b"]).unwrap_err();
        assert!(err.to_string().contains("1 boxes but 2 texts"), "{err}");
    }
    #[test]
    fn detections_without_a_recognition_result_are_kept_without_text() {
        let bbox = BoundingBox::from_coords(0., 10., 10., 15.);
        let region = Reading::default().region(bbox.clone(), String::new());
        assert_eq!(region.text, None);
        assert_eq!(region.confidence, None);
        assert_eq!(region.bounding_box.points, bbox.points);
        assert_eq!(region.dt_poly.unwrap().points, bbox.points);
        assert!(region.rec_poly.is_none());
    }
}
