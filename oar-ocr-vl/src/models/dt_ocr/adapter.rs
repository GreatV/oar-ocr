use super::{DtOcr, DtOcrParseOptions, DtOcrTask, region, table};
use crate::api::recognition::{EmptyLayoutBehavior, FormulaNumberComposition};
use crate::pipeline::crop::{self, CropOptions, CropRounding};
use crate::{
    BackendCapabilities, BoundingBox, DocParserProfile, Error, LayoutDeformOptions, LayoutElement,
    LayoutPostprocessOptions, LayoutShapeMode, RecognitionBackend, RecognitionTask,
};
use image::RgbImage;

fn task(label: &str) -> Option<RecognitionTask> {
    match label {
        "chart" | "image" | "footer_image" | "header_image" => None,
        "display_formula" | "inline_formula" => Some(RecognitionTask::Formula),
        "table" => Some(RecognitionTask::Table),
        _ => Some(RecognitionTask::Ocr),
    }
}

fn layout_options() -> LayoutPostprocessOptions {
    LayoutPostprocessOptions::paddlex()
        .with_split_formula(true)
        .with_score_thresholds(
            0.25,
            [
                ("text".into(), 0.15),
                ("display_formula".into(), 0.15),
                ("image".into(), 0.45),
            ],
        )
}

// Work from the floating-point quad, before the detector rounds its rectangle.
// Ignore non-recognition regions and stop halfway to each neighboring crop.
fn table_bounds(
    index: usize,
    elements: &[LayoutElement],
    polygons: &[Option<BoundingBox>],
    (w, h): (u32, u32),
) -> [u32; 4] {
    let bounds = |i: usize| {
        let b = polygons
            .get(i)
            .and_then(Option::as_ref)
            .unwrap_or(&elements[i].bbox);
        [
            b.x_min().floor() as u32,
            b.y_min().floor() as u32,
            (b.x_max().ceil() as u32).min(w),
            (b.y_max().ceil() as u32).min(h),
        ]
    };
    let [x, y, r, b] = bounds(index);
    let (mut right, mut bottom) = (4, 5);
    for (i, e) in elements.iter().enumerate() {
        if i == index || task(region::label(e)).is_none() {
            continue;
        }
        let [ox, oy, or, ob] = bounds(i);
        if y.max(oy) < b.min(ob) && ox >= r {
            right = right.min((ox - r) / 2);
        }
        if x.max(ox) < r.min(or) && oy >= b {
            bottom = bottom.min((oy - b) / 2);
        }
    }
    [
        x,
        y,
        r.saturating_add(right).min(w),
        b.saturating_add(bottom).min(h),
    ]
}

fn crop_table(
    image: &RgbImage,
    index: usize,
    elements: &[LayoutElement],
    polygons: &[Option<BoundingBox>],
    crop: &CropOptions,
) -> Option<Result<RgbImage, Error>> {
    // Pixel padding would change an explicitly requested mask or coordinate grid.
    if crop.shape_mode == LayoutShapeMode::Poly
        || crop.coordinate_grid.is_some()
        || region::label(elements.get(index)?) != "table"
    {
        return None;
    }
    let bounds = table_bounds(index, elements, polygons, image.dimensions());
    Some(crop::crop_with_options(
        image,
        bounds.map(f64::from),
        &crop.with_shape_mode(LayoutShapeMode::Rect),
    ))
}

impl DtOcrParseOptions {
    fn profile(&self) -> DocParserProfile {
        DocParserProfile::default()
            .with_max_tokens(self.generation.max_new_tokens)
            .with_formula_numbers(FormulaNumberComposition::AdjacentTag)
            .with_skip_auxiliary_regions(false)
            .with_merge_labels(vec![])
            .with_markdown_ignore_labels(vec![])
            .with_markdown_pretty(false)
            .with_empty_layout(EmptyLayoutBehavior::Empty)
            .with_layout(Some(layout_options()))
            .with_layout_deform(LayoutDeformOptions::default().with_enabled(true))
            .with_crop(
                CropOptions::default()
                    .with_shape_mode(LayoutShapeMode::Auto)
                    .with_rounding(CropRounding::Nearest),
            )
    }
}

impl RecognitionBackend for DtOcr {
    fn doc_parser_profile(&self) -> DocParserProfile {
        self.options.profile()
    }

    fn recognition_task_for_label(
        &self,
        label: &str,
        _: Option<RecognitionTask>,
    ) -> Option<RecognitionTask> {
        task(label)
    }

    fn crop_unrectified(
        &self,
        image: &RgbImage,
        index: usize,
        elements: &[LayoutElement],
        polygons: &[Option<BoundingBox>],
        crop: &CropOptions,
    ) -> Option<Result<RgbImage, Error>> {
        crop_table(image, index, elements, polygons, crop)
    }

    fn recognize(
        &self,
        image: RgbImage,
        task: RecognitionTask,
        max_tokens: usize,
    ) -> Result<String, Error> {
        let task = match task {
            RecognitionTask::Ocr => DtOcrTask::Text,
            RecognitionTask::Table => DtOcrTask::Table,
            RecognitionTask::Formula => DtOcrTask::Formula,
            RecognitionTask::Chart => {
                return Err(Error::invalid_input("DT-OCR does not recognize charts"));
            }
        };
        self.generate(
            &image,
            task,
            &self.options.generation.with_max_new_tokens(max_tokens),
        )
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_chart: false,
            table_output_is_otsl: true,
            ..Default::default()
        }
    }

    fn postprocess_region_output(
        &self,
        _: &str,
        task: RecognitionTask,
        raw: &str,
    ) -> Option<String> {
        // Keep the original OCR in structured blocks. Markdown uses a separate projection.
        Some(if task == RecognitionTask::Table {
            table::to_html(raw)
        } else {
            raw.to_owned()
        })
    }

    fn page_markdown(
        &self,
        elements: &[LayoutElement],
        size: Option<(u32, u32)>,
        ignored: &[String],
        formula_numbers: FormulaNumberComposition,
    ) -> Option<String> {
        // A detached StructureResult has only region bounds.
        let size = size.unwrap_or_else(|| {
            elements.iter().fold((1, 1), |(w, h), e| {
                (
                    w.max(e.bbox.x_max().ceil() as u32),
                    h.max(e.bbox.y_max().ceil() as u32),
                )
            })
        });
        Some(region::markdown(
            elements,
            size,
            ignored,
            formula_numbers,
            self.options.page_rules,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_parser_honors_formula_number_overrides_for_borrowed_backends() {
        use crate::{DocParser, DocParserOptions, LayoutElementType, StructureResult};

        // Exercise the DT-OCR profile and renderer without loading recognition weights.
        struct RenderOnly;
        impl RecognitionBackend for RenderOnly {
            fn doc_parser_profile(&self) -> DocParserProfile {
                DtOcrParseOptions::default().profile()
            }

            fn recognize(
                &self,
                _: RgbImage,
                _: RecognitionTask,
                _: usize,
            ) -> Result<String, Error> {
                unreachable!("rendering uses existing recognition results")
            }

            fn page_markdown(
                &self,
                elements: &[LayoutElement],
                size: Option<(u32, u32)>,
                ignored: &[String],
                formula_numbers: FormulaNumberComposition,
            ) -> Option<String> {
                Some(region::markdown(
                    elements,
                    size.unwrap_or((100, 100)),
                    ignored,
                    formula_numbers,
                    true,
                ))
            }
        }

        let block = |label: &str, text: &str| {
            LayoutElement::new(
                BoundingBox::from_coords(0., 0., 100., 10.),
                LayoutElementType::from_label(label),
                1.,
            )
            .with_label(label)
            .with_text(text)
        };
        let page = StructureResult::new("<memory>", 0).with_layout_elements(vec![
            block("display_formula", "x"),
            block("formula_number", "(1)"),
            block("text", "Proof"),
            block("formula_number", "(2)"),
        ]);
        let backend = &RenderOnly;
        let render = |options| {
            DocParser::new(&backend)
                .with_options(options)
                .render_markdown(&page)
        };
        assert_eq!(
            render(DocParserOptions::default()),
            "$$\nx \\tag{1}\n$$\n\nProof"
        );
        for mode in [
            FormulaNumberComposition::SeparateParagraph,
            FormulaNumberComposition::None,
        ] {
            assert_eq!(
                render(DocParserOptions::default().with_formula_numbers(mode)),
                "$$\nx\n$$\n\n(1)\n\nProof\n\n(2)"
            );
        }
        assert_eq!(
            render(
                DocParserOptions::default()
                    .with_formula_numbers(FormulaNumberComposition::FollowingStarTag)
            ),
            "$$\nx\n \\tag*{(1)}$$\n\nProof\n\n(2)"
        );
    }

    #[test]
    fn unrectified_table_rotates_after_padding_and_defers_custom_geometry() {
        let image = RgbImage::from_fn(30, 20, |x, y| image::Rgb([x as u8, y as u8, 0]));
        let table = LayoutElement::new(
            BoundingBox::from_coords(2., 3., 12., 6.),
            crate::LayoutElementType::Table,
            1.,
        )
        .with_label("table");
        let elements = [table];
        let crop = |options| crop_table(&image, 0, &elements, &[], &options);
        let options = CropOptions::default().with_angle(Some(90));
        let rotated = crop(options).unwrap().unwrap();
        assert_eq!(rotated.dimensions(), (8, 14));
        assert_eq!(rotated.get_pixel(0, 0), image.get_pixel(15, 3));
        assert_eq!(rotated.get_pixel(7, 13), image.get_pixel(2, 10));
        assert!(crop(options.with_shape_mode(LayoutShapeMode::Poly)).is_none());
        assert!(crop(options.with_coordinate_grid(Some(1000))).is_none());
    }

    #[test]
    fn asymmetric_table_padding_uses_quad_and_only_recognized_neighbors() {
        let make = |label: &str, x, y, r, b| {
            LayoutElement::new(
                BoundingBox::from_coords(x, y, r, b),
                crate::LayoutElementType::from_label(label),
                1.,
            )
            .with_label(label)
        };
        let mut elements = vec![
            make("table", 2., 3., 40., 50.),
            make("chart", 41., 4., 44., 5.),
        ];
        let quads = [Some(BoundingBox::from_coords(1.7, 2.7, 40.2, 50.1))];
        assert_eq!(table_bounds(0, &elements, &quads, (60, 60)), [1, 2, 45, 56]);
        elements.push(make("text", 46., 5., 55., 12.));
        elements.push(make("seal", 2., 54., 30., 59.));
        assert_eq!(table_bounds(0, &elements, &quads, (60, 60)), [1, 2, 43, 52]);
        assert_eq!(table_bounds(0, &elements, &quads, (41, 51)), [1, 2, 41, 51]);
    }

    #[test]
    fn tasks_and_layout_thresholds_are_label_specific() {
        for name in ["seal", "formula_number", "header", "number", "footnote"] {
            assert_eq!(task(name), Some(RecognitionTask::Ocr));
        }
        assert_eq!(task("header_image"), None);
        assert_eq!(task("inline_formula"), Some(RecognitionTask::Formula));
        let options = layout_options();
        assert_eq!(options.threshold("image", 0.3), 0.45);
        assert_eq!(options.threshold("text", 0.3), 0.15);
        assert_eq!(options.threshold("table", 0.3), 0.25);
    }
}
