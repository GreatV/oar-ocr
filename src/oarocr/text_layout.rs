//! Structure analysis from text: OCR lines grouped into layout blocks and tables by LayoutNet.
use super::OAROCR;
use super::reading::FAINT_LABEL;
use crate::core::OCRError;
use crate::domain::structure::{
    LayoutElement, LayoutElementType, StructureResult, TableCell, TableResult, TableType,
};
use crate::models::layout_net::{BLOCK_CLASSES, LayoutNetModel, LayoutUnit};
use crate::processors::BoundingBox;
use crate::processors::layout_sorting::{SortableElement, sort_layout_enhanced};

/// OCR followed by a layout model that reads the recognized lines.
#[derive(Debug)]
pub(super) struct TextLayoutStructure {
    pub(super) ocr: OAROCR,
    pub(super) layout_net: LayoutNetModel,
}

/// The element type of a LayoutNet block class.
///
/// A "Table" block that was not decoded into a grid, a formula read as plain text, and text inside figures or key-value forms are ordinary text here.
fn element_type(class: &str) -> LayoutElementType {
    match class {
        "Heading" => LayoutElementType::ParagraphTitle,
        "Title" => LayoutElementType::DocTitle,
        "PageHeader" => LayoutElementType::Header,
        "PageFooter" => LayoutElementType::Footer,
        "List" => LayoutElementType::List,
        "Caption" => LayoutElementType::FigureTableChartTitle,
        "Footnote" => LayoutElementType::Footnote,
        "Code" => LayoutElementType::Algorithm,
        _ => LayoutElementType::Text,
    }
}

fn rect(b: [f32; 4]) -> BoundingBox {
    BoundingBox::from_coords(b[0], b[1], b[2], b[3])
}

impl TextLayoutStructure {
    pub(super) fn predict_image(
        &self,
        image: &image::RgbImage,
    ) -> Result<StructureResult, OCRError> {
        let page = self
            .ocr
            .predict(std::slice::from_ref(image))?
            .pop()
            .ok_or_else(|| OCRError::invalid_input("OCR returned no page"))?;
        self.predict_page(page)
    }

    pub(super) fn predict_image_owned(
        &self,
        image: image::RgbImage,
    ) -> Result<StructureResult, OCRError> {
        let page = self
            .ocr
            .predict_owned(vec![image])?
            .pop()
            .ok_or_else(|| OCRError::invalid_input("OCR returned no page"))?;
        self.predict_page(page)
    }

    fn predict_page(&self, page: crate::oarocr::OAROCRResult) -> Result<StructureResult, OCRError> {
        let lines: Vec<LayoutUnit> = page
            .text_regions
            .iter()
            .filter_map(|r| {
                let text = r.text.as_deref().filter(|t| !t.trim().is_empty())?;
                let b = &r.bounding_box;
                let line = match b.points.as_slice() {
                    [p0, p1, p2, p3] => LayoutUnit::from_polygon(
                        [[p0.x, p0.y], [p1.x, p1.y], [p2.x, p2.y], [p3.x, p3.y]],
                        text,
                    ),
                    _ => LayoutUnit::new([b.x_min(), b.y_min(), b.x_max(), b.y_max()], text),
                };
                // A faint token's reading is hidden from the model: a lone value between two cells makes it fuse the table's rows.
                Some(
                    line.confidence(r.confidence.unwrap_or(1.0))
                        .opaque(r.label.as_deref() == Some(FAINT_LABEL)),
                )
            })
            .collect();
        let mut found = self.layout_net.predict(&page.input_img, &lines)?;
        let units = std::mem::take(&mut found.units);
        let (tables_found, blocks_found) = (
            std::mem::take(&mut found.tables),
            std::mem::take(&mut found.blocks),
        );

        let mut in_table = vec![false; units.len()];
        let mut elements = Vec::new();
        let mut tables = Vec::new();
        for table in tables_found {
            for &i in &table.units {
                in_table[i] = true;
            }
            let bbox = rect(table.bbox);
            elements.push(
                LayoutElement::new(bbox.clone(), LayoutElementType::Table, table.score)
                    .with_label("Table"),
            );
            let cells = table
                .cells
                .iter()
                .map(|c| {
                    TableCell::new(rect(c.bbox), table.score)
                        .with_position(c.row, c.col)
                        .with_span(c.row_span, c.col_span)
                        .with_text(c.text.clone())
                })
                .collect();
            tables.push(
                TableResult::new(bbox, TableType::Unknown)
                    .with_structure_confidence(table.score)
                    .with_cells(cells)
                    .with_html_structure(table.html)
                    .with_e2e(true),
            );
        }
        if blocks_found.is_empty() {
            // The model skips pages with almost no text, whose units are then the blocks.
            for unit in &units {
                let element = LayoutElement::new(rect(unit.bbox), LayoutElementType::Text, 1.0);
                elements.push(element.with_text(unit.text.clone()));
            }
        }
        for block in blocks_found {
            // Blocks cover every unit, and tables are decoded separately: a table's units leave the block, and what is left keeps its place.
            let rest: Vec<usize> = block
                .units
                .iter()
                .copied()
                .filter(|&i| !in_table[i])
                .collect();
            if rest.is_empty() {
                continue;
            }
            let class = BLOCK_CLASSES[block.class];
            let kind = element_type(class);
            let texts: Vec<&str> = rest.iter().map(|&i| units[i].text.as_str()).collect();
            // A list has one item per unit.
            let text = texts.join(if kind == LayoutElementType::List {
                "\n"
            } else {
                " "
            });
            let bbox = if rest.len() == block.units.len() {
                block.bbox
            } else {
                rest.iter().fold(
                    [
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                    ],
                    |b, &i| {
                        let u = units[i].bbox;
                        [
                            b[0].min(u[0]),
                            b[1].min(u[1]),
                            b[2].max(u[2]),
                            b[3].max(u[3]),
                        ]
                    },
                )
            };
            elements.push(
                LayoutElement::new(rect(bbox), kind, block.score)
                    .with_label(class)
                    .with_text(text),
            );
        }
        // Reading order is found in the page's reading frame, which is not the image's for a page read sideways or upside down.
        let sortable: Vec<SortableElement> = elements
            .iter()
            .map(|e| {
                let b = &e.bbox;
                SortableElement {
                    bbox: rect(found.reading_frame([b.x_min(), b.y_min(), b.x_max(), b.y_max()])),
                    element_type: e.element_type,
                    num_lines: e.num_lines,
                }
            })
            .collect();
        let (width, height) = found.reading_frame_size();
        let order = sort_layout_enhanced(&sortable, width, height);
        if order.len() == elements.len() {
            elements = order.into_iter().map(|i| elements[i].clone()).collect();
        }
        for (i, element) in elements.iter_mut().enumerate() {
            element.order_index = Some(i as u32 + 1);
        }
        let mut result = StructureResult::new("memory", 0)
            .with_rectified_img(page.input_img)
            .with_layout_elements(elements)
            .with_tables(tables)
            .with_orientation_angle(page.orientation_angle);
        result.text_regions = (!page.text_regions.is_empty()).then_some(page.text_regions);
        Ok(result)
    }
}
