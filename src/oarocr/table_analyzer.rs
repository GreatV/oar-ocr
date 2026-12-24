//! # Stage Definition: Table Analysis
//!
//! This service is considered "Done" when it fulfills the following contract:
//!
//! - **Inputs**: Full page `image::RgbImage` and detected `LayoutElement`s.
//! - **Outputs**: `Vec<TableResult>` containing parsed grid structure, cells mapped to page coordinates, and HTML.
//! - **Logging**: Traces table classification, rotation, and whether E2E or cell-detection mode was selected.
//! - **Error Behavior**: Returns `OCRError` whenever a detected table cannot be turned into a real `TableResult` — crop failure, adapter failure, no structure adapter, no detected cells, or no structure tokens. No stub/placeholder results are emitted; failures are surfaced to the caller rather than producing empty tables.
//! - **Invariants**:
//!     - Output cell coordinates are always transformed back to the original page space.
//!     - Table results include both logical grid info (row/col) and visual bounding boxes.
//!     - This stage does not match OCR text to cells; OCR/formula stitching into
//!       cells happens downstream in `stitch_layout_elements`. Detected cell boxes
//!       are carried on the result (in page coordinates) for that later matching.

use crate::core::OCRError;
use crate::domain::structure::{
    LayoutElement, LayoutElementType, TableCell, TableResult, TableType,
};
use crate::predictors::{
    DocumentOrientationPredictor, TableCellDetection, TableCellDetectionPredictor,
    TableClassificationPredictor, TableStructureRecognitionPredictor,
};
use crate::processors::BoundingBox;
use crate::utils::BBoxCrop;
use image::RgbImage;
use std::collections::HashMap;
use std::sync::Arc;

/// HTML structure tokens paired with the row-major cell ordering implied by those tokens.
type HtmlStructureResult = (Vec<String>, Vec<(usize, crate::processors::CellGridInfo)>);

#[derive(Debug, Default)]
pub(crate) struct TableAnalyzer {
    pub table_classification_adapter: Option<TableClassificationPredictor>,
    pub table_orientation_adapter: Option<DocumentOrientationPredictor>,
    pub table_structure_recognition_adapter: Option<TableStructureRecognitionPredictor>,
    pub wired_table_structure_adapter: Option<TableStructureRecognitionPredictor>,
    pub wireless_table_structure_adapter: Option<TableStructureRecognitionPredictor>,
    pub table_cell_detection_adapter: Option<TableCellDetectionPredictor>,
    pub wired_table_cell_adapter: Option<TableCellDetectionPredictor>,
    pub wireless_table_cell_adapter: Option<TableCellDetectionPredictor>,
    pub use_e2e_wired_table_rec: bool,
    pub use_e2e_wireless_table_rec: bool,
    pub use_wired_table_cells_trans_to_html: bool,
    pub use_wireless_table_cells_trans_to_html: bool,
}

/// Clusters close coordinates and returns averaged positions.
fn cluster_positions(mut positions: Vec<f32>, tolerance: f32) -> Vec<f32> {
    positions.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    positions
        .chunk_by(|a, b| (a - b).abs() <= tolerance)
        .map(|group| group.iter().sum::<f32>() / group.len() as f32)
        .collect()
}

fn nearest_index(positions: &[f32], value: f32) -> usize {
    positions
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = (*a - value).abs();
            let db = (*b - value).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn cell_bbox_from_coords(coords: &[f32]) -> BoundingBox {
    if coords.len() >= 8 {
        let extent = |axis| {
            coords[axis..8]
                .iter()
                .step_by(2)
                .copied()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v), hi.max(v))
                })
        };
        let (left, right) = extent(0);
        let (top, bottom) = extent(1);
        BoundingBox::from_coords(left, top, right, bottom)
    } else if let [x_min, y_min, x_max, y_max, ..] = coords {
        BoundingBox::from_coords(*x_min, *y_min, *x_max, *y_max)
    } else {
        BoundingBox::from_coords(0.0, 0.0, 0.0, 0.0)
    }
}

/// Converts detected table cell boxes to PaddleX-like HTML structure tokens and
/// returns the row-major cell ordering implied by those tokens.
fn table_cells_to_html_structure(
    cell_bboxes: &[BoundingBox],
    tolerance: f32,
) -> Option<HtmlStructureResult> {
    if cell_bboxes.is_empty() {
        return None;
    }

    let mut x_coords = Vec::with_capacity(cell_bboxes.len() * 2);
    let mut y_coords = Vec::with_capacity(cell_bboxes.len() * 2);
    for bbox in cell_bboxes {
        x_coords.push(bbox.x_min());
        x_coords.push(bbox.x_max());
        y_coords.push(bbox.y_min());
        y_coords.push(bbox.y_max());
    }

    let x_positions = cluster_positions(x_coords, tolerance);
    let y_positions = cluster_positions(y_coords, tolerance);

    if x_positions.len() < 2 || y_positions.len() < 2 {
        return None;
    }

    let num_rows = y_positions.len() - 1;
    let num_cols = x_positions.len() - 1;

    let mut entries = Vec::with_capacity(cell_bboxes.len());
    let mut cell_map: HashMap<(usize, usize), usize> = HashMap::new();

    for (source_idx, bbox) in cell_bboxes.iter().enumerate() {
        let x1_idx = nearest_index(&x_positions, bbox.x_min());
        let x2_idx = nearest_index(&x_positions, bbox.x_max());
        let y1_idx = nearest_index(&y_positions, bbox.y_min());
        let y2_idx = nearest_index(&y_positions, bbox.y_max());

        let col_start = x1_idx.min(x2_idx).min(num_cols.saturating_sub(1));
        let col_end = x1_idx.max(x2_idx).min(num_cols);
        let row_start = y1_idx.min(y2_idx).min(num_rows.saturating_sub(1));
        let row_end = y1_idx.max(y2_idx).min(num_rows);

        let row_span = row_end.saturating_sub(row_start).max(1);
        let col_span = col_end.saturating_sub(col_start).max(1);

        entries.push(crate::processors::CellGridInfo {
            row: row_start,
            col: col_start,
            row_span,
            col_span,
        });

        let row_stop = (row_start + row_span).min(num_rows);
        let col_stop = (col_start + col_span).min(num_cols);
        for r in row_start..row_stop {
            for c in col_start..col_stop {
                cell_map.entry((r, c)).or_insert(source_idx);
            }
        }
    }

    let mut structure_tokens = Vec::new();
    let mut cell_order = Vec::new();
    structure_tokens.push("<table>".to_string());
    structure_tokens.push("<tbody>".to_string());

    for r in 0..num_rows {
        structure_tokens.push("<tr>".to_string());
        let mut c = 0usize;
        while c < num_cols {
            if let Some(&entry_idx) = cell_map.get(&(r, c)) {
                let entry = &entries[entry_idx];
                if entry.row == r && entry.col == c {
                    let mut tag = String::from("<td");
                    for (name, span) in [("rowspan", entry.row_span), ("colspan", entry.col_span)] {
                        if span > 1 {
                            tag.push_str(&format!(" {name}=\"{span}\""));
                        }
                    }
                    tag.push_str("></td>");
                    structure_tokens.push(tag);
                    cell_order.push((entry_idx, entry.clone()));
                }
                c += entry.col_span.max(1);
            } else {
                c += 1;
            }
        }
        structure_tokens.push("</tr>".to_string());
    }

    structure_tokens.push("</tbody>".to_string());
    structure_tokens.push("</table>".to_string());

    if cell_order.is_empty() {
        None
    } else {
        Some((structure_tokens, cell_order))
    }
}

fn crop_origin(table: &BoundingBox) -> (f32, f32) {
    (table.x_min().max(0.0), table.y_min().max(0.0))
}

fn cell_on_page(
    mut bbox: BoundingBox,
    rotation: Option<super::preprocess::OrientationCorrection>,
    dx: f32,
    dy: f32,
) -> BoundingBox {
    if let Some(rot) = rotation
        && rot.angle.abs() > 1.0
    {
        bbox = bbox.rotate_back_to_original(rot.angle, rot.rotated_width, rot.rotated_height);
    }
    bbox.translate(dx, dy)
}

type StructurePayload = ((Vec<String>, Vec<Vec<f32>>), f32);

struct TableWork<'a> {
    idx: usize,
    bbox: &'a BoundingBox,
    image: Arc<RgbImage>,
    rotation: Option<super::preprocess::OrientationCorrection>,
    kind: TableType,
    confidence: Option<f32>,
    structure: Option<Result<Option<StructurePayload>, OCRError>>,
    detected: Option<Vec<TableCellDetection>>,
}

impl<'a> TableWork<'a> {
    fn crop(idx: usize, element: &'a LayoutElement, page: &RgbImage) -> Result<Self, OCRError> {
        let bbox = &element.bbox;
        let image = BBoxCrop::crop_bounding_box(page, bbox).map_err(|e| {
            tracing::warn!(target: "structure", table_index = idx, error = %e, "Failed to crop table region");
            OCRError::adapter_execution_error("table_analyzer", format!("table {idx}: failed to crop table region"), e)
        })?;
        tracing::debug!(target: "structure", table_index = idx, bbox = ?bbox.aabb(),
            crop_size = ?image.dimensions(), "Cropped table region");
        Ok(Self {
            idx,
            bbox,
            image: Arc::new(image),
            rotation: None,
            kind: TableType::Unknown,
            confidence: None,
            structure: None,
            detected: None,
        })
    }
}

// Group by actual adapter identity: different table types can share the same
// fallback. Always scatter back to the original slots, including on failure.
fn run_stage<'a, A: 'a, I: ExactSizeIterator>(
    tables: &mut [TableWork<'_>],
    select: impl Fn(&TableWork<'_>) -> Option<&'a A>,
    limit: impl Fn(&A) -> usize,
    predict: impl Fn(&A, &[&RgbImage]) -> Result<I, OCRError>,
    apply: impl Fn(&mut TableWork<'_>, Result<Option<I::Item>, OCRError>),
) {
    let single = |adapter: &A, table: &mut TableWork<'_>| {
        let result = predict(adapter, &[&table.image]).map(|mut items| items.next());
        apply(table, result);
    };
    if let [table] = tables {
        if let Some(adapter) = select(table) {
            single(adapter, table);
        }
        return;
    }
    let mut groups: Vec<(&A, Vec<usize>)> = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        if let Some(adapter) = select(table) {
            if let Some((_, indices)) = groups.iter_mut().find(|(a, _)| std::ptr::eq(*a, adapter)) {
                indices.push(i);
            } else {
                groups.push((adapter, vec![i]));
            }
        }
    }
    for (adapter, indices) in groups {
        for batch in indices.chunks(limit(adapter).max(1)) {
            if batch.len() > 1 {
                let images: Vec<_> = batch.iter().map(|&i| tables[i].image.as_ref()).collect();
                match predict(adapter, &images) {
                    Ok(items) if items.len() == batch.len() => {
                        for (&i, item) in batch.iter().zip(items) {
                            apply(&mut tables[i], Ok(Some(item)));
                        }
                        continue;
                    }
                    Ok(items) => {
                        tracing::warn!(target: "structure", adapter = std::any::type_name::<A>(),
                            expected = batch.len(), got = items.len(),
                            "Unexpected table batch length, retrying individually")
                    }
                    Err(e) => {
                        tracing::warn!(target: "structure", adapter = std::any::type_name::<A>(), error = %e,
                        "Table batch failed, retrying individually")
                    }
                }
            }
            // Fixed-batch exports and malformed batches retain per-table diagnostics.
            for &i in batch {
                single(adapter, &mut tables[i]);
            }
        }
    }
}

impl TableAnalyzer {
    /// Returns true if at least one table structure model or cells-to-HTML
    /// cell detector is configured.
    pub(crate) fn is_configured(&self) -> bool {
        let has_structure = self.table_structure_recognition_adapter.is_some()
            || self.wired_table_structure_adapter.is_some()
            || self.wireless_table_structure_adapter.is_some();
        let has_cells_to_html = (self.use_wired_table_cells_trans_to_html
            && (self.wired_table_cell_adapter.is_some()
                || self.table_cell_detection_adapter.is_some()))
            || (self.use_wireless_table_cells_trans_to_html
                && (self.wireless_table_cell_adapter.is_some()
                    || self.table_cell_detection_adapter.is_some()));
        has_structure || has_cells_to_html
    }

    fn use_e2e(&self, kind: TableType) -> bool {
        if kind == TableType::Wired {
            self.use_e2e_wired_table_rec
        } else {
            self.use_e2e_wireless_table_rec
        }
    }

    pub(crate) fn analyze_tables(
        &self,
        page_image: &image::RgbImage,
        layout_elements: &[LayoutElement],
    ) -> Result<Vec<TableResult>, OCRError> {
        let mut elements = layout_elements
            .iter()
            .filter(|e| e.element_type == LayoutElementType::Table)
            .enumerate()
            .peekable();
        let mut output = Vec::new();
        // Bound live crops to one classifier batch even on table-heavy pages.
        const WINDOW: usize = 32;
        while let Some((idx, element)) = elements.next() {
            let mut first = TableWork::crop(idx, element, page_image)?;
            if elements.peek().is_none() {
                self.predict_tables(std::slice::from_mut(&mut first));
                output.push(self.finish_table(first)?);
                break;
            }
            let mut tables = vec![first];
            let mut crop_error = None;
            for (idx, element) in elements.by_ref().take(WINDOW - 1) {
                match TableWork::crop(idx, element, page_image) {
                    Ok(table) => tables.push(table),
                    Err(err) => {
                        crop_error = Some(err);
                        break;
                    }
                }
            }
            self.predict_tables(&mut tables);
            for table in tables {
                output.push(self.finish_table(table)?);
            }
            // An earlier recognition error takes precedence over a later crop error.
            if let Some(err) = crop_error {
                return Err(err);
            }
        }
        Ok(output)
    }

    fn cells_to_html(&self, table_type: TableType) -> bool {
        match table_type {
            TableType::Wired => self.use_wired_table_cells_trans_to_html,
            TableType::Wireless => self.use_wireless_table_cells_trans_to_html,
            TableType::Unknown => false,
        }
    }

    fn structure_adapter(
        &self,
        table_type: TableType,
    ) -> Option<&TableStructureRecognitionPredictor> {
        let wired = self.wired_table_structure_adapter.as_ref();
        let wireless = self.wireless_table_structure_adapter.as_ref();
        let generic = self.table_structure_recognition_adapter.as_ref();
        match table_type {
            TableType::Wired => wired.or(generic),
            TableType::Wireless => wireless.or(generic),
            TableType::Unknown => generic.or(wireless).or(wired),
        }
    }

    fn cell_adapter(&self, table: &TableWork<'_>) -> Option<&TableCellDetectionPredictor> {
        let table_type = table.kind;
        let use_cells_trans_to_html = self.cells_to_html(table_type);
        if !use_cells_trans_to_html {
            if !matches!(table.structure, Some(Ok(_))) {
                return None;
            }
            if self.use_e2e(table_type) {
                tracing::info!(target: "structure", table_index = table.idx, ?table_type, "Using E2E mode: skipping cell detection");
                return None;
            }
        }
        tracing::info!(target: "structure", table_index = table.idx, ?table_type, use_cells_trans_to_html, "Using cell detection");
        let wired = self.wired_table_cell_adapter.as_ref();
        let wireless = self.wireless_table_cell_adapter.as_ref();
        let generic = self.table_cell_detection_adapter.as_ref();
        match table_type {
            TableType::Wired => wired.or(generic),
            TableType::Wireless => wireless.or(generic),
            TableType::Unknown => generic.or(wired).or(wireless),
        }
    }

    fn predict_tables(&self, tables: &mut [TableWork<'_>]) {
        if let Some(adapter) = self.table_orientation_adapter.as_ref() {
            run_stage(
                tables,
                |_| Some(adapter),
                DocumentOrientationPredictor::recommended_batch_size,
                |a, imgs| Ok(a.predict_refs(imgs)?.orientations.into_iter()),
                |table, result| match result {
                    Ok(classes) => {
                        let id = classes.and_then(|v| v.first().map(|c| c.class_id));
                        (table.image, table.rotation) =
                            super::preprocess::apply_orientation_from_class_id(
                                Arc::clone(&table.image),
                                id,
                            );
                        if let Some(c) = table.rotation
                            && c.angle.abs() > 1.0
                        {
                            tracing::debug!(target: "structure", table_index=table.idx, rotation_angle=c.angle,
                                "Rotating table to correct orientation");
                        }
                    }
                    Err(e) => tracing::warn!(target: "structure", table_index=table.idx, error=%e,
                        "Table orientation detection failed; proceeding without rotation"),
                },
            );
        }
        if let Some(adapter) = self.table_classification_adapter.as_ref() {
            run_stage(
                tables,
                |_| Some(adapter),
                TableClassificationPredictor::recommended_batch_size,
                |a, imgs| Ok(a.predict_refs(imgs)?.classifications.into_iter()),
                |table, result| match result {
                    Ok(classes) => {
                        if let Some(top) = classes.and_then(|v| v.into_iter().next()) {
                            table.kind = match top.label.to_lowercase().as_str() {
                                "wired" | "wired_table" => TableType::Wired,
                                "wireless" | "wireless_table" => TableType::Wireless,
                                _ => TableType::Unknown,
                            };
                            table.confidence = Some(top.score);
                        }
                    }
                    Err(e) => tracing::warn!(target: "structure", table_index=table.idx, error=%e,
                        "Table classification failed, using unknown table type"),
                },
            );
        }
        run_stage(
            tables,
            |table| self.structure_adapter(table.kind),
            TableStructureRecognitionPredictor::recommended_batch_size,
            |a, imgs| {
                let output = a.predict_refs(imgs)?;
                Ok(output
                    .structures
                    .into_iter()
                    .zip(output.bboxes)
                    .zip(output.structure_scores))
            },
            |table, result| table.structure = Some(result),
        );
        run_stage(
            tables,
            |table| self.cell_adapter(table),
            TableCellDetectionPredictor::recommended_batch_size,
            |a, imgs| Ok(a.predict_refs(imgs)?.cells.into_iter()),
            |table, result| match result {
                Ok(cells) => table.detected = cells.filter(|cells| !cells.is_empty()),
                Err(e) => {
                    tracing::warn!(target: "structure", table_index=table.idx, table_type=?table.kind, error=%e,
                    "Cell detection failed, continuing without detected cells")
                }
            },
        );
    }

    fn finish_table(&self, table: TableWork<'_>) -> Result<TableResult, OCRError> {
        let TableWork {
            idx,
            bbox: table_bbox,
            rotation: table_rotation,
            kind: table_type,
            confidence: classification_confidence,
            structure,
            detected,
            ..
        } = table;
        // PaddleX maps cells back using the float crop origin, not truncated pixels.
        let (table_x_offset, table_y_offset) = crop_origin(table_bbox);
        let use_e2e_mode = self.use_e2e(table_type);
        let use_cells_trans_to_html = self.cells_to_html(table_type);
        let payload = match structure {
            Some(Ok(data)) => {
                if data.is_none() {
                    tracing::warn!(target: "structure", table_index = idx, ?table_type,
                        "Structure recognition returned no usable structure payload");
                }
                data
            }
            Some(Err(e)) if use_cells_trans_to_html => {
                tracing::warn!(target: "structure", table_index = idx, ?table_type, error = %e,
                    "Structure adapter failed; falling back to cells->html mode");
                None
            }
            Some(Err(e)) => {
                return Err(OCRError::adapter_execution_error(
                    "table_structure_recognition",
                    format!("table {idx} ({table_type:?}): structure recognition failed"),
                    e,
                ));
            }
            None if use_cells_trans_to_html => {
                tracing::info!(target: "structure", table_index = idx, ?table_type,
                    "No structure adapter available; using cells->html mode");
                None
            }
            None => {
                return Err(OCRError::config_error_detailed(
                    "table_structure_recognition",
                    format!(
                        "table {idx} ({table_type:?}): no structure adapter available and cells->html conversion is disabled"
                    ),
                ));
            }
        };
        let (mut structure_tokens_opt, structure_bboxes, mut structure_score_opt) = payload
            .map(|((tokens, boxes), score)| (Some(tokens), boxes, Some(score)))
            .unwrap_or_default();

        let to_page = |bbox| cell_on_page(bbox, table_rotation, table_x_offset, table_y_offset);
        let mut cells: Vec<TableCell> =
            if let Some(structure_tokens) = structure_tokens_opt.as_ref() {
                let grid_info = crate::processors::parse_cell_grid_info(structure_tokens);
                structure_bboxes
                    .iter()
                    .enumerate()
                    .map(|(cell_idx, bbox_coords)| {
                        let bbox = to_page(cell_bbox_from_coords(bbox_coords));
                        let mut cell = TableCell::new(bbox, 1.0);
                        if let Some(info) = grid_info.get(cell_idx) {
                            cell = cell
                                .with_position(info.row, info.col)
                                .with_span(info.row_span, info.col_span);
                        }
                        cell
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let mut detected_page_bboxes = None;
        if let Some(detected) = detected {
            if use_cells_trans_to_html {
                cells = detected
                    .into_iter()
                    .map(|cell| TableCell::new(to_page(cell.bbox), cell.score))
                    .collect();
                structure_tokens_opt = None;
            } else if !use_e2e_mode {
                // Keep structure cell grid metadata and detected geometry separately for row matching.
                detected_page_bboxes = Some(
                    detected
                        .into_iter()
                        .map(|cell| to_page(cell.bbox))
                        .collect(),
                );
            }
        }

        if cells.is_empty() {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "table {idx} ({table_type:?}): structure recognition produced no cells"
                ),
            });
        }

        // Generate structure tokens from detected/inferred cell boxes once when
        // no structure sequence exists or when cells-to-HTML mode is active.
        if structure_tokens_opt.is_none() || use_cells_trans_to_html {
            let crop_boxes: Vec<_> = cells
                .iter()
                .map(|c| c.bbox.translate(-table_x_offset, -table_y_offset))
                .collect();
            if let Some((tokens, order)) = table_cells_to_html_structure(&crop_boxes, 5.0)
                && !order.is_empty()
            {
                cells = order
                    .into_iter()
                    .map(|(i, grid)| {
                        cells[i]
                            .clone()
                            .with_position(grid.row, grid.col)
                            .with_span(grid.row_span, grid.col_span)
                    })
                    .collect();
                structure_tokens_opt = Some(tokens);
                if use_cells_trans_to_html {
                    structure_score_opt.get_or_insert(1.0);
                }
            }
        }

        let Some(structure_tokens) = structure_tokens_opt else {
            return Err(OCRError::InvalidInput {
                message: format!(
                    "table {idx} ({table_type:?}): structure recognition produced no structure tokens"
                ),
            });
        };

        let html_structure = crate::processors::wrap_table_html(&structure_tokens);
        let mut final_result = TableResult::new(table_bbox.clone(), table_type)
            .with_cells(cells)
            .with_html_structure(html_structure)
            .with_structure_tokens(structure_tokens)
            .with_e2e(use_e2e_mode);

        final_result.structure_confidence = structure_score_opt;
        final_result.classification_confidence = classification_confidence;
        final_result.detected_cell_bboxes = detected_page_bboxes;
        Ok(final_result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Creates a minimal TableAnalyzer with no adapters.
    fn create_stub_analyzer() -> TableAnalyzer {
        TableAnalyzer {
            use_e2e_wired_table_rec: true,
            use_e2e_wireless_table_rec: true,
            ..Default::default()
        }
    }

    /// Creates a test image with specified dimensions.
    fn create_test_image(width: u32, height: u32) -> image::RgbImage {
        image::RgbImage::new(width, height)
    }

    #[test]
    fn test_table_cells_to_html_structure_row_major_order() {
        let boxes = vec![
            BoundingBox::from_coords(0.0, 0.0, 50.0, 20.0),
            BoundingBox::from_coords(50.0, 0.0, 100.0, 20.0),
            BoundingBox::from_coords(0.0, 20.0, 50.0, 40.0),
            BoundingBox::from_coords(50.0, 20.0, 100.0, 40.0),
        ];

        let (tokens, order) =
            table_cells_to_html_structure(&boxes, 5.0).expect("expected html conversion");

        assert_eq!(order.len(), 4);
        assert_eq!(tokens.first().map(String::as_str), Some("<table>"));
        assert_eq!(tokens.last().map(String::as_str), Some("</table>"));
        assert_eq!(
            tokens.iter().filter(|t| t.as_str() == "<td></td>").count(),
            4
        );

        let grid_positions: Vec<(usize, usize)> =
            order.iter().map(|(_, g)| (g.row, g.col)).collect();
        assert_eq!(grid_positions, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    }

    #[test]
    fn test_table_cells_to_html_structure_with_rowspan() {
        let boxes = vec![
            BoundingBox::from_coords(0.0, 0.0, 50.0, 40.0), // rowspan=2
            BoundingBox::from_coords(50.0, 0.0, 100.0, 20.0), // row 0 col 1
            BoundingBox::from_coords(50.0, 20.0, 100.0, 40.0), // row 1 col 1
        ];

        let (tokens, order) =
            table_cells_to_html_structure(&boxes, 5.0).expect("expected html conversion");

        assert_eq!(order.len(), 3);
        assert!(tokens.iter().any(|t| t.contains("rowspan=\"2\"")));
    }

    #[test]
    fn cell_coordinates_preserve_rotation_and_fractional_offsets() {
        use super::super::preprocess::OrientationCorrection;
        let bbox = BoundingBox::from_coords(10.0, 20.0, 30.0, 40.0);
        let table = BoundingBox::from_coords(-0.25, 123.4567, 100., 200.);
        assert_eq!(crop_origin(&table), (0., 123.4567));
        for (angle, expected) in [
            (0.0, (10., 20., 30., 40.)),
            (0.5, (10., 20., 30., 40.)),
            (90., (160., 10., 180., 30.)),
            (180., (70., 160., 90., 180.)),
            (270., (20., 70., 40., 90.)),
        ] {
            let rot = OrientationCorrection {
                angle,
                rotated_width: 100,
                rotated_height: 200,
            };
            let (x1, y1, x2, y2) = expected;
            assert_eq!(
                cell_on_page(bbox.clone(), Some(rot), 10.75, 20.25).aabb(),
                (x1 + 10.75, y1 + 20.25, x2 + 10.75, y2 + 20.25)
            );
        }
    }

    #[test]
    fn mixed_batches_scatter_in_page_order_and_retry_only_failed_groups() {
        let page = RgbImage::from_fn(80, 10, |x, _| image::Rgb([(x / 10) as u8; 3]));
        let elements: Vec<_> = (0..8)
            .map(|i| {
                let x = (10 * i) as f32;
                LayoutElement::new(
                    BoundingBox::from_coords(x, 0., x + 10., 10.),
                    LayoutElementType::Table,
                    1.,
                )
            })
            .collect();
        let mut tables: Vec<_> = elements
            .iter()
            .enumerate()
            .map(|(i, e)| TableWork::crop(i, e, &page).unwrap())
            .collect();
        // Equal values, distinct adapter instances. Table 7 skips this stage.
        let adapters = [1u8, 1u8];
        let calls = std::cell::RefCell::new(Vec::new());
        run_stage(
            &mut tables,
            |t| (t.idx != 7).then_some(&adapters[t.idx % 2]),
            |_| 2,
            |_, imgs| {
                let ids: Vec<_> = imgs.iter().map(|img| img[(0, 0)][0]).collect();
                calls.borrow_mut().push(ids.clone());
                match ids.as_slice() {
                    [1, 3] | [3] => Err(OCRError::InvalidInput {
                        message: "failed".into(),
                    }),
                    [4, 6] => Ok(vec![99].into_iter()), // partial output must be discarded
                    _ => Ok(ids.into_iter()),
                }
            },
            |t, result| t.confidence = result.ok().flatten().map(f32::from),
        );
        assert_eq!(
            calls.into_inner(),
            [
                vec![0, 2],
                vec![4, 6],
                vec![4],
                vec![6],
                vec![1, 3],
                vec![1],
                vec![3],
                vec![5]
            ]
        );
        assert_eq!(
            tables.iter().map(|t| t.confidence).collect::<Vec<_>>(),
            [
                Some(0.),
                Some(1.),
                Some(2.),
                None,
                Some(4.),
                Some(5.),
                Some(6.),
                None
            ]
        );
    }

    #[test]
    fn structure_failure_uses_only_the_affected_tables_fallback_policy() {
        let page = create_test_image(80, 60);
        let element = LayoutElement::new(
            BoundingBox::from_coords(10., 20., 60., 55.),
            LayoutElementType::Table,
            1.,
        );
        let analyzer = TableAnalyzer {
            use_wired_table_cells_trans_to_html: true,
            ..Default::default()
        };
        let failed = |kind| {
            let mut table = TableWork::crop(3, &element, &page).unwrap();
            table.kind = kind;
            table.structure = Some(Err(OCRError::InvalidInput {
                message: "failed".into(),
            }));
            table.detected = Some(vec![TableCellDetection {
                bbox: BoundingBox::from_coords(1., 2., 45., 30.),
                score: 0.9,
                label: "cell".into(),
            }]);
            table
        };
        let wired = analyzer.finish_table(failed(TableType::Wired)).unwrap();
        assert_eq!(wired.cells[0].bbox.aabb(), (11., 22., 55., 50.));
        let err = analyzer
            .finish_table(failed(TableType::Wireless))
            .unwrap_err();
        assert!(err.to_string().contains("table 3 (Wireless)"));
    }

    #[test]
    fn test_stub_analyzer_returns_none_when_no_tables() -> Result<(), OCRError> {
        let analyzer = create_stub_analyzer();
        assert!(!analyzer.is_configured());
        let page_image = create_test_image(800, 600);

        // No table elements in layout
        let layout_elements: Vec<LayoutElement> = vec![];

        let result = analyzer.analyze_tables(&page_image, &layout_elements)?;

        assert!(result.is_empty());
        Ok(())
    }

    #[test]
    fn ocr_crop_coordinates_and_table_containment() {
        let table = BoundingBox::from_coords(100., 100., 500., 400.);
        let inside = BoundingBox::from_coords(150., 150., 200., 180.);
        assert!(inside.is_fully_inside(&table, 0.));
        assert_eq!(inside.translate(-100., -100.).aabb(), (50., 50., 100., 80.));
        assert!(!BoundingBox::from_coords(450., 350., 550., 420.).is_fully_inside(&table, 0.));
    }

    #[test]
    fn test_cell_bbox_from_8_point_polygon() {
        // Table structure recognition can return 8-point polygons
        let bbox_coords: Vec<f32> = vec![
            10.0, 20.0, // top-left
            90.0, 20.0, // top-right
            90.0, 80.0, // bottom-right
            10.0, 80.0, // bottom-left
        ];

        let bbox = cell_bbox_from_coords(&bbox_coords);

        assert_eq!(bbox.x_min(), 10.0);
        assert_eq!(bbox.y_min(), 20.0);
        assert_eq!(bbox.x_max(), 90.0);
        assert_eq!(bbox.y_max(), 80.0);
    }

    #[test]
    fn test_cell_bbox_from_4_point_rect() {
        // 4-value format: [x_min, y_min, x_max, y_max]
        let bbox_coords: Vec<f32> = vec![10.0, 20.0, 90.0, 80.0];

        let bbox = cell_bbox_from_coords(&bbox_coords);

        assert_eq!(bbox.x_min(), 10.0);
        assert_eq!(bbox.y_min(), 20.0);
        assert_eq!(bbox.x_max(), 90.0);
        assert_eq!(bbox.y_max(), 80.0);
    }

    #[test]
    fn test_cell_bbox_fallback_for_empty_coords() {
        let bbox_coords: Vec<f32> = vec![];

        let bbox = cell_bbox_from_coords(&bbox_coords);

        // Fallback to zero-sized bbox
        assert_eq!(bbox.x_min(), 0.0);
        assert_eq!(bbox.y_min(), 0.0);
        assert_eq!(bbox.x_max(), 0.0);
        assert_eq!(bbox.y_max(), 0.0);
    }

    #[test]
    fn unknown_table_uses_wireless_e2e_setting() {
        let analyzer = TableAnalyzer {
            use_e2e_wired_table_rec: true,
            ..Default::default()
        };
        assert!(analyzer.use_e2e(TableType::Wired));
        assert!(!analyzer.use_e2e(TableType::Wireless));
        assert!(!analyzer.use_e2e(TableType::Unknown));
    }

    #[test]
    fn test_analyze_tables_with_table_element_no_adapters() {
        // When a table element exists but no structure adapter is available,
        // the analyzer surfaces an error rather than emitting a stub table.
        let analyzer = create_stub_analyzer();
        let page_image = create_test_image(800, 600);

        // Create a table layout element
        let table_element = LayoutElement::new(
            BoundingBox::from_coords(100.0, 100.0, 400.0, 300.0),
            LayoutElementType::Table,
            0.9,
        );
        let layout_elements = vec![table_element];

        let result = analyzer.analyze_tables(&page_image, &layout_elements);
        assert!(
            result.is_err(),
            "expected an error when no structure adapter is available, got {result:?}"
        );
    }

    #[test]
    fn test_analyze_tables_skips_non_table_elements() -> Result<(), OCRError> {
        let analyzer = create_stub_analyzer();
        let page_image = create_test_image(800, 600);

        // Create non-table layout elements
        let text_element = LayoutElement::new(
            BoundingBox::from_coords(50.0, 50.0, 200.0, 100.0),
            LayoutElementType::Text,
            0.95,
        );
        let image_element = LayoutElement::new(
            BoundingBox::from_coords(300.0, 300.0, 500.0, 500.0),
            LayoutElementType::Image,
            0.85,
        );
        let layout_elements = vec![text_element, image_element];

        let result = analyzer.analyze_tables(&page_image, &layout_elements)?;

        // No tables should be returned since there are no Table elements
        assert!(result.is_empty());
        Ok(())
    }

    #[test]
    fn test_analyze_tables_multiple_tables_no_adapter_errors() {
        // With table elements but no structure adapter, the first table that
        // cannot be recognized aborts the whole call with an error (no stubs).
        let analyzer = create_stub_analyzer();
        let page_image = create_test_image(1000, 800);

        let table1 = LayoutElement::new(
            BoundingBox::from_coords(50.0, 50.0, 300.0, 200.0),
            LayoutElementType::Table,
            0.9,
        );
        let table2 = LayoutElement::new(
            BoundingBox::from_coords(50.0, 250.0, 300.0, 400.0),
            LayoutElementType::Table,
            0.85,
        );
        let layout_elements = vec![table1, table2];

        let result = analyzer.analyze_tables(&page_image, &layout_elements);
        assert!(
            result.is_err(),
            "expected an error when no structure adapter is available, got {result:?}"
        );
    }

    #[test]
    fn test_analyze_tables_handles_edge_crop_region() {
        let analyzer = create_stub_analyzer();
        // Small image where table bbox extends beyond bounds
        let page_image = create_test_image(100, 100);

        // Table element with bbox starting outside image bounds.
        // BBoxCrop clamps coordinates and still produces a valid crop region, so
        // the table reaches structure recognition — which, with no adapter,
        // surfaces an error rather than a stub.
        let table_element = LayoutElement::new(
            BoundingBox::from_coords(200.0, 200.0, 500.0, 400.0),
            LayoutElementType::Table,
            0.9,
        );
        let layout_elements = vec![table_element];

        let result = analyzer.analyze_tables(&page_image, &layout_elements);
        assert!(
            result.is_err(),
            "expected an error when no structure adapter is available, got {result:?}"
        );
    }
}
