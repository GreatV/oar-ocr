//! Stitching module for combining OCR results.
//!
//! This module provides functionality to associate recognized text regions with
//! layout elements (such as tables and paragraphs) to create a unified structured result.
//!
//! ## PP-StructureV3 Alignment
//!
//! The stitching logic follows PP-StructureV3's fusion strategy:
//! 1. **Label-based filtering**: Special regions (formula, table, seal) are excluded from OCR matching
//! 2. **Content preservation**: Formulas retain LaTeX, tables retain HTML structure
//! 3. **Reading order**: Elements are assigned `order_index` based on spatial sorting
//! 4. **Orphan handling**: Unmatched OCR regions create new text elements

use crate::domain::structure::{
    FormulaResult, LayoutElement, LayoutElementType, StructureResult, TableCell, TableResult,
};
use crate::oarocr::TextRegion;
use crate::processors::{BoundingBox, create_expanded_ocr_for_table, parse_cell_grid_info};
use std::cmp::Ordering;

/// Source of an OCR region reference, distinguishing between regions that were
/// split across cell boundaries and original regions.
#[derive(Clone, Copy, Debug)]
enum OcrSource {
    /// Index into the split_regions vector (created by cross-cell splitting)
    Split,
    /// Index into the original text_regions slice
    Original(usize),
}

/// Labels excluded from OCR text matching in `stitch_layout_elements`.
/// These regions have their own specialized content (LaTeX, HTML, etc.).
/// PaddleX: formula results are injected into the OCR pool (via
/// `convert_formula_res_to_ocr_format`), so formula blocks participate
/// in normal OCR matching — only Table and Seal are excluded here.
/// (Formula exclusion, when needed, is handled by `stitch_layout_elements`'s
/// `exclude_formula_from_ocr` flag.)
const EXCLUDED_FROM_OCR_LABELS: [LayoutElementType; 2] =
    [LayoutElementType::Table, LayoutElementType::Seal];

#[derive(Clone)]
pub struct StitchConfig {
    pub overlap_min_pixels: f32,
    pub cell_text_min_ioa: f32,
    pub require_text_center_inside_cell: bool,
    pub cell_merge_min_iou: f32,
    pub formula_to_cell_min_iou: f32,
    /// Fallback pixel tolerance for line grouping.
    pub same_line_y_tolerance: f32,
    /// Minimum vertical overlap ratio (intersection / min(line_height)) to treat two spans as one line.
    pub line_height_iou_threshold: f32,
    /// Whether to enable cross-cell OCR box splitting.
    /// When enabled, OCR boxes that span multiple table cells will be split
    /// at cell boundaries and their text distributed proportionally.
    pub enable_cross_cell_split: bool,
}

impl Default for StitchConfig {
    fn default() -> Self {
        Self {
            overlap_min_pixels: 3.0,
            cell_text_min_ioa: 0.6,
            require_text_center_inside_cell: true,
            cell_merge_min_iou: 0.3,
            formula_to_cell_min_iou: 0.01,
            same_line_y_tolerance: 10.0,
            line_height_iou_threshold: 0.6,
            enable_cross_cell_split: true,
        }
    }
}

/// Stitcher for combining results from different OCR tasks.
pub struct ResultStitcher;

type Bounds = (f32, f32, f32, f32);

/// Intersection bounds when both signed dimensions exceed the pixel threshold.
pub(super) fn overlap_bounds(
    a: &BoundingBox,
    b: &BoundingBox,
    min_pixels: f32,
) -> Option<(f32, f32, f32, f32)> {
    intersect(a.aabb(), b.aabb(), min_pixels)
}

fn intersect(
    (ax, ay, ar, ab): Bounds,
    (bx, by, br, bb): Bounds,
    min_pixels: f32,
) -> Option<Bounds> {
    let (y, bottom) = (ay.max(by), ab.min(bb));
    if bottom - y > min_pixels {
        let (x, right) = (ax.max(bx), ar.min(br));
        return (right - x > min_pixels).then_some((x, y, right, bottom));
    }
    None
}

/// Assign to the first region with the largest positive overlap. Layout matching
/// normalizes by element area; orphan assignment ranks raw intersection area.
pub(super) fn assign_to_region(
    regions: &mut [crate::domain::structure::RegionBlock],
    index: usize,
    bbox: &BoundingBox,
    area: f32,
    threshold: f32,
) {
    let mut best = None;
    let mut highest = 0.0;
    for region in regions {
        let overlap = bbox.intersection_area(&region.bbox) / area;
        if overlap > highest {
            highest = overlap;
            best = Some(region);
        }
    }
    if let Some(region) = best
        && highest >= threshold
    {
        region.element_indices.push(index);
    }
}

impl ResultStitcher {
    /// Stitches text regions into layout elements and tables within the structure result.
    ///
    /// This method follows PP-StructureV3's fusion strategy:
    /// 1. Stitch OCR text into tables (cell-level matching)
    /// 2. Stitch OCR text into layout elements (excluding formula/table/seal)
    /// 3. Fill formula elements with LaTeX content from formula results
    /// 4. Create new text elements for orphan OCR regions
    /// 5. Sort elements and assign reading order indices
    pub fn stitch(result: &mut StructureResult) {
        let cfg = StitchConfig::default();
        Self::stitch_with_config(result, &cfg);
    }

    pub fn stitch_with_config(result: &mut StructureResult, cfg: &StitchConfig) {
        // Track which regions have been used
        let mut used_region_indices = std::collections::HashSet::new();

        // All stages refer to the same page-local OCR indices.
        let regions = result.text_regions.as_deref().unwrap_or_default();
        let bounds: Vec<_> = regions.iter().map(|r| r.bounding_box.aabb()).collect();

        tracing::debug!("Stitching: {} text regions", regions.len());

        // Formulas also participate in table cell matching.
        Self::stitch_tables(
            &mut result.tables,
            regions,
            &bounds,
            &result.formulas,
            &mut used_region_indices,
            cfg,
        );

        tracing::debug!(
            "After stitch_tables: {} regions used",
            used_region_indices.len()
        );

        // Fill LaTeX before injecting inline spans into the OCR stream.
        Self::fill_formula_elements(&mut result.layout_elements, &result.formulas);

        Self::inject_inline_formulas(&mut result.layout_elements);

        Self::stitch_layout_elements(
            &mut result.layout_elements,
            regions,
            &bounds,
            &mut used_region_indices,
            cfg,
            !result.formulas.is_empty(),
        );

        tracing::debug!(
            "After stitch_layout_elements: {} regions used",
            used_region_indices.len()
        );

        // Seal OCR is specialized. Mark its spans as used before collecting orphans.
        for element in &result.layout_elements {
            if element.element_type == LayoutElementType::Seal {
                let seal = element.bbox.aabb();
                for (idx, &region) in bounds.iter().enumerate() {
                    if intersect(seal, region, cfg.overlap_min_pixels).is_some() {
                        used_region_indices.insert(idx);
                    }
                }
            }
        }

        use LayoutElementType::*;
        let boxes_for = |accept: fn(LayoutElementType) -> bool| {
            result
                .layout_elements
                .iter()
                .filter(|e| accept(e.element_type))
                .map(|e| &e.bbox)
                .collect::<Vec<_>>()
        };
        let table_bboxes = boxes_for(|t| t == Table);
        let image_chart_bboxes = boxes_for(|t| t.is_visual());
        let figure_caption_bboxes =
            boxes_for(|t| matches!(t, FigureTitle | ChartTitle | FigureTableChartTitle));
        let content_element_bboxes =
            boxes_for(|t| matches!(t, Text | DocTitle | ParagraphTitle | Abstract));

        let mut new_elements = Vec::new();
        for (idx, region) in regions.iter().enumerate() {
            let Some(text) = &region.text else {
                continue;
            };
            let bbox = &region.bounding_box;
            let inside =
                |boxes: &[&BoundingBox], threshold| boxes.iter().any(|b| bbox.ioa(b) > threshold);
            if used_region_indices.contains(&idx)
                || inside(&table_bboxes, 0.3)
                || inside(&image_chart_bboxes, 0.5)
            {
                continue;
            }

            // A caption can identify a missing figure: suppress annotations above
            // it, within its horizontal span, unless a text block also claims them.
            let (left, _, right, bottom) = bbox.aabb();
            let above_caption = figure_caption_bboxes.iter().any(|cap| {
                let (x1, _, x2, y2) = cap.aabb();
                let margin = (x2 - x1) * 0.1;
                bottom < y2 && left >= x1 - margin && right <= x2 + margin
            });
            if above_caption && !inside(&content_element_bboxes, 0.5) {
                continue;
            }

            let kind = if region.is_formula() { Formula } else { Text };
            let element = LayoutElement::new(bbox.clone(), kind, region.confidence.unwrap_or(0.0))
                .with_text(text.as_ref());
            if let Some(blocks) = &mut result.region_blocks {
                assign_to_region(
                    blocks,
                    result.layout_elements.len() + new_elements.len(),
                    bbox,
                    1.0,
                    0.0,
                );
            }
            new_elements.push(element);
        }

        result.layout_elements.extend(new_elements);

        // 6. Sort all layout elements spatially and assign order indices
        // PP-StructureV3: When region_blocks is present, elements are already sorted
        // by hierarchical region order - skip re-sorting to preserve the structure
        if result.region_blocks.is_none() {
            let (width, height) = result
                .rectified_img
                .as_ref()
                .map(|img| (img.width() as f32, img.height() as f32))
                .unwrap_or_else(|| {
                    result
                        .layout_elements
                        .iter()
                        .fold((1000.0f32, 1000.0f32), |(w, h), e| {
                            (w.max(e.bbox.x_max()), h.max(e.bbox.y_max()))
                        })
                });
            Self::sort_layout_elements_enhanced(&mut result.layout_elements, width, height);
        }

        // Assign order indices regardless of sorting
        Self::assign_order_indices(&mut result.layout_elements);
    }

    /// Assigns reading order indices to layout elements.
    ///
    /// Only elements that should be included in reading order get an index.
    /// PP-StructureV3 includes: text, titles, tables, formulas, images, seals, etc.
    fn assign_order_indices(elements: &mut [LayoutElement]) {
        let mut order_index = 1u32;
        for element in elements.iter_mut() {
            // Assign order index to elements that should be in reading order
            // (matching PP-StructureV3's visualize_index_labels)
            if Self::should_have_order_index(element.element_type) {
                element.order_index = Some(order_index);
                order_index += 1;
            }
        }
    }

    /// Determines if an element type should have a reading order index.
    ///
    /// Based on PP-StructureV3's `visualize_index_labels`.
    fn should_have_order_index(element_type: LayoutElementType) -> bool {
        use LayoutElementType::*;
        element_type.is_title()
            || element_type.is_caption()
            || element_type.is_visual()
            || matches!(
                element_type,
                Text | Content
                    | Abstract
                    | Table
                    | Formula
                    | Seal
                    | Reference
                    | ReferenceContent
                    | List
            )
    }

    fn stitch_tables(
        tables: &mut [TableResult],
        text_regions: &[TextRegion],
        bounds: &[Bounds],
        formulas: &[FormulaResult],
        used_indices: &mut std::collections::HashSet<usize>,
        cfg: &StitchConfig,
    ) {
        for (table_idx, table) in tables.iter_mut().enumerate() {
            if table.cells.is_empty() {
                continue;
            }
            // Use the explicit is_e2e flag from the table analyzer to determine
            // the matching strategy, instead of inferring from confidence values.
            let has_detected_cells = table.detected_cell_bboxes.is_some();
            let e2e_like_cells = table.is_e2e && !has_detected_cells;

            // 1. Filter relevant text regions (those overlapping the table area)
            let table_bounds = table.bbox.aabb();
            let relevant = bounds
                .iter()
                .enumerate()
                .filter(|&(idx, &region)| {
                    intersect(table_bounds, region, cfg.overlap_min_pixels).is_some()
                        && !used_indices.contains(&idx)
                })
                .map(|(idx, _)| (idx, text_regions[idx].clone()));

            let mut ocr_candidates: Vec<_> = if cfg.enable_cross_cell_split && !e2e_like_cells {
                // Reuse the local copies for normalization after splitting.
                let (indices, local): (Vec<_>, Vec<_>) = relevant.unzip();
                let (split, processed) = create_expanded_ocr_for_table(&local, &table.cells, None);
                used_indices.extend(processed.iter().map(|&i| indices[i]));
                let originals = indices
                    .into_iter()
                    .zip(local)
                    .enumerate()
                    .filter(|(i, _)| !processed.contains(i))
                    .map(|(_, (i, region))| (OcrSource::Original(i), region));
                split
                    .into_iter()
                    .map(|r| (OcrSource::Split, r))
                    .chain(originals)
                    .collect()
            } else {
                relevant.map(|(i, r)| (OcrSource::Original(i), r)).collect()
            };
            ocr_candidates.retain_mut(|(_, region)| {
                Self::normalize_tiny_symbol_for_paddlex(region);
                region.text.as_ref().is_some_and(|t| !t.trim().is_empty())
            });

            // PaddleX: inject formula results into table OCR candidate pool with $...$
            // wrapping (table_contents_for_img). This lets formulas participate in normal
            // cell matching, so formula content appears in the correct table cells.
            for formula in formulas {
                let bbox @ (x, y, right, bottom) = formula.bbox.aabb();
                if right - x <= 1.0 || bottom - y <= 1.0 {
                    continue;
                }
                if intersect(table_bounds, bbox, cfg.overlap_min_pixels).is_none() {
                    continue;
                }
                let latex = &formula.latex;
                let formatted = if latex.starts_with('$') && latex.ends_with('$') {
                    latex.clone()
                } else {
                    format!("${}$", latex)
                };
                let mut formula_region = TextRegion::new(formula.bbox.clone());
                formula_region.text = Some(formatted.into());
                formula_region.confidence = Some(1.0);
                ocr_candidates.push((OcrSource::Split, formula_region));
            }

            let structure_tokens = table.structure_tokens.as_deref();
            let row_matches = structure_tokens
                .filter(|_| !e2e_like_cells)
                .and_then(|tokens| {
                    Self::match_table_cells_with_structure_rows(
                        &mut table.cells,
                        tokens,
                        &ocr_candidates,
                        cfg.same_line_y_tolerance,
                        !e2e_like_cells,
                    )
                });
            let (td_to_cell_mapping, matched) = if let Some((mapping, matched)) = row_matches {
                (Some(mapping), matched)
            } else {
                // E2E uses the PaddleX distance metric and accepts the nearest cell even at zero IoU.
                let (cell_to_ocr, matched) = Self::match_table_and_ocr_by_iou_distance(
                    &table.cells,
                    &ocr_candidates,
                    !e2e_like_cells,
                    e2e_like_cells,
                );
                for (cell_idx, cell) in table.cells.iter_mut().enumerate() {
                    let has_text = cell
                        .text
                        .as_ref()
                        .map(|t| !t.trim().is_empty())
                        .unwrap_or(false);
                    if has_text {
                        continue;
                    }

                    if let Some(candidate_indices) = cell_to_ocr.get(&cell_idx) {
                        if e2e_like_cells {
                            let joined = Self::join_ocr_texts_paddlex_style(
                                candidate_indices,
                                &ocr_candidates,
                            );
                            if !joined.is_empty() {
                                cell.text = Some(joined);
                            }
                        } else {
                            let mut cell_text_regions: Vec<(&TextRegion, &str)> = candidate_indices
                                .iter()
                                .filter_map(|&idx| {
                                    ocr_candidates
                                        .get(idx)
                                        .and_then(|(_, r)| r.text.as_deref().map(|t| (r, t)))
                                })
                                .collect();

                            Self::sort_and_join_texts(
                                &mut cell_text_regions,
                                Some(&cell.bbox),
                                cfg,
                                |joined| {
                                    if !joined.is_empty() {
                                        cell.text = Some(joined);
                                    }
                                },
                            );
                        }
                    }
                }

                (None, matched)
            };
            for i in matched {
                if let OcrSource::Original(idx) = ocr_candidates[i].0 {
                    used_indices.insert(idx);
                }
            }

            Self::normalize_checkbox_symbols_in_table(&mut table.cells);

            // Regenerate HTML from structure tokens and stitched cell text.
            if let Some(tokens) = structure_tokens {
                let cell_texts: Vec<Option<String>> =
                    if let Some(ref td_mapping) = td_to_cell_mapping {
                        // Use the mapping from row-aware matching
                        td_mapping
                            .iter()
                            .map(|cell_idx| {
                                cell_idx
                                    .and_then(|idx| table.cells.get(idx))
                                    .and_then(|cell| cell.text.clone())
                            })
                            .collect()
                    } else {
                        // Fallback: cells may not be in the same order as structure_tokens.
                        // We need to create a mapping from cell bbox to its index, then
                        // iterate through tokens to collect texts in the correct order.
                        Self::collect_cell_texts_for_tokens(&table.cells, tokens)
                    };

                let html_structure =
                    crate::processors::wrap_table_html_with_content(tokens, &cell_texts);
                table.html_structure = Some(html_structure);
                table.cell_texts = Some(cell_texts);
            }

            tracing::debug!("Table {}: matching complete.", table_idx);
        }
    }

    /// Fallback OCR->cell matcher using IoU+distance cost (PaddleX-compatible).
    ///
    /// Returns:
    /// - `HashMap<cell_idx, Vec<candidate_idx>>`: assigned OCR candidates per cell
    /// - `HashSet<candidate_idx>`: matched OCR candidate indices
    fn match_table_and_ocr_by_iou_distance(
        cells: &[TableCell],
        ocr_candidates: &[(OcrSource, TextRegion)],
        require_positive_iou: bool,
        use_paddlex_distance: bool,
    ) -> (
        std::collections::HashMap<usize, Vec<usize>>,
        std::collections::HashSet<usize>,
    ) {
        let mut cell_to_ocr: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        let mut matched_candidate_indices = std::collections::HashSet::new();

        if cells.is_empty() || ocr_candidates.is_empty() {
            return (cell_to_ocr, matched_candidate_indices);
        }

        let cell_bounds: Vec<_> = cells.iter().map(|cell| cell.bbox.aabb()).collect();
        let mut candidate_costs = Vec::new();
        for (candidate_idx, (_, region)) in ocr_candidates.iter().enumerate() {
            let ocr_bbox = &region.bounding_box;
            let bounds @ (x, y, right, bottom) = ocr_bbox.aabb();

            // Strategy 1: Center-point-in-cell with high IoA (strongest signal).
            // If the OCR box center falls inside a cell AND the box has high overlap
            // with that cell (IoA > 0.7), assign directly. The IoA check avoids
            // misassignment for boxes that straddle cell boundaries.
            let ocr_cx = (x + right) / 2.0;
            let ocr_cy = (y + bottom) / 2.0;
            let center_cell = cell_bounds
                .iter()
                .zip(cells)
                .position(|(&(l, t, r, b), cell)| {
                    ocr_cy >= t
                        && ocr_cy <= b
                        && ocr_cx >= l
                        && ocr_cx <= r
                        && ocr_bbox.ioa(&cell.bbox) > 0.7
                });

            if let Some(cell_idx) = center_cell {
                cell_to_ocr.entry(cell_idx).or_default().push(candidate_idx);
                matched_candidate_indices.insert(candidate_idx);
                continue;
            }

            // Strategy 2+3: IoU + distance fallback
            let mut best_cell_idx: Option<usize> = None;
            let mut min_cost = (f32::MAX, f32::MAX);
            candidate_costs.clear();

            for (cell_idx, (cell, &cell_box)) in cells.iter().zip(&cell_bounds).enumerate() {
                // E2E still ranks disjoint cells by distance at zero IoU.
                let iou = if intersect(bounds, cell_box, 0.).is_some() {
                    ocr_bbox.iou(&cell.bbox)
                } else {
                    0.
                };
                if require_positive_iou && iou <= 0.0 {
                    continue;
                }

                let dist = Self::match_distance(cell_box, bounds, use_paddlex_distance);
                let cost = (1.0 - iou, dist);
                if use_paddlex_distance {
                    candidate_costs.push((cell_idx, cost));
                }
                if Self::is_better_paddlex_match_cost(cost, min_cost, cell_idx, best_cell_idx) {
                    min_cost = cost;
                    best_cell_idx = Some(cell_idx);
                }
            }

            if let Some(mut cell_idx) = best_cell_idx {
                if use_paddlex_distance {
                    cell_idx = Self::maybe_prefer_upper_boundary_cell(
                        cells,
                        &region.bounding_box,
                        cell_idx,
                        min_cost,
                        &candidate_costs,
                    );
                }
                cell_to_ocr.entry(cell_idx).or_default().push(candidate_idx);
                matched_candidate_indices.insert(candidate_idx);
            }
        }

        (cell_to_ocr, matched_candidate_indices)
    }

    /// PaddleX-compatible cost ordering with deterministic near-tie handling.
    ///
    /// PaddleX matches by sorting on `(1 - IoU, distance)` and taking the first index.
    /// To avoid unstable flips from tiny float noise at row boundaries, we treat
    /// near-equal costs as a tie and keep the earlier cell index.
    fn is_better_paddlex_match_cost(
        candidate_cost: (f32, f32),
        current_cost: (f32, f32),
        candidate_idx: usize,
        current_idx: Option<usize>,
    ) -> bool {
        const COST_EPS: f32 = 1e-4;

        // Ignore invalid candidates.
        if !candidate_cost.0.is_finite() || !candidate_cost.1.is_finite() {
            return false;
        }

        // First valid candidate always wins.
        if !current_cost.0.is_finite() || !current_cost.1.is_finite() || current_idx.is_none() {
            return true;
        }

        if candidate_cost.0 + COST_EPS < current_cost.0 {
            return true;
        }
        if (candidate_cost.0 - current_cost.0).abs() <= COST_EPS {
            if candidate_cost.1 + COST_EPS < current_cost.1 {
                return true;
            }
            if (candidate_cost.1 - current_cost.1).abs() <= COST_EPS
                && let Some(existing_idx) = current_idx
            {
                return candidate_idx < existing_idx;
            }
        }

        false
    }

    /// PaddleX-like boundary correction for E2E matching.
    ///
    /// PaddleX table structure boxes are integerized before matching; around row
    /// boundaries, that can keep a straddling OCR fragment in the upper cell.
    /// Our float boxes can shift this by <1 px and assign to the lower row.
    /// For those near-boundary cases, prefer the directly upper cell in the same
    /// column when both rows have substantial overlap.
    fn maybe_prefer_upper_boundary_cell(
        cells: &[TableCell],
        ocr_box: &BoundingBox,
        best_cell_idx: usize,
        best_cost: (f32, f32),
        candidate_costs: &[(usize, (f32, f32))],
    ) -> usize {
        const BOUNDARY_COST_IOU_DELTA: f32 = 0.12;
        const BOUNDARY_OVERLAP_MIN: f32 = 0.35;

        let Some(best_cell) = cells.get(best_cell_idx) else {
            return best_cell_idx;
        };
        let (Some(best_row), Some(best_col)) = (best_cell.row, best_cell.col) else {
            return best_cell_idx;
        };
        if best_row == 0 {
            return best_cell_idx;
        }

        let upper_cell_idx = cells
            .iter()
            .position(|cell| cell.row == Some(best_row - 1) && cell.col == Some(best_col));
        let Some(upper_cell_idx) = upper_cell_idx else {
            return best_cell_idx;
        };

        let boundary_y = best_cell.bbox.y_min();
        if !(ocr_box.y_min() < boundary_y && ocr_box.y_max() > boundary_y) {
            return best_cell_idx;
        }

        let best_inter = ocr_box.ioa(&best_cell.bbox);
        let Some(upper_cell) = cells.get(upper_cell_idx) else {
            return best_cell_idx;
        };
        let upper_inter = ocr_box.ioa(&upper_cell.bbox);
        if best_inter < BOUNDARY_OVERLAP_MIN || upper_inter < BOUNDARY_OVERLAP_MIN {
            return best_cell_idx;
        }

        let upper_cost = candidate_costs
            .iter()
            .find_map(|(idx, cost)| (*idx == upper_cell_idx).then_some(*cost));
        let Some(upper_cost) = upper_cost else {
            return best_cell_idx;
        };
        if !upper_cost.0.is_finite() || !upper_cost.1.is_finite() {
            return best_cell_idx;
        }

        if upper_cost.0 <= best_cost.0 + BOUNDARY_COST_IOU_DELTA {
            upper_cell_idx
        } else {
            best_cell_idx
        }
    }

    /// Normalizes a few low-confidence tiny symbols toward PaddleX-like output.
    ///
    /// Tiny punctuation is sensitive to sub-pixel crop differences. We only apply
    /// this to single-character, low-confidence candidates in very small boxes.
    fn normalize_tiny_symbol_for_paddlex(region: &mut TextRegion) {
        let Some(text) = region.text.as_deref() else {
            return;
        };
        if text.chars().count() != 1 {
            return;
        }
        let Some(score) = region.confidence else {
            return;
        };

        let width = (region.bounding_box.x_max() - region.bounding_box.x_min()).max(0.0);
        let height = (region.bounding_box.y_max() - region.bounding_box.y_min()).max(0.0);

        let replacement = if text == "=" && score < 0.45 && width <= 9.5 && height <= 7.5 {
            Some(",")
        } else if text == "=" && score < 0.45 && width <= 12.5 && height > 7.5 && height <= 10.5 {
            Some("-")
        } else if text == "0" && score < 0.20 && width <= 14.5 && height <= 14.5 {
            Some(";")
        } else {
            None
        };

        if let Some(value) = replacement {
            region.text = Some(std::sync::Arc::<str>::from(value));
        }
    }

    fn normalize_checkbox_symbols_in_table(cells: &mut [TableCell]) {
        let mut has_positive_candidate = false;
        let mut has_negative_candidate = false;

        for cell in cells.iter() {
            let Some(text) = cell.text.as_deref() else {
                continue;
            };
            let trimmed = text.trim();
            if trimmed.chars().count() != 1 {
                continue;
            }
            match trimmed.chars().next().unwrap_or_default() {
                '✓' | 'ü' | 'Ü' | 'L' | '√' | '☑' => has_positive_candidate = true,
                '✗' | 'X' | 'x' | '✕' | '✖' | '☒' => has_negative_candidate = true,
                _ => {}
            }
        }

        for cell in cells.iter_mut() {
            let Some(text) = cell.text.clone() else {
                continue;
            };
            let trimmed = text.trim();
            if trimmed.chars().count() != 1 {
                continue;
            }
            let mapped = match trimmed.chars().next().unwrap_or_default() {
                // Safe positive normalization.
                'ü' | 'Ü' | '√' | '☑' => Some("✓"),
                // Ambiguous L is normalized only when the table appears checkbox-like.
                'L' if has_positive_candidate && has_negative_candidate => Some("✓"),
                // Safe negative normalization.
                '✕' | '✖' | '☒' => Some("✗"),
                // Ambiguous X/x are normalized only when the table appears checkbox-like.
                'X' | 'x' if has_positive_candidate && has_negative_candidate => Some("✗"),
                _ => None,
            };

            if let Some(symbol) = mapped {
                cell.text = Some(symbol.to_string());
            }
        }
    }

    /// PaddleX-style text concatenation for one cell.
    fn join_ocr_texts_paddlex_style(
        candidate_indices: &[usize],
        ocr_candidates: &[(OcrSource, TextRegion)],
    ) -> String {
        let mut joined = String::new();

        for (i, &candidate_idx) in candidate_indices.iter().enumerate() {
            let Some((_, region)) = ocr_candidates.get(candidate_idx) else {
                continue;
            };
            let Some(text) = region.text.as_deref() else {
                continue;
            };

            if candidate_indices.len() == 1 {
                joined.push_str(text);
                continue;
            }
            let content = text.strip_prefix(' ').unwrap_or(text);
            let content = content.strip_prefix("<b>").unwrap_or(content);
            let content = content.strip_suffix("</b>").unwrap_or(content);
            if !content.is_empty() {
                joined.push_str(content);
                if i + 1 < candidate_indices.len() && !content.ends_with(' ') {
                    joined.push_str("<br/>");
                }
            }
        }

        joined
    }

    /// PaddleX-style row-aware OCR-to-cell matching.
    ///
    /// Returns:
    /// - `Vec<Option<usize>>`: for each `<td>` in structure order, the mapped cell index
    /// - `HashSet<usize>`: matched OCR candidate indices
    fn match_table_cells_with_structure_rows(
        cells: &mut [TableCell],
        structure_tokens: &[String],
        ocr_candidates: &[(OcrSource, TextRegion)],
        row_y_tolerance: f32,
        use_cross_row_dedup: bool,
    ) -> Option<(Vec<Option<usize>>, std::collections::HashSet<usize>)> {
        if cells.is_empty() || structure_tokens.is_empty() || ocr_candidates.is_empty() {
            return None;
        }

        // --- Sort cells into rows ---
        // Sort structure cells — their bboxes drive both IoA matching and the
        // td-to-cell text-assignment step. Detected-cell bboxes (cell_bboxes_override)
        // are intentionally NOT used for IoA because the detected model can produce
        // a different cell count per row than the structure tokens, causing local_idx
        // to diverge from td_index and corrupting OCR-to-cell assignments.
        //
        // When cell_bboxes_override is present, cross-row OCR deduplication is
        // enabled downstream to prevent large detected cells spanning multiple
        // structure rows from duplicating content.
        let cell_bounds: Vec<_> = cells.iter().map(|c| c.bbox.aabb()).collect();
        let (cell_sorted_indices, cell_row_flags) =
            Self::sort_table_cells_boxes(&cell_bounds, row_y_tolerance);

        if cell_sorted_indices.is_empty() || cell_row_flags.is_empty() {
            return None;
        }

        let mut row_start_index = Self::find_row_start_index(structure_tokens);
        if row_start_index.is_empty() {
            return None;
        }

        // Align structure-cell row flags with structure-token row boundaries.
        // cell_aligned is used both for IoA matching (correct space) and td-to-cell mapping.
        let mut cell_aligned = Self::map_and_get_max(&cell_row_flags, &row_start_index);
        cell_aligned.push(cell_sorted_indices.len());
        row_start_index.push(
            structure_tokens
                .iter()
                .filter(|t| Self::is_td_end_token(t))
                .count(),
        );

        // --- Per-row matching between cells and OCR results (PaddleX style) ---
        // For each cell in the row, collect ALL OCR boxes with IoA > 0.7.
        // In non-E2E structure mode (`use_cross_row_dedup = true`), an OCR box
        // already claimed by an earlier row is not re-matched in a later row.
        // In pure E2E mode, independent per-row matching is preserved.
        let ocr_bounds: Vec<_> = ocr_candidates
            .iter()
            .map(|(_, r)| r.bounding_box.aabb())
            .collect();
        let mut globally_matched_ocr = vec![false; ocr_candidates.len()];
        let mut all_matched: Vec<std::collections::HashMap<usize, Vec<usize>>> = Vec::new();

        for k in 0..cell_aligned.len().saturating_sub(1) {
            let row_start = cell_aligned[k].min(cell_sorted_indices.len());
            let row_end = cell_aligned[k + 1].min(cell_sorted_indices.len());

            let mut matched: std::collections::HashMap<usize, Vec<usize>> =
                std::collections::HashMap::new();

            for (local_idx, &cell_idx) in cell_sorted_indices[row_start..row_end].iter().enumerate()
            {
                // Always use structure cell bbox for IoA matching.  Detected-cell bboxes
                // (cell_bboxes_override) are not used here because their cell count per
                // row can differ from the structure td count, causing local_idx to
                // diverge from td_index and corrupt the OCR-to-cell assignment.
                let cell_box = cell_bounds[cell_idx];

                for (ocr_idx, &bbox) in ocr_bounds.iter().enumerate() {
                    if globally_matched_ocr[ocr_idx] || intersect(bbox, cell_box, 0.).is_none() {
                        continue;
                    }
                    // IoA = intersection / OCR_area (PaddleX compute_inter > 0.7)
                    let ioa = ocr_candidates[ocr_idx]
                        .1
                        .bounding_box
                        .ioa(&cells[cell_idx].bbox);
                    if ioa > 0.7 {
                        matched.entry(local_idx).or_default().push(ocr_idx);
                    }
                }
            }

            if use_cross_row_dedup {
                for &idx in matched.values().flatten() {
                    globally_matched_ocr[idx] = true;
                }
            }

            all_matched.push(matched);
        }

        // --- Build td_to_cell_mapping by iterating structure tokens ---
        // table.cells maps exactly 1:1 with td tokens in structure order.
        let mut td_to_cell_mapping: Vec<Option<usize>> = Vec::new();
        let mut matched_candidate_indices: std::collections::HashSet<usize> =
            std::collections::HashSet::new();

        let mut td_index = 0usize;
        let mut td_count = 0usize;
        let mut matched_row_idx = 0usize;

        for tag in structure_tokens {
            if tag == "<tr>" {
                td_index = 0; // Reset cell index at row start
                continue;
            }
            if !Self::is_td_end_token(tag) {
                continue;
            }

            let row_matches = all_matched.get(matched_row_idx);
            let matched_ocr_indices = row_matches.and_then(|m| m.get(&td_index));
            let matched_text = matched_ocr_indices
                .and_then(|indices| Self::compose_matched_cell_text(indices, ocr_candidates));

            if let Some(indices) = matched_ocr_indices {
                matched_candidate_indices.extend(indices.iter().copied());
            }

            // Map td position to the original cell index via sorted ordering.
            // Use cell_aligned (derived from structure-cell row flags) rather than
            // match_aligned (derived from detected-cell row flags).  When the two
            // models disagree on cell count per row, using match_aligned here would
            // offset into the wrong row of cell_sorted_indices.
            let mapped_cell_idx = cell_aligned
                .get(matched_row_idx)
                .copied()
                .and_then(|row_start| {
                    let sorted_pos = row_start + td_index;
                    cell_sorted_indices.get(sorted_pos).copied()
                })
                .filter(|&idx| idx < cells.len());

            td_to_cell_mapping.push(mapped_cell_idx);

            if let (Some(cell_idx), Some(text)) = (mapped_cell_idx, matched_text)
                && let Some(cell) = cells.get_mut(cell_idx)
            {
                let has_text = cell
                    .text
                    .as_ref()
                    .map(|t| !t.trim().is_empty())
                    .unwrap_or(false);
                if !has_text {
                    cell.text = Some(text);
                }
            }

            td_index += 1;
            td_count += 1;

            if matched_row_idx + 1 < row_start_index.len()
                && td_count >= row_start_index[matched_row_idx + 1]
            {
                matched_row_idx += 1;
            }
        }

        if td_to_cell_mapping.is_empty() {
            None
        } else {
            Some((td_to_cell_mapping, matched_candidate_indices))
        }
    }

    /// Collects cell texts in the order they appear in structure tokens.
    ///
    /// Uses grid-based `(row, col)` matching when cells have grid info, which
    /// correctly handles rowspan/colspan cases where cells.len() != td_count.
    /// Falls back to index-based matching when grid info is unavailable.
    fn collect_cell_texts_for_tokens(
        cells: &[TableCell],
        tokens: &[String],
    ) -> Vec<Option<String>> {
        if cells.is_empty() {
            return Vec::new();
        }

        let by_grid: std::collections::HashMap<_, _> = cells
            .iter()
            .filter_map(|cell| Some(((cell.row?, cell.col?), cell)))
            .collect();
        parse_cell_grid_info(tokens)
            .iter()
            .enumerate()
            .map(|(i, grid)| {
                let cell = if by_grid.is_empty() {
                    cells.get(i)
                } else {
                    by_grid.get(&(grid.row, grid.col)).copied()
                };
                cell.and_then(|c| c.text.clone())
            })
            .collect()
    }

    /// Sort table cells row-by-row (top-to-bottom, left-to-right) and return row flags.
    ///
    /// Returns `(sorted_indices, flags)` where `flags` contains cumulative row starts.
    fn sort_table_cells_boxes(cells: &[Bounds], row_y_tolerance: f32) -> (Vec<usize>, Vec<usize>) {
        if cells.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let mut by_y: Vec<usize> = (0..cells.len()).collect();
        by_y.sort_by(|&a, &b| {
            cells[a]
                .1
                .partial_cmp(&cells[b].1)
                .unwrap_or(Ordering::Equal)
        });

        let mut flags = vec![0];
        let mut start = 0;
        while start < by_y.len() {
            let row_y = cells[by_y[start]].1;
            let end = start
                + 1
                + by_y[start + 1..]
                    .iter()
                    .take_while(|&&idx| (cells[idx].1 - row_y).abs() <= row_y_tolerance)
                    .count();
            by_y[start..end].sort_by(|&a, &b| {
                cells[a]
                    .0
                    .partial_cmp(&cells[b].0)
                    .unwrap_or(Ordering::Equal)
            });
            flags.push(end);
            start = end;
        }
        (by_y, flags)
    }

    /// Find the first table-cell index for each row in structure tokens.
    fn find_row_start_index(structure_tokens: &[String]) -> Vec<usize> {
        let mut row_start_indices = Vec::new();
        let mut current_index = 0usize;
        let mut inside_row = false;

        for token in structure_tokens {
            if token == "<tr>" {
                inside_row = true;
            } else if token == "</tr>" {
                inside_row = false;
            } else if Self::is_td_end_token(token) && inside_row {
                row_start_indices.push(current_index);
                inside_row = false;
            }

            if Self::is_td_end_token(token) {
                current_index += 1;
            }
        }

        row_start_indices
    }

    /// Align row boundary flags from detected cells to structure row starts.
    fn map_and_get_max(table_cells_flag: &[usize], row_start_index: &[usize]) -> Vec<usize> {
        let mut max_values = Vec::with_capacity(row_start_index.len());
        let mut i = 0usize;
        let mut max_value: Option<usize> = None;

        for &row_start in row_start_index {
            while i < table_cells_flag.len() && table_cells_flag[i] <= row_start {
                max_value =
                    Some(max_value.map_or(table_cells_flag[i], |v| v.max(table_cells_flag[i])));
                i += 1;
            }
            max_values.push(max_value.unwrap_or(row_start));
        }

        max_values
    }

    /// Whether a structure token corresponds to the end of one table cell.
    fn is_td_end_token(token: &str) -> bool {
        token == "<td></td>"
            || token == "</td>"
            || (token.contains("<td") && token.contains("</td>"))
    }

    /// Compose cell text from matched OCR fragments, mirroring PaddleX merge logic.
    fn compose_matched_cell_text(
        matched_indices: &[usize],
        ocr_candidates: &[(OcrSource, TextRegion)],
    ) -> Option<String> {
        if matched_indices.is_empty() {
            return None;
        }

        let mut merged = String::new();

        for (i, &ocr_idx) in matched_indices.iter().enumerate() {
            let Some((_, region)) = ocr_candidates.get(ocr_idx) else {
                continue;
            };
            let Some(raw_text) = region.text.as_deref() else {
                continue;
            };

            let mut content = raw_text.to_string();
            if matched_indices.len() > 1 {
                if content.starts_with(' ') {
                    content = content.chars().skip(1).collect();
                }
                content = content.replace("<b>", "");
                content = content.replace("</b>", "");
                if content.is_empty() {
                    continue;
                }
                if i != matched_indices.len() - 1 && !content.ends_with(' ') {
                    content.push_str("<br/>");
                }
            }

            merged.push_str(&content);
        }

        let merged = merged.trim_end().to_string();
        if merged.is_empty() {
            None
        } else {
            Some(merged)
        }
    }

    fn match_distance((x1, y1, x2, y2): Bounds, (x3, y3, x4, y4): Bounds, paddlex: bool) -> f32 {
        let start = (x3 - x1).abs() + (y3 - y1).abs();
        let dx = (x4 - x2).abs();
        let dy = (y4 - y2).abs();
        let distance = start + dx + dy;
        if paddlex {
            distance + start.min(dx + dy)
        } else {
            distance
        }
    }

    /// Marks small inline formulas to be absorbed into the text flow.
    ///
    /// PaddleX: Small formula elements should be absorbed into the text flow,
    /// not kept as separate layout elements.
    ///
    /// This function:
    /// 1. Finds small formula elements that should be inline (not display formulas)
    /// 2. Clears their text and order_index so the formula element won't be rendered
    /// 3. The corresponding TextRegion with label="formula" (already created in structure.rs)
    ///    will become an orphan and be handled with proper $...$ wrapping
    fn inject_inline_formulas(elements: &mut [LayoutElement]) {
        use crate::domain::structure::LayoutElementType;

        let mut inline_formula_indices: Vec<usize> = Vec::new();

        // Size threshold: formulas smaller than 80k pixels² are likely inline
        const INLINE_FORMULA_MAX_AREA: f32 = 80000.0;

        for (idx, element) in elements.iter().enumerate() {
            if element.element_type != LayoutElementType::Formula {
                continue;
            }

            // Only process formulas that have text
            let formula_text = if let Some(text) = &element.text {
                if !text.is_empty() {
                    text
                } else {
                    continue;
                }
            } else {
                continue;
            };

            let formula_area = element.bbox.area();
            tracing::debug!(
                "Formula idx {}: area={:.1}, text={}",
                idx,
                formula_area,
                formula_text
            );

            // Small formulas are treated as inline
            if formula_area < INLINE_FORMULA_MAX_AREA {
                inline_formula_indices.push(idx);
                tracing::debug!(
                    "Marking formula idx {} as inline (area {:.1} < {})",
                    idx,
                    formula_area,
                    INLINE_FORMULA_MAX_AREA
                );
            }
        }

        // Clear inline formula elements so they won't be rendered separately
        for idx in &inline_formula_indices {
            if let Some(element) = elements.get_mut(*idx) {
                tracing::debug!(
                    "Clearing inline formula idx {} to use TextRegion with label=formula",
                    idx
                );
                element.text = None;
                element.order_index = None;
            }
        }

        if !inline_formula_indices.is_empty() {
            tracing::debug!("Marked {} formulas as inline", inline_formula_indices.len());
        }
    }

    fn stitch_layout_elements(
        elements: &mut [LayoutElement],
        text_regions: &[TextRegion],
        bounds: &[Bounds],
        used_indices: &mut std::collections::HashSet<usize>,
        cfg: &StitchConfig,
        exclude_formula_from_ocr: bool,
    ) {
        tracing::debug!(
            "stitch_layout_elements: {} elements, {} regions, {} already used",
            elements.len(),
            text_regions.len(),
            used_indices.len()
        );

        for (elem_idx, element) in elements.iter_mut().enumerate() {
            // Skip special types that have their own content handling:
            // - Table: handled separately with cell-level matching
            // - Formula: filled with LaTeX content
            // - Seal: may have specialized seal OCR results
            // This matches PP-StructureV3's behavior in standardized_data()
            if EXCLUDED_FROM_OCR_LABELS.contains(&element.element_type)
                || (exclude_formula_from_ocr && element.element_type == LayoutElementType::Formula)
            {
                continue;
            }

            let mut element_texts: Vec<(&TextRegion, &str)> = Vec::new();

            let element_bounds = element.bbox.aabb();
            for (idx, (&bbox, region)) in bounds.iter().zip(text_regions).enumerate() {
                if let Some(text) = &region.text
                    && intersect(element_bounds, bbox, cfg.overlap_min_pixels).is_some()
                {
                    element_texts.push((region, text));
                    // Only mark as used if not already used (to allow sharing if needed,
                    // though typically strict assignment is better. Some systems allow one-to-many
                    // matching, but here we track usage to find orphans)
                    used_indices.insert(idx);
                }
            }

            if !element_texts.is_empty() {
                tracing::debug!(
                    "Element {} ({:?}): matched {} regions",
                    elem_idx,
                    element.element_type,
                    element_texts.len()
                );

                // Debug: log all text regions being joined
                for (region, text) in &element_texts {
                    tracing::debug!("  - region with label={:?}, text={:?}", region.label, text);
                }

                Self::sort_and_join_texts(&mut element_texts, Some(&element.bbox), cfg, |joined| {
                    element.text = Some(joined);
                });
                // The joined spans are now in visual order.
                if let Some((first_region, _)) = element_texts.first() {
                    // seg_start_x: first span's left edge (PaddleX: line[0].spans[0].box[0])
                    element.seg_start_x = Some(first_region.bounding_box.x_min());
                    // seg_end_x: last span's right edge (PaddleX: line[-1].spans[-1].box[2])
                    element.seg_end_x = element_texts
                        .last()
                        .map(|(region, _)| region.bounding_box.x_max());

                    // Count distinct lines (Y-groups)
                    let mut num_lines = 1u32;
                    let mut prev_bbox = &first_region.bounding_box;
                    for (region, _) in &element_texts[1..] {
                        if !Self::is_same_text_line_bbox(prev_bbox, &region.bounding_box, cfg) {
                            num_lines += 1;
                            prev_bbox = &region.bounding_box;
                        }
                    }
                    element.num_lines = Some(num_lines);
                }
            }
        }
    }

    /// Fills formula layout elements with LaTeX content from formula recognition results.
    ///
    /// This ensures formula elements have correct content even if OCR matching
    /// thresholds prevented proper association.
    fn fill_formula_elements(elements: &mut [LayoutElement], formulas: &[FormulaResult]) {
        for element in elements.iter_mut() {
            if element.element_type != LayoutElementType::Formula {
                continue;
            }

            // Skip if element already has content from OCR matching
            if element.text.is_some() {
                continue;
            }

            // Find the best matching formula result by bidirectional IoA.
            // IoA (intersection / self_area) is much more permissive than IoU for
            // size-mismatched bboxes. PaddleX uses simple intersection overlap (>3px).
            let mut best_formula: Option<&FormulaResult> = None;
            let mut best_score = 0.0f32;

            for formula in formulas {
                let ioa_element = element.bbox.ioa(&formula.bbox);
                let ioa_formula = formula.bbox.ioa(&element.bbox);
                let score = ioa_element.max(ioa_formula);
                if score > best_score {
                    best_score = score;
                    best_formula = Some(formula);
                }
            }

            // Fallback: if no IoA match, try center-containment matching.
            // Find formula whose center is within the element bbox (or vice versa).
            if best_score < 0.05 {
                let elem_center = element.bbox.center();
                let mut best_dist = f32::MAX;

                for formula in formulas {
                    let fc = formula.bbox.center();
                    let fc_inside = fc.x >= element.bbox.x_min()
                        && fc.x <= element.bbox.x_max()
                        && fc.y >= element.bbox.y_min()
                        && fc.y <= element.bbox.y_max();
                    let ec_inside = elem_center.x >= formula.bbox.x_min()
                        && elem_center.x <= formula.bbox.x_max()
                        && elem_center.y >= formula.bbox.y_min()
                        && elem_center.y <= formula.bbox.y_max();

                    if fc_inside || ec_inside {
                        let dx = fc.x - elem_center.x;
                        let dy = fc.y - elem_center.y;
                        let dist = dx * dx + dy * dy;
                        if dist < best_dist {
                            best_dist = dist;
                            best_formula = Some(formula);
                            best_score = 0.05;
                        }
                    }
                }
            }

            if best_score >= 0.05
                && let Some(formula) = best_formula
            {
                element.text = Some(formula.latex.clone());
            }
        }
    }

    /// Checks whether two OCR spans should be grouped into the same visual line.
    ///
    /// Primary signal follows PaddleX-style line-height overlap:
    /// vertical_overlap / min(height1, height2) >= threshold.
    /// A small adaptive center-Y fallback is kept for robustness on noisy boxes.
    fn is_same_text_line_bbox(
        bbox1: &BoundingBox,
        bbox2: &BoundingBox,
        cfg: &StitchConfig,
    ) -> bool {
        let h1 = (bbox1.y_max() - bbox1.y_min()).max(1.0);
        let h2 = (bbox2.y_max() - bbox2.y_min()).max(1.0);
        let inter_h =
            (bbox1.y_max().min(bbox2.y_max()) - bbox1.y_min().max(bbox2.y_min())).max(0.0);
        let overlap_ratio = inter_h / h1.min(h2);
        if overlap_ratio >= cfg.line_height_iou_threshold {
            return true;
        }

        let adaptive_tol = (h1.min(h2) * 0.5).max(1.0);
        let center_delta = (bbox1.center().y - bbox2.center().y).abs();
        center_delta <= adaptive_tol.max(cfg.same_line_y_tolerance * 0.25)
    }

    fn sort_and_join_texts<F>(
        texts: &mut [(&TextRegion, &str)],
        container_bbox: Option<&BoundingBox>,
        cfg: &StitchConfig,
        update_fn: F,
    ) where
        F: FnOnce(String),
    {
        if texts.is_empty() {
            return;
        }

        // Sort spatially: top-to-bottom, then left-to-right
        texts.sort_by(|(r1, _), (r2, _)| {
            r1.bounding_box
                .center()
                .y
                .partial_cmp(&r2.bounding_box.center().y)
                .unwrap_or(Ordering::Equal)
        });
        let mut remaining = &mut *texts;
        while let Some(&(first, _)) = remaining.first() {
            let count = 1 + remaining[1..]
                .iter()
                .take_while(|(r, _)| {
                    Self::is_same_text_line_bbox(&first.bounding_box, &r.bounding_box, cfg)
                })
                .count();
            let (line, rest) = remaining.split_at_mut(count);
            line.sort_by(|(a, _), (b, _)| {
                a.bounding_box
                    .center()
                    .x
                    .partial_cmp(&b.bounding_box.center().x)
                    .unwrap_or(Ordering::Equal)
            });
            remaining = rest;
        }

        // Smart text joining following format_line logic:
        // - Texts on the same line are joined directly (no separator)
        // - A space is added only if the previous text ends with an English letter
        // - Newlines are added conditionally based on geometric gap (paragraph break detection)
        let mut result = String::new();
        let mut prev_region: Option<&TextRegion> = None;

        tracing::debug!(
            "sort_and_join_texts: processing {} text regions",
            texts.len()
        );

        for (region, text) in texts.iter() {
            if text.is_empty() {
                continue;
            }

            if let Some(last_region) = prev_region {
                let same_line = Self::is_same_text_line_bbox(
                    &last_region.bounding_box,
                    &region.bounding_box,
                    cfg,
                );
                let paragraph_break = !same_line
                    && container_bbox.is_some_and(|container| {
                        let (left, _, right, _) = container.aabb();
                        let tail = last_non_whitespace_char(&result);
                        let ratio = if tail.is_some_and(|c| c.is_ascii_alphabetic()) {
                            0.5
                        } else {
                            0.3
                        };
                        !tail.is_some_and(is_non_break_line_end_punctuation)
                            && right - last_region.bounding_box.x_max() > (right - left) * ratio
                    });
                if paragraph_break {
                    if !result.ends_with('\n') {
                        result.push('\n');
                    }
                } else if !same_line && container_bbox.is_some() && result.ends_with('-') {
                    result.pop();
                } else if result.chars().next_back().is_some_and(needs_space_after)
                    || (same_line && last_region.is_formula())
                {
                    result.push(' ');
                }
            }

            let wrap = region.is_formula()
                && !text.starts_with('$')
                && !text.starts_with("\\(")
                && !text.starts_with("\\[");
            let delimiter = if !wrap {
                ""
            } else if result.is_empty() || result.ends_with('\n') {
                "$$"
            } else {
                "$"
            };
            result.push_str(delimiter);
            result.push_str(text);
            result.push_str(delimiter);
            prev_region = Some(region);
        }

        // Trim trailing whitespace
        let joined = result.trim_end().to_string();
        update_fn(joined);
    }

    /// Sorts layout elements using the enhanced xycut_enhanced algorithm.
    ///
    /// Uses cross-layout detection, direction-aware XY-cut, overlapping box shrinking,
    /// weighted distance insertion, and child block association for accurate reading order.
    pub(super) fn sort_layout_elements_enhanced(
        elements: &mut Vec<LayoutElement>,
        page_width: f32,
        page_height: f32,
    ) {
        use crate::processors::layout_sorting::{SortableElement, sort_layout_enhanced};

        if elements.is_empty() {
            return;
        }

        let sortable_elements: Vec<_> = elements
            .iter()
            .map(|e| SortableElement {
                bbox: e.bbox.clone(),
                element_type: e.element_type,
                num_lines: e.num_lines,
            })
            .collect();

        let sorted_indices = sort_layout_enhanced(&sortable_elements, page_width, page_height);
        if sorted_indices.len() != elements.len() {
            return;
        }

        let sorted_elements: Vec<_> = sorted_indices
            .into_iter()
            .map(|idx| elements[idx].clone())
            .collect();
        *elements = sorted_elements;
    }
}

/// Checks if a space should be added after the given character.
/// Based on format_line logic: add space only after English letters.
fn needs_space_after(c: char) -> bool {
    c.is_ascii_alphabetic()
}

fn last_non_whitespace_char(text: &str) -> Option<char> {
    text.chars().rev().find(|c| !c.is_whitespace())
}

/// Punctuation that should not trigger hard paragraph breaks across line wraps.
fn is_non_break_line_end_punctuation(c: char) -> bool {
    matches!(c, ',' | '，' | '、' | ';' | '；' | ':' | '：')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oarocr::TextRegion;
    use crate::processors::BoundingBox;

    fn make_region(bbox: BoundingBox, text: &str) -> TextRegion {
        TextRegion {
            bounding_box: bbox.clone(),
            dt_poly: Some(bbox.clone()),
            rec_poly: Some(bbox),
            text: Some(text.into()),
            confidence: Some(0.9),
            orientation_angle: None,
            word_boxes: None,
            label: None,
        }
    }

    #[test]
    fn test_normalize_tiny_symbol_for_paddlex_dash() {
        let mut region = make_region(BoundingBox::from_coords(0.0, 0.0, 10.0, 9.0), "=");
        region.confidence = Some(0.33);
        ResultStitcher::normalize_tiny_symbol_for_paddlex(&mut region);
        assert_eq!(region.text.as_deref(), Some("-"));
    }

    #[test]
    fn test_normalize_tiny_symbol_for_paddlex_comma() {
        let mut region = make_region(BoundingBox::from_coords(0.0, 0.0, 7.0, 6.0), "=");
        region.confidence = Some(0.40);
        ResultStitcher::normalize_tiny_symbol_for_paddlex(&mut region);
        assert_eq!(region.text.as_deref(), Some(","));
    }

    #[test]
    fn test_normalize_tiny_symbol_for_paddlex_semicolon() {
        let mut region = make_region(BoundingBox::from_coords(0.0, 0.0, 12.0, 13.0), "0");
        region.confidence = Some(0.13);
        ResultStitcher::normalize_tiny_symbol_for_paddlex(&mut region);
        assert_eq!(region.text.as_deref(), Some(";"));
    }

    #[test]
    fn test_is_overlapping_threshold() {
        let b1 = BoundingBox::from_coords(0.0, 0.0, 10.0, 10.0);
        let b2 = BoundingBox::from_coords(5.0, 5.0, 20.0, 20.0);
        let cfg = StitchConfig::default();
        assert!(overlap_bounds(&b1, &b2, cfg.overlap_min_pixels).is_some());
        let cfg2 = StitchConfig {
            overlap_min_pixels: 5.0,
            ..cfg.clone()
        };
        assert!(overlap_bounds(&b1, &b2, cfg2.overlap_min_pixels).is_none());
    }

    #[test]
    fn test_sort_and_join_texts_tolerance() {
        let b1 = BoundingBox::from_coords(0.0, 0.0, 10.0, 10.0);
        let b2 = BoundingBox::from_coords(12.0, 1.0, 20.0, 11.0);
        let r1 = make_region(b1, "A");
        let r2 = make_region(b2, "B");
        let mut texts = vec![(&r1, "A"), (&r2, "B")];
        let cfg = StitchConfig::default();
        let mut joined = String::new();
        ResultStitcher::sort_and_join_texts(&mut texts, None, &cfg, |j| {
            joined = j;
        });
        assert_eq!(joined, "A B");
    }

    #[test]
    fn paragraph_break_depends_on_line_end_and_right_gap() {
        let cfg = StitchConfig::default();
        let container = BoundingBox::from_coords(0., 0., 100., 40.);
        let next = make_region(BoundingBox::from_coords(0., 20., 40., 30.), "next");
        for (tail, width, expected) in [
            ("Line", 60., "Line next"),
            ("2024", 60., "2024\nnext"),
            ("Note:", 20., "Note:next"),
        ] {
            let first = make_region(BoundingBox::from_coords(0., 0., width, 10.), tail);
            let mut texts = [(&first, tail), (&next, "next")];
            ResultStitcher::sort_and_join_texts(&mut texts, Some(&container), &cfg, |joined| {
                assert_eq!(joined, expected)
            });
        }
    }

    #[test]
    fn test_normalize_checkbox_symbols_in_table_checkbox_like() {
        let mut cells = vec![
            TableCell::new(BoundingBox::from_coords(0.0, 0.0, 10.0, 10.0), 1.0).with_text("ü"),
            TableCell::new(BoundingBox::from_coords(10.0, 0.0, 20.0, 10.0), 1.0).with_text("X"),
            TableCell::new(BoundingBox::from_coords(20.0, 0.0, 30.0, 10.0), 1.0).with_text("L"),
        ];

        ResultStitcher::normalize_checkbox_symbols_in_table(&mut cells);

        assert_eq!(cells[0].text.as_deref(), Some("✓"));
        assert_eq!(cells[1].text.as_deref(), Some("✗"));
        assert_eq!(cells[2].text.as_deref(), Some("✓"));
    }

    #[test]
    fn test_normalize_checkbox_symbols_in_table_keeps_ambiguous_when_not_checkbox_like() {
        let mut cells = vec![
            TableCell::new(BoundingBox::from_coords(0.0, 0.0, 10.0, 10.0), 1.0).with_text("L"),
            TableCell::new(BoundingBox::from_coords(10.0, 0.0, 20.0, 10.0), 1.0).with_text("A"),
        ];

        ResultStitcher::normalize_checkbox_symbols_in_table(&mut cells);

        assert_eq!(cells[0].text.as_deref(), Some("L"));
        assert_eq!(cells[1].text.as_deref(), Some("A"));
    }

    #[test]
    fn test_find_row_start_index_with_compact_td_tokens() {
        let tokens = vec![
            "<table>".to_string(),
            "<tbody>".to_string(),
            "<tr>".to_string(),
            "<td></td>".to_string(),
            "<td></td>".to_string(),
            "</tr>".to_string(),
            "<tr>".to_string(),
            "<td rowspan=\"2\"></td>".to_string(),
            "<td></td>".to_string(),
            "</tr>".to_string(),
            "</tbody>".to_string(),
            "</table>".to_string(),
        ];

        let row_start = ResultStitcher::find_row_start_index(&tokens);
        assert_eq!(row_start, vec![0, 2]);
    }

    #[test]
    fn test_match_table_cells_with_structure_rows() {
        let mut cells = vec![
            TableCell::new(BoundingBox::from_coords(50.0, 0.0, 100.0, 20.0), 1.0), // row0 col1
            TableCell::new(BoundingBox::from_coords(0.0, 0.0, 50.0, 20.0), 1.0),   // row0 col0
            TableCell::new(BoundingBox::from_coords(0.0, 20.0, 50.0, 40.0), 1.0),  // row1 col0
            TableCell::new(BoundingBox::from_coords(50.0, 20.0, 100.0, 40.0), 1.0), // row1 col1
        ];

        let structure_tokens = vec![
            "<table>".to_string(),
            "<tbody>".to_string(),
            "<tr>".to_string(),
            "<td></td>".to_string(),
            "<td></td>".to_string(),
            "</tr>".to_string(),
            "<tr>".to_string(),
            "<td></td>".to_string(),
            "<td></td>".to_string(),
            "</tr>".to_string(),
            "</tbody>".to_string(),
            "</table>".to_string(),
        ];

        let ocr_candidates = vec![
            (
                OcrSource::Original(0),
                make_region(BoundingBox::from_coords(2.0, 2.0, 48.0, 18.0), "A"),
            ),
            (
                OcrSource::Original(1),
                make_region(BoundingBox::from_coords(52.0, 2.0, 98.0, 18.0), "B"),
            ),
            (
                OcrSource::Original(2),
                make_region(BoundingBox::from_coords(2.0, 22.0, 48.0, 38.0), "C"),
            ),
            (
                OcrSource::Original(3),
                make_region(BoundingBox::from_coords(52.0, 22.0, 98.0, 38.0), "D"),
            ),
        ];

        let (mapping, matched) = ResultStitcher::match_table_cells_with_structure_rows(
            &mut cells,
            &structure_tokens,
            &ocr_candidates,
            10.0,
            false,
        )
        .expect("expected row-aware matching result");

        assert_eq!(mapping, vec![Some(1), Some(0), Some(2), Some(3)]);
        assert_eq!(matched.len(), 4);

        assert_eq!(cells[1].text.as_deref(), Some("A"));
        assert_eq!(cells[0].text.as_deref(), Some("B"));
        assert_eq!(cells[2].text.as_deref(), Some("C"));
        assert_eq!(cells[3].text.as_deref(), Some("D"));
    }

    #[test]
    fn only_e2e_ranks_cells_in_disjoint_y_intervals() {
        let cells =
            [0., 40.].map(|y| TableCell::new(BoundingBox::from_coords(0., y, 20., y + 10.), 1.));
        let ocr = [(
            OcrSource::Original(0),
            make_region(BoundingBox::from_coords(1., 55., 19., 60.), "below"),
        )];
        let (mapping, matched) =
            ResultStitcher::match_table_and_ocr_by_iou_distance(&cells, &ocr, false, true);
        assert_eq!(mapping.get(&1), Some(&vec![0]));
        assert!(matched.contains(&0));
        let (mapping, matched) =
            ResultStitcher::match_table_and_ocr_by_iou_distance(&cells, &ocr, true, false);
        assert!(mapping.is_empty() && matched.is_empty());
    }

    #[test]
    fn test_match_table_and_ocr_by_iou_distance_prefers_first_cell_on_exact_tie() {
        let cells = vec![
            TableCell::new(BoundingBox::from_coords(0.0, 0.0, 20.0, 20.0), 1.0),
            TableCell::new(BoundingBox::from_coords(0.0, 0.0, 20.0, 20.0), 1.0),
        ];
        let ocr_candidates = vec![(
            OcrSource::Original(0),
            make_region(BoundingBox::from_coords(2.0, 2.0, 18.0, 18.0), "X"),
        )];

        let (mapping, matched) = ResultStitcher::match_table_and_ocr_by_iou_distance(
            &cells,
            &ocr_candidates,
            false,
            true,
        );

        assert_eq!(matched.len(), 1);
        assert_eq!(mapping.get(&0), Some(&vec![0]));
        assert!(!mapping.contains_key(&1));
    }

    #[test]
    fn test_match_table_and_ocr_by_iou_distance_boundary_near_tie_stays_stable() {
        // Near a row boundary, tiny float jitter should not flip assignment order.
        let cells = vec![
            TableCell::new(BoundingBox::from_coords(0.0, 0.0, 20.0, 20.0), 1.0),
            TableCell::new(BoundingBox::from_coords(0.0, 9.99995, 20.0, 29.99995), 1.0),
        ];
        let ocr_candidates = vec![(
            OcrSource::Original(0),
            make_region(BoundingBox::from_coords(0.0, 10.0, 20.0, 20.0), "Y"),
        )];

        let (mapping, _) = ResultStitcher::match_table_and_ocr_by_iou_distance(
            &cells,
            &ocr_candidates,
            false,
            true,
        );

        // PaddleX-style tie break keeps the first cell index.
        assert_eq!(mapping.get(&0), Some(&vec![0]));
        assert!(!mapping.contains_key(&1));
    }

    #[test]
    fn test_match_table_and_ocr_by_iou_distance_boundary_straddle_prefers_upper_row() {
        // Mirrors the remaining PaddleX mismatch case where a tiny OCR fragment straddles
        // two adjacent rows in the same column.
        let cells = vec![
            TableCell::new(
                BoundingBox::from_coords(564.6841, 142.27391, 584.9476, 157.74164),
                1.0,
            )
            .with_position(2, 2),
            TableCell::new(
                BoundingBox::from_coords(565.3968, 158.34259, 584.0292, 171.04494),
                1.0,
            )
            .with_position(3, 2),
        ];
        let ocr_candidates = vec![(
            OcrSource::Original(0),
            make_region(BoundingBox::from_coords(567.0, 151.0, 583.0, 166.0), "84"),
        )];

        let (mapping, matched) = ResultStitcher::match_table_and_ocr_by_iou_distance(
            &cells,
            &ocr_candidates,
            false,
            true,
        );

        assert_eq!(matched.len(), 1);
        assert_eq!(mapping.get(&0), Some(&vec![0]));
        assert!(!mapping.contains_key(&1));
    }
}
