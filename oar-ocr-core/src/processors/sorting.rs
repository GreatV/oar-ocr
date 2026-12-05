//! Text box sorting utilities for OCR.
//!
//! This module provides sorting algorithms for detected text boxes to establish
//! reading order, following the standard approach of sorting from top to bottom,
//! left to right.
//!
//! ## Algorithms
//!
//! - **Simple sorting**: Basic top-to-bottom, left-to-right sorting
//! - **XY-cut sorting**: Recursive projection-based sorting (PP-StructureV3 compatible)
//!
//! ## XY-cut Algorithm
//!
//! The XY-cut algorithm recursively divides the page by projecting bounding boxes
//! onto the X and Y axes, finding gaps in the projection, and recursively sorting
//! each partition. This produces a more accurate reading order for complex layouts
//! like multi-column documents.

use crate::processors::BoundingBox;

/// Sort quad boxes (4-point bounding boxes) in reading order.
///
/// The boxes are sorted from top to bottom, left to right. Boxes on the same
/// horizontal line (within a threshold of 10 pixels) are sorted by their x-coordinate.
///
/// This follows standard quad box sorting implementation.
///
/// # Arguments
///
/// * `boxes` - Slice of bounding boxes to sort
///
/// # Returns
///
/// A vector of sorted bounding boxes
pub fn sort_quad_boxes(boxes: &[BoundingBox]) -> Vec<BoundingBox> {
    quad_box_order(boxes)
        .into_iter()
        .map(|i| boxes[i].clone())
        .collect()
}

/// Return indices in the same reading order as `sort_quad_boxes`.
pub fn quad_box_order(boxes: &[BoundingBox]) -> Vec<usize> {
    let mut sorted: Vec<_> = (0..boxes.len()).collect();

    // Sort by y-coordinate first (top-left point), then by x-coordinate
    sorted.sort_by(|&i, &j| {
        let (a, b) = (&boxes[i], &boxes[j]);
        let a_y = a.y_min();
        let a_x = a.x_min();
        let b_y = b.y_min();
        let b_x = b.x_min();

        // Primary sort: y-coordinate
        match a_y.partial_cmp(&b_y) {
            Some(std::cmp::Ordering::Equal) => {
                // Secondary sort: x-coordinate
                a_x.partial_cmp(&b_x).unwrap_or(std::cmp::Ordering::Equal)
            }
            other => other.unwrap_or(std::cmp::Ordering::Equal),
        }
    });

    // Bubble sort to handle boxes on the same line
    // If two adjacent boxes have y-coordinates within 10 pixels and the lower one
    // has a smaller x-coordinate, swap them
    let num_boxes = sorted.len();
    for i in 0..num_boxes.saturating_sub(1) {
        for j in (0..=i).rev() {
            if j + 1 >= sorted.len() {
                break;
            }

            let curr_y = boxes[sorted[j]].y_min();
            let next_y = boxes[sorted[j + 1]].y_min();
            let curr_x = boxes[sorted[j]].x_min();
            let next_x = boxes[sorted[j + 1]].x_min();

            // Check if boxes are on the same horizontal line (within 10 pixels)
            if (next_y - curr_y).abs() < 10.0 && next_x < curr_x {
                sorted.swap(j, j + 1);
            } else {
                break;
            }
        }
    }

    sorted
}

// XY-cut Algorithm Implementation (PP-StructureV3 compatible)

/// Direction for XY-cut sorting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDirection {
    /// Horizontal direction (left-to-right reading order)
    Horizontal,
    /// Vertical direction (top-to-bottom reading order)
    Vertical,
}

/// Sort bounding boxes using the XY-cut algorithm.
///
/// The XY-cut algorithm recursively divides the page by projecting bounding boxes
/// onto axes, finding gaps in the projection, and sorting each partition.
/// This produces accurate reading order for complex multi-column layouts.
///
/// Follows the PP-StructureV3 `sort_by_xycut` implementation.
///
/// # Arguments
///
/// * `boxes` - Slice of bounding boxes to sort
/// * `direction` - Initial cut direction (Vertical for Y-first, Horizontal for X-first)
/// * `min_gap` - Minimum gap width to consider a separation (default: 1)
///
/// # Returns
///
/// Indices representing the sorted order of input boxes
///
/// # Example
///
/// ```
/// use oar_ocr_core::processors::{BoundingBox, SortDirection, sort_by_xycut};
///
/// let boxes = vec![
///     BoundingBox::from_coords(10.0, 10.0, 50.0, 30.0),
///     BoundingBox::from_coords(60.0, 10.0, 100.0, 30.0),
///     BoundingBox::from_coords(10.0, 40.0, 100.0, 60.0),
/// ];
/// let sorted_indices = sort_by_xycut(&boxes, SortDirection::Vertical, 1);
/// ```
pub fn sort_by_xycut(boxes: &[BoundingBox], direction: SortDirection, min_gap: i32) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }

    // Convert boxes to non-negative integer coordinates for projection.
    let int_boxes: Vec<[i32; 4]> = boxes
        .iter()
        .map(|b| {
            [
                b.x_min().max(0.0) as i32,
                b.y_min().max(0.0) as i32,
                b.x_max().max(0.0) as i32,
                b.y_max().max(0.0) as i32,
            ]
        })
        .collect();

    let indices: Vec<usize> = (0..boxes.len()).collect();
    let mut result = Vec::new();

    match direction {
        SortDirection::Vertical => {
            recursive_yx_cut(&int_boxes, &indices, &mut result, min_gap);
        }
        SortDirection::Horizontal => {
            recursive_xy_cut(&int_boxes, &indices, &mut result, min_gap);
        }
    }

    result
}

/// Generate a 1D projection histogram from bounding boxes along a specified axis.
///
/// # Arguments
///
/// * `boxes` - Array of bounding boxes as `[x_min, y_min, x_max, y_max]`
/// * `axis` - 0 for X-axis projection, 1 for Y-axis projection
///
/// # Returns
///
/// A 1D vector representing the projection histogram
pub(crate) fn projection_by_bboxes(boxes: &[[i32; 4]], axis: usize) -> Vec<i32> {
    assert!(axis <= 1, "axis must be 0 or 1");

    if boxes.is_empty() {
        return Vec::new();
    }

    // Find the maximum coordinate
    let max_length = boxes
        .iter()
        .map(|b| b[axis + 2].unsigned_abs() as usize)
        .max()
        .unwrap_or(0);

    // Cap projection histogram length so corrupt huge coordinates cannot OOM.
    const MAX_PROJECTION_LEN: usize = 1_000_000;
    if max_length == 0 || max_length > MAX_PROJECTION_LEN {
        return Vec::new();
    }

    let mut projection = vec![0i32; max_length + 1];

    // Mark interval endpoints, then accumulate once instead of walking every
    // box's span. Keep the original endpoint conversion and clipping: reversed
    // boxes can extend past the length derived from their original end coordinate.
    for b in boxes {
        let start = b[axis].unsigned_abs() as usize;
        let end = b[axis + 2].unsigned_abs() as usize;
        let (start, end) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        let end = end.min(projection.len());
        if start < end {
            projection[start] += 1;
            if end < projection.len() {
                projection[end] -= 1;
            }
        }
    }

    let mut count = 0;
    for value in &mut projection {
        count += *value;
        *value = count;
    }

    projection
}

/// Split the projection profile into segments based on gaps.
///
/// # Arguments
///
/// * `arr_values` - 1D array representing the projection profile
/// * `min_value` - Minimum value threshold to consider significant
/// * `min_gap` - Minimum gap width to consider a separation
///
/// # Returns
///
/// Optional tuple of (segment_starts, segment_ends)
pub(crate) fn split_projection_profile(
    arr_values: &[i32],
    min_value: i32,
    min_gap: i32,
) -> Option<(Vec<usize>, Vec<usize>)> {
    // Find indices where the projection exceeds the minimum value
    let significant_indices: Vec<usize> = arr_values
        .iter()
        .enumerate()
        .filter(|(_, val)| **val > min_value)
        .map(|(idx, _)| idx)
        .collect();

    if significant_indices.is_empty() {
        return None;
    }

    // Calculate gaps between significant indices
    let mut segment_starts = Vec::new();
    let mut segment_ends = Vec::new();

    segment_starts.push(significant_indices[0]);

    for i in 1..significant_indices.len() {
        let gap = (significant_indices[i] - significant_indices[i - 1]) as i32;
        if gap > min_gap {
            segment_ends.push(significant_indices[i - 1] + 1);
            segment_starts.push(significant_indices[i]);
        }
    }

    segment_ends.push(significant_indices[significant_indices.len() - 1] + 1);

    Some((segment_starts, segment_ends))
}

/// Recursively sort boxes using Y-axis first, then X-axis (YX-cut).
///
/// This is the preferred order for vertical reading direction (top-to-bottom).
fn recursive_yx_cut(boxes: &[[i32; 4]], indices: &[usize], result: &mut Vec<usize>, min_gap: i32) {
    if boxes.is_empty() || indices.is_empty() {
        return;
    }

    // Sort by y_min for Y-axis projection
    let mut y_sorted: Vec<(usize, &[i32; 4], usize)> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| (i, b, indices[i]))
        .collect();
    y_sorted.sort_by_key(|(_, b, _)| b[1]);

    let y_sorted_boxes: Vec<[i32; 4]> = y_sorted.iter().map(|(_, b, _)| **b).collect();
    let y_sorted_indices: Vec<usize> = y_sorted.iter().map(|(_, _, idx)| *idx).collect();

    // Perform Y-axis projection
    let y_projection = projection_by_bboxes(&y_sorted_boxes, 1);
    let y_intervals = split_projection_profile(&y_projection, 0, 1);

    let Some((y_starts, y_ends)) = y_intervals else {
        result.extend(y_sorted_indices);
        return;
    };

    let mut assigned = vec![false; y_sorted_boxes.len()];

    // Process each segment defined by Y-axis projection
    for (y_start, y_end) in y_starts.iter().zip(y_ends.iter()) {
        // Select boxes within the current y interval
        let mut y_chunk: Vec<(usize, [i32; 4])> = Vec::new();
        for (i, b) in y_sorted_boxes.iter().enumerate() {
            let y_min = b[1].unsigned_abs() as usize;
            if y_min >= *y_start && y_min < *y_end {
                assigned[i] = true;
                y_chunk.push((y_sorted_indices[i], *b));
            }
        }

        if y_chunk.is_empty() {
            continue;
        }

        // Sort by x_min for X-axis projection
        let mut x_sorted = y_chunk.clone();
        x_sorted.sort_by_key(|(_, b)| b[0]);

        let x_sorted_boxes: Vec<[i32; 4]> = x_sorted.iter().map(|(_, b)| *b).collect();
        let x_sorted_indices: Vec<usize> = x_sorted.iter().map(|(idx, _)| *idx).collect();

        // Perform X-axis projection
        let x_projection = projection_by_bboxes(&x_sorted_boxes, 0);
        let x_intervals = split_projection_profile(&x_projection, 0, min_gap);

        let Some((x_starts, x_ends)) = x_intervals else {
            result.extend(x_sorted_indices);
            continue;
        };

        // If X-axis cannot be further segmented, add current indices to results
        if x_starts.len() == 1 {
            result.extend(x_sorted_indices);
            continue;
        }

        let mut x_assigned = vec![false; x_sorted_boxes.len()];

        // Recursively process each segment defined by X-axis projection
        for (x_start, x_end) in x_starts.iter().zip(x_ends.iter()) {
            let mut x_chunk_boxes = Vec::new();
            let mut x_chunk_indices = Vec::new();
            for (i, b) in x_sorted_boxes.iter().enumerate() {
                let x_min = b[0].unsigned_abs() as usize;
                if x_min >= *x_start && x_min < *x_end {
                    x_assigned[i] = true;
                    x_chunk_boxes.push(*b);
                    x_chunk_indices.push(x_sorted_indices[i]);
                }
            }

            recursive_yx_cut(&x_chunk_boxes, &x_chunk_indices, result, min_gap);
        }

        for (i, was_assigned) in x_assigned.into_iter().enumerate() {
            if !was_assigned {
                result.push(x_sorted_indices[i]);
            }
        }
    }

    for (i, was_assigned) in assigned.into_iter().enumerate() {
        if !was_assigned {
            result.push(y_sorted_indices[i]);
        }
    }
}

/// Recursively sort boxes using X-axis first, then Y-axis (XY-cut).
///
/// This is the preferred order for horizontal reading direction (left-to-right).
fn recursive_xy_cut(boxes: &[[i32; 4]], indices: &[usize], result: &mut Vec<usize>, min_gap: i32) {
    if boxes.is_empty() || indices.is_empty() {
        return;
    }

    // Sort by x_min for X-axis projection
    let mut x_sorted: Vec<(usize, &[i32; 4], usize)> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| (i, b, indices[i]))
        .collect();
    x_sorted.sort_by_key(|(_, b, _)| b[0]);

    let x_sorted_boxes: Vec<[i32; 4]> = x_sorted.iter().map(|(_, b, _)| **b).collect();
    let x_sorted_indices: Vec<usize> = x_sorted.iter().map(|(_, _, idx)| *idx).collect();

    // Perform X-axis projection
    let x_projection = projection_by_bboxes(&x_sorted_boxes, 0);
    let x_intervals = split_projection_profile(&x_projection, 0, 1);

    let Some((x_starts, x_ends)) = x_intervals else {
        result.extend(x_sorted_indices);
        return;
    };

    let mut assigned = vec![false; x_sorted_boxes.len()];

    // Process each segment defined by X-axis projection
    for (x_start, x_end) in x_starts.iter().zip(x_ends.iter()) {
        // Select boxes within the current x interval
        let mut x_chunk: Vec<(usize, [i32; 4])> = Vec::new();
        for (i, b) in x_sorted_boxes.iter().enumerate() {
            let x_min = b[0].unsigned_abs() as usize;
            if x_min >= *x_start && x_min < *x_end {
                assigned[i] = true;
                x_chunk.push((x_sorted_indices[i], *b));
            }
        }

        if x_chunk.is_empty() {
            continue;
        }

        // Sort by y_min for Y-axis projection
        let mut y_sorted = x_chunk.clone();
        y_sorted.sort_by_key(|(_, b)| b[1]);

        let y_sorted_boxes: Vec<[i32; 4]> = y_sorted.iter().map(|(_, b)| *b).collect();
        let y_sorted_indices: Vec<usize> = y_sorted.iter().map(|(idx, _)| *idx).collect();

        // Perform Y-axis projection
        let y_projection = projection_by_bboxes(&y_sorted_boxes, 1);
        let y_intervals = split_projection_profile(&y_projection, 0, min_gap);

        let Some((y_starts, y_ends)) = y_intervals else {
            result.extend(y_sorted_indices);
            continue;
        };

        // If Y-axis cannot be further segmented, add current indices to results
        if y_starts.len() == 1 {
            result.extend(y_sorted_indices);
            continue;
        }

        let mut y_assigned = vec![false; y_sorted_boxes.len()];

        // Recursively process each segment defined by Y-axis projection
        for (y_start, y_end) in y_starts.iter().zip(y_ends.iter()) {
            let mut y_chunk_boxes = Vec::new();
            let mut y_chunk_indices = Vec::new();
            for (i, b) in y_sorted_boxes.iter().enumerate() {
                let y_min = b[1].unsigned_abs() as usize;
                if y_min >= *y_start && y_min < *y_end {
                    y_assigned[i] = true;
                    y_chunk_boxes.push(*b);
                    y_chunk_indices.push(y_sorted_indices[i]);
                }
            }

            recursive_xy_cut(&y_chunk_boxes, &y_chunk_indices, result, min_gap);
        }

        for (i, was_assigned) in y_assigned.into_iter().enumerate() {
            if !was_assigned {
                result.push(y_sorted_indices[i]);
            }
        }
    }

    for (i, was_assigned) in assigned.into_iter().enumerate() {
        if !was_assigned {
            result.push(x_sorted_indices[i]);
        }
    }
}

/// Calculates the overlap ratio of box a covered by box b.
/// Returns intersection_area / area_a
pub fn calculate_overlap_ratio(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let x1 = a.x_min().max(b.x_min());
    let y1 = a.y_min().max(b.y_min());
    let x2 = a.x_max().min(b.x_max());
    let y2 = a.y_max().min(b.y_max());

    let intersection_width = (x2 - x1).max(0.0);
    let intersection_height = (y2 - y1).max(0.0);
    let intersection_area = intersection_width * intersection_height;

    let area_a = (a.x_max() - a.x_min()) * (a.y_max() - a.y_min());

    if area_a > 0.0 {
        intersection_area / area_a
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sort_quad_boxes_vertical() {
        // Create boxes at different vertical positions
        let box1 = BoundingBox::from_coords(10.0, 50.0, 50.0, 70.0); // bottom
        let box2 = BoundingBox::from_coords(10.0, 10.0, 50.0, 30.0); // top
        let box3 = BoundingBox::from_coords(10.0, 30.0, 50.0, 50.0); // middle

        let boxes = vec![box1, box2, box3];
        let sorted = sort_quad_boxes(&boxes);

        assert_eq!(sorted[0].y_min(), 10.0); // top box first
        assert_eq!(sorted[1].y_min(), 30.0); // middle box second
        assert_eq!(sorted[2].y_min(), 50.0); // bottom box third
    }

    #[test]
    fn test_sort_quad_boxes_same_line() {
        // Create boxes on the same horizontal line
        let box1 = BoundingBox::from_coords(60.0, 10.0, 100.0, 30.0); // right
        let box2 = BoundingBox::from_coords(10.0, 12.0, 50.0, 32.0); // left (y within 10px)

        let boxes = vec![box1, box2];
        let sorted = sort_quad_boxes(&boxes);

        // Left box should come first
        assert!(sorted[0].x_min() < sorted[1].x_min());
    }

    #[test]
    fn test_sort_quad_boxes_mixed() {
        // Create boxes with mixed positions
        let box1 = BoundingBox::from_coords(60.0, 10.0, 100.0, 30.0); // top-right
        let box2 = BoundingBox::from_coords(10.0, 11.0, 50.0, 31.0); // top-left (same line)
        let box3 = BoundingBox::from_coords(10.0, 50.0, 50.0, 70.0); // bottom-left
        let box4 = BoundingBox::from_coords(60.0, 52.0, 100.0, 72.0); // bottom-right

        let boxes = vec![box1.clone(), box2.clone(), box3.clone(), box4.clone()];
        let sorted = sort_quad_boxes(&boxes);

        // Expected order: box2 (top-left), box1 (top-right), box3 (bottom-left), box4 (bottom-right)
        assert!(sorted[0].x_min() < sorted[1].x_min()); // top line: left before right
        assert!(sorted[0].y_min() < sorted[2].y_min()); // top before bottom
        assert!(sorted[2].x_min() < sorted[3].x_min()); // bottom line: left before right
    }

    #[test]
    fn test_sort_empty_boxes() {
        let boxes: Vec<BoundingBox> = Vec::new();
        let sorted = sort_quad_boxes(&boxes);
        assert!(sorted.is_empty());
    }

    // XY-cut algorithm tests

    #[test]
    fn test_xycut_single_column() {
        // Single column layout - boxes stacked vertically
        let boxes = vec![
            BoundingBox::from_coords(10.0, 10.0, 100.0, 30.0), // top
            BoundingBox::from_coords(10.0, 40.0, 100.0, 60.0), // middle
            BoundingBox::from_coords(10.0, 70.0, 100.0, 90.0), // bottom
        ];

        let sorted_indices = sort_by_xycut(&boxes, SortDirection::Vertical, 1);

        // Should maintain top-to-bottom order
        assert_eq!(sorted_indices.len(), 3);
        // First box should be the top one (index 0)
        assert_eq!(sorted_indices[0], 0);
        // Second box should be middle one (index 1)
        assert_eq!(sorted_indices[1], 1);
        // Third box should be bottom one (index 2)
        assert_eq!(sorted_indices[2], 2);
    }

    #[test]
    fn test_xycut_two_columns() {
        // Two-column layout with clear separation
        let boxes = vec![
            BoundingBox::from_coords(10.0, 10.0, 45.0, 30.0), // left-col, row 1
            BoundingBox::from_coords(55.0, 10.0, 90.0, 30.0), // right-col, row 1
            BoundingBox::from_coords(10.0, 40.0, 45.0, 60.0), // left-col, row 2
            BoundingBox::from_coords(55.0, 40.0, 90.0, 60.0), // right-col, row 2
        ];

        let sorted_indices = sort_by_xycut(&boxes, SortDirection::Vertical, 1);

        // With YX-cut (Vertical direction), should read left column first, then right
        // Expected order: left-col-row1, left-col-row2, right-col-row1, right-col-row2
        assert_eq!(sorted_indices.len(), 4);
    }

    #[test]
    fn test_xycut_empty_boxes() {
        let boxes: Vec<BoundingBox> = Vec::new();
        let sorted_indices = sort_by_xycut(&boxes, SortDirection::Vertical, 1);
        assert!(sorted_indices.is_empty());
    }

    #[test]
    fn projection_matches_span_loop_at_boundaries() {
        fn reference(boxes: &[[i32; 4]], axis: usize) -> Vec<i32> {
            let max_length = boxes
                .iter()
                .map(|b| b[axis + 2].unsigned_abs() as usize)
                .max()
                .unwrap_or(0);
            if max_length == 0 {
                return Vec::new();
            }
            let mut projection = vec![0; max_length + 1];
            for b in boxes {
                let start = b[axis].unsigned_abs() as usize;
                let end = b[axis + 2].unsigned_abs() as usize;
                let (start, end) = if start <= end {
                    (start, end)
                } else {
                    (end, start)
                };
                for i in start..end.min(projection.len()) {
                    projection[i] += 1;
                }
            }
            projection
        }

        let cases = [
            vec![],
            vec![[0; 4]],
            vec![[9, -13, 0, 0]], // Zero original ends still produce no histogram.
            vec![[10, 0, 20, 10], [15, 0, 25, 10]],
            vec![
                [8, 9, 2, 3],
                [-5, -7, -2, -4],
                [4, 6, 4, 6],
                [-3, 4, 3, -4],
                [100, -100, 6, -6],
                [i32::MIN, i32::MIN, 2, 3],
                [i32::MAX, i32::MAX, 1, 1],
            ],
        ];
        for boxes in cases {
            for axis in 0..2 {
                assert_eq!(
                    projection_by_bboxes(&boxes, axis),
                    reference(&boxes, axis),
                    "axis {axis}, boxes {boxes:?}"
                );
            }
        }
    }

    #[test]
    fn test_split_projection_profile() {
        // Profile with a gap
        let profile = vec![1, 1, 0, 0, 0, 1, 1];
        let result = split_projection_profile(&profile, 0, 1);

        assert!(result.is_some());
        let Some((starts, ends)) = result else {
            panic!("expected split_projection_profile to return Some");
        };
        assert_eq!(starts.len(), 2);
        assert_eq!(ends.len(), 2);
    }

    #[test]
    fn xycut_preserves_negative_degenerate_and_huge_boxes() {
        let boxes = vec![
            BoundingBox::from_coords(-5.0, -3.0, 40.0, 20.0),
            BoundingBox::from_coords(10.0, 50.0, 10.0, 50.0), // degenerate 0x0
            BoundingBox::from_coords(10.0, 80.0, 60.0, 100.0),
        ];
        for dir in [SortDirection::Vertical, SortDirection::Horizontal] {
            let mut order = sort_by_xycut(&boxes, dir, 1);
            order.sort_unstable();
            assert_eq!(order, vec![0, 1, 2]);
        }

        // Huge coordinate must not OOM; returns all box indices.
        let huge = vec![
            BoundingBox::from_coords(0.0, 0.0, 2_000_000.0, 10.0),
            BoundingBox::from_coords(0.0, 20.0, 100.0, 40.0),
        ];
        let mut order = sort_by_xycut(&huge, SortDirection::Vertical, 1);
        order.sort_unstable();
        assert_eq!(order, vec![0, 1]);
    }
}
