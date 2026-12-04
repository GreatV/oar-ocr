//! Grid-projection signals for LayoutNet.
//!
//! LayoutNet was trained on text items that LiteParse had already projected onto a page grid: items are grouped into lines and blocks, items sharing a left, right or centre edge form anchor groups, and each item records its block, the size of its anchor groups, the edge it snaps to and whether its block is flowing prose. This module computes those signals. Adapted from LiteParse's `projection.rs` (Apache-2.0). See `processors/NOTICE`.
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default)]
pub struct TextItem {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub rotation: f32,
    pub font_size: f32,
    pub ocr_faint: bool,
}

#[derive(Debug)]
pub struct ProjectedTextItem {
    pub item: TextItem,
    pub is_margin_line_number: bool,
    pub rotated: bool,
    pub d: f32,
    pub orig_x: f32,
    pub orig_y: f32,
    pub orig_width: f32,
    pub orig_height: f32,
}

pub type AnchorMap = HashMap<i32, Vec<(usize, usize)>>;

// Flowing text detection constants
const FLOWING_MAX_TOTAL_ANCHORS: usize = 4;
const FLOWING_MAX_LEFT_ANCHORS: usize = 3;
const FLOWING_MIN_LINES: usize = 3;
const FLOWING_WIDE_LINE_RATIO: f32 = 0.5;
const FLOWING_WIDE_LINE_THRESHOLD: f32 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapKind {
    Left,
    Right,
    Center,
}

type LineRange = std::ops::Range<usize>;

fn compute_median_textbox_size(items: &[ProjectedTextItem]) -> (f32, f32) {
    if items.is_empty() {
        return (0., 0.);
    }
    fn median(mut values: Vec<f32>) -> f32 {
        if values.is_empty() {
            return 1.;
        }
        values.sort_by(f32::total_cmp);
        let mid = values.len() / 2;
        if values.len().is_multiple_of(2) {
            (values[mid - 1] + values[mid]) / 2.
        } else {
            values[mid]
        }
    }
    let widths = items
        .iter()
        .filter_map(|p| {
            let n = p.item.text.chars().count();
            if p.item.width <= 0. || n == 0 {
                None
            } else {
                Some(p.item.width / n as f32)
            }
        })
        .collect();
    let heights = items
        .iter()
        .map(|p| p.item.height)
        .filter(|&h| h > 0.)
        .collect();
    (median(widths), median(heights))
}

fn canonical_rotation(rotation: f32) -> i32 {
    let r = rotation.rem_euclid(360.0);

    let nearest = (r / 90.).round() * 90.;
    if (r - nearest).abs() <= 2. {
        (nearest as i32) % 360
    } else {
        r.round() as i32
    }
}

/// Append `right` (the item to the right on the page) to `left` in reading order: after it for
/// a left-to-right pair, before it when the pair reads right to left (Hebrew / Arabic words
/// PDFium emitted as separate runs). Joining in x order reversed RTL word order.
fn join_in_reading_order(left: &mut String, right: &str, sep: &str) {
    if bidi::is_rtl_pieces([left.as_str(), right]) {
        let mut joined = right.trim_end().to_string();
        if !sep.is_empty() && !joined.is_empty() {
            joined.push_str(sep);
        }
        joined.push_str(left.trim_start());
        *left = joined;
    } else {
        if !sep.is_empty() && !left.ends_with(' ') {
            left.push_str(sep);
        }
        left.push_str(right);
    }
}

fn handle_rotation_reading_order(items: &mut [ProjectedTextItem], page_height: f32) {
    if !items
        .iter()
        .any(|b| canonical_rotation(b.item.rotation) != 0)
    {
        return;
    }

    // Group all items by rotation value.
    let mut groups_by_rotation: HashMap<i32, Vec<usize>> = HashMap::new();
    for (idx, bbox) in items.iter().enumerate() {
        let r = canonical_rotation(bbox.item.rotation);
        groups_by_rotation.entry(r).or_default().push(idx);
    }

    // For 90/270° groups, further split into spatially distinct clusters by y proximity.
    // This prevents e.g. top and bottom pin labels from being merged into one group.
    let mut bbox_groups: Vec<Vec<usize>> = Vec::new();
    for (rot, mut group) in groups_by_rotation {
        group.sort_by(|a, b| items[*a].item.y.total_cmp(&items[*b].item.y));
        if (rot == 90 || rot == 270) && group.len() > 1 {
            // Split when y gap between consecutive items exceeds a threshold
            let max_h = group
                .iter()
                .map(|idx| items[*idx].item.height)
                .fold(0.0f32, |a, b| a.max(b));
            let gap_threshold = max_h * 3.0;
            bbox_groups.extend(
                group
                    .chunk_by(|&a, &b| {
                        let previous = &items[a].item;
                        let gap = items[b].item.y - (previous.y + previous.height);
                        gap.partial_cmp(&gap_threshold) != Some(std::cmp::Ordering::Greater)
                    })
                    .map(<[usize]>::to_vec),
            );
        } else {
            bbox_groups.push(group);
        }
    }

    // Ties go to the topmost item, then to its original input index.
    let min_x = |group: &[usize]| {
        group
            .iter()
            .map(|&i| items[i].item.x)
            .fold(f32::INFINITY, f32::min)
    };
    bbox_groups.sort_by(|a, b| {
        min_x(a)
            .total_cmp(&min_x(b))
            .then_with(|| items[a[0]].item.y.total_cmp(&items[b[0]].item.y))
            .then_with(|| a[0].cmp(&b[0]))
    });
    for (group_idx, group) in bbox_groups.iter().enumerate() {
        let group_rotation = canonical_rotation(items[group[0]].item.rotation);
        if group_rotation != 90 && group_rotation != 270 {
            continue;
        }

        // Long-span guard: a rotated group whose screen-space extent along its
        // reading direction spans a large fraction of the page is almost
        // always sidebar/marginalia (page footers, signature stamps, vertical
        // disclaimers on legal/scanned docs) — never an inline label. Force the
        // separate-block branch so it doesn't get flattened onto body lines.
        //
        // For 90/270° text the reading direction is screen-vertical, so the
        // group's vertical screen span is the relevant axis.
        let group_min_y = group
            .iter()
            .map(|idx| items[*idx].item.y)
            .fold(f32::INFINITY, f32::min);
        let group_max_y = group
            .iter()
            .map(|idx| items[*idx].item.y + items[*idx].item.height)
            .fold(f32::NEG_INFINITY, f32::max);
        let group_vspan = (group_max_y - group_min_y).max(0.0);
        let long_span = page_height > 0.0 && group_vspan > page_height * 0.4;

        // Check if non-rotated/other-rotated items visually overlap or are near this group.
        // Use a proximity margin so rotated labels in diagrams (e.g. pin diagrams)
        // that are close to but don't strictly overlap non-rotated items are kept inline.
        let global_overlap = items.iter().any(|other| {
            let o = &other.item;
            canonical_rotation(o.rotation) != group_rotation
                && group.iter().any(|&i| {
                    let b = &items[i].item;
                    let margin = b.height.max(o.height);
                    b.x < o.x + o.width
                        && b.x + b.width > o.x
                        && b.y < o.y + o.height + margin
                        && b.y + b.height + margin > o.y
                })
        });

        if global_overlap && !long_span {
            let avg_cy = group
                .iter()
                .map(|&i| items[i].item.y + items[i].item.height / 2.)
                .sum::<f32>()
                / group.len() as f32;
            let avg_w =
                group.iter().map(|&i| items[i].item.width).sum::<f32>() / group.len() as f32;
            for &i in group {
                items[i].item.y = avg_cy - avg_w / 2.;
                items[i].item.height = avg_w;
                items[i].d = 0.;
            }
        } else {
            let group_max_x = group
                .iter()
                .map(|idx| items[*idx].item.x + items[*idx].item.width)
                .fold(f32::NEG_INFINITY, |acc, v| acc.max(v));

            let mut delta_y = 0.0f32;
            if group_idx != 0 {
                let previous_group = &bbox_groups[group_idx - 1];
                let previous_group_max_y = previous_group
                    .iter()
                    .map(|idx| items[*idx].item.y + items[*idx].item.height)
                    .fold(f32::NEG_INFINITY, |acc, v| acc.max(v));
                delta_y = previous_group_max_y + page_height;
            }

            for &i in group {
                let it = &mut items[i].item;
                let x = if group_rotation == 90 {
                    it.y
                } else {
                    group_max_y - it.y - it.height
                };
                it.y = it.x + delta_y;
                it.x = x.round();
                std::mem::swap(&mut it.width, &mut it.height);
            }

            // Push later groups just below the block. `delta_y` already includes
            // earlier pushes, so pushing by the block's absolute bottom compounds them.
            let block_bottom = delta_y + group_max_x;
            let later_top = bbox_groups[(group_idx + 1)..]
                .iter()
                .flatten()
                .map(|idx| items[*idx].item.y + items[*idx].d)
                .fold(f32::INFINITY, f32::min);
            let global_delta = if later_top.is_finite() {
                (block_bottom + page_height - later_top).max(0.0)
            } else {
                0.0
            };
            for other_group in &bbox_groups[(group_idx + 1)..] {
                for idx in other_group {
                    let rot = canonical_rotation(items[*idx].item.rotation);
                    if rot == 90 || rot == 270 {
                        items[*idx].d += global_delta;
                    } else {
                        items[*idx].item.y += global_delta;
                    }
                }
            }
        }
        for &i in group {
            items[i].item.rotation = 0.;
            items[i].rotated = true;
        }
    }

    for it in items
        .iter_mut()
        .filter(|it| canonical_rotation(it.item.rotation) == 180)
    {
        it.item.rotation = 0.;
        it.rotated = true;
    }
    items.sort_by(|a, b| a.item.y.total_cmp(&b.item.y));
}

/// One or two ASCII digits, optionally followed by an OCR "O", in the narrow central gutter.
fn is_gutter_number_candidate(item: &ProjectedTextItem, page_width: f32) -> bool {
    let center = item.item.x + item.item.width * 0.5;
    let text = item.item.text.trim();
    let digits = text.strip_suffix('O').unwrap_or(text).as_bytes();
    center > page_width * 0.5 - 5.0
        && center < page_width * 0.5 + 20.0
        && item.item.width < 15.0
        && (1..=2).contains(&digits.len())
        && digits.iter().all(u8::is_ascii_digit)
}

fn clean_projected_items(items: &mut Vec<ProjectedTextItem>) {
    // Isolated footers are never marked. A marked number survives only alongside other content.
    let content_rows: HashSet<_> = items
        .iter()
        .filter(|p| !p.is_margin_line_number)
        .map(|p| p.item.y.round() as i32)
        .collect();
    items.retain(|p| !p.is_margin_line_number || content_rows.contains(&(p.item.y.round() as i32)));
}

fn form_lines(
    items: &mut Vec<ProjectedTextItem>,
    median_width: f32,
    median_height: f32,
    page_width: f32,
    page_height: f32,
) -> Vec<Vec<ProjectedTextItem>> {
    // Y-tolerance for sorting: items within this threshold are considered same line
    let y_sort_tolerance: f32 = (median_height * 0.5).max(5.0);

    // A lone centered footer has the same shape as a gutter number. Require
    // a repeated column or text on both sides before marking it for removal.
    if page_width > 0.0 {
        // A real gutter line number is isolated on its baseline. An item that
        // abuts a neighbour is a fragment of a larger token, e.g. the "7" of a
        // table cell PDFium emits as "7" + ".7" (issue #465).
        /// Preserve the existing token-fragment guard: a quarter glyph height
        /// admits a tight join, and half a height restricts it to one baseline.
        /// The 0.5 pt overlap tolerance accommodates rounded box widths.
        fn abuts_neighbour(items: &[ProjectedTextItem], idx: usize) -> bool {
            let it = &items[idx].item;
            let max_gap = it.height * 0.25;
            items.iter().enumerate().any(|(j, other)| {
                if j == idx {
                    return false;
                }
                let o = &other.item;
                if (o.y - it.y).abs() > it.height * 0.5 {
                    return false;
                }
                let gap_right = o.x - (it.x + it.width);
                let gap_left = it.x - (o.x + o.width);
                (-0.5..=max_gap).contains(&gap_right) || (-0.5..=max_gap).contains(&gap_left)
            })
        }

        let margin_idxs: Vec<usize> = (0..items.len())
            .filter(|&i| {
                is_gutter_number_candidate(&items[i], page_width) && !abuts_neighbour(items, i)
            })
            .collect();
        for i in margin_idxs {
            if !isolated_numeric_footer(items, i, page_width, page_height) {
                items[i].is_margin_line_number = true;
            }
        }
    }

    // Sort by y then x. Snap y to a grid so items on the same visual line
    // get identical keys — this keeps the comparator transitive (total order).
    let snap_y = |y: f32| (y / y_sort_tolerance).round() as i64;
    items.sort_by(|a, b| {
        let ya = snap_y(a.item.y);
        let yb = snap_y(b.item.y);
        ya.cmp(&yb).then_with(|| a.item.x.total_cmp(&b.item.x))
    });

    fn can_merge(prev: &TextItem, cur: &TextItem) -> bool {
        (cur.y - prev.y).abs() <= 0.1
            && (cur.height - prev.height).abs() <= 0.1
            && (-0.5..0.1).contains(&(cur.x - (prev.x + prev.width)))
    }

    fn merge_bbox(prev: &ProjectedTextItem, cur: &ProjectedTextItem) -> (f32, f32, f32, f32) {
        let x1 = prev.item.x.min(cur.item.x);
        let y1 = prev.item.y.min(cur.item.y);
        let x2 = (prev.item.x + prev.item.width).max(cur.item.x + cur.item.width);
        let y2 = (prev.item.y + prev.item.height).max(cur.item.y + cur.item.height);
        (x1, y1, x2 - x1, y2 - y1)
    }

    fn merge_orig_bbox(prev: &mut ProjectedTextItem, cur: &ProjectedTextItem) {
        let x1 = prev.orig_x.min(cur.orig_x);
        let y1 = prev.orig_y.min(cur.orig_y);
        let x2 = (prev.orig_x + prev.orig_width).max(cur.orig_x + cur.orig_width);
        let y2 = (prev.orig_y + prev.orig_height).max(cur.orig_y + cur.orig_height);

        prev.orig_x = x1;
        prev.orig_y = y1;
        prev.orig_width = x2 - x1;
        prev.orig_height = y2 - y1;
    }

    let mut merged_items: Vec<ProjectedTextItem> = Vec::with_capacity(items.len());
    for cur in items.drain(..) {
        if let Some(prev) = merged_items.last_mut()
            && can_merge(&prev.item, &cur.item)
        {
            (prev.item.x, prev.item.y, prev.item.width, prev.item.height) = merge_bbox(prev, &cur);
            prev.item.text.push_str(&cur.item.text);
            merge_orig_bbox(prev, &cur);
        } else {
            merged_items.push(cur);
        }
    }

    *items = merged_items;

    // try to find the bounding box that forms a line and group items by line
    let mut lines: Vec<Vec<ProjectedTextItem>> = Vec::new();
    let mut current_line: Vec<ProjectedTextItem> = Vec::new();
    let mut current_line_min_y = f32::INFINITY;
    let mut current_line_max_y = f32::NEG_INFINITY;
    for item in items.drain(..) {
        if !current_line.is_empty() {
            let line_collide = current_line.iter().any(|p| {
                let right = (p.item.x + p.item.width).min(item.item.x + item.item.width);
                right - p.item.x.max(item.item.x) > 5.0_f32.max(median_width / 3.0)
            });
            let margin_mismatch =
                current_line.iter().any(|p| p.is_margin_line_number) != item.is_margin_line_number;
            let y_within_tolerance = item.rotated
                && (item.item.y - current_line_min_y).abs() < (median_height * 2.0).max(20.0);

            let proposed_min_y = current_line_min_y.min(item.item.y);
            let proposed_max_y = current_line_max_y.max(item.item.y + item.item.height);
            // Prevent staggered columns from growing the line beyond its smallest reliable height.
            let line_anchor_h = current_line
                .iter()
                .filter(|p| p.item.font_size > 1.5 || p.item.height < median_height)
                .map(|p| p.item.height)
                .fold(f32::INFINITY, f32::min);
            let too_tall_threshold = if line_anchor_h.is_finite() {
                (line_anchor_h * 1.8).max(median_height * 0.6)
            } else {
                median_height * 1.8
            };
            let too_tall = (proposed_max_y - proposed_min_y) > too_tall_threshold;

            if !line_collide
                && !margin_mismatch
                && !too_tall
                && (y_within_tolerance
                    || (item.item.y + item.item.height * 0.5 >= current_line_min_y
                        && item.item.y + item.item.height * 0.5 <= current_line_max_y)
                    || (item.item.y >= current_line_min_y && item.item.y <= current_line_max_y))
            {
                current_line_min_y = proposed_min_y;
                current_line_max_y = proposed_max_y;
                current_line.push(item);
                continue;
            }
            lines.push(std::mem::take(&mut current_line));
        }
        current_line_min_y = item.item.y;
        current_line_max_y = item.item.y + item.item.height;
        current_line.push(item);
    }

    if !current_line.is_empty() {
        lines.push(current_line);
    }

    // sort each line by x
    for line in lines.iter_mut() {
        line.sort_by(|a, b| a.item.x.total_cmp(&b.item.x));
    }

    // sort lines by y
    lines.sort_by(|a, b| a[0].item.y.total_cmp(&b[0].item.y));

    fn looks_like_table_number(text: &str) -> bool {
        // Strip trailing statistical-significance markers ("0.77**", "0.31 *")
        // so decorated correlation/p-value cells still count as numbers. Without
        // this, the `both_are_numbers` guard below misfires and two adjacent
        // stat cells get merged into one, destroying the table's column tracks.
        let trimmed = text
            .trim()
            .trim_end_matches(|c: char| c == '*' || c == '†' || c == '‡' || c.is_whitespace());
        if trimmed.chars().count() < 2 {
            return false;
        }

        let mut chars = trimmed.chars().peekable();
        if matches!(chars.peek(), Some('$')) {
            chars.next();
        }
        if matches!(chars.peek(), Some('-')) {
            chars.next();
        }

        let mut has_digit = false;
        let mut has_decimal = false;
        for c in chars {
            if c.is_ascii_digit() {
                has_digit = true;
            } else if c == ',' {
                continue;
            } else if c == '.' {
                if has_decimal {
                    return false;
                }
                has_decimal = true;
            } else if c == '%' {
                return has_digit && trimmed.ends_with('%');
            } else {
                return false;
            }
        }

        has_digit
    }

    for line in lines.iter_mut() {
        let mut merged_line: Vec<ProjectedTextItem> = Vec::with_capacity(line.len());
        for item in line.drain(..) {
            if let Some(prev) = merged_line.last_mut() {
                let both_are_numbers = looks_like_table_number(&prev.item.text)
                    && looks_like_table_number(&item.item.text);

                let delta_x = item.item.x - prev.item.x - prev.item.width;
                let y_compatible = (item.item.y - prev.item.y).abs() <= 1.5;
                let last = prev.item.text.chars().next_back();
                let mut next = item.item.text.chars();
                let first = next.next();
                // A contiguous decimal suffix belongs to the preceding numeric cell.
                let is_decimal_continuation = y_compatible
                    && (-2.0..=1.0).contains(&delta_x)
                    && last.is_some_and(|c| c.is_ascii_digit())
                    && first == Some('.')
                    && next.next().is_some_and(|c| c.is_ascii_digit());
                let alpha_alpha_gap = delta_x > 0.0
                    && last.is_some_and(char::is_alphabetic)
                    && first.is_some_and(char::is_alphabetic);
                let separator = if is_decimal_continuation
                    || (y_compatible && !both_are_numbers && !alpha_alpha_gap && delta_x <= 1.0)
                {
                    Some("")
                } else if y_compatible
                    && !both_are_numbers
                    && delta_x < prev.item.width / prev.item.text.chars().count().max(1) as f32
                {
                    Some(" ")
                } else {
                    None
                };
                if let Some(separator) = separator {
                    prev.item.width = item.item.x + item.item.width - prev.item.x;
                    join_in_reading_order(&mut prev.item.text, &item.item.text, separator);
                    merge_orig_bbox(prev, &item);
                    continue;
                }
            }

            merged_line.push(item);
        }

        *line = merged_line;
    }

    // Merge overlapping lines when there is no horizontal bbox overlap,
    // folding into an accumulator whose last line keeps absorbing successors.
    // Ribbon pages reach 10⁵+ lines, so this must stay linear: the x-sort of
    // a merged line is deferred until it stops absorbing (no check here
    // depends on item order) and its y-range is maintained incrementally.
    let y_range = |line: &[ProjectedTextItem]| -> (f32, f32) {
        line.iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |acc, v| {
                (acc.0.min(v.item.y), acc.1.max(v.item.y + v.item.height))
            })
    };
    let mut merged: Vec<Vec<ProjectedTextItem>> = Vec::with_capacity(lines.len());
    let mut prev_range = (f32::INFINITY, f32::NEG_INFINITY);
    let mut prev_absorbed = false;
    for mut current in lines {
        let (current_min_y, current_max_y) = y_range(&current);
        if let Some(previous) = merged.last_mut() {
            let (previous_min_y, previous_max_y) = prev_range;

            // Do the two lines overlap vertically?
            let lines_overlap = previous_max_y > current_min_y && previous_min_y < current_max_y;

            if lines_overlap {
                let bbox_overlap = current.iter().any(|bbox| {
                    previous.iter().any(|prev_bbox| {
                        (bbox.item.x >= prev_bbox.item.x
                            && bbox.item.x <= prev_bbox.item.x + prev_bbox.item.width)
                            || (prev_bbox.item.x >= bbox.item.x
                                && prev_bbox.item.x <= bbox.item.x + bbox.item.width)
                    })
                });

                if !bbox_overlap {
                    previous.append(&mut current);
                    prev_range = (
                        previous_min_y.min(current_min_y),
                        previous_max_y.max(current_max_y),
                    );
                    prev_absorbed = true;
                    continue;
                }
            }
            if prev_absorbed {
                previous.sort_by(|a, b| a.item.x.total_cmp(&b.item.x));
            }
        }
        merged.push(current);
        prev_range = (current_min_y, current_max_y);
        prev_absorbed = false;
    }
    if prev_absorbed && let Some(previous) = merged.last_mut() {
        previous.sort_by(|a, b| a.item.x.total_cmp(&b.item.x));
    }
    let lines = merged;

    // Insert blank lines for vertical gaps between lines. Gaps are measured
    // between consecutive content lines only; inserted blanks never
    // participate.
    let mut with_blanks: Vec<Vec<ProjectedTextItem>> = Vec::with_capacity(lines.len());
    let mut prev_metrics: Option<(f32, f32, f32)> = None;
    for line in lines {
        let cur_metrics = representative_line_metrics(&line, median_height);
        if let Some(prev_metrics) = prev_metrics {
            let y_delta = cur_metrics.0 - prev_metrics.1; // cur_top - prev_bottom
            let reference_height = median_height.max(prev_metrics.2.min(cur_metrics.2));

            if y_delta > reference_height {
                let num_blank = ((y_delta / reference_height).round() as usize).saturating_sub(1);
                for _ in 0..num_blank.clamp(1, 10) {
                    with_blanks.push(Vec::new());
                }
            }
        }
        prev_metrics = Some(cur_metrics);
        with_blanks.push(line);
    }

    with_blanks
}

/// Returns (top, bottom, height) for representative items in a line,
/// filtering out items much shorter than median height.
fn representative_line_metrics(
    line: &[ProjectedTextItem],
    global_median_height: f32,
) -> (f32, f32, f32) {
    if line.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let min_representative = global_median_height * 0.5;
    let has_representative = line.iter().any(|b| b.item.height >= min_representative);

    let (top, bottom) = line
        .iter()
        .filter(|b| !has_representative || b.item.height >= min_representative)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(top, bottom), b| {
            (top.min(b.item.y), bottom.max(b.item.y + b.item.height))
        });
    (top, bottom, bottom - top)
}

#[derive(Clone, Debug, Default)]
struct BoxMeta {
    left_anchor: Option<i32>,
    right_anchor: Option<i32>,
    snap: Option<SnapKind>,
    // Recorded only when projection signals are collected: which block the item sits in,
    // whether that block rendered as flowing prose, and how many items share each of its
    // anchors (0 = no anchor of that kind).
    block_idx: usize,
    flowing: bool,
    left_count: usize,
    right_count: usize,
    center_count: usize,
}

fn anchor_key(x: f32) -> i32 {
    (x * 4.0).round() as i32
}

fn anchor_to_x(key: i32) -> f32 {
    key as f32 / 4.0
}

fn merge_nearby_anchor_groups(collection: &mut HashMap<i32, Vec<(usize, usize)>>) {
    const MERGE_TOLERANCE: i32 = 8; // 2 units in quarter-point anchor key space

    let mut keys: Vec<_> = collection.keys().copied().collect();
    keys.sort_unstable();
    for (i, &anchor) in keys.iter().enumerate() {
        for &next in &keys[i + 1..] {
            let Some(current) = collection.get(&anchor) else {
                break;
            };
            if next.abs_diff(anchor) > MERGE_TOLERANCE as u32 {
                break;
            }
            let Some(neighbor) = collection.get(&next) else {
                continue;
            };
            let (keep, drop) = if neighbor.len() > current.len() {
                (next, anchor)
            } else {
                (anchor, next)
            };
            let members = collection.remove(&drop).unwrap();
            collection.get_mut(&keep).unwrap().extend(members);
            if drop == anchor {
                break;
            }
        }
    }
}

/// Segments page lines into blocks separated by double blank lines.
fn segment_blocks(lines: &[Vec<ProjectedTextItem>]) -> Vec<LineRange> {
    let mut blocks = Vec::new();
    let mut start = None;
    let mut blanks = 0;
    for (i, line) in lines.iter().enumerate() {
        if line.is_empty() {
            blanks += 1;
            if blanks == 2
                && let Some(s) = start.take()
            {
                blocks.push(s..i + 1);
            }
        } else {
            start.get_or_insert(i);
            blanks = 0;
        }
    }
    if let Some(s) = start {
        blocks.push(s..lines.len());
    }
    if blocks.is_empty() && !lines.is_empty() {
        blocks.push(0..lines.len());
    }
    blocks
}

/// Extract anchor maps for a single block of lines.
/// Returns (anchor_left, anchor_right, anchor_center) with absolute line indices.
fn extract_block_anchors(
    lines: &[Vec<ProjectedTextItem>],
    block: &LineRange,
) -> (AnchorMap, AnchorMap, AnchorMap) {
    let mut anchors = [AnchorMap::new(), AnchorMap::new(), AnchorMap::new()];
    for (li, line) in lines.iter().enumerate().take(block.end).skip(block.start) {
        for (bi, bbox) in line.iter().enumerate().filter(|(_, b)| !b.rotated) {
            let item = &bbox.item;
            let edges = [item.x, item.x + item.width, item.x + item.width * 0.5];
            for (groups, x) in anchors.iter_mut().zip(edges) {
                groups.entry(anchor_key(x)).or_default().push((li, bi));
            }
        }
    }
    let [left, right, center] = anchors;
    (left, right, center)
}

/// Remove vertically isolated items from anchor groups.
/// Items must have a neighbor within `page_height * delta` to survive.
fn delta_min_filter(
    collection: &mut HashMap<i32, Vec<(usize, usize)>>,
    lines: &[Vec<ProjectedTextItem>],
    page_height: f32,
    delta: f32,
) {
    let max_delta = page_height * delta;

    for members in collection.values_mut() {
        // Sort members by y coordinate
        members.sort_by(|a, b| {
            let ya = lines[a.0][a.1].item.y;
            let yb = lines[b.0][b.1].item.y;
            ya.total_cmp(&yb)
        });

        let mut keep = vec![false; members.len()];
        for (i, pair) in members.windows(2).enumerate() {
            let [(a, b), (c, d)] = [pair[0], pair[1]];
            if lines[c][d].item.y - lines[a][b].item.y < max_delta {
                keep[i] = true;
                keep[i + 1] = true;
            }
        }
        let mut mask = keep.into_iter();
        members.retain(|_| mask.next().unwrap());
    }

    collection.retain(|_, v| !v.is_empty());
}

/// Remove anchors where text from other items visually crosses the anchor x-position
/// between every consecutive pair of anchor members.
fn intercept_filter(
    collection: &mut HashMap<i32, Vec<(usize, usize)>>,
    lines: &[Vec<ProjectedTextItem>],
) {
    collection.retain(|&key, members| {
        let x = anchor_to_x(key);
        members.len() < 2
            || members.windows(2).any(|pair| {
                let [(a, b), (c, d)] = [pair[0], pair[1]];
                let (y1, y2) = (lines[a][b].item.y, lines[c][d].item.y);
                !lines.iter().any(|line| {
                    line.first()
                        .is_some_and(|p| p.item.y > y1.min(y2) && p.item.y < y1.max(y2))
                        && line
                            .iter()
                            .any(|p| p.item.x < x && p.item.x + p.item.width > x)
                })
            })
    });
}

/// Try to align floating bboxes (not in any surviving anchor) to nearby anchors
/// on adjacent lines within the given margin.
fn try_align_floating(
    target: &mut HashMap<i32, Vec<(usize, usize)>>,
    lines: &[Vec<ProjectedTextItem>],
    block: &LineRange,
    anchored: &HashSet<(usize, usize)>,
    margin: f32,
    ref_x_fn: fn(&TextItem) -> f32,
) {
    for line_idx in block.start..block.end {
        for box_idx in 0..lines[line_idx].len() {
            if anchored.contains(&(line_idx, box_idx)) {
                continue;
            }
            // Skip rotated items — they are excluded from anchor extraction
            // and should remain floating to avoid spurious snap assignments.
            if lines[line_idx][box_idx].rotated {
                continue;
            }

            let ref_x = ref_x_fn(&lines[line_idx][box_idx].item);

            // Check adjacent lines for candidate anchors
            let mut candidate_anchor: Option<i32> = None;
            let mut prev_diff = margin + 1.0;

            let neighbors = [
                line_idx.checked_sub(1).filter(|&i| i >= block.start),
                (line_idx + 1 < block.end).then_some(line_idx + 1),
            ];
            for adj in neighbors.into_iter().flatten() {
                for adj_box in &lines[adj] {
                    let cand_key = anchor_key(ref_x_fn(&adj_box.item));
                    if !target.contains_key(&cand_key) {
                        continue;
                    }
                    let x_diff = (anchor_to_x(cand_key) - ref_x).abs();
                    if x_diff <= margin && x_diff < prev_diff {
                        candidate_anchor = Some(cand_key);
                        prev_diff = x_diff;
                    }
                }
            }

            if let Some(key) = candidate_anchor {
                target.get_mut(&key).unwrap().push((line_idx, box_idx));
            }
        }
    }
}

/// Check if a line has a column-like gap: one gap that is much larger than
/// the typical inter-word gaps on the same line. This catches two-column
/// layouts where the absolute column gap is below the threshold but is
/// clearly an outlier relative to other gaps on the line.
fn line_has_column_gap(line: &[ProjectedTextItem], median_width: f32, page_width: f32) -> bool {
    let midpoint = page_width * 0.5;
    line.windows(2).any(|pair| {
        let end = pair[0].item.x + pair[0].item.width;
        let start = pair[1].item.x;
        start - end > median_width * 2.0 && end < midpoint && start > midpoint
    })
}

/// Check if a block of lines is flowing paragraph text (vs structured/tabular).
fn is_flowing_text_block(
    lines: &[Vec<ProjectedTextItem>],
    block: &LineRange,
    anchor_left: &HashMap<i32, Vec<(usize, usize)>>,
    anchor_right: &HashMap<i32, Vec<(usize, usize)>>,
    anchor_center: &HashMap<i32, Vec<(usize, usize)>>,
    page_width: f32,
    median_width: f32,
) -> bool {
    let total_anchors = anchor_left.len() + anchor_right.len() + anchor_center.len();
    if total_anchors > FLOWING_MAX_TOTAL_ANCHORS {
        return false;
    }
    if anchor_left.len() > FLOWING_MAX_LEFT_ANCHORS {
        return false;
    }

    let mut non_empty_lines = 0usize;
    let mut wide_lines = 0usize;
    let mut column_gap_lines = 0usize;

    for line in lines.iter().take(block.end).skip(block.start) {
        if line.is_empty() {
            continue;
        }
        non_empty_lines += 1;

        let line_start = line[0].item.x;
        let line_end = line.last().map(|b| b.item.x + b.item.width).unwrap_or(0.0);
        if line_end - line_start > page_width * FLOWING_WIDE_LINE_RATIO {
            wide_lines += 1;
        }
        if line_has_column_gap(line, median_width, page_width) {
            column_gap_lines += 1;
        }
    }

    non_empty_lines >= FLOWING_MIN_LINES
        && column_gap_lines < 2
        && (wide_lines as f32 / non_empty_lines as f32) > FLOWING_WIDE_LINE_THRESHOLD
}

/// A footer is a centered one- to three-digit item below every other text item.
/// Use original glyph geometry so grid snapping cannot change this decision.
///
/// The lower half limits the search to the page end. In the bottom tenth, the
/// half-height gap only requires a distinct baseline. Above that band, require
/// two smaller-glyph heights, leaving a blank line between body and footer.
/// This stronger gap handles large blank bottom margins without detaching a
/// nearby numeric table value. These fractions are conservative layout rules.
fn isolated_numeric_footer(
    items: &[ProjectedTextItem],
    idx: usize,
    page_width: f32,
    page_height: f32,
) -> bool {
    let item = &items[idx];
    let text = item.item.text.trim();
    let center = item.orig_x + item.orig_width * 0.5;
    if item.is_margin_line_number
        || !(1..=3).contains(&text.len())
        || !text.bytes().all(|b| b.is_ascii_digit())
        || item.orig_y < page_height * 0.5
        || center <= page_width * 0.5 - 5.0
        || center >= page_width * 0.5 + 20.0
    {
        return false;
    }
    let gap_ratio = if item.orig_y < page_height * 0.9 {
        2.0
    } else {
        0.5
    };
    items.iter().enumerate().all(|(other_idx, other)| {
        other_idx == idx
            || other.item.text.trim().is_empty()
            || other.orig_y + item.orig_height.min(other.orig_height) * gap_ratio < item.orig_y
    })
}

/// A projected item with its signals: box as left, top, width and height in page points.
#[derive(Debug, Clone)]
pub(super) struct Projected {
    pub text: String,
    pub bx: [f32; 4],
    pub faint: bool,
    pub block: usize,
    pub flow: bool,
    pub snap: char,
    pub lc: usize,
    pub rc: usize,
    pub cc: usize,
    pub leaf: f32,
}

mod bidi {

    /// Strong right-to-left character (Unicode bidi class R or AL). Covers Hebrew,
    /// Arabic, Syriac, Thaana, N'Ko, Samaritan, Mandaic, Adlam and the Arabic
    /// presentation-form blocks that subset fonts commonly map to.
    pub(crate) fn is_rtl_char(c: char) -> bool {
        matches!(c as u32,
            0x0590..=0x05FF   // Hebrew
            | 0x0600..=0x07BF // Arabic, Syriac, Thaana, N'Ko
            | 0x0800..=0x085F // Samaritan, Mandaic
            | 0x08A0..=0x08FF // Arabic Extended-A
            | 0xFB1D..=0xFDFF // Hebrew/Arabic presentation forms A
            | 0xFE70..=0xFEFF // Arabic presentation forms B
            | 0x10800..=0x10FFF // Cypriot..Old Hungarian etc.
            | 0x1E800..=0x1EFFF // Mende Kikakui, Adlam, Arabic Math
        )
    }

    /// Vote with strong directional characters only. ASCII runs cannot contain RTL text.
    pub(super) fn is_rtl_pieces(pieces: [&str; 2]) -> bool {
        if pieces.iter().all(|p| p.is_ascii()) {
            return false;
        }
        let mut rtl = 0usize;
        let mut ltr = 0usize;
        for c in pieces.into_iter().flat_map(str::chars) {
            if is_rtl_char(c) {
                rtl += 1;
            } else if c.is_alphabetic() {
                ltr += 1;
            }
        }
        rtl > ltr
    }
}

/// Per-item projection signals of a page: lines, blocks, anchor groups, snap and flow, as the first half of LiteParse's `project_to_grid` computes them.
pub(super) fn project_signals(
    page_width: f32,
    page_height: f32,
    mut projection_boxes: Vec<ProjectedTextItem>,
) -> Vec<Projected> {
    if projection_boxes.is_empty() {
        return Vec::new();
    }

    // Filter out items that are purely dots
    let dots = |p: &ProjectedTextItem| p.item.text.chars().all(|c| matches!(c, '.' | '·' | '•'));
    let count = projection_boxes.iter().filter(|p| dots(p)).count();
    if count > 100 && count as f64 > projection_boxes.len() as f64 * 0.05 {
        projection_boxes.retain(|p| !dots(p));
    }

    // Round dimensions
    for item in projection_boxes.iter_mut() {
        item.item.width = item.item.width.round();
        item.item.height = item.item.height.round();
    }

    // Compute median distances
    let (median_width, median_height) = compute_median_textbox_size(&projection_boxes);

    // Handle reading order rotations
    handle_rotation_reading_order(&mut projection_boxes, page_height);

    // Form lines of boxes
    let lines = form_lines(
        &mut projection_boxes,
        median_width,
        median_height,
        page_width,
        page_height,
    );
    if lines.is_empty() {
        return Vec::new();
    }

    // Segment into blocks
    let blocks = segment_blocks(&lines);

    let mut meta: Vec<Vec<BoxMeta>> = lines
        .iter()
        .map(|line| vec![BoxMeta::default(); line.len()])
        .collect();

    for (block_idx, block) in blocks.iter().enumerate() {
        for meta_line in meta.iter_mut().take(block.end).skip(block.start) {
            for m in meta_line {
                m.block_idx = block_idx;
            }
        }
        // --- Anchor extraction (per block) ---
        let (mut anchor_left, mut anchor_right, mut anchor_center) =
            extract_block_anchors(&lines, block);

        let left: fn(&TextItem) -> f32 = |it| it.x;
        for (anchors, delta, x) in [
            (&mut anchor_left, 0.25, left),
            (&mut anchor_right, 0.17, |it| it.x + it.width),
            (&mut anchor_center, 0.05, |it| it.x + it.width * 0.5),
        ] {
            merge_nearby_anchor_groups(anchors);
            delta_min_filter(anchors, &lines, page_height, delta);
            intercept_filter(anchors, &lines);
            let anchored = anchors.values().flatten().copied().collect();
            try_align_floating(anchors, &lines, block, &anchored, 4., x);
            anchors.retain(|_, v| v.len() >= 2);
        }

        // --- Flowing block detection ---
        if is_flowing_text_block(
            &lines,
            block,
            &anchor_left,
            &anchor_right,
            &anchor_center,
            page_width,
            median_width,
        ) {
            for meta_line in meta.iter_mut().take(block.end).skip(block.start) {
                for m in meta_line {
                    m.flowing = true;
                }
            }
            continue;
        }

        // A box may be aligned at several edges. Keep the member counts used by LayoutNet.
        for (kind, anchors) in [
            (SnapKind::Left, &anchor_left),
            (SnapKind::Right, &anchor_right),
            (SnapKind::Center, &anchor_center),
        ] {
            for (&key, members) in anchors {
                for &(li, bi) in members {
                    let m = &mut meta[li][bi];
                    match kind {
                        SnapKind::Left => {
                            m.left_anchor = Some(key);
                            m.left_count = members.len();
                        }
                        SnapKind::Right => {
                            m.right_anchor = Some(key);
                            m.right_count = members.len();
                        }
                        SnapKind::Center => m.center_count = members.len(),
                    }
                }
            }
        }
        for meta_line in &mut meta[block.start..block.end] {
            for m in meta_line {
                let (left_count, right_count, center_count) =
                    (m.left_count, m.right_count, m.center_count);
                if left_count == 0 && right_count == 0 && center_count == 0 {
                    continue;
                }

                // Prefer left alignment when left and right counts are close.
                // In justified text, the right margin often collects slightly more
                // members than the left (due to indented paragraphs breaking the
                // left margin but keeping the right). A left-bias prevents justified
                // body text from right-snapping, which causes ragged left margins.
                let left_biased = left_count > 0
                    && right_count > 0
                    && left_count as f64 >= right_count as f64 * 0.8;

                let kind =
                    if (left_count >= right_count || left_biased) && left_count >= center_count {
                        SnapKind::Left
                    } else if right_count >= left_count && right_count >= center_count {
                        SnapKind::Right
                    } else {
                        SnapKind::Center
                    };
                m.snap = Some(kind);
            }
        }

        // In justified columns a slightly indented line can share only its right edge with its neighbors.
        for (&key, members) in &anchor_right {
            if members.len() < 10 {
                continue;
            }
            let mut xs: Vec<_> = members
                .iter()
                .filter(|&&(li, bi)| meta[li][bi].left_anchor.is_some())
                .map(|&(li, bi)| lines[li][bi].item.x)
                .collect();
            if (xs.len() as f64 / members.len() as f64) < 0.9 {
                continue;
            }
            xs.sort_by(f32::total_cmp);
            let median_x = xs[xs.len() / 2];
            for &(li, bi) in members {
                let m = &mut meta[li][bi];
                if m.snap == Some(SnapKind::Right)
                    && m.right_anchor == Some(key)
                    && m.left_anchor.is_none()
                    && (lines[li][bi].item.x - median_x).abs() <= page_width * 0.25
                {
                    m.snap = None;
                    m.right_anchor = None;
                }
            }
        }
        // Short lines in a right-hand column float when most of their group snaps right.
        for (&key, members) in &anchor_left {
            if key < anchor_key(page_width * 0.4) || members.len() < 4 {
                continue;
            }
            let snapped = members
                .iter()
                .filter(|&&(li, bi)| meta[li][bi].snap == Some(SnapKind::Right))
                .count();
            if (snapped as f64 / members.len() as f64) < 0.5 {
                continue;
            }
            for &(li, bi) in members {
                let m = &mut meta[li][bi];
                if m.snap == Some(SnapKind::Left)
                    && m.left_anchor == Some(key)
                    && m.right_anchor.is_none()
                {
                    m.snap = None;
                    m.left_anchor = None;
                }
            }
        }
    }

    let mut out = Vec::new();
    let mut flattened = Vec::new();
    for (line_idx, line) in lines.into_iter().enumerate() {
        for (box_idx, item) in line.into_iter().enumerate() {
            let m = &meta[line_idx][box_idx];
            out.push(Projected {
                bx: [item.orig_x, item.orig_y, item.orig_width, item.orig_height],
                faint: item.item.ocr_faint,
                text: item.item.text.clone(),
                block: m.block_idx,
                flow: m.flowing,
                snap: match m.snap {
                    Some(SnapKind::Left) => 'L',
                    Some(SnapKind::Right) => 'R',
                    Some(SnapKind::Center) => 'C',
                    None => ' ',
                },
                lc: m.left_count,
                rc: m.right_count,
                cc: m.center_count,
                leaf: -1.0,
            });
            flattened.push(item);
        }
    }

    // XY-cut leaves of the page: an item's leaf id numbers the leaves in the order items first reach them.
    clean_projected_items(&mut flattened);
    let leaves = xy_cut(&flattened, page_width, page_height);
    let coord = |x: f32, y: f32| ((x * 10.0).round() as i64, (y * 10.0).round() as i64);
    let mut leaf_at = HashMap::new();
    for (leaf, indices) in leaves.iter().enumerate() {
        for &idx in indices {
            let item = &flattened[idx];
            leaf_at
                .entry(coord(item.orig_x, item.orig_y))
                .or_insert(leaf);
        }
    }
    let mut ids = HashMap::new();
    for item in &mut out {
        // Items without text or area are not units and take no id.
        if item.text.trim().is_empty() || item.bx[2] <= 0.0 || item.bx[3] <= 0.0 {
            continue;
        }
        if let Some(&leaf) = leaf_at.get(&coord(item.bx[0], item.bx[1])) {
            let next = ids.len();
            item.leaf = *ids.entry(leaf).or_insert(next) as f32;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutAxis {
    Horizontal,
    Vertical,
}

/// Bucket size for the 1D density projection (points).
const XY_BUCKET_PT: f32 = 2.0;
/// Upper bound on density-histogram buckets per axis; longer extents get wider
/// buckets instead of a multi-GB histogram.
const XY_MAX_BUCKETS: usize = 1 << 16;

/// Bucket width for an axis of `length` points, capped at `XY_MAX_BUCKETS` buckets.
fn xy_bucket_pt(length: f32) -> f32 {
    XY_BUCKET_PT.max(length / XY_MAX_BUCKETS as f32)
}
/// Density threshold for a "valley", expressed as a fraction of the local
/// median non-zero bucket density.
const XY_T_DENS: f32 = 0.10;
/// Minimum vertical-cut (column gutter) valley width.
const XY_MIN_V_VALLEY_PT: f32 = 8.0;
/// Minimum horizontal-cut (row gap) valley width, expressed as a multiple of
/// the median line height.
const XY_MIN_H_VALLEY_FACTOR: f32 = 1.4;
/// Hard recursion cap.
// Backstop only — every cut still passes the banner/density/histogram gates.
// 6 starved pages with several stacked floats (tables + captions above a
// 2-col body): each banner peel burns a level, and the body band leafs out
// un-split at the cap.
const XY_MAX_DEPTH: u32 = 12;
/// Below this item count we stop trying to cut.
const XY_MIN_ITEMS_TO_CUT: usize = 4;
/// A horizontal cut must leave at least this many distinct text lines on each
/// side; otherwise we don't slice prose into sliver bands.
const XY_MIN_LINES_PER_H_SIDE: usize = 2;
/// Vertical-cut score must beat the horizontal score by this factor to be
/// chosen. Tie-breaks in favor of horizontal so pages are sliced into bands
/// before columns — matches natural reading order.
const XY_V_PREFERENCE_MARGIN: f32 = 1.1;

/// Bucket width used by the column-start histogram fallback. 5pt is finer
/// than typical inter-column gutters (8–20pt) and coarser than baseline
/// noise / kerning drift, so column edges land in distinct buckets.
const XY_COLUMN_BUCKET_PT: f32 = 5.0;
/// Minimum lines stacked at the same left-edge cluster for the cluster to
/// count as a column peak. A real column has many lines at one x (15+);
/// indented paragraph-starts and footnote markers produce a handful (3–6).
/// We set this above the typical "indented paragraph" count so those drop
/// out and only true column-left edges remain.
const XY_COLUMN_MIN_LINES_PER_PEAK: usize = 10;
/// Minimum horizontal distance between two column peaks, as a fraction of
/// `bbox.width`. Sub-paragraph indents and list nesting produce
/// closely-spaced peaks; a real column gutter is much further out.
const XY_COLUMN_MIN_GAP_FRACTION: f32 = 0.25;
/// Minimum fraction of items that must start at one of the two detected
/// column peaks. Real 2-column layouts cluster nearly every line at one of
/// two left edges; tables, lists, and scattered prose don't.
const XY_COLUMN_PEAK_DOMINANCE: f32 = 0.55;
/// Minimum smaller/larger ratio between the two column peaks' line counts.
/// Balanced 2-column layouts have ~equal line counts in each column; a
/// 90/10 split is almost certainly a single column with one off-x bullet
/// stack, not a real two-column structure.
const XY_COLUMN_PEAK_BALANCE_RATIO: f32 = 0.4;
/// Minimum per-column horizontal fill for an N-column (3+ peak) split.
/// Genuine N-column prose fills each inter-peak slot nearly edge-to-edge
/// with text; a data table leaves wide intra-row whitespace, so its cells
/// cover only a fraction of each slot. Gate the N-column split on the
/// least-filled column so we keep splitting prose but bail (→ table
/// detector) on sparse tabular layouts.
const XY_COLUMN_MIN_FILL: f32 = 0.55;

/// An equation number set at a column edge: "(22)", "(3.14)", "(A.2)".
fn is_equation_number(text: &str) -> bool {
    let t = text.trim();
    let Some(inner) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) else {
        return false;
    };
    !inner.is_empty()
        && inner.len() <= 6
        && inner.chars().any(|c| c.is_ascii_digit())
        && inner.chars().all(|c| c.is_ascii_alphanumeric() || c == '.')
}

/// Text with no run of three letters: a matrix entry, a bracket piece or an
/// accent the math pass left behind ("0", "¯", ", B =").
fn is_formula_fragment(text: &str) -> bool {
    let mut run = 0;
    for c in text.chars() {
        run = if c.is_alphabetic() { run + 1 } else { 0 };
        if run >= 3 {
            return false;
        }
    }
    !text.trim().is_empty()
}

/// A peak whose band count is below this fraction of the most-banded column's
/// is treated as a figure-scatter "phantom" (axis tick labels, a point cloud
/// spread across x) rather than a real column. Real table columns have one
/// cell per row, so their band counts are comparable to their siblings; a
/// plot embedded in 2-column prose contributes a sparse, low-fill third peak
/// that would otherwise flip the whole region to `tabular` and suppress the
/// genuine column split. See the phantom-drop in `xy_find_column_cut`.
const XY_COLUMN_PHANTOM_BAND_FRACTION: f32 = 0.25;

#[derive(Debug, Clone, Copy)]
struct CutCandidate {
    axis: CutAxis,
    /// Coordinate of the split (y for horizontal cut, x for vertical).
    position: f32,
    score: f32,
}

impl CutCandidate {
    fn is_histogram(self) -> bool {
        self.axis == CutAxis::Vertical && (self.score - 1.0e9).abs() < 1.0
    }
}

/// Character-weighted contribution of an item to the projection. Headings get
/// roughly the same weight as the body text they're competing with, instead of
/// being amplified by their bbox area.
fn xy_item_weight(it: &TextItem) -> f32 {
    it.text.chars().count().max(1) as f32
}

fn xy_root_bbox(
    items: &[ProjectedTextItem],
    indices: &[usize],
    page_width: f32,
    page_height: f32,
) -> Rect {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &idx in indices {
        let it = &items[idx];
        if it.item.text.is_empty() {
            continue;
        }
        min_x = min_x.min(it.item.x);
        min_y = min_y.min(it.item.y);
        max_x = max_x.max(it.item.x + it.item.width.max(0.0));
        max_y = max_y.max(it.item.y + it.item.height.max(0.0));
    }
    if !min_x.is_finite() {
        return Rect {
            x: 0.0,
            y: 0.0,
            width: page_width.max(1.0),
            height: page_height.max(1.0),
        };
    }
    let x = min_x.max(0.0);
    let y = min_y.max(0.0);
    let w = (max_x - x).max(1.0);
    let h = (max_y - y).max(1.0);
    // Span the actual item extent. The page dimensions are only used as a
    // fallback (no items). We must NOT clamp the bbox down to them:
    // `handle_rotation_reading_order` lays rotated marginalia (e.g. an arXiv
    // sidebar stamp) out on a virtual canvas taller/wider than the physical
    // page and pushes the non-rotated body below it. Clamping to page_height
    // would drop those displaced body items outside the density buckets, so no
    // horizontal valley between a full-width header and the 2-column body is
    // ever found and the column V-cut shreds the centered title/author band.
    Rect {
        x,
        y,
        width: w,
        height: h,
    }
}

fn xy_median_line_height(items: &[ProjectedTextItem], idxs: &[usize]) -> f32 {
    let mut heights: Vec<f32> = idxs
        .iter()
        .filter_map(|&i| {
            let h = items[i].item.height;
            if h > 0.5 { Some(h) } else { None }
        })
        .collect();
    if heights.is_empty() {
        return 10.0;
    }
    heights.sort_by(|a, b| a.total_cmp(b));
    heights[heights.len() / 2]
}

/// Approximate distinct-line count by y-banding, used only to enforce
/// `XY_MIN_LINES_PER_H_SIDE`.
fn xy_distinct_lines(items: &[ProjectedTextItem], idxs: &[usize], median_h: f32) -> usize {
    if idxs.is_empty() {
        return 0;
    }
    let band = (median_h * 0.5).max(2.0);
    let mut ys: Vec<f32> = idxs.iter().map(|&i| items[i].item.y).collect();
    ys.sort_by(|a, b| a.total_cmp(b));
    let mut lines = 1usize;
    let mut last = ys[0];
    for &y in &ys[1..] {
        if (y - last).abs() > band {
            lines += 1;
            last = y;
        }
    }
    lines
}

/// Find the best valley along `axis` inside `bbox` for the given items. The
/// returned position is in absolute page coordinates.
fn xy_find_best_cut(
    items: &[ProjectedTextItem],
    idxs: &[usize],
    bbox: &Rect,
    axis: CutAxis,
    median_h: f32,
) -> Option<CutCandidate> {
    let (origin, length) = match axis {
        CutAxis::Horizontal => (bbox.y, bbox.height),
        CutAxis::Vertical => (bbox.x, bbox.width),
    };
    if length <= 0.0 {
        return None;
    }
    let bucket_pt = xy_bucket_pt(length);
    let n_buckets = ((length / bucket_pt).ceil() as usize).max(1);
    let mut density = vec![0.0f32; n_buckets];

    for &i in idxs {
        let it = &items[i].item;
        let (c0, c1) = match axis {
            CutAxis::Horizontal => (it.y, it.y + it.height.max(0.0)),
            CutAxis::Vertical => (it.x, it.x + it.width.max(0.0)),
        };
        let weight = xy_item_weight(it);
        let b0_f = ((c0 - origin) / bucket_pt).floor();
        let b1_f = ((c1 - origin) / bucket_pt).ceil();
        let b0 = b0_f.max(0.0) as usize;
        let b1 = (b1_f.max(b0_f + 1.0) as usize).min(n_buckets);
        // An item or figure past the box's far edge starts after the last bucket and adds nothing.
        for slot in &mut density[b0.min(b1)..b1] {
            *slot += weight;
        }
    }

    let mut nonzero: Vec<f32> = density.iter().copied().filter(|d| *d > 0.0).collect();
    if nonzero.is_empty() {
        return None;
    }
    nonzero.sort_by(|a, b| a.total_cmp(b));
    let median = nonzero[nonzero.len() / 2];
    if median <= 0.0 {
        return None;
    }
    let threshold = median * XY_T_DENS;

    // Don't cut at leading/trailing whitespace — only consider valleys interior
    // to the content's span on this axis.
    let first_dense = density.iter().position(|d| *d > threshold)?;
    let last_dense = density.iter().rposition(|d| *d > threshold)?;
    if last_dense <= first_dense + 1 {
        return None;
    }

    let min_valley_pt = match axis {
        CutAxis::Vertical => XY_MIN_V_VALLEY_PT,
        CutAxis::Horizontal => median_h * XY_MIN_H_VALLEY_FACTOR,
    };
    let min_valley_buckets = ((min_valley_pt / bucket_pt).ceil() as usize).max(1);

    let mut best: Option<CutCandidate> = None;
    let mut i = first_dense + 1;
    while i <= last_dense {
        if density[i] <= threshold {
            let s = i;
            while i <= last_dense && density[i] <= threshold {
                i += 1;
            }
            let e = i; // exclusive
            let width = e - s;
            if width >= min_valley_buckets {
                let mean: f32 = density[s..e].iter().sum::<f32>() / width as f32;
                let depth = (1.0 - mean / median).max(0.0);
                let score = width as f32 * depth;
                let mid = (s as f32 + e as f32) * 0.5;
                let position = origin + mid * bucket_pt;
                if best.as_ref().is_none_or(|b| score > b.score) {
                    best = Some(CutCandidate {
                        axis,
                        position,
                        score,
                    });
                }
            }
        } else {
            i += 1;
        }
    }
    best
}

fn xy_split_bbox(bbox: &Rect, cut: &CutCandidate) -> (Rect, Rect) {
    let (mut first, mut second) = (*bbox, *bbox);
    match cut.axis {
        CutAxis::Horizontal => {
            first.height = (cut.position - bbox.y).max(0.0);
            second.y = cut.position;
            second.height = (bbox.height - first.height).max(0.0);
        }
        CutAxis::Vertical => {
            first.width = (cut.position - bbox.x).max(0.0);
            second.x = cut.position;
            second.width = (bbox.width - first.width).max(0.0);
        }
    }
    (first, second)
}

/// Minimum fraction of region width a banner band must cover.
const XY_BANNER_WIDTH_FRACTION: f32 = 0.6;
/// Banner clearance gap above/below in multiples of median line height.
const XY_BANNER_CLEARANCE_FACTOR: f32 = 1.5;

// A band is measured from its first baseline, so a sequence of small offsets cannot bridge two rows.
fn y_bands<'a>(
    items: &'a [ProjectedTextItem],
    mut sorted: &'a [usize],
    tolerance: f32,
) -> impl Iterator<Item = &'a [usize]> {
    std::iter::from_fn(move || {
        let &first = sorted.first()?;
        let y = items[first].item.y;
        let n = 1 + sorted[1..]
            .iter()
            .take_while(|&&i| (items[i].item.y - y).abs() <= tolerance)
            .count();
        let band;
        (band, sorted) = sorted.split_at(n);
        Some(band)
    })
}

fn sorted_by_baseline(items: &[ProjectedTextItem], indices: &[usize]) -> Vec<usize> {
    let mut sorted = indices.to_vec();
    sorted.sort_by(|&a, &b| {
        let (a, b) = (&items[a].item, &items[b].item);
        a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x))
    });
    sorted
}

#[derive(Clone, Copy, Default)]
struct ColumnFill {
    bands: usize,
    covered: f32,
    math: usize,
    formula: usize,
}

impl ColumnFill {
    fn mean(self) -> f32 {
        self.covered / self.bands.max(1) as f32
    }

    fn summary(columns: &[Self]) -> (f32, f32) {
        let mut min = f32::INFINITY;
        let mut sum = 0.;
        let mut bands = 0.;
        for c in columns.iter().filter(|c| c.bands > 0) {
            min = min.min(c.mean());
            sum += c.mean() * c.bands as f32;
            bands += c.bands as f32;
        }
        (
            min,
            if bands > 0. {
                sum / bands
            } else {
                f32::INFINITY
            },
        )
    }
}

// Measure how much of each candidate column is occupied on each baseline. Sparse columns
// can indicate a table, equation numbers, or labels within a figure.
fn column_fills(
    items: &[ProjectedTextItem],
    sorted: &[usize],
    peaks: &[(f32, usize)],
    tolerance: f32,
    max_x: f32,
    classify_math: bool,
) -> Vec<ColumnFill> {
    let mut columns = vec![ColumnFill::default(); peaks.len()];
    let mut spans = Vec::new();
    for band in y_bands(items, sorted, tolerance) {
        spans.clear();
        spans.resize(peaks.len(), (f32::INFINITY, f32::NEG_INFINITY, true, true));
        for &idx in band {
            let item = &items[idx].item;
            if !item.x.is_finite() {
                continue;
            }
            let col = peaks[1..].partition_point(|p| item.x >= p.0 - XY_COLUMN_BUCKET_PT);
            let (left, right, math, formula) = &mut spans[col];
            *left = left.min(item.x);
            *right = right.max(item.x + item.width.max(0.));
            if classify_math {
                let equation = is_equation_number(&item.text);
                *math &= equation;
                *formula &= equation || is_formula_fragment(&item.text);
            }
        }
        for (i, &(left, right, math, formula)) in spans.iter().enumerate() {
            let width = peaks.get(i + 1).map_or(max_x, |p| p.0) - peaks[i].0;
            if right > left && width > 1. {
                columns[i].covered += ((right - left) / width).min(1.);
                columns[i].bands += 1;
                columns[i].math += usize::from(math);
                columns[i].formula += usize::from(formula);
            }
        }
    }
    columns
}

fn xy_find_column_cut(
    items: &[ProjectedTextItem],
    idxs: &[usize],
    bbox: &Rect,
    median_h: f32,
    tabular: &mut bool,
) -> Option<CutCandidate> {
    if bbox.width <= 1.0 || idxs.len() < 8 {
        return None;
    }

    // Count each horizontal run once per baseline, including runs on opposite sides of a gutter.
    let band_tol = (median_h * 0.5).max(2.0);
    let gutter_gap = (median_h * 0.5).max(4.0);

    let sorted = sorted_by_baseline(items, idxs);
    let mut line_starts: Vec<f32> = Vec::with_capacity(idxs.len() / 2);
    // Reconsider tight gaps later if their starts align across multiple baselines.
    let mut near_starts: Vec<f32> = Vec::new();
    let near_gap_floor = gutter_gap * 0.6;
    for band in y_bands(items, &sorted, band_tol) {
        let mut band_items = band.to_vec();
        band_items.sort_by(|&a, &b| items[a].item.x.total_cmp(&items[b].item.x));
        let mut prev_right = f32::NEG_INFINITY;
        for &idx in &band_items {
            let it = &items[idx].item;
            if it.x.is_finite() {
                let gap = it.x - prev_right;
                if gap > gutter_gap {
                    line_starts.push(it.x);
                } else if gap > near_gap_floor {
                    near_starts.push(it.x);
                }
            }
            let right = it.x + it.width.max(0.0);
            if right > prev_right {
                prev_right = right;
            }
        }
    }

    if line_starts.len() < 8 {
        return None;
    }

    // Histogram extent uses full item bounds so `XY_COLUMN_MIN_GAP_FRACTION`
    // calibration (fraction of layout width) is preserved. Only line-starts
    // contribute to the bucket counts and the dominance denominator.
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    for &i in idxs {
        let it = &items[i].item;
        if it.x.is_finite() {
            min_x = min_x.min(it.x);
            max_x = max_x.max(it.x + it.width.max(0.0));
        }
    }
    if !min_x.is_finite() || max_x <= min_x + 1.0 {
        return None;
    }
    let total_w = max_x - min_x;
    let bucket_pt = XY_COLUMN_BUCKET_PT;
    let n_buckets = ((total_w / bucket_pt).ceil() as usize).max(1);
    let mut hist = vec![0usize; n_buckets];
    for &x in &line_starts {
        let b_f = ((x - min_x) / bucket_pt).floor();
        let b = b_f.max(0.0) as usize;
        if b < n_buckets {
            hist[b] += 1;
        }
    }

    // Require two strict starts within 1.5 points so justified word gaps cannot create a column.
    let mut counted_starts = line_starts.clone();
    for x in near_starts {
        if line_starts
            .iter()
            .filter(|&&s| (s - x).abs() <= 1.5)
            .nth(1)
            .is_some()
        {
            let b = ((x - min_x) / bucket_pt).floor().max(0.0) as usize;
            if let Some(bucket) = hist.get_mut(b) {
                *bucket += 1;
                counted_starts.push(x);
            }
        }
    }
    let n_starts = counted_starts.len();

    // Cluster adjacent occupied buckets into peaks. A peak is a contiguous
    // run of buckets with ≥1 count, merged through gaps of ≤2 zero buckets
    // (~10pt) to absorb slight intra-column drift.
    let mut peaks: Vec<(f32, usize)> = Vec::new(); // (x_center, item_count)
    let occupied: Vec<_> = hist
        .iter()
        .enumerate()
        .filter(|(_, count)| **count != 0)
        .collect();
    for group in occupied.chunk_by(|a, b| b.0 - a.0 <= 3) {
        let start = group[0].0 as f32;
        let end = group[group.len() - 1].0 as f32;
        let center = min_x + bucket_pt * (start + end + 1.0) * 0.5;
        peaks.push((center, group.iter().map(|(_, count)| **count).sum()));
    }

    // Preserve unfiltered peaks to identify sparse tables.
    let raw_counts: Vec<(f32, usize)> = peaks.clone();
    // Small columns have fewer stacked starts. Cap the support threshold on large pages.
    let adaptive_min = (n_starts / 6).clamp(4, XY_COLUMN_MIN_LINES_PER_PEAK);
    peaks.retain(|(_, c)| *c >= adaptive_min);
    if peaks.len() < 2 {
        // A table with a sparse row drops most peaks just under
        // `adaptive_min`, so the fill gate below never runs and density
        // V-cuts are free to slice the table's cell gutters (transposing it
        // column-major). 3+ balanced, dominant, low-fill raw peaks are still
        // tabular evidence — classify only, never cut.
        if raw_counts.len() >= 3 {
            let raw_sum: usize = raw_counts.iter().map(|(_, c)| *c).sum();
            let raw_min = raw_counts.iter().map(|(_, c)| *c).min().unwrap_or(0);
            let raw_max = raw_counts.iter().map(|(_, c)| *c).max().unwrap_or(0);
            let balanced = raw_max > 0
                && raw_min >= 2
                && raw_min as f32 / raw_max as f32 >= XY_COLUMN_PEAK_BALANCE_RATIO;
            let dominance = raw_sum as f32 / n_starts.max(1) as f32;
            if balanced && dominance >= XY_COLUMN_PEAK_DOMINANCE {
                // The low-fill requirement is load-bearing: N-column prose
                // whose short columns fell under `adaptive_min` (newspaper
                // pages, multi-column TOCs) matches the peak shape but fills
                // its slots nearly edge-to-edge.
                let (min_fill, avg_fill) = ColumnFill::summary(&column_fills(
                    items,
                    &sorted,
                    &raw_counts,
                    band_tol,
                    max_x,
                    false,
                ));
                let sparse = (min_fill.is_finite() && min_fill < 0.38)
                    || (avg_fill.is_finite() && avg_fill < XY_COLUMN_MIN_FILL);
                if sparse {
                    *tabular = true;
                }
            }
        }
        return None;
    }
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Retain balanced columns, or just the two dominant columns when the other peaks look like floats.
    if peaks.len() > 2 {
        let mut by_count = peaks.clone();
        by_count.sort_by_key(|p| std::cmp::Reverse(p.1));
        let third = by_count[2].1 as f32;
        let second = by_count[1].1 as f32;
        let largest = by_count[0].1 as f32;
        if third / second >= XY_COLUMN_PEAK_BALANCE_RATIO {
            // Occupied widths below distinguish multi-column prose from tabular cells.
            peaks.retain(|(_, c)| (*c as f32) / largest >= XY_COLUMN_PEAK_BALANCE_RATIO);
            if peaks.len() < 2 {
                return None;
            }
        } else {
            // Top-2 dominate → assume real columns + weak floats. Keep
            // top-2 (re-sorted left→right) and continue.
            let mut top2 = vec![by_count[0], by_count[1]];
            top2.sort_by(|a, b| a.0.total_cmp(&b.0));
            peaks = top2;
        }
    }
    const MIN_FILL: f32 = 0.38;
    let mut columns = column_fills(items, &sorted, &peaks, band_tol, max_x, peaks.len() > 2);
    if peaks.len() > 2 {
        // Drop sparsely occupied figure labels or display-math peaks only if at least two well-filled columns remain.
        let max_bands = columns.iter().map(|c| c.bands).max().unwrap_or(0);
        let floor = (max_bands as f32 * XY_COLUMN_PHANTOM_BAND_FRACTION).ceil() as usize;
        let survivors: Vec<_> = columns
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                let math = c.math * 3 >= c.bands && c.formula * 3 >= c.bands * 2;
                !(c.mean() < MIN_FILL && (c.bands < floor || math))
            })
            .map(|(i, _)| i)
            .collect();
        if survivors.len() >= 2
            && survivors.len() < peaks.len()
            && survivors.iter().all(|&i| columns[i].mean() >= MIN_FILL)
        {
            peaks = survivors.iter().map(|&i| peaks[i]).collect();
            columns = survivors.iter().map(|&i| columns[i]).collect();
        }
    }
    let (min_fill, avg_fill) = ColumnFill::summary(&columns);
    if (peaks.len() > 2 && min_fill < MIN_FILL) || avg_fill < XY_COLUMN_MIN_FILL {
        *tabular = true;
        return None;
    }
    // Columns must account for most line starts and have comparable line counts.
    let peak_sum: usize = peaks.iter().map(|(_, c)| *c).sum();
    let dominance = (peak_sum as f32) / (n_starts as f32);
    if dominance < XY_COLUMN_PEAK_DOMINANCE {
        return None;
    }

    let smallest = peaks.iter().map(|(_, c)| *c).min().unwrap() as f32;
    let largest = peaks.iter().map(|(_, c)| *c).max().unwrap() as f32;
    if smallest / largest < XY_COLUMN_PEAK_BALANCE_RATIO {
        return None;
    }

    // Peel the leftmost sufficiently wide gutter. Recursion handles further columns.
    let min_gap = total_w * XY_COLUMN_MIN_GAP_FRACTION;
    let li = peaks.windows(2).position(|w| w[1].0 - w[0].0 >= min_gap)?;
    // Peak centers mark left edges. Use the actual occupied extents to place the cut between columns.
    let mid_centers = (peaks[li].0 + peaks[li + 1].0) * 0.5;
    let right_min_start = counted_starts
        .iter()
        .copied()
        .filter(|&x| x > mid_centers)
        .fold(f32::INFINITY, f32::min);
    let boundary = if right_min_start.is_finite() {
        right_min_start
    } else {
        peaks[li + 1].0
    };
    let mut gutter_left = f32::NEG_INFINITY;
    for &i in idxs {
        let it = &items[i].item;
        if it.x.is_finite() {
            let r = it.x + it.width.max(0.0);
            if r <= boundary - 1.0 && r > gutter_left {
                gutter_left = r;
            }
        }
    }
    let cut_x = if gutter_left.is_finite() && gutter_left > peaks[li].0 {
        (gutter_left + boundary) * 0.5
    } else {
        mid_centers
    };
    // Reject cuts outside the content span, including pages with negative coordinates.
    if cut_x <= min_x + 1.0 || cut_x >= max_x - 1.0 {
        return None;
    }
    // High finite score so this beats every density cut but stays below
    // banner's infinity.
    Some(CutCandidate {
        axis: CutAxis::Vertical,
        position: cut_x,
        score: 1.0e9,
    })
}

/// X position of the vertical gutter that splits `idxs` (within `bbox`) into
/// columns — from the density V-cut or the column-start histogram fallback.
/// `None` when the region is single-column. Used to decide whether peeling a
/// wide spanning line above this region is productive.
fn column_cut_x(
    items: &[ProjectedTextItem],
    idxs: &[usize],
    bbox: &Rect,
    median_h: f32,
) -> Option<f32> {
    xy_find_best_cut(items, idxs, bbox, CutAxis::Vertical, median_h)
        .or_else(|| {
            let mut tabular = false;
            xy_find_column_cut(items, idxs, bbox, median_h, &mut tabular)
        })
        .map(|c| c.position)
}

/// Union horizontal extent (min x, max x) of `idxs`.
fn x_extent(items: &[ProjectedTextItem], idxs: &[usize]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &i in idxs {
        let it = &items[i].item;
        lo = lo.min(it.x);
        hi = hi.max(it.x + it.width.max(0.0));
    }
    (lo, hi)
}

/// Horizontal cut that isolates lines crossing a vertical gutter at `gutter_x` (see
/// `xy_cut_rec`). A band crosses when one of its items reaches at least three line heights past
/// the gutter on both sides (a heading or float spanning the columns, not a line of the left
/// column overhanging a misplaced gutter), and at most a third of the bands cross. Cuts above the first crossing band that has non-crossing bands
/// above it; when the crossing bands only open the region, cuts below them.
fn xy_find_crossing_line_cut(
    items: &[ProjectedTextItem],
    idxs: &[usize],
    gutter_x: f32,
    median_h: f32,
) -> Option<CutCandidate> {
    let mut sorted: Vec<usize> = idxs.to_vec();
    sorted.sort_by(|&a, &b| items[a].item.y.total_cmp(&items[b].item.y));
    let band_tol = (median_h * 0.5).max(2.0);
    let reach = 3.0 * median_h.max(4.0);
    // (y_min, y_max, crosses)
    let mut bands: Vec<(f32, f32, bool)> = Vec::new();
    for &i in &sorted {
        let it = &items[i].item;
        let (y0, y1) = (it.y, it.y + it.height.max(0.0));
        let crosses = it.x < gutter_x - reach && it.x + it.width > gutter_x + reach;
        match bands.last_mut() {
            Some(last)
                if y0 <= last.1 - band_tol || (y0 - (last.0 + last.1) * 0.5).abs() <= band_tol =>
            {
                last.0 = last.0.min(y0);
                last.1 = last.1.max(y1);
                last.2 |= crosses;
            }
            _ => bands.push((y0, y1, crosses)),
        }
    }
    // Spanning lines are a minority of a region's lines; when most lines cross, the gutter is
    // misplaced (inside a column), not crossed.
    let crossing = bands.iter().filter(|b| b.2).count();
    if bands.len() < 3 || crossing == 0 || crossing * 3 > bands.len() {
        return None;
    }
    let between = |a: usize| CutCandidate {
        axis: CutAxis::Horizontal,
        position: (bands[a].1 + bands[a + 1].0) * 0.5,
        score: f32::INFINITY,
    };
    let first = bands.iter().position(|b| b.2)?;
    if first > 0 {
        return Some(between(first - 1));
    }
    let last_opening = bands.iter().position(|b| !b.2)? - 1;
    Some(between(last_opening))
}

fn xy_find_banner_cut(
    items: &[ProjectedTextItem],
    idxs: &[usize],
    bbox: &Rect,
    median_h: f32,
) -> Option<CutCandidate> {
    if bbox.width <= 1.0 || idxs.len() < 2 {
        return None;
    }
    let mut sorted: Vec<usize> = idxs.to_vec();
    sorted.sort_by(|&a, &b| items[a].item.y.total_cmp(&items[b].item.y));
    let band_tol = (median_h * 0.5).max(2.0);
    let min_clearance = (median_h * XY_BANNER_CLEARANCE_FACTOR).max(8.0);
    let width_threshold = XY_BANNER_WIDTH_FRACTION * bbox.width;

    // Group items into y-bands. A new item joins the current band when its top
    // is within `band_tol` of either the band's center or its existing bottom
    // (handles slight baseline variation).
    let mut bands: Vec<(f32, f32, f32, f32)> = Vec::new(); // (y_min, y_max, x_min, x_max)
    for &i in &sorted {
        let it = &items[i].item;
        let y0 = it.y;
        let y1 = it.y + it.height.max(0.0);
        let x0 = it.x;
        let x1 = it.x + it.width.max(0.0);
        if let Some(last) = bands.last_mut() {
            let center = (last.0 + last.1) * 0.5;
            if (y0 - center).abs() <= band_tol || y0 <= last.1 + band_tol {
                last.0 = last.0.min(y0);
                last.1 = last.1.max(y1);
                last.2 = last.2.min(x0);
                last.3 = last.3.max(x1);
                continue;
            }
        }
        bands.push((y0, y1, x0, x1));
    }
    if bands.is_empty() {
        return None;
    }
    let is_wide = |b: &(f32, f32, f32, f32)| -> bool { (b.3 - b.2) >= width_threshold };

    // Walk top→bottom. For each run of consecutive wide bands (close enough to
    // each other to count as a single banner stack), check above/below clearance
    // and emit a cut if isolated.
    let mut i = 0;
    while i < bands.len() {
        if !is_wide(&bands[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        // Extend through consecutive wide bands separated by less than the
        // clearance threshold — multi-line title + authors counts as one
        // banner stack.
        while end + 1 < bands.len()
            && is_wide(&bands[end + 1])
            && bands[end + 1].0 - bands[end].1 < min_clearance
        {
            end += 1;
        }
        let banner_top = bands[start].0;
        let banner_bot = bands[end].1;
        let above_y = start.checked_sub(1).map(|i| bands[i].1);
        let below_y = bands.get(end + 1).map(|band| band.0);
        let above_clear = above_y.is_none_or(|ay| banner_top - ay >= min_clearance);
        let below_clear = below_y.is_none_or(|by| by - banner_bot >= min_clearance);

        if above_clear && below_clear {
            // Prefer cutting BELOW the banner so it becomes the top region of
            // the split (matches natural reading order). Fall back to cutting
            // above only when there's nothing below to cut against.
            let cut_y = if let Some(by) = below_y {
                (banner_bot + by) * 0.5
            } else if let Some(ay) = above_y {
                (ay + banner_top) * 0.5
            } else {
                // Banner spans the whole region — no productive cut.
                i = end + 1;
                continue;
            };
            // Skip degenerate cuts that would leave one side empty.
            if cut_y > bbox.y + 1.0 && cut_y < bbox.y + bbox.height - 1.0 {
                return Some(CutCandidate {
                    axis: CutAxis::Horizontal,
                    position: cut_y,
                    score: f32::INFINITY,
                });
            }
        }
        i = end + 1;
    }
    None
}

fn xy_cut_rec(
    items: &[ProjectedTextItem],
    idxs: Vec<usize>,
    bbox: Rect,
    depth: u32,
    inherited_tabular: bool,
    median_h: f32,
    leaves: &mut Vec<Vec<usize>>,
) {
    if idxs.len() <= XY_MIN_ITEMS_TO_CUT || depth >= XY_MAX_DEPTH {
        leaves.push(idxs);
        return;
    }
    // Banner cut wins over density-based valleys. Score is f32::INFINITY so
    // the existing comparison logic naturally selects it.
    let banner = xy_find_banner_cut(items, &idxs, &bbox, median_h);
    let h = xy_find_best_cut(items, &idxs, &bbox, CutAxis::Horizontal, median_h);
    let v = xy_find_best_cut(items, &idxs, &bbox, CutAxis::Vertical, median_h);

    // Probe the histogram even when density cuts exist: its fill gate detects tabular regions.
    let mut region_tabular = false;
    let column = xy_find_column_cut(items, &idxs, &bbox, median_h, &mut region_tabular);
    let effective_tabular = region_tabular || (inherited_tabular && column.is_none());
    let crossing = if effective_tabular {
        None
    } else {
        v.or(column)
            .and_then(|c| xy_find_crossing_line_cut(items, &idxs, c.position, median_h))
    };
    let v = v.filter(|_| !effective_tabular);
    let (first, second) = match (h, v) {
        (Some(h), Some(v)) if v.score > h.score * XY_V_PREFERENCE_MARGIN => (Some(v), Some(h)),
        _ => (h, v),
    };
    // Prefer a spanning banner or heading, then a density valley, then the column histogram.
    // Avoid re-testing a histogram cut already represented by a density candidate.
    let fallback = column.filter(|_| {
        ![banner, crossing, first, second]
            .into_iter()
            .flatten()
            .any(|c| c.is_histogram())
    });
    for cut in [banner, crossing, first, second, fallback]
        .into_iter()
        .flatten()
    {
        let (left, right): (Vec<_>, Vec<_>) = if cut.is_histogram() {
            let sorted = sorted_by_baseline(items, &idxs);
            let tolerance = (median_h * 0.5).max(2.);
            let mut rows = 0;
            let mut straddling = 0;
            for band in y_bands(items, &sorted, tolerance) {
                let xs = band
                    .iter()
                    .map(|&i| items[i].item.x)
                    .filter(|x| x.is_finite());
                let left = xs.clone().any(|x| x < cut.position);
                let right = xs.into_iter().any(|x| x >= cut.position);
                rows += usize::from(left || right);
                straddling += usize::from(left && right);
            }
            if rows > 0 && straddling as f32 / rows as f32 >= 0.25 {
                idxs.iter()
                    .copied()
                    .partition(|&i| items[i].item.x < cut.position)
            } else {
                // Wrapped lines stay together when few baselines cross the apparent gutter.
                let (mut left, mut right) = (Vec::new(), Vec::new());
                for band in y_bands(items, &sorted, tolerance) {
                    let goes_left = band.iter().any(|&i| {
                        let x = items[i].item.x;
                        x.is_finite() && x < cut.position
                    });
                    if goes_left {
                        left.extend_from_slice(band);
                    } else {
                        right.extend_from_slice(band);
                    }
                }
                (left, right)
            }
        } else {
            idxs.iter().copied().partition(|&i| {
                let it = &items[i].item;
                let center = match cut.axis {
                    CutAxis::Horizontal => it.y + it.height.max(0.) * 0.5,
                    CutAxis::Vertical => it.x + it.width.max(0.) * 0.5,
                };
                center < cut.position
            })
        };
        if left.is_empty() || right.is_empty() {
            continue;
        }
        let (left_bbox, right_bbox) = xy_split_bbox(&bbox, &cut);

        // A root banner may isolate a one-line heading. Deeper cuts must preserve paragraph continuity.
        let root_banner = cut.axis == CutAxis::Horizontal && cut.score.is_infinite() && depth == 0;
        if !root_banner {
            let lc = xy_distinct_lines(items, &left, median_h);
            let rc = xy_distinct_lines(items, &right, median_h);
            if lc.min(rc) < XY_MIN_LINES_PER_H_SIDE {
                if cut.axis == CutAxis::Vertical || lc.max(rc) < XY_MIN_LINES_PER_H_SIDE {
                    continue;
                }
                // Allow a single heading if it spans the wider side's column gutter.
                let (thin, wide, bounds) = if lc < rc {
                    (&left, &right, &right_bbox)
                } else {
                    (&right, &left, &left_bbox)
                };
                let Some(gutter) = column_cut_x(items, wide, bounds, median_h) else {
                    continue;
                };
                let (x1, x2) = x_extent(items, thin);
                if !(x1 < gutter - 1. && x2 > gutter + 1.) {
                    continue;
                }
            }
        }

        let child_inherited_tabular = effective_tabular && cut.axis == CutAxis::Horizontal;
        for (indices, bounds) in [(left, left_bbox), (right, right_bbox)] {
            xy_cut_rec(
                items,
                indices,
                bounds,
                depth + 1,
                child_inherited_tabular,
                median_h,
                leaves,
            );
        }
        return;
    }
    leaves.push(idxs);
}

/// Build the page's XY-cut body region tree.
///
/// Exclude isolated footer numbers from both density/banner cuts and the root
/// bounds. One extra bottom line can change which column split is accepted and
/// alter reading order. Retain the original items for a detached footer line.
fn xy_cut(items: &[ProjectedTextItem], page_width: f32, page_height: f32) -> Vec<Vec<usize>> {
    let all: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(i, it)| {
            !it.item.text.is_empty() && !isolated_numeric_footer(items, *i, page_width, page_height)
        })
        .map(|(i, _)| i)
        .collect();
    if all.is_empty() {
        return Vec::new();
    }
    let bbox = xy_root_bbox(items, &all, page_width, page_height);
    let median_h = xy_median_line_height(items, &all);
    let mut leaves = Vec::new();
    xy_cut_rec(items, all, bbox, 0, false, median_h, &mut leaves);
    leaves
}

/// One recognized line in page points: left, top, width and height.
pub(super) struct OcrLine {
    pub bx: [f32; 4],
    pub text: String,
    /// Quarter-turn rotation in degrees counter-clockwise.
    pub rotation: f32,
    pub font_size: f32,
    pub confidence: f32,
    pub faint: bool,
}

fn canonical_quarter(rot: f32) -> u32 {
    ((rot.rem_euclid(360.0) / 90.0).round() as u32 % 4) * 90
}

/// The quarter turn a line's polygon reads at, from its longer side. Near-square polygons have no reliable reading axis and count as upright.
pub(super) fn polygon_rotation(poly: &[[f32; 2]; 4]) -> f32 {
    let e0 = [poly[1][0] - poly[0][0], poly[1][1] - poly[0][1]];
    let e1 = [poly[2][0] - poly[1][0], poly[2][1] - poly[1][1]];
    let len0 = (e0[0] * e0[0] + e0[1] * e0[1]).sqrt();
    let len1 = (e1[0] * e1[0] + e1[1] * e1[1]).sqrt();
    if len0.max(len1) < 1.0 {
        return 0.0;
    }
    let (longer, shorter) = if len0 >= len1 {
        (len0, len1)
    } else {
        (len1, len0)
    };
    if shorter > 0.0 && longer / shorter < 1.3 {
        return 0.0;
    }
    let reading = if len0 >= len1 { e0 } else { e1 };
    // atan2 with screen-down y, negated for the counter-clockwise angle.
    canonical_quarter(-reading[1].atan2(reading[0]).to_degrees()) as f32
}

/// Strip table border misreads (`|`, brackets) from around numeric cell text.
fn clean_ocr_table_artifacts(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let without_artifacts: &str = trimmed
        .trim_start_matches(['|', '[', ']', '(', ')', '{', '}'])
        .trim_end_matches(['|', '[', ']', '(', ')', '{', '}'])
        .trim();
    if without_artifacts.is_empty() {
        return trimmed.to_string();
    }
    // Only numeric-looking content is cleaned, so "(note)" keeps its brackets.
    let is_numeric_ish = without_artifacts
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | ' ' | '%' | '-' | '+' | '*' | '/'))
        || without_artifacts == "N/A"
        || without_artifacts == "Z"
        || without_artifacts == "-";
    if is_numeric_ish {
        // Parentheses directly around a number mark it negative, so that pair stays.
        if let Some((before, after)) = trimmed.split_once(without_artifacts)
            && before.ends_with('(')
            && after.starts_with(')')
        {
            return format!("({without_artifacts})");
        }
        without_artifacts.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Share of a page's text, by characters, that must share one quarter turn for the page to be read as a scan on its side or upside down.
const ROTATED_SCAN_MIN_SHARE: f32 = 0.7;

/// Project the recognized lines of a page without a text layer.
///
/// Returns the projected items, the quarter turns (0..=3) the page was read at, and the size of the frame the items are in. A page whose text mostly shares one rotation is turned upright first, and a quarter turn swaps the frame's sides.
pub(super) fn project_ocr_page(
    page: (f32, f32),
    lines: Vec<OcrLine>,
) -> (Vec<Projected>, usize, (f32, f32)) {
    let mut items: Vec<TextItem> = lines
        .into_iter()
        .filter(|line| line.confidence > 0.1)
        .filter_map(|line| {
            let text = clean_ocr_table_artifacts(&line.text);
            (!text.is_empty()).then(|| TextItem {
                text,
                x: line.bx[0],
                y: line.bx[1],
                width: line.bx[2],
                height: line.bx[3],
                rotation: line.rotation,
                font_size: line.font_size,
                ocr_faint: line.faint,
            })
        })
        .collect();
    let mut chars = [0usize; 4];
    for it in &items {
        chars[(canonical_quarter(it.rotation) / 90) as usize] += it.text.chars().count();
    }
    let total: usize = chars.iter().sum();
    let (mut turn, &top) = chars.iter().enumerate().max_by_key(|&(_, c)| *c).unwrap();
    if turn == 0 || total < 20 || (top as f32) < total as f32 * ROTATED_SCAN_MIN_SHARE {
        turn = 0;
    }
    let (w, h) = page;
    let mut frame = page;
    if turn != 0 {
        for it in &mut items {
            [it.x, it.y, it.width, it.height] =
                turn_box([it.x, it.y, it.width, it.height], turn, page);
            it.rotation = 0.0;
        }
        if turn != 2 {
            frame = (h, w);
        }
    }
    let boxes = items
        .into_iter()
        .map(|item| ProjectedTextItem {
            orig_x: item.x,
            orig_y: item.y,
            orig_width: item.width,
            orig_height: item.height,
            item,
            is_margin_line_number: false,
            rotated: false,
            d: 0.0,
        })
        .collect();
    (project_signals(frame.0, frame.1, boxes), turn, frame)
}

/// A box on the page, as left, top, width and height, in the reading frame of a page read at `turn` quarter turns.
pub(super) fn turn_box(b: [f32; 4], turn: usize, page: (f32, f32)) -> [f32; 4] {
    let [x, y, bw, bh] = b;
    let (w, h) = page;
    match turn {
        // Reading bottom to top: the page's top edge is on the left.
        1 => [h - (y + bh), x, bh, bw],
        2 => [w - (x + bw), h - (y + bh), bw, bh],
        // Reading top to bottom: the page's top edge is on the right.
        3 => [y, w - (x + bw), bh, bw],
        _ => b,
    }
}

/// A box of a turned page's reading frame, back on the page as left, top, width and height.
pub(super) fn unturn(b: [f32; 4], turn: usize, page: (f32, f32)) -> [f32; 4] {
    let [x, y, bw, bh] = b;
    let (w, h) = page;
    match turn {
        1 => [y, h - x - bw, bh, bw],
        2 => [w - x - bw, h - y - bh, bw, bh],
        3 => [w - y - bh, x, bh, bw],
        _ => b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(x: f32, y: f32, w: f32, text: &str) -> OcrLine {
        OcrLine {
            bx: [x, y, w, 12.0],
            text: text.to_string(),
            rotation: 0.0,
            font_size: 12.0,
            confidence: 0.95,
            faint: false,
        }
    }

    #[test]
    fn a_column_of_cells_forms_anchor_groups_on_its_shared_edges() {
        // A label column with ragged right edges and a value column whose cells share both edges.
        let mut lines = Vec::new();
        for (row, label) in ["Revenue", "Cost of sales", "Margin"]
            .into_iter()
            .enumerate()
        {
            let y = 100.0 + 30.0 * row as f32;
            lines.push(line(50.0, y, 8.0 * label.len() as f32, label));
            lines.push(line(300.0, y, 40.0, "1,234"));
        }
        let (items, turn, frame) = project_ocr_page((600.0, 800.0), lines);
        assert_eq!((turn, frame), (0, (600.0, 800.0)));
        assert_eq!(items.len(), 6);
        for item in &items {
            let value = item.text == "1,234";
            assert_eq!(
                (item.lc, item.rc, item.snap),
                (3, if value { 3 } else { 0 }, 'L')
            );
            assert!(!item.flow);
        }
    }

    #[test]
    fn a_page_read_sideways_is_projected_upright_and_boxes_map_back() {
        let page = (600.0, 800.0);
        // Lines running bottom to top, as on a page scanned a quarter turn clockwise.
        let lines: Vec<OcrLine> = (0..4)
            .map(|i| OcrLine {
                bx: [100.0 + 30.0 * i as f32, 200.0, 12.0, 300.0],
                rotation: 90.0,
                ..line(0.0, 0.0, 0.0, "sideways text line")
            })
            .collect();
        let (items, turn, frame) = project_ocr_page(page, lines);
        assert_eq!((turn, frame), (1, (800.0, 600.0)));
        // In the reading frame the first line is 300 wide and 12 tall.
        assert_eq!(items[0].bx, [300.0, 100.0, 300.0, 12.0]);
        assert_eq!(unturn(items[0].bx, turn, page), [100.0, 200.0, 12.0, 300.0]);
        for turn in 0..4 {
            let b = [40.0, 90.0, 120.0, 16.0];
            assert_eq!(unturn(turn_box(b, turn, page), turn, page), b);
        }
    }

    #[test]
    fn a_cut_search_skips_an_item_past_the_far_edge_of_its_box() {
        let item = |y: f32| ProjectedTextItem {
            item: TextItem {
                text: "word".to_string(),
                y,
                width: 40.0,
                height: 10.0,
                ..Default::default()
            },
            is_margin_line_number: false,
            rotated: false,
            d: 0.0,
            orig_x: 0.0,
            orig_y: y,
            orig_width: 40.0,
            orig_height: 10.0,
        };
        // The second item starts beyond the box, past the last density bucket.
        let items = [item(0.0), item(500.0)];
        let bbox = Rect {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
        };
        let cut = xy_find_best_cut(&items, &[0, 1], &bbox, CutAxis::Horizontal, 10.0);
        assert!(cut.is_none());
    }
}
