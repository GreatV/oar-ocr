//! Document structure analysis result types.
//!
//! This module defines the result types for document structure analysis,
//! including layout detection, table recognition, and formula recognition.

use super::text_region::TextRegion;
use crate::processors::BoundingBox;
use image::RgbImage;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::LazyLock;

/// Title numbering pattern for detecting section numbers like 1, 1.2, 1.2.3, (1), 一、etc.
/// This follows standard title numbering pattern.
static TITLE_NUMBERING_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?x)
        ^\s*
        (
            # Arabic numerals: 1, 1.2, 1.2.3, etc.
            [1-9][0-9]*(?:\.[1-9][0-9]*)*[\.、]?
            |
            # Parenthesized Arabic numerals: (1), (1.2), etc.
            [(（][1-9][0-9]*(?:\.[1-9][0-9]*)*[)）]
            |
            # Chinese numerals with punctuation: 一、 二、
            [一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾][、.]?
            |
            # Parenthesized Chinese numerals: （一）
            [(（][一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+[)）]
            |
            # Roman numerals with delimiter (period or followed by space)
            (?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\.|\b)
        )
        (\s+)
        (.*)
        $
    ",
    )
    .unwrap_or_else(|e| panic!("Invalid title numbering regex: {e}"))
});

fn is_section_keyword(s: &str) -> bool {
    matches!(
        s.trim().trim_end_matches(':').to_ascii_uppercase().as_str(),
        "ABSTRACT" | "INTRODUCTION" | "REFERENCES" | "REFERENCE"
    )
}

/// Format a paragraph title with automatic level detection based on numbering.
///
/// Following PaddleX's title formatting logic:
/// - Extracts numbering prefix (1.2.3, etc.)
/// - Determines heading level from number of dots
/// - Returns (level, formatted_title) where level starts from 2 (## for paragraph titles)
///
/// PaddleX logic: `level = dots + 1`, then uses `#{'#' * level}` which means:
/// - "1 Introduction" (0 dots) -> level=1 -> `## 1 Introduction`
/// - "2.1 Method" (1 dot) -> level=2 -> `### 2.1 Method`
/// - "2.1.1 Details" (2 dots) -> level=3 -> `#### 2.1.1 Details`
///
/// To align with PaddleX, we return level+1 to account for the extra `#`:
/// - "1 Introduction" -> (2, "1 Introduction") -> `## 1 Introduction`
/// - "2.1 Method" -> (3, "2.1 Method") -> `### 2.1 Method`
/// - "2.1.1 Details" -> (4, "2.1.1 Details") -> `#### 2.1.1 Details`
fn semantic_title_level_and_format(cleaned: &str) -> Option<(usize, String)> {
    let trimmed = cleaned.trim();

    // Common unnumbered top-level section headers.
    if is_section_keyword(trimmed) {
        return Some((2, trimmed.to_string()));
    }

    if let Some(captures) = TITLE_NUMBERING_REGEX.captures(cleaned) {
        let numbering = captures.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let title_content = captures.get(3).map(|m| m.as_str()).unwrap_or("");

        let dot_count = numbering.matches('.').count();
        let level = (dot_count + 2).clamp(2, 6);

        let formatted = if title_content.is_empty() {
            numbering.trim_end_matches('.').to_string()
        } else {
            format!(
                "{} {}",
                numbering.trim_end_matches('.'),
                title_content.trim_start()
            )
        };
        return Some((level, formatted));
    }

    None
}

fn semantic_title_level(text: &str) -> Option<usize> {
    let cleaned = text.replace("-\n", "").replace('\n', " ");
    semantic_title_level_and_format(&cleaned).map(|(level, _)| level)
}

fn format_title_with_level(title: &str, clustered_level: Option<usize>) -> (usize, String) {
    // Clean up line breaks
    let cleaned = title.replace("-\n", "").replace('\n', " ");
    if let Some((level, formatted)) = semantic_title_level_and_format(&cleaned) {
        return (level, formatted);
    }

    // No semantic signal: use voting hint from relative/font-size signals.
    let level = clustered_level.unwrap_or(2).clamp(2, 6);
    (level, cleaned)
}

/// Estimate per-title heading levels using three-signal voting:
/// 1) semantic numbering/keyword level
/// 2) relative indentation order
/// 3) font-size k-means (k<=4)
///
fn infer_paragraph_title_levels(elements: &[LayoutElement]) -> HashMap<usize, usize> {
    let title_indices: Vec<usize> = elements
        .iter()
        .enumerate()
        .filter(|(_, e)| e.element_type == LayoutElementType::ParagraphTitle)
        .map(|(idx, _)| idx)
        .collect();
    if title_indices.is_empty() {
        return HashMap::new();
    }

    let height_samples: Vec<(usize, f32)> = title_indices
        .iter()
        .filter_map(|&idx| {
            let e = &elements[idx];
            let height = (e.bbox.y_max() - e.bbox.y_min()).max(1.0);
            let line_h = height / e.num_lines.unwrap_or(1).max(1) as f32;
            let v = line_h.max(1.0);
            if v.is_finite() { Some((idx, v)) } else { None }
        })
        .collect();

    let indent_samples: Vec<(usize, f32)> = title_indices
        .iter()
        .filter_map(|&idx| {
            let x = elements[idx].bbox.x_min();
            if x.is_finite() { Some((idx, x)) } else { None }
        })
        .collect();
    let font_levels = infer_levels_by_kmeans_feature(&height_samples, true);
    // Smaller x_min (less indent) -> higher-level heading.
    let relative_levels = infer_levels_by_kmeans_feature(&indent_samples, false);

    let mut voted = HashMap::new();
    for idx in title_indices {
        let semantic = elements[idx].text.as_deref().and_then(semantic_title_level);
        let mut votes = [0; 7];
        for (level, weight) in [
            (semantic, 2),
            (font_levels.get(&idx).copied(), 1),
            (relative_levels.get(&idx).copied(), 1),
        ] {
            if let Some(level) = level {
                votes[level.clamp(1, 6)] += weight;
            }
        }
        // Break vote ties on semantic agreement, then shallower depth. An unclassified heading defaults to level 2.
        let best_level = (1..=6)
            .filter(|&level| votes[level] > 0)
            .max_by_key(|&level| {
                (
                    votes[level],
                    semantic == Some(level),
                    std::cmp::Reverse(level),
                )
            })
            .unwrap_or(2);
        voted.insert(idx, best_level.clamp(1, 6));
    }

    voted
}

/// Cluster one scalar feature into heading levels with 1D k-means.
///
/// `descending=true` means larger feature -> higher-level heading (smaller markdown depth).
/// `descending=false` means smaller feature -> higher-level heading.
fn infer_levels_by_kmeans_feature(
    samples: &[(usize, f32)],
    descending: bool,
) -> HashMap<usize, usize> {
    if samples.len() < 2 {
        return HashMap::new();
    }

    let mut values: Vec<f32> = samples.iter().map(|(_, v)| *v).collect();
    values.sort_by(|a, b| a.total_cmp(b));
    let unique_count = values
        .windows(2)
        .filter(|w| (w[1] - w[0]).abs() > 1e-3)
        .count()
        + 1;
    let k = unique_count.clamp(1, 4).min(samples.len());
    if k <= 1 {
        return HashMap::new();
    }

    let mut centroids = (0..k)
        .map(|i| {
            let pos = ((i as f32 + 0.5) / k as f32 * values.len() as f32).floor() as usize;
            values[pos.min(values.len() - 1)]
        })
        .collect::<Vec<_>>();

    let closest = |value: f32, centroids: &[f32]| {
        centroids
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (value - **a).abs().total_cmp(&(value - **b).abs()))
            .unwrap()
            .0
    };
    for _ in 0..16 {
        let mut sums = vec![0.0f32; k];
        let mut counts = vec![0usize; k];
        for (_, value) in samples {
            let best_idx = closest(*value, &centroids);
            sums[best_idx] += *value;
            counts[best_idx] += 1;
        }
        for idx in 0..k {
            if counts[idx] > 0 {
                centroids[idx] = sums[idx] / counts[idx] as f32;
            }
        }
    }

    let mut order: Vec<_> = (0..k).collect();
    order.sort_by(|&a, &b| {
        let cmp = centroids[a].total_cmp(&centroids[b]);
        if descending { cmp.reverse() } else { cmp }
    });
    let mut levels = vec![2; k];
    for (rank, cluster) in order.into_iter().enumerate() {
        levels[cluster] += rank;
    }
    samples
        .iter()
        .map(|&(i, value)| (i, levels[closest(value, &centroids)]))
        .collect()
}

/// A detected document region block (from PP-DocBlockLayout).
///
/// Region blocks represent hierarchical groupings of layout elements,
/// typically columns or logical sections of a document. They are used
/// for hierarchical reading order determination.
///
/// # PP-StructureV3 Alignment
///
/// PP-DocBlockLayout detects "region" type blocks that group related
/// layout elements together. Elements within the same region should
/// be read together before moving to the next region.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionBlock {
    /// Bounding box of the region
    pub bbox: BoundingBox,
    /// Confidence score of the detection
    pub confidence: f32,
    /// Index of this region in the reading order
    pub order_index: Option<u32>,
    /// Indices of layout elements that belong to this region
    pub element_indices: Vec<usize>,
}

/// Page continuation flags for multi-page document processing.
///
/// These flags indicate whether the page starts or ends in the middle of
/// a semantic paragraph, which is crucial for properly concatenating
/// markdown output from multiple pages.
///
/// - `paragraph_start`: `false` means this page continues a paragraph from previous page
/// - `paragraph_end`: `false` means this page's content continues to next page
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageContinuationFlags {
    /// Whether the first element on this page is a paragraph continuation
    pub paragraph_start: bool,
    /// Whether the last element on this page continues to the next page
    pub paragraph_end: bool,
}

impl PageContinuationFlags {
    pub fn new(paragraph_start: bool, paragraph_end: bool) -> Self {
        Self {
            paragraph_start,
            paragraph_end,
        }
    }

    /// Returns the tuple format (is_start, is_end) for compatibility
    pub fn as_tuple(&self) -> (bool, bool) {
        (self.paragraph_start, self.paragraph_end)
    }
}

/// Result of document structure analysis.
///
/// This struct contains all the results from analyzing a document's structure,
/// including layout elements, tables, formulas, and OCR results.
///
/// # Coordinate System
///
/// The coordinate system of bounding boxes depends on which preprocessing was applied:
///
/// - **No preprocessing / Orientation correction only**: Boxes are in the original
///   input image's coordinate system (`rectified_img`, when populated by `OARStructure`,
///   holds that same original image so crops and visualizations align with the boxes).
///
/// - **Rectification applied** (UVDoc): Boxes remain in the **rectified image's
///   coordinate system** (`rectified_img`), since UVDoc warps cannot be precisely
///   inverted. Use `rectified_img` for visualization instead of the original image.
///
/// - **Both orientation and rectification**: Boxes are in the rectified coordinate system
///   (rectification takes precedence since it's applied after orientation correction).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StructureResult {
    /// Path to the input image file
    pub input_path: Arc<str>,
    /// Index of the image in a batch (0 for single image processing)
    pub index: usize,
    /// Pixel width of the image the boxes are in: the input image, or the rectified image when document rectification ran. Zero when the result was not produced from an image.
    #[serde(default)]
    pub width: u32,
    /// Pixel height of the image the boxes are in.
    #[serde(default)]
    pub height: u32,
    /// Detected layout elements (text regions, tables, figures, etc.)
    pub layout_elements: Vec<LayoutElement>,
    /// Recognized tables with their structure and content
    pub tables: Vec<TableResult>,
    /// Recognized mathematical formulas
    pub formulas: Vec<FormulaResult>,
    /// OCR text regions (if OCR was integrated)
    pub text_regions: Option<Vec<TextRegion>>,
    /// Document orientation angle (if orientation correction was used)
    pub orientation_angle: Option<f32>,
    /// Detected region blocks for hierarchical ordering (PP-DocBlockLayout)
    /// When present, layout_elements are already sorted by region hierarchy
    pub region_blocks: Option<Vec<RegionBlock>>,
    /// Rectified image (if document rectification was used)
    /// Note: Bounding boxes are already transformed back to original coordinates for rotation,
    /// but for rectification (UVDoc), boxes are in the rectified image's coordinate system.
    /// Use this image for visualization when rectification was applied.
    #[serde(skip)]
    pub rectified_img: Option<Arc<RgbImage>>,
    /// Page continuation flags for multi-page document processing.
    /// This indicates whether this page continues a paragraph from the previous page
    /// or continues to the next page, which is crucial for proper markdown concatenation.
    pub page_continuation_flags: Option<PageContinuationFlags>,
}

impl StructureResult {
    /// Creates a new structure result.
    pub fn new(input_path: impl Into<Arc<str>>, index: usize) -> Self {
        Self {
            input_path: input_path.into(),
            index,
            ..Self::default()
        }
    }

    /// Set the document orientation in degrees, or clear it with `None`.
    pub fn with_orientation_angle(mut self, angle: impl Into<Option<f32>>) -> Self {
        self.orientation_angle = angle.into();
        self
    }

    /// Attach the image in the result's coordinate frame and use its pixel dimensions for export.
    pub fn with_rectified_img(mut self, image: impl Into<Arc<RgbImage>>) -> Self {
        let image = image.into();
        (self.width, self.height) = image.dimensions();
        self.rectified_img = Some(image);
        self
    }

    /// Sets the pixel size of the image the boxes are in.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Adds layout elements to the result.
    pub fn with_layout_elements(mut self, elements: Vec<LayoutElement>) -> Self {
        self.layout_elements = elements;
        self
    }

    /// Adds tables to the result.
    pub fn with_tables(mut self, tables: Vec<TableResult>) -> Self {
        self.tables = tables;
        self
    }

    /// Adds formulas to the result.
    pub fn with_formulas(mut self, formulas: Vec<FormulaResult>) -> Self {
        self.formulas = formulas;
        self
    }

    /// Adds OCR text regions to the result.
    pub fn with_text_regions(mut self, regions: Vec<TextRegion>) -> Self {
        self.text_regions = Some(regions);
        self
    }

    /// Adds region blocks to the result (PP-DocBlockLayout).
    ///
    /// Region blocks represent hierarchical groupings of layout elements.
    /// When set, layout_elements should already be sorted by region hierarchy.
    pub fn with_region_blocks(mut self, blocks: Vec<RegionBlock>) -> Self {
        self.region_blocks = Some(blocks);
        self
    }

    /// Sets page continuation flags for multi-page document processing.
    pub fn with_page_continuation_flags(mut self, flags: PageContinuationFlags) -> Self {
        self.page_continuation_flags = Some(flags);
        self
    }

    /// Converts the result to a Markdown string.
    ///
    /// Follows PP-StructureV3's formatting rules:
    /// - DocTitle: `# title`
    /// - ParagraphTitle: Auto-detect numbering (1.2.3 -> ###)
    /// - Formula: `$$latex$$`
    /// - Table: HTML with border
    /// - Images: `![Figure](caption)`
    ///
    /// Note: Low-confidence text elements that overlap with table regions are filtered out
    /// to avoid duplicate content from table OCR.
    pub fn to_markdown(&self) -> String {
        use LayoutElementType::*;
        let elements = &self.layout_elements;
        let table_bboxes: Vec<_> = elements
            .iter()
            .filter(|e| e.element_type == Table)
            .map(|e| &e.bbox)
            .collect();
        let original_image_width = self.page_width().unwrap_or(1.0);
        let separate = |md: &mut String| {
            if !md.is_empty() {
                md.push_str("\n\n");
            }
        };
        let mut md = String::new();
        let paragraph_title_levels = infer_paragraph_title_levels(elements);
        // Track the most recent Text/ReferenceContent element so paragraph
        // continuation works across intervening figures/tables.
        let mut prev_text_element: Option<&LayoutElement> = None;

        for (idx, element) in elements.iter().enumerate() {
            let kind = element.element_type;
            if kind.is_header()
                || kind.is_footer()
                || matches!(kind, Number | AsideText | FormulaNumber)
            {
                continue;
            }
            // Suppress low-confidence OCR fragments inside a table.
            if kind == Text
                && element.confidence < 0.7
                && table_bboxes.iter().any(|b| element.bbox.ioa(b) > 0.3)
            {
                continue;
            }
            let is_continuation =
                kind == Text && prev_text_element.is_some_and(|prev| !get_seg_flag(element, prev));

            match kind {
                // Document title
                DocTitle => {
                    separate(&mut md);
                    if let Some(text) = &element.text {
                        let cleaned = clean_ocr_text(text);
                        // Downgrade section-level keywords to ## when misclassified as DocTitle
                        md.push_str(if is_section_keyword(&cleaned) {
                            "## "
                        } else {
                            "# "
                        });
                        md.push_str(&cleaned);
                    }
                }
                // Paragraph/section title - auto-detect numbering for level
                ParagraphTitle => {
                    separate(&mut md);
                    if let Some(text) = &element.text {
                        let cleaned = clean_ocr_text(text);
                        let clustered = paragraph_title_levels.get(&idx).copied();
                        let (level, formatted_title) = format_title_with_level(&cleaned, clustered);
                        for _ in 0..level {
                            md.push('#');
                        }
                        md.push(' ');
                        md.push_str(&formatted_title);
                    } else {
                        md.push_str("## ");
                    }
                }
                // Table - preserve HTML structure with border and center alignment
                // Following PaddleX's format with <div style="text-align: center;"> wrapper
                Table => {
                    separate(&mut md);
                    if let Some(html) = self.block_content(element) {
                        let bordered = html.replacen("<table>", "<table border=\"1\">", 1);
                        md.push_str(&format!(
                            "<div style=\"text-align: center;\">{}</div>",
                            clean_ocr_text(&bordered)
                        ));
                    } else {
                        md.push_str("[Table]");
                    }
                }
                // Formula - detect inline vs display formula based on context
                Formula => {
                    // Extract and clean LaTeX content; skip if empty
                    let raw = element.text.as_deref().unwrap_or("").trim();
                    if raw.is_empty() {
                        continue;
                    }
                    let latex_content = if raw.starts_with("$$") && raw.ends_with("$$") {
                        &raw[2..raw.len() - 2]
                    } else if raw.starts_with('$') && raw.ends_with('$') {
                        &raw[1..raw.len() - 1]
                    } else {
                        raw
                    };
                    // Both nearest non-formula neighbors must be text on the same baseline.
                    let body = |e: &&LayoutElement| !e.element_type.is_formula();
                    let same_line = |e: &LayoutElement| {
                        matches!(e.element_type, Text | ReferenceContent)
                            && is_same_line(&element.bbox, &e.bbox)
                    };
                    let is_inline = elements[..idx]
                        .iter()
                        .rev()
                        .find(body)
                        .is_some_and(same_line)
                        && elements[idx + 1..].iter().find(body).is_some_and(same_line);

                    if is_inline {
                        // Inline formula: use $...$
                        md.push('$');
                        md.push_str(latex_content);
                        md.push_str("$ ");
                    } else {
                        // Display formula: use $$...$$
                        separate(&mut md);
                        md.push_str("$$");
                        md.push_str(latex_content);
                        md.push_str("$$");
                    }
                }
                // Image/Chart - figure format with center alignment
                Image | Chart => {
                    separate(&mut md);
                    let (x1, y1, x2, y2) = element.bbox.aabb();
                    let width = (((x2 - x1) / original_image_width * 100.0) as u32).clamp(1, 100);
                    md.push_str(&format!("<div style=\"text-align: center;\"><img src=\"imgs/img_in_{}_box_{x1:.0}_{y1:.0}_{x2:.0}_{y2:.0}.jpg\" alt=\"Image\" width=\"{width}%\" /></div>", element.element_type.as_str()));
                }
                // Seal - show as image with text
                Seal => {
                    separate(&mut md);
                    md.push_str("![Seal]");
                    if let Some(text) = &element.text {
                        md.push_str("\n> ");
                        md.push_str(text);
                    }
                }
                kind => {
                    if let Some(text) = &element.text {
                        let cleaned = clean_ocr_text(text);
                        let bullets = has_bullet_markers(&cleaned);
                        if !is_continuation || bullets {
                            separate(&mut md);
                        }
                        match kind {
                            kind if kind.is_caption() => md.push_str(&format!(
                                "<div style=\"text-align: center;\">{cleaned} </div>"
                            )),
                            Abstract => md.push_str(&format_first_line(
                                text,
                                " ",
                                &["abstract", "摘要"],
                                "## ",
                            )),
                            Reference => md.push_str(&format_first_line(
                                text,
                                "\n",
                                &["references", "参考文献"],
                                "## ",
                            )),
                            Content => md.push_str(&format_content_block(text)),
                            List => append_bullets(format_text_block(text).lines(), &mut md),
                            Algorithm => md.push_str(text.trim_matches('\n')),
                            _ if bullets => append_bullets(cleaned.split(BULLET_MARKERS), &mut md),
                            _ => md.push_str(&format_text_block(text)),
                        }
                    }
                }
            }

            if matches!(kind, Text | ReferenceContent) {
                prev_text_element = Some(element);
            }
        }
        md.trim().to_string()
    }

    /// Calculates the page continuation flags for this result.
    ///
    /// This follows PaddleX's `get_seg_flag` logic to determine whether
    /// the page starts/ends in the middle of a semantic paragraph.
    ///
    /// Returns (paragraph_start, paragraph_end) where:
    /// - `paragraph_start`: false means page continues from previous
    /// - `paragraph_end`: false means content continues to next page
    pub fn calculate_continuation_flags(&self) -> PageContinuationFlags {
        use LayoutElementType::*;
        let mut text = self.layout_elements.iter().filter(|e| {
            matches!(
                e.element_type,
                Text | DocTitle | ParagraphTitle | Abstract | Reference
            )
        });
        let Some(first) = text.next() else {
            return PageContinuationFlags::new(true, true);
        };
        let last = text.next_back().unwrap_or(first);
        let width = self.page_width();
        PageContinuationFlags::new(
            first.bbox.x_min() <= width.map_or(50., |w| w * 0.05),
            width.is_none_or(|w| last.bbox.x_max() <= w - w * 0.1),
        )
    }

    fn page_width(&self) -> Option<f32> {
        self.rectified_img
            .as_ref()
            .map(|img| img.width() as f32)
            .or_else(|| {
                self.layout_elements
                    .iter()
                    .map(|e| e.bbox.x_max())
                    .reduce(f32::max)
            })
    }

    /// Converts the result to an HTML string.
    ///
    /// Follows PP-StructureV3's formatting rules with semantic HTML tags.
    pub fn to_html(&self) -> String {
        let mut html = String::from(
            "<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"UTF-8\">\n</head>\n<body>\n",
        );

        use LayoutElementType::*;
        for element in &self.layout_elements {
            let text = element.text.as_deref();
            let (open, close) = match element.element_type {
                DocTitle => ("<h1>", "</h1>\n"),
                ParagraphTitle => ("<h2>", "</h2>\n"),
                Formula | FormulaNumber => ("<p class=\"formula\">$$", "$$</p>\n"),
                Abstract => (
                    "<section class=\"abstract\">\n<h3>Abstract</h3>\n<p>",
                    "</p>\n</section>\n",
                ),
                Reference | ReferenceContent => {
                    ("<section class=\"references\">\n<p>", "</p>\n</section>\n")
                }
                kind if kind.is_header() => ("<header>", "</header>\n"),
                kind if kind.is_footer() => ("<footer>", "</footer>\n"),
                Table => {
                    if let Some(table) = self.block_content(element) {
                        html.push_str(&table.replacen(
                            "<table>",
                            "<table border=\"1\" style=\"border-collapse: collapse;\">",
                            1,
                        ));
                        html.push('\n');
                    } else {
                        html.push_str("<p>[Table]</p>\n");
                    }
                    continue;
                }
                Image | Chart | Seal => {
                    html.push_str(if element.element_type == Seal {
                        "<figure class=\"seal\">\n<img alt=\"Seal\" />\n"
                    } else {
                        "<figure>\n<img alt=\"Figure\" />\n"
                    });
                    if let Some(text) = text {
                        html.push_str(&format!(
                            "<figcaption>{}</figcaption>\n",
                            Self::escape_html(text)
                        ));
                    }
                    html.push_str("</figure>\n");
                    continue;
                }
                List => {
                    html.push_str("<ul>\n");
                    for line in text.unwrap_or_default().lines() {
                        html.push_str(&format!("<li>{}</li>\n", Self::escape_html(line)));
                    }
                    html.push_str("</ul>\n");
                    continue;
                }
                _ if text.is_none() => continue,
                kind if kind.is_caption() => ("<figcaption>", "</figcaption>\n"),
                _ => ("<p>", "</p>\n"),
            };
            html.push_str(open);
            if let Some(text) = text {
                html.push_str(&Self::escape_html(text));
            }
            html.push_str(close);
        }
        html.push_str("</body>\n</html>");
        html
    }

    /// Escapes HTML special characters.
    fn escape_html(text: &str) -> String {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
            .replace('\'', "&#39;")
    }

    /// Export layout, recognized text, tables and formulas as DocLang in reading order, with boxes normalized to [`width`](Self::width) by [`height`](Self::height).
    pub fn to_doclang(&self) -> String {
        let mut xml = String::from("<doclang>");
        for element in &self.layout_elements {
            let bbox =
                super::doclang::normalize(element.bbox.aabb().into(), self.width, self.height);
            super::doclang::push_block(
                &mut xml,
                element.export_label(),
                bbox,
                self.block_content(element).as_deref().unwrap_or(""),
            );
        }
        xml.push_str("</doclang>");
        xml
    }

    /// Exports this page in the shared page JSON format.
    ///
    /// This is the versioned interchange format documented in
    /// `docs/page-format.md`, emitted identically by the vision-language
    /// pipeline's `PageDocument::to_json`, so consumers get one shape
    /// from either pipeline. Blocks follow the layout elements in reading
    /// order with canonical `type` labels (the original model label rides in
    /// `label` when it differs), pixel bounding boxes, explicit reading
    /// order indices, and recognized content (text, table HTML, or formula
    /// LaTeX). Structured table and formula detail stays in
    /// the result's `Serialize` output (`serde_json::to_value`), and `markdown` is the
    /// [`to_markdown`](Self::to_markdown) rendering.
    ///
    /// The page size is [`width`](Self::width) by [`height`](Self::height),
    /// the pixel dimensions of the coordinate space the boxes are in: the
    /// input image, whose coordinates orientation correction maps boxes back
    /// to, or the rectified image when document rectification (UVDoc) is
    /// enabled, since rectification cannot be inverted. Table content comes
    /// from the paired [`TableResult`] HTML (the plain table, without the
    /// exporters' border and centering styling), because stitching leaves
    /// table element text empty.
    pub fn to_json(&self) -> serde_json::Value {
        let blocks = self
            .layout_elements
            .iter()
            .map(|element| {
                let canonical = element.export_label();
                let mut block = serde_json::json!({
                    "type": canonical,
                    "bbox": element.bbox.aabb(),
                    "order": element.order_index,
                    "confidence": element.confidence,
                    "angle": null,
                    "content": self.block_content(element),
                });
                // The original label rides along only when it differs from
                // the canonical type.
                if let Some(label) = &element.label
                    && !label.eq_ignore_ascii_case(canonical)
                {
                    block["label"] = serde_json::Value::String(label.clone());
                }
                block
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "version": 1,
            "pipeline": "classic",
            "page": {
                "index": self.index,
                "width": self.width,
                "height": self.height,
                "angle": self.orientation_angle,
            },
            "blocks": blocks,
            "markdown": self.to_markdown(),
            "raw_output": null,
            "diagnostics": [],
        })
    }

    /// A layout element's page-JSON content: table HTML or formula LaTeX
    /// from the paired result, otherwise the stitched element text.
    fn block_content(&self, element: &LayoutElement) -> Option<String> {
        match element.element_type {
            LayoutElementType::Table => self
                .tables
                .iter()
                .find(|table| table.bbox.iou(&element.bbox) > 0.5)
                .and_then(|table| table.html_structure.as_deref())
                .map(simplify_table_html),
            // Inline formulas have their element text cleared after being
            // injected into the surrounding text, so read the recognized LaTeX
            // from the paired formula result.
            LayoutElementType::Formula => self
                .formulas
                .iter()
                .find(|formula| formula.bbox.iou(&element.bbox) > 0.5)
                .map(|formula| formula.latex.clone())
                .or_else(|| element.text.clone()),
            _ => element.text.clone(),
        }
    }

    /// Saves the analysis results to the specified directory.
    ///
    /// This generates:
    /// - `*_res.json`: The full structured result
    /// - `*_res.html`: An HTML representation
    ///
    /// Note: Markdown export with image extraction should use the example utilities
    /// (`examples/utils/markdown.rs`) instead, as that requires I/O operations
    /// that belong in the application layer. Use `StructureResult::to_markdown()`
    /// for pure markdown generation without side effects.
    ///
    /// # Arguments
    ///
    /// * `output_dir` - Directory to save the output files
    /// * `to_json` - If true, save a JSON representation
    /// * `to_html` - If true, save an HTML representation
    pub fn save_results(
        &self,
        output_dir: impl AsRef<Path>,
        to_json: bool,
        to_html: bool,
    ) -> std::io::Result<()> {
        let output_dir = output_dir.as_ref();
        if !output_dir.exists() {
            std::fs::create_dir_all(output_dir)?;
        }

        // A PDF reference such as report.pdf#3 uses report_3 as its file stem.
        let path = self.input_path.as_ref();
        let (base, page) = path
            .rsplit_once('#')
            .map_or((path, None), |(base, page)| (base, Some(page)));
        let stem = Path::new(base)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("result");
        let stem = page.map_or_else(|| stem.to_owned(), |page| format!("{stem}_{page}"));

        // Save JSON
        if to_json {
            let json_path = output_dir.join(format!("{}.json", stem));
            let json_file = std::fs::File::create(json_path)?;
            serde_json::to_writer_pretty(json_file, self)?;
        }

        // Save HTML
        if to_html {
            let html_path = output_dir.join(format!("{}.html", stem));
            std::fs::write(html_path, self.to_html())?;
        }

        Ok(())
    }
}

/// Determines paragraph continuity flags for the current element relative to the previous.
///
/// This implements PaddleX's `get_seg_flag` logic from `layout_parsing/utils.py`:
/// - `seg_start_flag = true` means this element starts a NEW paragraph
/// - `seg_start_flag = false` means this element CONTINUES the previous paragraph
///
/// The logic checks whether:
/// 1. Previous block's last line ends near the right edge (text fills to right)
/// 2. Current block's first line starts near the left edge (no indentation)
/// 3. Previous block has more than one line
/// 4. The two blocks are horizontally close enough
///
/// Returns `seg_start_flag` (true = new paragraph, false = continuation).
fn get_seg_flag(current: &LayoutElement, prev: &LayoutElement) -> bool {
    const COORD_THRESHOLD: f32 = 10.0;

    let seg_start = current.seg_start_x.unwrap_or(current.bbox.x_min());
    let (left, _, right, _) = current.bbox.aabb();
    let (prev_left, _, prev_right, _) = prev.bbox.aabb();
    let prev_end = prev.seg_end_x.unwrap_or(prev_right);
    let (context_left, context_right, gap) = if left < prev_right && right > prev_left {
        (left.min(prev_left), right.max(prev_right), 0.)
    } else {
        (left, right, (left - prev_right).abs())
    };
    !((context_right - prev_end).abs() < COORD_THRESHOLD
        && seg_start - context_left < COORD_THRESHOLD
        && prev.num_lines.unwrap_or(1) > 1
        && gap < (prev_right - prev_left).max(right - left))
}

/// Concatenates markdown content from multiple pages into a single document.
///
/// This follows PaddleX's `concatenate_markdown_pages` logic to intelligently
/// merge pages while preserving paragraph continuity.
///
/// # Arguments
///
/// * `results` - Slice of structure results from multiple pages (in order)
///
/// # Returns
///
/// A single markdown string with all pages properly concatenated
pub fn concatenate_markdown_pages(results: &[StructureResult]) -> String {
    if results.is_empty() {
        return String::new();
    }

    if results.len() == 1 {
        return results[0].to_markdown();
    }

    let mut markdown = String::new();
    let mut prev_page_end_flag = true; // First page is treated as starting fresh

    for result in results.iter() {
        let flags = result
            .page_continuation_flags
            .as_ref()
            .cloned()
            .unwrap_or_else(|| result.calculate_continuation_flags());

        let page_markdown = result.to_markdown();

        // Skip empty pages
        if page_markdown.trim().is_empty() {
            prev_page_end_flag = flags.paragraph_end;
            continue;
        }

        if !flags.paragraph_start && !prev_page_end_flag {
            if !markdown.chars().next_back().is_some_and(is_chinese_char)
                && !page_markdown.chars().next().is_some_and(is_chinese_char)
            {
                markdown.push(' ');
            }
            markdown.push_str(page_markdown.trim_start());
        } else {
            if !markdown.is_empty() {
                markdown.push_str("\n\n");
            }
            markdown.push_str(&page_markdown);
        }
        prev_page_end_flag = flags.paragraph_end;
    }

    markdown.trim().to_string()
}

/// Cleans OCR text content by removing common artifacts.
///
/// This function removes PDF line-break hyphens and fixes spacing issues
/// in OCR text content. It should only be applied to raw OCR text, not to
/// formatted markdown or HTML.
///
/// Following PaddleX's approach:
/// 1. Remove hyphenation artifacts: `-\n` -> `` (join words)
/// 2. Convert newlines to spaces: `\n` -> ` `
fn clean_ocr_text(text: &str) -> String {
    // First remove hyphenation (word breaks), then convert newlines to spaces
    text.replace("-\n", "").replace('\n', " ")
}

/// Formats the first non-empty line of a block if it matches a template keyword.
///
/// This is the Rust equivalent of PaddleX's `format_first_line_func`:
/// 1. Split text by `spliter`
/// 2. Find the first non-empty token
/// 3. If it matches any template (case-insensitive exact match), replace it with `format_func(token)`
/// 4. Rejoin with `spliter`
///
/// The matched token is replaced with `{heading_prefix}{token}\n`.
/// For abstract: `spliter=" "`, templates=["abstract","摘要"], heading_prefix=`## `
/// For reference: `spliter="\n"`, templates=["references","参考文献"], heading_prefix=`## `
fn format_first_line(
    text: &str,
    spliter: &str,
    templates: &[&str],
    heading_prefix: &str,
) -> String {
    let mut parts: Vec<_> = text.split(spliter).collect();
    let heading;
    if let Some(first) = parts.iter_mut().find(|p| !p.trim().is_empty())
        && templates
            .iter()
            .any(|t| first.trim().eq_ignore_ascii_case(t))
    {
        heading = format!("{heading_prefix}{}\n", first.trim());
        *first = &heading;
    }
    parts.join(spliter)
}

/// Formats text blocks following PaddleX's text handling:
/// 1. First remove hyphenation: `-\n` -> `` (join broken words)
/// 2. Then: `.replace("\n\n", "\n").replace("\n", "\n\n")`
///
/// This converts OCR line breaks into proper paragraph breaks.
fn format_text_block(text: &str) -> String {
    // First, remove hyphenation artifacts (word breaks at line ends)
    let dehyphenated = text.replace("-\n", "");
    // Collapse double newlines to single (undo paragraph breaks)
    let step1 = dehyphenated.replace("\n\n", "\n");
    // Then, convert single newlines to paragraph breaks
    step1.replace('\n', "\n\n")
}

/// Formats content blocks (table of contents) following PaddleX:
/// `.replace("-\n", "  \n").replace("\n", "  \n")`
///
/// This uses markdown's soft line break (two spaces at end of line).
fn format_content_block(text: &str) -> String {
    // Handle PDF hyphen line breaks first
    let step1 = text.replace("-\n", "  \n");
    // Convert newlines to soft breaks
    step1.replace('\n', "  \n")
}

/// Bullet marker characters commonly found in OCR text.
const BULLET_MARKERS: &[char] = &['•', '●', '◦', '▪', '◆'];

/// Checks if text contains bullet markers that should be formatted as a list.
fn has_bullet_markers(text: &str) -> bool {
    BULLET_MARKERS.iter().any(|&m| text.contains(m))
}

/// Formats text with bullet markers as a markdown list.
///
/// Splits on any bullet marker character so mixed markers (e.g. `• item1 ▪ item2`)
/// are all handled correctly.
fn append_bullets<'a>(items: impl Iterator<Item = &'a str>, md: &mut String) {
    for item in items {
        let item = item.trim();
        if !item.is_empty() {
            md.push_str("- ");
            md.push_str(item);
            md.push('\n');
        }
    }
}

/// Checks if a character is a Chinese character.
///
/// Used to determine spacing rules when concatenating pages.
fn is_chinese_char(c: char) -> bool {
    match c {
        '\u{4E00}'..='\u{9FFF}' | // CJK Unified Ideographs
        '\u{3400}'..='\u{4DBF}' | // CJK Unified Ideographs Extension A
        '\u{20000}'..='\u{2A6DF}' | // CJK Unified Ideographs Extension B
        '\u{2A700}'..='\u{2B73F}' | // CJK Unified Ideographs Extension C
        '\u{2B740}'..='\u{2B81F}' | // CJK Unified Ideographs Extension D
        '\u{2B820}'..='\u{2CEAF}' | // CJK Unified Ideographs Extension E
        '\u{2CEB0}'..='\u{2EBEF}' => // CJK Unified Ideographs Extension F
            true,
        _ => false,
    }
}

/// Removes PDF hyphenation artifacts from text.
/// Dehyphenation: only handles hyphen-newline patterns (word breaks across lines).
///
/// Matches PaddleX's behavior where hyphens are only stripped at line boundaries
/// (hyphen immediately followed by newline). Mid-word hyphens in compound words
/// like "real-time", "end-to-end", "one-to-many" are preserved.
fn dehyphenate(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    let mut i = 0;

    // Helper to check if we're in a URL-like pattern
    let is_url_context = |pos: usize| -> bool {
        let start = pos.saturating_sub(10);
        let end = (pos + 5).min(len);
        let window: String = chars[start..end].iter().collect();
        window.contains("http") || window.contains("www") || window.contains("://")
    };

    while i < len {
        if chars[i] == '-'
            && chars.get(i + 1) == Some(&'\n')
            && chars.get(i + 2).is_some_and(char::is_ascii_lowercase)
            && !is_url_context(i)
        {
            i += 2;
            continue;
        }
        result.push(chars[i]);
        i += 1;
    }

    result
}

/// Fixes missing spaces between merged words.
///
/// OCR and PDF extraction can result in merged words like
/// "enhancetheencoder'sfeaturerepresentation" or "48.1%AP".
/// This function detects and fixes common patterns.
fn fix_merged_words(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    for (i, &current) in chars.iter().enumerate() {
        if i > 0 {
            let prev = chars[i - 1];
            let next = chars.get(i + 1);
            let possessive = i >= 2
                && chars[i - 2] == '\''
                && prev.is_ascii_lowercase()
                && current.is_ascii_lowercase();
            let capitalized = prev.is_ascii_lowercase()
                && current.is_ascii_uppercase()
                && next.is_some_and(char::is_ascii_lowercase);
            let unit = (prev.is_ascii_digit() || prev == '%') && current.is_ascii_uppercase();
            let embedded_digit = prev.is_ascii_alphabetic()
                && current.is_ascii_digit()
                && next.is_some_and(char::is_ascii_alphabetic);
            if possessive || capitalized || unit || embedded_digit {
                result.push(' ');
            }
        }
        result.push(current);
    }

    result
}

/// Simplifies table HTML by removing wrapper tags, following PaddleX's `simplify_table_func`.
///
/// This removes `<html>`, `</html>`, `<body>`, and `</body>` tags from table HTML
/// to produce cleaner markdown output.
fn simplify_table_html(html: &str) -> String {
    html.replace("<html>", "")
        .replace("</html>", "")
        .replace("<body>", "")
        .replace("</body>", "")
}

/// Post-processes text content to fix common OCR/PDF artifacts.
///
/// This applies multiple cleanup steps:
/// 1. Dehyphenation - removes line-break hyphens
/// 2. Word merging fixes - adds missing spaces
/// 3. Spacing normalization - fixes multiple spaces
pub fn postprocess_text(text: &str) -> String {
    let text = dehyphenate(text);
    let text = fix_merged_words(&text);

    // Normalize whitespace (collapse multiple spaces, fix spacing after punctuation)
    let mut result = String::new();
    let mut in_space = false;

    for c in text.chars() {
        if c.is_whitespace() {
            if !in_space && !result.is_empty() {
                result.push(' ');
                in_space = true;
            }
        } else {
            // Fix missing space after period (when followed by letter)
            if c == '.' && !result.is_empty() {
                let last = result.chars().last().unwrap();
                if last.is_ascii_alphabetic() || last.is_ascii_digit() {
                    result.push('.');
                    in_space = true;
                    continue;
                }
            }
            // Fix spacing after punctuation
            if in_space && matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}') {
                result.pop(); // Remove the space before punctuation
                result.push(c);
                continue;
            }
            result.push(c);
            in_space = false;
        }
    }

    result
}

/// Removes duplicate section headers from concatenated markdown.
///
/// When concatenating pages, section headers like "**Abstract**" or
/// "**References**" may appear multiple times. This function deduplicates
/// them while preserving the first occurrence.
fn deduplicate_sections(markdown: &str) -> String {
    let mut result = String::new();
    let mut seen_sections = std::collections::HashSet::new();

    for line in markdown.lines() {
        let trimmed = line.trim();

        if let Some(title) = trimmed
            .strip_prefix("**")
            .and_then(|s| s.strip_suffix("**"))
            && !title.is_empty()
            && !seen_sections.insert(title)
        {
            continue;
        }

        if !result.is_empty() {
            result.push('\n');
        }
        result.push_str(line);
    }

    result
}

/// Checks if two bounding boxes are on the same line (have significant vertical overlap).
///
/// Two boxes are considered on the same line if their vertical overlap is greater than
/// 50% of the smaller box's height.
fn is_same_line(bbox1: &BoundingBox, bbox2: &BoundingBox) -> bool {
    let y1_min = bbox1.y_min();
    let y1_max = bbox1.y_max();
    let y2_min = bbox2.y_min();
    let y2_max = bbox2.y_max();

    // Calculate vertical overlap
    let overlap_start = y1_min.max(y2_min);
    let overlap_end = y1_max.min(y2_max);
    let overlap = (overlap_end - overlap_start).max(0.0);

    // Calculate minimum height
    let height1 = y1_max - y1_min;
    let height2 = y2_max - y2_min;
    let min_height = height1.min(height2);

    // Consider same line if overlap > 50% of min height
    min_height > 0.0 && overlap / min_height > 0.5
}

/// Filters empty formula blocks from markdown.
///
/// Formula blocks with no LaTeX content like `$$\n$$` are removed.
fn filter_empty_formulas(markdown: &str) -> String {
    let mut result = String::new();
    let lines: Vec<&str> = markdown.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];

        // Check for empty formula block pattern
        if line.trim() == "$$" {
            // Check if next line is also $$ (empty formula)
            if i + 1 < lines.len() && lines[i + 1].trim() == "$$" {
                // Skip both lines
                i += 2;
                // Also skip the blank line after
                if i < lines.len() && lines[i].trim().is_empty() {
                    i += 1;
                }
                continue;
            }
            if lines[i + 1..]
                .iter()
                .find(|line| !line.trim().is_empty())
                .is_none_or(|line| line.trim() == "$$")
            {
                i += 1;
                continue;
            }
        }

        if !result.is_empty() {
            result.push('\n');
        }
        result.push_str(line);
        i += 1;
    }

    result
}

/// Applies all post-processing steps to concatenated markdown.
///
/// This is the main entry point for cleaning up concatenated markdown output.
pub fn postprocess_markdown(markdown: &str) -> String {
    let markdown = filter_empty_formulas(markdown);
    let markdown = deduplicate_sections(&markdown);

    // Apply text post-processing line by line for text content
    let mut result = String::new();
    let mut in_code_block = false;
    let mut in_formula = false;

    for line in markdown.lines() {
        let trimmed = line.trim();

        if trimmed.starts_with("```") {
            in_code_block = !in_code_block;
            result.push_str(line);
        } else if trimmed == "$$" {
            in_formula = !in_formula;
            result.push_str(line);
        } else if in_formula && !in_code_block {
            result.push_str(&line.replace('$', "\\$"));
        } else if in_code_block || trimmed.starts_with(['#', '*', '>', '|', '-', '+']) {
            result.push_str(line);
        } else {
            result.push_str(&postprocess_text(line));
        }
        result.push('\n');
    }

    result
}

/// Extension trait for convenient multi-page processing.
pub trait StructureResultExt {
    /// Converts multiple results to a single concatenated markdown.
    fn to_concatenated_markdown(results: &[Self]) -> String
    where
        Self: Sized;

    /// Saves multiple results with concatenated markdown.
    fn save_multi_page_results(
        results: &[Self],
        output_dir: impl AsRef<std::path::Path>,
        base_name: &str,
        to_json: bool,
        to_markdown: bool,
        to_html: bool,
    ) -> std::io::Result<()>
    where
        Self: Sized;
}

impl StructureResultExt for StructureResult {
    fn to_concatenated_markdown(results: &[Self]) -> String {
        concatenate_markdown_pages(results)
    }

    fn save_multi_page_results(
        results: &[Self],
        output_dir: impl AsRef<std::path::Path>,
        base_name: &str,
        to_json: bool,
        to_markdown: bool,
        to_html: bool,
    ) -> std::io::Result<()>
    where
        Self: Sized,
    {
        let output_dir = output_dir.as_ref();
        if !output_dir.exists() {
            std::fs::create_dir_all(output_dir)?;
        }

        // Save individual page results
        for (idx, result) in results.iter().enumerate() {
            let page_dir = output_dir.join(format!("page_{:03}", idx));
            std::fs::create_dir_all(&page_dir)?;
            result.save_results(&page_dir, to_json, to_html)?;
        }

        // Save concatenated markdown
        if to_markdown {
            let concat_md_path = output_dir.join(format!("{}.md", base_name));
            std::fs::write(concat_md_path, Self::to_concatenated_markdown(results))?;
        }

        // Save concatenated JSON (array of results)
        if to_json {
            let concat_json_path = output_dir.join(format!("{}.json", base_name));
            let json_file = std::fs::File::create(concat_json_path)?;
            serde_json::to_writer_pretty(json_file, &results)?;
        }

        Ok(())
    }
}

/// A layout element detected in the document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutElement {
    /// Bounding box of the element
    pub bbox: BoundingBox,
    /// Type of the layout element
    pub element_type: LayoutElementType,
    /// Confidence score for the detection
    pub confidence: f32,
    /// Optional label for the element (original model label)
    pub label: Option<String>,
    /// Optional text content for the element
    pub text: Option<String>,
    /// Reading order index (1-based, assigned during stitching)
    ///
    /// This index represents the element's position in the reading order.
    /// Only elements that should be included in reading flow (text, tables,
    /// formulas, images, etc.) will have an order index assigned.
    /// Headers, footers, and other auxiliary elements may have `None`.
    pub order_index: Option<u32>,
    /// X-coordinate of the first text span's left edge within this element.
    /// Used by `get_seg_flag` to detect paragraph continuity across blocks.
    /// Computed during stitching from the first OCR region (after spatial sort).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seg_start_x: Option<f32>,
    /// X-coordinate of the last text span's right edge within this element.
    /// Used by `get_seg_flag` to detect paragraph continuity across blocks.
    /// Computed during stitching from the last OCR region (after spatial sort).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seg_end_x: Option<f32>,
    /// Number of text lines within this element.
    /// Used by `get_seg_flag` to detect paragraph continuity across blocks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_lines: Option<u32>,
}

impl LayoutElement {
    fn export_label(&self) -> &str {
        if self.element_type == LayoutElementType::Other
            && let Some(label) = self.label.as_deref()
        {
            label
        } else {
            self.element_type.as_str()
        }
    }

    /// Creates a new layout element.
    pub fn new(bbox: BoundingBox, element_type: LayoutElementType, confidence: f32) -> Self {
        Self {
            bbox,
            element_type,
            confidence,
            label: None,
            text: None,
            order_index: None,
            seg_start_x: None,
            seg_end_x: None,
            num_lines: None,
        }
    }

    /// Sets the label for the element.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Sets the text content for the element.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }
}

// Keep the canonical label, model aliases and semantic category together.
macro_rules! layout_labels {
    ($($(#[$doc:meta])* $kind:ident => $category:literal, $label:literal $(| $alias:literal)*;)+) => {
        /// Fine-grained layout labels for PP-StructureV3 and other layout models.
        /// The original model label is preserved on the layout element.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum LayoutElementType { $($(#[$doc])* $kind,)+ }

        impl LayoutElementType {
            /// The PP-StructureV3 label for this element.
            pub fn as_str(&self) -> &'static str {
                match self { $(Self::$kind => $label,)+ }
            }
            /// Maps a model output label to its fine-grained type.
            pub fn from_label(label: &str) -> Self {
                match label.to_lowercase().as_str() {
                    $($label $(| $alias)* => Self::$kind,)+
                    _ => Self::Other,
                }
            }
            /// Groups fine-grained elements by their role on the page.
            pub fn semantic_category(&self) -> &'static str {
                match self { $(Self::$kind => $category,)+ }
            }
        }
    };
}

layout_labels! {
    /// Document title
    DocTitle => "title", "doc_title";
    /// Paragraph/section title
    ParagraphTitle => "title", "paragraph_title" | "title";
    /// General text content
    Text => "text", "text" | "paragraph" | "vertical_text";
    /// Table of contents
    Content => "text", "content";
    /// Abstract section
    Abstract => "text", "abstract";
    /// Image or figure
    Image => "visual", "image" | "figure" | "picture";
    /// Table
    Table => "table", "table";
    /// Chart or graph
    Chart => "visual", "chart" | "flowchart";
    /// Mathematical formula
    Formula => "formula", "formula" | "equation" | "display_formula" | "inline_formula";
    /// Figure caption/title
    FigureTitle => "caption", "figure_title";
    /// Table caption/title
    TableTitle => "caption", "table_title";
    /// Chart caption/title
    ChartTitle => "caption", "chart_title";
    /// Combined figure/table/chart title (PP-DocLayout)
    FigureTableChartTitle => "caption", "figure_table_chart_title" | "caption";
    /// Page header
    Header => "header", "header" | "page-header";
    /// Header image
    HeaderImage => "header", "header_image";
    /// Page footer
    Footer => "footer", "footer" | "page-footer";
    /// Footer image
    FooterImage => "footer", "footer_image";
    /// Footnote
    Footnote => "footer", "footnote" | "vision_footnote";
    /// Stamp or official seal
    Seal => "special", "seal" | "stamp";
    /// Page number
    Number => "special", "number";
    /// Reference section
    Reference => "special", "reference";
    /// Reference content (PP-DocLayout_plus-L)
    ReferenceContent => "special", "reference_content";
    /// Algorithm block
    Algorithm => "special", "algorithm";
    /// Formula number
    FormulaNumber => "formula", "formula_number";
    /// Marginal/aside text
    AsideText => "special", "aside_text";
    /// List items
    List => "list", "list";
    /// Generic document region block (PP-DocBlockLayout)
    /// Used for hierarchical layout ordering and block grouping
    Region => "region", "region";
    /// Other/unknown (original label preserved in LayoutElement.label)
    Other => "other", "other";
}
impl LayoutElementType {
    /// Returns whether this element type is a title variant.
    pub fn is_title(&self) -> bool {
        self.semantic_category() == "title"
    }

    /// Returns whether this element type is a visual element (image, chart, figure).
    pub fn is_visual(&self) -> bool {
        self.semantic_category() == "visual"
    }

    /// Returns whether this element type is a caption variant.
    pub fn is_caption(&self) -> bool {
        self.semantic_category() == "caption"
    }

    /// Returns whether this element type is a header variant.
    pub fn is_header(&self) -> bool {
        self.semantic_category() == "header"
    }

    /// Returns whether this element type is a footer variant.
    pub fn is_footer(&self) -> bool {
        self.semantic_category() == "footer"
    }

    /// Returns whether this element type is a formula variant.
    pub fn is_formula(&self) -> bool {
        self.semantic_category() == "formula"
    }

    /// Returns whether this element type contains text content that should be OCR'd.
    pub fn should_ocr(&self) -> bool {
        matches!(
            self.semantic_category(),
            "text" | "title" | "caption" | "header" | "footer" | "list" | "special"
        ) && *self != Self::Seal
    }
}

/// Removes heavily-overlapping layout elements in-place.
///
/// This mirrors PP-Structure-style overlap suppression where text takes priority over images.
/// Returns the number of elements removed.
pub fn remove_overlapping_layout_elements(
    layout_elements: &mut Vec<LayoutElement>,
    overlap_threshold: f32,
) -> usize {
    use std::collections::HashSet;

    if layout_elements.len() <= 1 {
        return 0;
    }

    let bboxes: Vec<_> = layout_elements.iter().map(|e| e.bbox.clone()).collect();
    let labels: Vec<&str> = layout_elements
        .iter()
        .map(|e| e.element_type.as_str())
        .collect();

    let remove_indices =
        crate::processors::get_overlap_removal_indices(&bboxes, &labels, overlap_threshold);
    if remove_indices.is_empty() {
        return 0;
    }

    let remove_set: HashSet<usize> = remove_indices.into_iter().collect();
    let before = layout_elements.len();

    let mut idx = 0;
    layout_elements.retain(|_| {
        let keep = !remove_set.contains(&idx);
        idx += 1;
        keep
    });

    before.saturating_sub(layout_elements.len())
}

/// Applies small, PP-Structure-style label fixes to layout elements.
///
/// This is intended to capture lightweight "glue" heuristics that shouldn't live in `predict`.
pub fn apply_standardized_layout_label_fixes(layout_elements: &mut [LayoutElement]) {
    use LayoutElementType::*;
    let area = |e: &LayoutElement| {
        let (x, y, right, bottom) = e.bbox.aabb();
        (right - x) * (bottom - y)
    };
    let mut max_area = 0.0_f32;
    let mut text_bottom = 0.0_f32;
    let mut titles = 0;
    for e in layout_elements.iter() {
        max_area = max_area.max(area(e));
        if e.element_type == Text {
            text_bottom = text_bottom.max(e.bbox.y_max());
        }
        if e.element_type.is_title() {
            titles += 1;
        }
    }
    for e in layout_elements {
        let corrected = match e.element_type {
            Footnote if e.bbox.y_max() < text_bottom => Text,
            ParagraphTitle if titles == 1 && area(e) > max_area * 0.3 => DocTitle,
            _ => continue,
        };
        e.element_type = corrected;
        e.label = Some(corrected.as_str().into());
    }
}

/// Result of table recognition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableResult {
    /// Bounding box of the table in the original image
    pub bbox: BoundingBox,
    /// Table type (wired or wireless)
    pub table_type: TableType,
    /// Confidence score for table type classification (None if classifier wasn't configured/run)
    pub classification_confidence: Option<f32>,
    /// Confidence score for table structure recognition (None if structure recognition failed)
    pub structure_confidence: Option<f32>,
    /// Detected table cells
    pub cells: Vec<TableCell>,
    /// HTML structure of the table (if available)
    pub html_structure: Option<String>,
    /// OCR text content for each cell (if OCR was integrated)
    pub cell_texts: Option<Vec<Option<String>>>,
    /// Structure tokens from table structure recognition (used for HTML generation after stitching)
    #[serde(skip)]
    pub structure_tokens: Option<Vec<String>>,
    /// Detected cell bounding boxes from the cell detection model (in page coordinates).
    /// Stored separately from `cells` (which carry structure/grid metadata from the structure model)
    /// and used by the stitcher for row-aware IoA-based OCR matching.
    #[serde(skip)]
    pub detected_cell_bboxes: Option<Vec<BoundingBox>>,
    /// Whether the table was processed in end-to-end (E2E) mode.
    /// When true, cells come from the structure model only (no separate cell detection).
    /// Used by the stitcher to select the appropriate OCR matching strategy.
    #[serde(skip)]
    pub is_e2e: bool,
}

impl TableResult {
    /// Creates a new table result.
    pub fn new(bbox: BoundingBox, table_type: TableType) -> Self {
        Self {
            bbox,
            table_type,
            classification_confidence: None,
            structure_confidence: None,
            cells: Vec::new(),
            html_structure: None,
            cell_texts: None,
            structure_tokens: None,
            detected_cell_bboxes: None,
            is_e2e: false,
        }
    }

    /// Sets the classification confidence.
    pub fn with_classification_confidence(mut self, confidence: f32) -> Self {
        self.classification_confidence = Some(confidence);
        self
    }

    /// Sets the structure recognition confidence.
    pub fn with_structure_confidence(mut self, confidence: f32) -> Self {
        self.structure_confidence = Some(confidence);
        self
    }

    /// Sets the table cells.
    pub fn with_cells(mut self, cells: Vec<TableCell>) -> Self {
        self.cells = cells;
        self
    }

    /// Sets the HTML structure.
    pub fn with_html_structure(mut self, html: impl Into<String>) -> Self {
        self.html_structure = Some(html.into());
        self
    }

    /// Sets the cell texts from OCR.
    pub fn with_cell_texts(mut self, texts: Vec<Option<String>>) -> Self {
        self.cell_texts = Some(texts);
        self
    }

    /// Sets the structure tokens for later HTML generation.
    pub fn with_structure_tokens(mut self, tokens: Vec<String>) -> Self {
        self.structure_tokens = Some(tokens);
        self
    }

    /// Stores detected cell bounding boxes for the stitcher's row-aware IoA matcher.
    pub fn with_detected_cell_bboxes(mut self, bboxes: Vec<BoundingBox>) -> Self {
        self.detected_cell_bboxes = Some(bboxes);
        self
    }

    /// Marks this table as processed in end-to-end (E2E) mode.
    pub fn with_e2e(mut self, is_e2e: bool) -> Self {
        self.is_e2e = is_e2e;
        self
    }

    /// Returns the best available confidence score for this table.
    ///
    /// This method provides a unified confidence API for callers who want to filter
    /// tables by confidence without caring whether classification or structure
    /// recognition was used. Priority:
    /// 1. If both classification and structure confidence are available, returns
    ///    the minimum (most conservative estimate)
    /// 2. If only structure confidence is available (common when classifier isn't
    ///    configured), returns that
    /// 3. If only classification confidence is available, returns that
    /// 4. Returns `None` only if neither confidence is available (stub result)
    pub fn confidence(&self) -> Option<f32> {
        match (self.classification_confidence, self.structure_confidence) {
            (Some(cls), Some(str)) => Some(cls.min(str)),
            (None, Some(str)) => Some(str),
            (Some(cls), None) => Some(cls),
            (None, None) => None,
        }
    }

    /// Returns true if this table has valid structure data.
    ///
    /// A table is considered valid if it has either cells or an HTML structure.
    /// Stub results (created when structure recognition fails) will return false.
    pub fn has_structure(&self) -> bool {
        !self.cells.is_empty() || self.html_structure.is_some()
    }
}

/// Type of table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TableType {
    /// Table with visible borders
    Wired,
    /// Table without visible borders
    Wireless,
    /// Unknown table type
    Unknown,
}

impl TableType {
    /// Stable configuration spelling for this table type.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wired => "wired",
            Self::Wireless => "wireless",
            Self::Unknown => "unknown",
        }
    }
}

impl AsRef<str> for TableType {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::str::FromStr for TableType {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "wired" => Ok(Self::Wired),
            "wireless" => Ok(Self::Wireless),
            "unknown" => Ok(Self::Unknown),
            _ => Err(format!(
                "unknown table type {value:?}; expected 'wired' or 'wireless'"
            )),
        }
    }
}

/// A cell in a table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableCell {
    /// Bounding box of the cell
    pub bbox: BoundingBox,
    /// Row index (0-based)
    pub row: Option<usize>,
    /// Column index (0-based)
    pub col: Option<usize>,
    /// Row span
    pub row_span: Option<usize>,
    /// Column span
    pub col_span: Option<usize>,
    /// Confidence score for the cell detection
    pub confidence: f32,
    /// Text content of the cell (if available)
    pub text: Option<String>,
}

impl TableCell {
    /// Creates a new table cell.
    pub fn new(bbox: BoundingBox, confidence: f32) -> Self {
        Self {
            bbox,
            row: None,
            col: None,
            row_span: None,
            col_span: None,
            confidence,
            text: None,
        }
    }

    /// Sets the row and column indices.
    pub fn with_position(mut self, row: usize, col: usize) -> Self {
        self.row = Some(row);
        self.col = Some(col);
        self
    }

    /// Sets the row and column spans.
    pub fn with_span(mut self, row_span: usize, col_span: usize) -> Self {
        self.row_span = Some(row_span);
        self.col_span = Some(col_span);
        self
    }

    /// Sets the text content.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }
}

/// Result of formula recognition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaResult {
    /// Bounding box of the formula in the original image
    pub bbox: BoundingBox,
    /// LaTeX representation of the formula
    pub latex: String,
    /// Confidence score for the recognition
    pub confidence: f32,
}

impl FormulaResult {
    /// Creates a new formula result.
    pub fn new(bbox: BoundingBox, latex: impl Into<String>, confidence: f32) -> Self {
        Self {
            bbox,
            latex: latex.into(),
            confidence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_json_matches_the_documented_format() {
        // The golden fixture from docs/page-format.md — one titled block
        // with a model label that differs from the canonical type — plus
        // the table block the classic fixture adds: stitching leaves table
        // element text empty, so its content is the plain HTML from the
        // paired TableResult.
        let element = LayoutElement::new(
            BoundingBox::from_coords(100.0, 200.0, 900.0, 400.0),
            LayoutElementType::DocTitle,
            0.875,
        )
        .with_label("Title")
        .with_text("Hello");
        let mut element = element;
        element.order_index = Some(1);
        let mut table_element = LayoutElement::new(
            BoundingBox::from_coords(100.0, 500.0, 900.0, 900.0),
            LayoutElementType::Table,
            0.75,
        );
        table_element.order_index = Some(2);
        let mut table = TableResult::new(
            BoundingBox::from_coords(100.0, 500.0, 900.0, 900.0),
            TableType::Wired,
        );
        table.html_structure =
            Some("<html><body><table><tr><td>cell</td></tr></table></body></html>".to_string());
        let result = StructureResult::new("page.png", 0)
            .with_size(1000, 2000)
            .with_layout_elements(vec![element, table_element])
            .with_tables(vec![table]);
        let expected = serde_json::json!({
            "version": 1,
            "pipeline": "classic",
            "page": { "index": 0, "width": 1000, "height": 2000, "angle": null },
            "blocks": [
                {
                    "type": "doc_title",
                    "label": "Title",
                    "bbox": [100.0, 200.0, 900.0, 400.0],
                    "order": 1,
                    "confidence": 0.875,
                    "angle": null,
                    "content": "Hello"
                },
                {
                    "type": "table",
                    "bbox": [100.0, 500.0, 900.0, 900.0],
                    "order": 2,
                    "confidence": 0.75,
                    "angle": null,
                    "content": "<table><tr><td>cell</td></tr></table>"
                }
            ],
            "markdown": result.to_markdown(),
            "raw_output": null,
            "diagnostics": []
        });
        let page = result.to_json();
        // The markdown wiring is pinned to the exporter rather than a
        // literal string; the renderer has its own tests.
        assert_eq!(page, expected);
    }

    #[test]
    fn test_layout_element_type_as_str() {
        assert_eq!(LayoutElementType::Text.as_str(), "text");
        assert_eq!(LayoutElementType::Table.as_str(), "table");
        assert_eq!(LayoutElementType::Formula.as_str(), "formula");
    }

    #[test]
    fn attaching_the_coordinate_frame_updates_legacy_export_dimensions() {
        let mut legacy = serde_json::to_value(StructureResult::new("scan.png", 1)).unwrap();
        let fields = legacy.as_object_mut().unwrap();
        fields.remove("width");
        fields.remove("height");
        let page: StructureResult = serde_json::from_value(legacy).unwrap();
        assert_eq!((page.width, page.height), (0, 0));
        let result = page
            .with_rectified_img(RgbImage::new(40, 20))
            .with_orientation_angle(90.0);
        let json = result.to_json();
        assert_eq!(json["page"]["width"], 40);
        assert_eq!(json["page"]["height"], 20);
        assert_eq!(json["page"]["angle"], 90.0);
    }

    #[test]
    fn test_structure_result_export() {
        let bbox = BoundingBox::from_coords(0.0, 0.0, 100.0, 100.0);
        let mut result = StructureResult::new("test.jpg", 0);

        let title = LayoutElement::new(bbox.clone(), LayoutElementType::DocTitle, 1.0)
            .with_text("Test Document");

        let text =
            LayoutElement::new(bbox.clone(), LayoutElementType::Text, 1.0).with_text("Hello world");

        result = result.with_layout_elements(vec![title, text]);

        let md = result.to_markdown();
        assert!(md.contains("# Test Document"));
        assert!(md.contains("Hello world"));

        let html = result.to_html();
        assert!(html.contains("<h1>Test Document</h1>"));
        assert!(html.contains("<p>Hello world</p>"));
    }

    #[test]
    fn test_format_title_with_level_keywords() {
        let (level, text) = format_title_with_level("Abstract", None);
        assert_eq!(level, 2);
        assert_eq!(text, "Abstract");

        let (level, text) = format_title_with_level("References:", None);
        assert_eq!(level, 2);
        assert_eq!(text, "References:");
    }

    #[test]
    fn test_format_title_with_level_cluster_fallback() {
        let (level, text) = format_title_with_level("Unnumbered Heading", Some(4));
        assert_eq!(level, 4);
        assert_eq!(text, "Unnumbered Heading");
    }

    use LayoutElementType::ParagraphTitle;

    fn block(kind: LayoutElementType, bounds: [f32; 4], text: &str) -> LayoutElement {
        let [x, y, right, bottom] = bounds;
        LayoutElement::new(BoundingBox::from_coords(x, y, right, bottom), kind, 1.0).with_text(text)
    }

    #[test]
    fn test_to_markdown_skips_footnote() {
        let mut result = StructureResult::new("test.jpg", 0);
        let body = block(LayoutElementType::Text, [0.0, 0.0, 100.0, 30.0], "Body");
        let footnote = block(
            LayoutElementType::Footnote,
            [0.0, 40.0, 100.0, 60.0],
            "Footnote text",
        );
        result = result.with_layout_elements(vec![body, footnote]);

        let md = result.to_markdown();
        assert!(md.contains("Body"));
        assert!(!md.contains("Footnote text"));
    }

    #[test]
    fn test_to_markdown_doc_title_joins_lines_with_space() {
        let mut result = StructureResult::new("test.jpg", 0);
        let title = block(
            LayoutElementType::DocTitle,
            [0.0, 0.0, 100.0, 20.0],
            "Main\nTitle",
        );
        result = result.with_layout_elements(vec![title]);
        let md = result.to_markdown();
        assert!(md.contains("# Main Title"));
    }

    #[test]
    fn test_to_markdown_content_uses_soft_breaks() {
        let mut result = StructureResult::new("test.jpg", 0);
        let toc = block(
            LayoutElementType::Content,
            [0.0, 0.0, 100.0, 40.0],
            "1 Intro\n2 Method",
        );
        result = result.with_layout_elements(vec![toc]);
        let md = result.to_markdown();
        assert!(md.contains("1 Intro  \n2 Method"));
    }

    #[test]
    fn test_infer_paragraph_title_levels_by_height() {
        let titles = vec![
            block(ParagraphTitle, [0.0, 0.0, 100.0, 40.0], "Large"),
            block(ParagraphTitle, [0.0, 50.0, 100.0, 74.0], "Medium"),
            block(ParagraphTitle, [0.0, 80.0, 100.0, 98.0], "Small"),
        ];

        let levels = infer_paragraph_title_levels(&titles);
        let l0 = levels.get(&0).copied().unwrap_or(2);
        let l1 = levels.get(&1).copied().unwrap_or(2);
        let l2 = levels.get(&2).copied().unwrap_or(2);
        assert!(l0 <= l1 && l1 <= l2);
    }

    #[test]
    fn test_infer_paragraph_title_levels_semantic_vote_wins_tie() {
        let titles = vec![
            block(ParagraphTitle, [0.0, 0.0, 100.0, 40.0], "1.1 Detail"),
            block(ParagraphTitle, [0.0, 50.0, 100.0, 70.0], "2 Intro"),
        ];

        let levels = infer_paragraph_title_levels(&titles);
        assert_eq!(levels.get(&0).copied(), Some(3));
        assert_eq!(levels.get(&1).copied(), Some(2));
    }

    #[test]
    fn test_infer_paragraph_title_levels_uses_relative_indent_signal() {
        let titles = vec![
            block(ParagraphTitle, [0.0, 0.0, 100.0, 24.0], "Heading A"),
            block(ParagraphTitle, [40.0, 40.0, 140.0, 64.0], "Heading B"),
        ];

        let levels = infer_paragraph_title_levels(&titles);
        let left_level = levels.get(&0).copied().unwrap_or(2);
        let indented_level = levels.get(&1).copied().unwrap_or(2);
        assert!(left_level < indented_level);
    }
}
