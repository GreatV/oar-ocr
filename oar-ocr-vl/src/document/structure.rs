//! Document structure types produced by [`DocParser`](crate::DocParser).
//!
//! Shares [`LayoutElementType`], [`TableType`], and [`FormulaResult`] with
//! `oar-ocr-core` while keeping VL-specific [`StructureResult`],
//! [`LayoutElement`], and [`TableResult`] trimmed to what VL backends populate.

use crate::document::geometry::BoundingBox;
pub use oar_ocr_core::domain::structure::{FormulaResult, LayoutElementType, TableType};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// A parsed page: its layout elements in reading order, plus the recognized
/// tables and formulas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureResult {
    /// Path of the source image, or `<memory>` for in-memory input.
    pub input_path: Arc<str>,
    /// Index of the page within a batch.
    pub index: usize,
    /// Detected regions, in reading order.
    pub layout_elements: Vec<LayoutElement>,
    /// Recognized tables.
    pub tables: Vec<TableResult>,
    /// Recognized formulas.
    pub formulas: Vec<FormulaResult>,
}

impl StructureResult {
    /// Creates an empty result for one page.
    pub fn new(input_path: impl Into<Arc<str>>, index: usize) -> Self {
        Self {
            input_path: input_path.into(),
            index,
            layout_elements: Vec::new(),
            tables: Vec::new(),
            formulas: Vec::new(),
        }
    }

    /// Attaches the detected layout elements.
    pub fn with_layout_elements(mut self, elements: Vec<LayoutElement>) -> Self {
        self.layout_elements = elements;
        self
    }

    /// Attaches the recognized tables.
    pub fn with_tables(mut self, tables: Vec<TableResult>) -> Self {
        self.tables = tables;
        self
    }

    /// Renders the page as Markdown with the defaults
    /// [`DocParser::parse_to_markdown`] uses: skipping
    /// [`DEFAULT_MARKDOWN_IGNORE_LABELS`] so running heads and page furniture
    /// stay out of the prose, and centring captions and tables.
    ///
    /// Call [`to_markdown`](crate::render::markdown::to_markdown) directly to choose
    /// other labels or turn the centring off.
    ///
    /// [`DEFAULT_MARKDOWN_IGNORE_LABELS`]: crate::render::markdown::DEFAULT_MARKDOWN_IGNORE_LABELS
    /// [`DocParser::parse_to_markdown`]: crate::DocParser::parse_to_markdown
    pub fn to_markdown(&self) -> String {
        crate::render::markdown::to_markdown(
            &self.layout_elements,
            &crate::render::markdown::default_markdown_ignore_labels(),
            true,
        )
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
    /// Reading order index (1-based).
    ///
    /// This index represents the element's position in the reading order.
    /// Only elements that should be included in reading flow (text, tables,
    /// formulas, images, etc.) will have an order index assigned.
    /// Headers, footers, and other auxiliary elements may have `None`.
    pub order_index: Option<u32>,
}

impl LayoutElement {
    /// Creates a new layout element.
    pub fn new(bbox: BoundingBox, element_type: LayoutElementType, confidence: f32) -> Self {
        Self {
            bbox,
            element_type,
            confidence,
            label: None,
            text: None,
            order_index: None,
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

/// Result of table recognition.
///
/// A VL backend recognizes a table region in one shot and returns HTML, so
/// there is no cell grid or per-stage confidence here — the classic pipeline's
/// cell detection, structure tokens and stitching live in `oar-ocr`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableResult {
    /// Bounding box of the table in the original image
    pub bbox: BoundingBox,
    /// Table type (wired or wireless)
    pub table_type: TableType,
    /// HTML structure of the table (if available)
    pub html_structure: Option<String>,
}

impl TableResult {
    /// Creates a new table result.
    pub fn new(bbox: BoundingBox, table_type: TableType) -> Self {
        Self {
            bbox,
            table_type,
            html_structure: None,
        }
    }

    /// Sets the HTML structure.
    pub fn with_html_structure(mut self, html: impl Into<String>) -> Self {
        self.html_structure = Some(html.into());
        self
    }

    /// Returns true if this table has recognized structure.
    pub fn has_structure(&self) -> bool {
        self.html_structure.is_some()
    }
}
