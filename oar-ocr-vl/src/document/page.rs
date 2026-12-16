//! Model-independent page document returned by high-level parsing pipelines.

use crate::document::structure::StructureResult;
use serde::{Deserialize, Serialize};

/// One normalized page block and its optional recognized content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentBlock {
    /// Model-native semantic label.
    #[serde(rename = "type")]
    pub block_type: String,
    /// Normalized `[x1, y1, x2, y2]` coordinates in `[0, 1]`.
    pub bbox: [f32; 4],
    /// Model-native rotation angle; its direction follows the model protocol.
    pub angle: Option<u16>,
    /// Recognized block content.
    pub content: Option<String>,
}

/// Non-fatal issue produced while parsing a page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseDiagnostic {
    /// Block index when the issue is block-specific.
    pub block_index: Option<usize>,
    /// Pipeline stage that produced the issue.
    pub stage: String,
    /// Human-readable diagnostic.
    pub message: String,
}

/// Unified high-level output for a parsed page.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PageDocument {
    /// Structured page blocks, when the model exposes layout.
    pub blocks: Vec<DocumentBlock>,
    /// Ready-to-render Markdown, when produced natively or by a renderer.
    pub markdown: Option<String>,
    /// Raw model protocol output retained for lossless diagnostics.
    pub raw_output: Option<String>,
    /// Non-fatal block or post-processing failures.
    pub diagnostics: Vec<ParseDiagnostic>,
    /// Pixel width of the parsed image, which the normalized block boxes scale to. Zero when the page was not parsed from an image.
    #[serde(default)]
    pub width: u32,
    /// Pixel height of the parsed image.
    #[serde(default)]
    pub height: u32,
}

/// A complete document, retaining joint model output and cross-page Markdown.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DocumentOutput {
    /// Parsed pages in input order, including pages without Markdown.
    pub pages: Vec<PageDocument>,
    /// Joint model Markdown, or the joined Markdown of pages that provide it.
    pub markdown: Option<String>,
    /// Raw joint model output, when the document was generated in one request.
    pub raw_output: Option<String>,
}

impl DocumentOutput {
    /// Export all pages in reading order with DocLang page breaks.
    pub fn to_doclang(&self) -> String {
        if let Some(raw) = &self.raw_output
            && crate::render::doclang::page_body(raw).is_some()
        {
            return raw.clone();
        }
        if self.pages.is_empty()
            && let Some(markdown) = &self.markdown
        {
            return crate::render::doclang::from_markdown(markdown);
        }
        crate::render::doclang::join_pages(self.pages.iter().map(PageDocument::to_doclang))
    }

    /// Build a document by joining available page Markdown in input order. Returns no document Markdown only when every page has `markdown: None`.
    pub fn from_pages(pages: Vec<PageDocument>) -> Self {
        let chunks: Vec<_> = pages
            .iter()
            .filter_map(|page| page.markdown.as_deref())
            .collect();
        let markdown = (!chunks.is_empty()).then(|| chunks.join("\n\n"));
        Self {
            pages,
            markdown,
            raw_output: None,
        }
    }
}

/// Maps built-in VL labels that `LayoutElementType::from_label` does not know
/// (MinerU's native block types) onto the canonical page JSON vocabulary.
pub(crate) fn canonical_alias(label: &str) -> &str {
    match label {
        "page_number" => "number",
        "page_footnote" | "table_footnote" | "image_footnote" => "footnote",
        "equation_block" => "formula",
        "table_caption" => "table_title",
        "image_caption" => "figure_title",
        "ref_text" => "reference_content",
        other => other,
    }
}

impl PageDocument {
    /// Set the structured blocks in reading order.
    pub fn with_blocks(mut self, blocks: Vec<DocumentBlock>) -> Self {
        self.blocks = blocks;
        self
    }

    /// Set the ready-to-render Markdown.
    pub fn with_markdown(mut self, markdown: impl Into<String>) -> Self {
        self.markdown = Some(markdown.into());
        self
    }

    /// Keep the original model response alongside the parsed page.
    pub fn with_raw_output(mut self, raw_output: impl Into<String>) -> Self {
        self.raw_output = Some(raw_output.into());
        self
    }

    /// Record non-fatal issues encountered while parsing the page.
    pub fn with_diagnostics(mut self, diagnostics: Vec<ParseDiagnostic>) -> Self {
        self.diagnostics = diagnostics;
        self
    }

    /// Sets the pixel size of the parsed image.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Export the page as DocLang, preserving native model XML verbatim.
    pub fn to_doclang(&self) -> String {
        crate::render::doclang::serialize(self)
    }

    /// Render normalized blocks with the shared label and Markdown policy.
    pub fn render_markdown(&self) -> String {
        use crate::document::{
            geometry::BoundingBox,
            structure::{LayoutElement, LayoutElementType},
        };
        let elements: Vec<_> = self
            .blocks
            .iter()
            .filter(|block| {
                block
                    .content
                    .as_deref()
                    .is_some_and(|text| !text.trim().is_empty())
            })
            .map(|block| {
                let label = canonical_alias(&block.block_type);
                let kind = LayoutElementType::from_label(label);
                let [x1, y1, x2, y2] = block.bbox;
                LayoutElement::new(BoundingBox::from_coords(x1, y1, x2, y2), kind, 1.0)
                    .with_label(if kind == LayoutElementType::Other {
                        label
                    } else {
                        kind.as_str()
                    })
                    .with_text(block.content.as_deref().unwrap_or_default())
            })
            .collect();
        let ignore_labels = crate::render::markdown::default_markdown_ignore_labels();
        elements
            .iter()
            .map(|element| {
                crate::render::markdown::to_markdown(
                    std::slice::from_ref(element),
                    &ignore_labels,
                    false,
                )
            })
            .filter(|chunk| !chunk.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// Exports this page in the shared page JSON format.
    ///
    /// This is the versioned interchange format documented in the
    /// repository's `docs/page-format.md`, emitted identically by the
    /// classic pipeline's `StructureResult::to_json`, so consumers get
    /// one shape from either pipeline. Normalized block boxes become pixel
    /// coordinates against [`width`](Self::width) and
    /// [`height`](Self::height), which every parser sets to the parsed
    /// image's dimensions, model-native labels map to
    /// the canonical `type` vocabulary with the original kept in `label`
    /// when it differs, and blocks get sequential `order` indices because
    /// the document stores them in reading order.
    pub fn to_json(&self) -> serde_json::Value {
        use crate::document::structure::LayoutElementType;
        let (width, height) = (self.width, self.height);
        let scale_x = width.max(1) as f32;
        let scale_y = height.max(1) as f32;
        let mut source_boxes = self
            .raw_output
            .as_deref()
            .and_then(super::decoding::nemotron_source_boxes);
        let blocks = self
            .blocks
            .iter()
            .enumerate()
            .map(|(position, block)| {
                // Map the model label onto the canonical vocabulary; an
                // unknown label passes through verbatim rather than
                // collapsing into "other".
                let mapped = LayoutElementType::from_label(canonical_alias(&block.block_type));
                let canonical = if mapped == LayoutElementType::Other
                    && !block.block_type.eq_ignore_ascii_case("other")
                {
                    block.block_type.as_str()
                } else {
                    mapped.as_str()
                };
                let source = source_boxes.as_mut().and_then(Iterator::next);
                let bbox = if let Some((label, coords)) = source
                    && label == block.block_type
                    && coords.map(|v| v as f32) == block.bbox
                {
                    let [x1, y1, x2, y2] = coords.map(|v| v.clamp(0., 1.));
                    [
                        x1.min(x2) * f64::from(width),
                        y1.min(y2) * f64::from(height),
                        x1.max(x2) * f64::from(width),
                        y1.max(y2) * f64::from(height),
                    ]
                } else {
                    let [x1, y1, x2, y2] = block.bbox;
                    [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y].map(f64::from)
                };
                let mut value = serde_json::json!({
                    "type": canonical,
                    "bbox": bbox,
                    "order": position as u32 + 1,
                    "confidence": null,
                    "angle": block.angle,
                    "content": block.content.as_deref(),
                });
                if !block.block_type.eq_ignore_ascii_case(canonical) {
                    value["label"] = serde_json::Value::String(block.block_type.clone());
                }
                value
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "version": 1,
            "pipeline": "vl",
            "page": {
                "index": null,
                "width": width,
                "height": height,
                "angle": null,
            },
            "blocks": blocks,
            "markdown": self.markdown.as_deref(),
            // Parsers that only produce a raw transcript (no blocks or
            // Markdown) keep it here so the page is not exported empty.
            "raw_output": if self.blocks.is_empty() && self.markdown.is_none() {
                self.raw_output.as_deref()
            } else {
                None
            },
            "diagnostics": &self.diagnostics,
        })
    }

    /// Converts a layout-first result using the default Markdown renderer.
    pub fn from_structure(result: StructureResult, image_width: u32, image_height: u32) -> Self {
        let markdown = result.to_markdown();
        Self::from_structure_with_markdown(result, image_width, image_height, markdown)
    }

    /// Converts a layout-first result with Markdown rendered by the caller.
    ///
    /// Blocks follow the result's reading order and retain original labels.
    /// Coordinates are normalized to the image dimensions and clamped to `[0, 1]`.
    /// For pixel coordinates and full structure metadata, use
    /// [`LayoutPageParser::parse_structure`](crate::LayoutPageParser::parse_structure).
    /// No single raw model output exists for this pipeline.
    pub fn from_structure_with_markdown(
        result: StructureResult,
        image_width: u32,
        image_height: u32,
        markdown: String,
    ) -> Self {
        let width = image_width.max(1) as f32;
        let height = image_height.max(1) as f32;
        let blocks = result
            .layout_elements
            .into_iter()
            .map(|element| DocumentBlock {
                block_type: element
                    .label
                    .unwrap_or_else(|| element.element_type.as_str().to_string()),
                bbox: [
                    (element.bbox.x_min() / width).clamp(0.0, 1.0),
                    (element.bbox.y_min() / height).clamp(0.0, 1.0),
                    (element.bbox.x_max() / width).clamp(0.0, 1.0),
                    (element.bbox.y_max() / height).clamp(0.0, 1.0),
                ],
                angle: None,
                content: element.text,
            })
            .collect();
        Self {
            blocks,
            markdown: Some(markdown),
            raw_output: None,
            diagnostics: Vec::new(),
            width: image_width,
            height: image_height,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::geometry::BoundingBox;
    use crate::document::structure::{LayoutElement, LayoutElementType};

    #[test]
    fn document_joins_only_pages_with_markdown() {
        let document = DocumentOutput::from_pages(vec![
            PageDocument {
                markdown: Some("first".into()),
                ..PageDocument::default()
            },
            PageDocument::default(),
            PageDocument {
                markdown: Some("last".into()),
                ..PageDocument::default()
            },
        ]);
        assert_eq!(document.pages.len(), 3);
        assert_eq!(document.markdown.as_deref(), Some("first\n\nlast"));
        assert!(
            DocumentOutput::from_pages(vec![PageDocument::default()])
                .markdown
                .is_none()
        );
        assert!(DocumentOutput::from_pages(Vec::new()).markdown.is_none());
        assert_eq!(
            DocumentOutput::from_pages(vec![PageDocument {
                markdown: Some(String::new()),
                ..PageDocument::default()
            }])
            .markdown
            .as_deref(),
            Some("")
        );
    }

    #[test]
    fn rendering_skips_empty_blocks_and_headings() {
        let blocks = [
            ("text", Some("first")),
            ("image", None),
            ("doc_title", Some("  ")),
            ("paragraph_title", Some("")),
            ("text", None),
            ("table", Some("<html></html>")),
            ("text", Some("last")),
        ]
        .into_iter()
        .map(|(label, content)| DocumentBlock {
            block_type: label.into(),
            bbox: [0.0, 0.0, 1.0, 1.0],
            angle: None,
            content: content.map(str::to_string),
        })
        .collect();
        assert_eq!(
            PageDocument {
                blocks,
                ..PageDocument::default()
            }
            .render_markdown(),
            "first\n\nlast"
        );
    }

    #[test]
    fn page_json_matches_the_documented_format() {
        // The golden fixture from docs/page-format.md through the VL view:
        // a normalized doc_title block over a 1000x2000 image. The VL
        // pipeline knows no page index or detection confidence, and its
        // label equals the canonical type so `label` is omitted.
        let page = PageDocument {
            blocks: vec![DocumentBlock {
                block_type: "doc_title".to_string(),
                bbox: [0.1, 0.1, 0.9, 0.2],
                angle: None,
                content: Some("Hello".to_string()),
            }],
            markdown: None,
            raw_output: None,
            diagnostics: Vec::new(),
            width: 1000,
            height: 2000,
        };
        let expected = serde_json::json!({
            "version": 1,
            "pipeline": "vl",
            "page": { "index": null, "width": 1000, "height": 2000, "angle": null },
            "blocks": [
                {
                    "type": "doc_title",
                    "bbox": [100.0, 200.0, 900.0, 400.0],
                    "order": 1,
                    "confidence": null,
                    "angle": null,
                    "content": "Hello"
                }
            ],
            "markdown": null,
            "raw_output": null,
            "diagnostics": []
        });
        assert_eq!(page.to_json(), expected);
    }

    #[test]
    fn structure_conversion_preserves_blocks_and_markdown() {
        let bbox = BoundingBox::from_coords(10.0, 20.0, 90.0, 60.0);
        let mut text = LayoutElement::new(bbox.clone(), LayoutElementType::Text, 0.75)
            .with_label("paragraph")
            .with_text("hello");
        text.order_index = Some(1);
        let table = LayoutElement::new(bbox.clone(), LayoutElementType::Table, 0.8)
            .with_text("<table><tr><td>cell</td></tr></table>");
        let result = StructureResult::new("page.png", 3).with_layout_elements(vec![text, table]);
        let expected_markdown = result.to_markdown();
        let page = PageDocument::from_structure(result, 100, 80);

        assert_eq!(page.markdown.as_deref(), Some(expected_markdown.as_str()));
        assert_eq!(page.blocks.len(), 2);
        assert_eq!(page.blocks[0].block_type, "paragraph");
        assert_eq!(page.blocks[0].bbox, [0.1, 0.25, 0.9, 0.75]);
        assert_eq!(page.blocks[0].content.as_deref(), Some("hello"));
        assert_eq!(page.blocks[1].block_type, "table");
        assert_eq!(page.blocks[0].angle, None);
        assert!(page.raw_output.is_none());
        assert_eq!(
            page.blocks[1].content.as_deref(),
            Some("<table><tr><td>cell</td></tr></table>")
        );
        assert!(page.diagnostics.is_empty());
        let expected_page = serde_json::to_value(&page).unwrap();
        let roundtrip: PageDocument = serde_json::from_value(expected_page.clone()).unwrap();
        assert_eq!(serde_json::to_value(roundtrip).unwrap(), expected_page);
    }

    #[test]
    fn normalized_coordinates_clamp_to_page_and_handle_empty_images() {
        let result =
            StructureResult::new("<memory>", 0).with_layout_elements(vec![LayoutElement::new(
                BoundingBox::from_coords(-20.0, -10.0, 120.0, 110.0),
                LayoutElementType::Other,
                1.0,
            )]);
        let page = PageDocument::from_structure(result.clone(), 100, 100);
        assert_eq!(page.blocks[0].bbox, [0.0, 0.0, 1.0, 1.0]);
        let page = PageDocument::from_structure(result, 0, 0);
        assert_eq!(page.blocks[0].bbox, [0.0, 0.0, 1.0, 1.0]);
    }
}
