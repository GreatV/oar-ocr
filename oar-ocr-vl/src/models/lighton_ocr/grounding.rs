//! Grounding-mode output: `![label](x1,y1,x2,y2)` markers, each owning the text up to the next one.
//!
//! Follows `grounding.py` of the LightOnOCR client: boxes are normalized to 0–1000 on both axes, a
//! trailing `+` on the label marks a block that continues the previous one, and the page Markdown
//! joins the block texts with blank lines, appending continuations to the preceding paragraph.

use crate::document::page::{DocumentBlock, PageDocument, ParseDiagnostic};
use regex::Regex;
use std::sync::LazyLock;

static MARKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"!\[([A-Za-z_][\w-]*?)(\+?)\]\(\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*\)[ \t]*",
    )
    .expect("static regex")
});

/// One grounded block of a page.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GroundingBlock {
    /// The block label, such as `text`, `title`, `table`, `image` or `chart`, without the `+`
    /// continuation suffix. Labels the model card does not list are kept as they are.
    pub label: String,
    /// `[x1, y1, x2, y2]`, normalized to 0–1000 on both axes.
    pub bbox: [u32; 4],
    /// The block content: transcribed text, an image description, or a chart's HTML data table.
    pub text: String,
    /// Whether the label carried the `+` suffix: the block continues the previous one, such as a
    /// paragraph flowing into the next column.
    pub continues: bool,
}

/// Split grounding output into blocks; text before the first marker is dropped.
pub fn parse_grounding(raw: &str) -> Vec<GroundingBlock> {
    let markers: Vec<_> = MARKER.captures_iter(raw).collect();
    markers
        .iter()
        .enumerate()
        .map(|(index, caps)| {
            let whole = caps.get(0).expect("whole match");
            let end = markers
                .get(index + 1)
                .map_or(raw.len(), |next| next.get(0).expect("whole match").start());
            let coord = |group: usize| caps[group].parse().unwrap_or(u32::MAX);
            GroundingBlock {
                label: caps[1].to_string(),
                bbox: [coord(3), coord(4), coord(5), coord(6)],
                text: raw[whole.end()..end]
                    .trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
                    .to_string(),
                continues: &caps[2] == "+",
            }
        })
        .collect()
}

/// Page Markdown from grounded blocks: block texts joined by blank lines, each continuation block
/// appended with a space to the paragraph before it. Empty blocks are skipped.
pub fn grounding_markdown(blocks: &[GroundingBlock]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut previous_kept = false;
    for block in blocks {
        if block.text.is_empty() {
            previous_kept = false;
            continue;
        }
        match parts.last_mut() {
            Some(last) if block.continues && previous_kept => {
                last.push(' ');
                last.push_str(&block.text);
            }
            _ => parts.push(block.text.clone()),
        }
        previous_kept = true;
    }
    parts.join("\n\n")
}

/// A page document from grounding output: one block per marker with its box normalized to
/// `[0, 1]`, and the official page Markdown.
pub(crate) fn grounding_page(text: &str) -> PageDocument {
    let blocks = parse_grounding(text);
    let mut page = PageDocument {
        markdown: Some(grounding_markdown(&blocks)),
        ..PageDocument::default()
    };
    for block in blocks {
        let [x1, y1, x2, y2] = block.bbox.map(|v| v as f32 / 1000.0);
        let bbox = [x1.min(1.0), y1.min(1.0), x2.min(1.0), y2.min(1.0)];
        let message = if x1 > x2 || y1 > y2 {
            Some("LightOnOCR-3 box corners are reversed")
        } else if bbox != [x1, y1, x2, y2] {
            Some("Clamped a LightOnOCR-3 box to the page")
        } else {
            None
        };
        if let Some(message) = message {
            page.diagnostics.push(ParseDiagnostic {
                block_index: Some(page.blocks.len()),
                stage: "postprocess".into(),
                message: message.into(),
            });
        }
        page.blocks.push(DocumentBlock {
            block_type: block.label,
            bbox,
            angle: None,
            content: Some(block.text),
        });
    }
    page
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_split_blocks_and_continuations_join_paragraphs() {
        let raw = concat!(
            "![title](80,70,920,140)\n# Company report 2025\n\n",
            "![text](80,175,460,225) Revenue rose\n",
            "![text+](540, 175, 920, 225)\t20%.\n\n",
            "![image](80,285,460,545)\nA solar-powered factory.\n",
            "![chart](540,285,920,545)\n<table>\n  <tr><th>Year</th></tr>\n</table>\n",
            "![page_number](480,960,520,1010)\n",
        );
        let blocks = parse_grounding(raw);
        assert_eq!(
            blocks.iter().map(|b| b.label.as_str()).collect::<Vec<_>>(),
            ["title", "text", "text", "image", "chart", "page_number"]
        );
        assert_eq!(blocks[2].bbox, [540, 175, 920, 225]);
        assert!(blocks[2].continues && !blocks[1].continues);
        assert_eq!(
            blocks[4].text,
            "<table>\n  <tr><th>Year</th></tr>\n</table>"
        );
        assert_eq!(
            grounding_markdown(&blocks),
            "# Company report 2025\n\nRevenue rose 20%.\n\nA solar-powered factory.\n\n<table>\n  <tr><th>Year</th></tr>\n</table>"
        );

        let page = grounding_page(raw);
        assert_eq!(page.blocks[0].bbox, [0.08, 0.07, 0.92, 0.14]);
        // The empty page-number block stays a block; its box runs past the page edge.
        assert_eq!(page.blocks[5].bbox[3], 1.0);
        assert_eq!(page.diagnostics.len(), 1);
        assert_eq!(page.diagnostics[0].block_index, Some(5));
    }

    #[test]
    fn a_continuation_after_a_skipped_block_starts_a_paragraph() {
        let blocks = parse_grounding("![text](0,0,1,1) a ![header](0,0,1,1) ![text+](0,0,1,1) b");
        assert_eq!(grounding_markdown(&blocks), "a\n\nb");
        assert!(parse_grounding("no markers here").is_empty());
    }
}
