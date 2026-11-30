//! Coordinate pairs enclose literal element bodies; the class follows the closing pair.
use crate::{
    DocumentBlock, PageDocument, ParseDiagnostic,
    render::{markdown::native_chart, table::latex, text::normalize_printed_text},
};
use regex::{Captures, Regex};
use std::{borrow::Cow, collections::HashSet, sync::LazyLock};

static ELEMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<x_([0-9]+(?:\.[0-9]+)?)><y_([0-9]+(?:\.[0-9]+)?)>(.*?)<x_([0-9]+(?:\.[0-9]+)?)><y_([0-9]+(?:\.[0-9]+)?)><class_([^>]+)>").unwrap()
});
static PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^[ \t]*<x_[0-9]+(?:\.[0-9]+)?><y_[0-9]+(?:\.[0-9]+)?><class_[A-Za-z][A-Za-z_-]*>\s*(<x_[0-9]+(?:\.[0-9]+)?><y_[0-9]+(?:\.[0-9]+)?>)").unwrap()
});
static MARKERS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<(?:x|y|class)_[^>]+>").unwrap());

fn coordinates(fields: &Captures<'_>) -> [f64; 4] {
    [1, 2, 4, 5].map(|i| fields[i].parse::<f64>().expect("numeric coordinate token"))
}

fn prepare_completion(text: &str) -> Cow<'_, str> {
    if text.contains("```") || text.contains("<class_Code>") || text.contains("<class_Formula>") {
        Cow::Borrowed(text)
    } else {
        PREFIX.replace_all(text, "$1")
    }
}

fn elements(completion: &str) -> impl Iterator<Item = ([f64; 4], &str, &str)> {
    let mut seen = HashSet::new();
    ELEMENT.captures_iter(completion).filter_map(move |fields| {
        let coords = coordinates(&fields);
        let body = fields.get(3).unwrap().as_str();
        let class = fields.get(6).unwrap().as_str();
        seen.insert((coords.map(f64::to_bits), body, class))
            .then_some((coords, body, class))
    })
}

/// Recover the checkpoint's decimal coordinates for pixel export. The public
/// block stores normalized f32 values while the raw stream preserves every digit.
pub(crate) fn source_boxes(raw: &str) -> Option<impl Iterator<Item = (String, [f64; 4])>> {
    let completion = prepare_completion(raw.strip_prefix(super::PROMPT)?);
    let boxes: Vec<_> = elements(&completion)
        .map(|(coords, _, class)| (class.to_owned(), coords))
        .collect();
    Some(boxes.into_iter())
}

/// Sara am composed (U+0E4D U+0E32 to U+0E33) and unit row and column spans dropped from table cell tags.
pub(super) fn standard_text(text: &str) -> String {
    static CELL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<t[dh]\b[^>]*>").unwrap());
    static UNIT_SPAN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"\s+(?:col|row)span="1""#).unwrap());
    let text = text.replace("\u{e4d}\u{e32}", "\u{e33}");
    CELL.replace_all(&text, |m: &Captures<'_>| {
        UNIT_SPAN.replace_all(&m[0], "").into_owned()
    })
    .into_owned()
}

/// A Formula block's `\(...\)` or `\[...\]` segments as one display formula, or `None` when the block holds
/// anything else. Several segments become one `gathered` environment, a line per segment.
fn display_formula(text: &str) -> Option<String> {
    static SEGMENT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?s)\\\((.*?)\\\)|\\\[(.*?)\\\]").unwrap());
    static GAP: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\A(?:\s|<br\s*/?>)*\z").unwrap());
    let mut segments = Vec::new();
    let mut pos = 0;
    for m in SEGMENT.captures_iter(text) {
        let whole = m.get(0).unwrap();
        if !GAP.is_match(&text[pos..whole.start()]) {
            return None;
        }
        segments.push(m.get(1).or_else(|| m.get(2)).unwrap().as_str().trim());
        pos = whole.end();
    }
    if segments.is_empty() || !GAP.is_match(&text[pos..]) {
        return None;
    }
    segments.retain(|s| !s.is_empty());
    match segments.as_slice() {
        [] => None,
        [one] => Some(format!("$${one}$$")),
        many => Some(format!(
            r"$$\begin{{gathered}}{}\end{{gathered}}$$",
            many.join(r" \\ ")
        )),
    }
}

/// Build the page document. With `openthai`, the OpenThai 2.1+ package defaults apply: page headers and footers are
/// left out of the Markdown (they stay in the blocks), Formula blocks render as display formulas, and the Markdown
/// and block contents get [`standard_text`].
pub(super) fn parse(raw: String, completion: &str, openthai: bool) -> PageDocument {
    let completion = prepare_completion(completion);
    let found: Vec<_> = elements(&completion).collect();
    let mut page = PageDocument::default();
    for &(coords, body, class) in &found {
        // The block export strips unknown-token markers before typography cleanup.
        let plain = body
            .replace("<tbc>", "")
            .replace(r"\<|unk|\>", "")
            .replace(r"\unknown", "");
        let content = normalize_printed_text(class, &plain);
        let content = match class {
            "Table" => latex::to_html(&content, true),
            "Chart" => native_chart::render(&content, None),
            _ => content,
        };
        if class == "Table" && content.contains(r"\begin{tabular}") {
            page.diagnostics.push(ParseDiagnostic {
                block_index: Some(page.blocks.len()),
                stage: "table".into(),
                message: "Table markup could not be fully converted; original content preserved."
                    .into(),
            });
        }
        page.blocks.push(DocumentBlock {
            block_type: class.to_owned(),
            bbox: coords.map(|v| v as f32),
            angle: None,
            content: Some(if openthai {
                standard_text(&content)
            } else {
                content
            }),
        });
    }
    let view: Vec<_> = found
        .iter()
        .filter(|(_, _, class)| !(openthai && matches!(*class, "Page-header" | "Page-footer")))
        .map(|&(coords, body, class)| {
            let body = match class {
                "Formula" if openthai => {
                    display_formula(body).map_or(Cow::Borrowed(body), Cow::Owned)
                }
                _ => Cow::Borrowed(body),
            };
            (coords, body, class)
        })
        .collect();
    let mut fragments = Vec::new();
    let mut context = Vec::new();
    for (coords, body, class) in &view {
        let literal = normalize_printed_text(class, body).replace("<tbc>", "");
        let value = literal.trim();
        let markdown = match *class {
            "Title" if !value.is_empty() && !value.starts_with('#') => {
                format!("# {}", latex::promote_html_headers(value))
            }
            "Section-header" if !value.is_empty() && !value.starts_with('#') => {
                format!("## {}", latex::promote_html_headers(value))
            }
            "Table" => latex::to_html(value, true),
            "Chart" => native_chart::render(value, None),
            // The reference promotes headers across the whole page. Skip Code blocks to preserve examples.
            "Code" => value.to_owned(),
            _ => latex::promote_html_headers(value),
        };
        fragments.push(markdown);
        context.push(native_chart::Region {
            class,
            coords: *coords,
            body: body.as_ref(),
        });
    }
    native_chart::relocate(&context, &mut fragments);
    let markdown = if found.is_empty() {
        // Infer headers in the unstructured text while preserving fenced examples.
        latex::to_html(
            MARKERS
                .replace_all(&completion, "")
                .replace("<tbc>", "")
                .trim(),
            true,
        )
    } else {
        fragments
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
    };
    page.markdown = Some(if openthai {
        standard_text(&markdown)
    } else {
        markdown
    });
    page.raw_output = Some(raw);
    page
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemotron_parse::PROMPT;

    #[test]
    fn header_promotion_preserves_code_examples() {
        let table = "<table><tr><td><b>Name</b></td><td><b>Count</b></td></tr><tr><td>A</td><td>1</td></tr></table>";
        let promoted = table
            .replace("<td><b>", "<th><b>")
            .replace("</b></td>", "</b></th>");
        let fenced = format!("```html\n{table}\n```");
        let block = |body: &str, class: &str| format!("<x_0><y_0>{body}<x_1><y_1><class_{class}>");
        let prose = format!("{fenced}\n{table}");
        let completion = [
            block(&fenced, "Code"),
            block(table, "Code"),
            block(&prose, "Text"),
        ]
        .concat();
        let page = parse(format!("{PROMPT}{completion}</s>"), &completion, false);
        assert_eq!(page.blocks[0].content.as_deref(), Some(fenced.as_str()));
        assert_eq!(
            page.markdown.unwrap(),
            format!("{fenced}\n\n{table}\n\n{fenced}\n{promoted}")
        );
        let fallback = parse(format!("{PROMPT}{prose}</s>"), &prose, false);
        assert!(fallback.blocks.is_empty());
        assert_eq!(fallback.markdown.unwrap(), format!("{fenced}\n{promoted}"));
    }

    #[test]
    fn empty_completion_renders_empty_markdown() {
        use crate::nemotron_parse::{Generation, parse_generation};
        use tokenizers::Tokenizer;

        // A subset of the checkpoint's byte-level vocabulary, including ordinary HTML characters.
        let tokenizer = Tokenizer::from_bytes(br#"{
            "model":{"type":"BPE","vocab":{"<s>":0,"</s>":2,"<predict_bbox>":50004,"<":50,"s":105,">":52,"x":110,"/":37},"merges":[]},
            "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}
        }"#).unwrap();
        let generation = Generation {
            bos_token_id: 0,
            eos_token_id: 2,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
        };
        let prompt = [2, 0, 50004];
        for (completion, markdown, raw_suffix) in [
            (&[2][..], "", "</s>"),
            (
                &[0, 50, 105, 52, 110, 50, 37, 105, 52, 2],
                "<s>x</s>",
                "<s><s>x</s></s>",
            ),
        ] {
            let ids = [prompt.as_slice(), completion].concat();
            let page =
                parse_generation(&tokenizer, &ids, prompt.len(), &generation, false).unwrap();
            assert_eq!(page.markdown.as_deref(), Some(markdown));
            assert!(page.blocks.is_empty());
            assert_eq!(
                page.raw_output.unwrap(),
                format!("</s><s><predict_bbox>{raw_suffix}")
            );
        }
    }

    #[test]
    fn pixel_export_uses_decimal_source_and_honors_edited_blocks() {
        let completion = "<x_0.9746><y_1.2>caption<x_0.0234><y_0.0123><class_Caption>";
        let mut page = parse(format!("{PROMPT}{completion}</s>"), completion, false);
        let bbox = |doc: &PageDocument| doc.to_json(1931, 1073)["blocks"][0]["bbox"].clone();
        assert_eq!(
            bbox(&page),
            serde_json::json!([0.0234 * 1931., 0.0123 * 1073., 0.9746 * 1931., 1073.])
        );
        page.blocks[0].bbox = [0., 0., 1., 1.];
        assert_eq!(bbox(&page), serde_json::json!([0., 0., 1931., 1073.]));
    }

    #[test]
    fn openthai_view_shapes_markdown_but_keeps_blocks() {
        let block = |body: &str, class: &str| format!("<x_0><y_0>{body}<x_1><y_1><class_{class}>");
        let completion = [
            block("หน้า 1", "Page-header"),
            block("น\u{e4d}\u{e32}", "Text"),
            block(r"\(a=b\) <br> \[c\]", "Formula"),
            block(r"\(x\) and y", "Formula"),
        ]
        .concat();
        let page = parse(format!("{PROMPT}{completion}</s>"), &completion, true);
        assert_eq!(page.blocks.len(), 4);
        assert_eq!(page.blocks[1].content.as_deref(), Some("น\u{e33}"));
        assert_eq!(
            page.markdown.as_deref(),
            Some("น\u{e33}\n\n$$\\begin{gathered}a=b \\\\ c\\end{gathered}$$\n\n\\(x\\) and y")
        );
        assert_eq!(
            standard_text(
                r#"<td rowspan="1" colspan="2">a</td><th colspan="1">b</th> colspan="1""#
            ),
            r#"<td colspan="2">a</td><th>b</th> colspan="1""#
        );
    }

    #[test]
    fn repair_empty_prefix_and_deduplicate_exact_elements() {
        let block = "<x_0.1><y_0.2>Hello<x_0.9><y_0.4><class_Title>";
        let completion = format!("<x_0><y_0><class_Title>{block}{block}");
        let raw = format!("{PROMPT}{completion}</s>");
        let page = parse(raw.clone(), &completion, false);
        assert_eq!(page.blocks.len(), 1);
        assert_eq!(page.blocks[0].bbox, [0.1, 0.2, 0.9, 0.4]);
        assert_eq!(page.markdown.as_deref(), Some("# Hello"));
        assert_eq!(page.raw_output.as_deref(), Some(raw.as_str()));
        assert_eq!(source_boxes(&raw).unwrap().count(), 1);
    }
}
