//! The official package's output post-processing (`infinity_parser2/utils/utils.py`, Apache-2.0; see `NOTICE`).

use super::MODEL_NAME;
use super::model::InfinityParser2Task;
use crate::document::page::{DocumentBlock, PageDocument, ParseDiagnostic};
use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

/// Categories the official Markdown leaves out (`keep_header_footer=False`).
const MARGINAL: [&str; 3] = ["header", "footer", "page_footnote"];

/// Post-process a raw answer (see [`InfinityParser2::decode_tokens`](super::InfinityParser2::decode_tokens))
/// the way the official package does. doc2json yields one block per layout element, with its
/// category and its box normalized to `[0, 1]`, and Markdown from the element texts without
/// headers, footers and page footnotes; doc2md yields Markdown only, without a code fence. The
/// raw answer is not kept in `raw_output`.
pub fn parse_output(task: InfinityParser2Task, raw: &str) -> PageDocument {
    match task {
        InfinityParser2Task::Doc2Json => json_page(raw),
        InfinityParser2Task::Doc2Md => PageDocument {
            markdown: Some(clean_markdown(raw)),
            ..PageDocument::default()
        },
    }
}

/// Turn a doc2json answer into blocks and Markdown the way `postprocess_doc2json_result` and
/// `convert_json_to_markdown` do: take the JSON fence body, cut an unfinished trailing element,
/// then render the text of every element but headers, footers and page footnotes, joined by blank
/// lines. Boxes go from 0–1000 to `[0, 1]`. Output that is not a JSON array becomes the Markdown
/// as is, like the package does.
fn json_page(raw: &str) -> PageDocument {
    let mut page = PageDocument::default();
    let text = extract_json_content(raw);
    let truncated = truncate_last_incomplete_element(text);
    if truncated.is_some() {
        diagnose(
            &mut page,
            None,
            format!("Dropped the last {MODEL_NAME} layout element as incomplete"),
        );
    }
    let text = truncated.as_deref().unwrap_or(text);
    let items = match serde_json::from_str::<Value>(text) {
        Ok(Value::Array(items)) => items,
        Ok(_) => {
            diagnose(
                &mut page,
                None,
                format!("{MODEL_NAME} layout JSON is not an array; kept it as Markdown"),
            );
            page.markdown = Some(text.to_string());
            return page;
        }
        Err(e) => {
            diagnose(
                &mut page,
                None,
                format!("{MODEL_NAME} layout JSON does not parse ({e}); kept it as Markdown"),
            );
            page.markdown = Some(text.to_string());
            return page;
        }
    };

    let mut lines = Vec::new();
    for item in &items {
        let category = item.get("category").and_then(Value::as_str);
        let content = item
            .get("text")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty());
        if let Some(content) = content
            && !category.is_some_and(|category| MARGINAL.contains(&category))
        {
            lines.push(content);
        }
        let Some([x1, y1, x2, y2]) = item.get("bbox").and_then(bbox) else {
            diagnose(
                &mut page,
                None,
                format!("Skipped a {MODEL_NAME} layout element without a valid box"),
            );
            continue;
        };
        let normalized = [x1, y1, x2, y2].map(|v| (v / 1000.0) as f32);
        let clamped = normalized.map(|v| v.clamp(0.0, 1.0));
        let message = if x1 > x2 || y1 > y2 {
            Some(format!("{MODEL_NAME} box corners are reversed"))
        } else if clamped != normalized {
            Some(format!("Clamped an {MODEL_NAME} box to the page"))
        } else {
            None
        };
        if let Some(message) = message {
            let index = page.blocks.len();
            diagnose(&mut page, Some(index), message);
        }
        page.blocks.push(DocumentBlock {
            block_type: category.unwrap_or("unknown").to_string(),
            bbox: clamped,
            angle: None,
            content: content.map(str::to_string),
        });
    }
    page.markdown = Some(lines.join("\n\n"));
    page
}

/// Remove a Markdown code fence around a doc2md answer (`postprocess_doc2md_result`).
fn clean_markdown(text: &str) -> String {
    static OPEN_MARKDOWN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^```markdown\s*\n?").unwrap());
    static OPEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^```\s*\n?").unwrap());
    static CLOSE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n?```$").unwrap());
    let text = OPEN_MARKDOWN.replace(text.trim(), "");
    let text = OPEN.replace(&text, "");
    CLOSE.replace(&text, "").trim().to_string()
}

/// `extract_json_content`: the body of the first closed ```` ```json ```` fence, else of an
/// unclosed one, else the text unchanged.
fn extract_json_content(text: &str) -> &str {
    static CLOSED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?s)```json\n(.*?)\n```").unwrap());
    static OPEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)```json\n(.*)").unwrap());
    CLOSED
        .captures(text)
        .or_else(|| OPEN.captures(text))
        .and_then(|captures| captures.get(1))
        .map_or(text, |body| body.as_str().trim())
}

/// `truncate_last_incomplete_element`: when the answer does not end with `]` (or is longer than
/// 65,536 characters) and holds more than one element, cut it before the last `{"bbox":` and close
/// the array.
fn truncate_last_incomplete_element(text: &str) -> Option<String> {
    const ELEMENT: &str = r#"{"bbox":"#;
    let needs_truncation = text.chars().count() > 65_536 || !text.trim_end().ends_with(']');
    if !needs_truncation || text.matches(ELEMENT).count() <= 1 {
        return None;
    }
    let truncated = text[..text.rfind(ELEMENT)?].trim_end();
    Some(match truncated.strip_suffix(',') {
        Some(head) => format!("{head}]"),
        None => truncated.to_string(),
    })
}

/// Four numbers, as `restore_abs_bbox_coordinates` requires.
fn bbox(value: &Value) -> Option<[f64; 4]> {
    match value.as_array()?.as_slice() {
        [x1, y1, x2, y2] => Some([x1.as_f64()?, y1.as_f64()?, x2.as_f64()?, y2.as_f64()?]),
        _ => None,
    }
}

fn diagnose(page: &mut PageDocument, block_index: Option<usize>, message: String) {
    page.diagnostics.push(ParseDiagnostic {
        block_index,
        stage: "postprocess".into(),
        message,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_answers_keep_complete_elements_and_skip_margins_in_markdown() {
        let raw = concat!(
            "```json\n[",
            r#"{"bbox": [0, 0, 500, 40], "category": "header", "text": "Running head"}, "#,
            r#"{"bbox": [100, 200, 900, 1100], "category": "title", "text": "\\# Title"}, "#,
            r#"{"bbox": [900, 300, 100, 400], "category": "figure", "text": ""}, "#,
            r#"{"bbox": [100, 500, 900, 600], "category": "text", "text": "Body $x$"}, "#,
            r#"{"bbox": [100, 700, 9"#,
        );
        let page = json_page(raw);
        let types: Vec<_> = page.blocks.iter().map(|b| b.block_type.as_str()).collect();
        assert_eq!(types, ["header", "title", "figure", "text"]);
        assert_eq!(page.blocks[1].bbox, [0.1, 0.2, 0.9, 1.0]);
        assert_eq!(page.blocks[2].content, None);
        assert_eq!(page.markdown.as_deref(), Some("\\# Title\n\nBody $x$"));
        let diagnostics: Vec<_> = page
            .diagnostics
            .iter()
            .map(|d| (d.block_index, d.message.as_str()))
            .collect();
        assert_eq!(
            diagnostics,
            [
                (
                    None,
                    "Dropped the last Infinity-Parser2-Flash layout element as incomplete"
                ),
                (Some(1), "Clamped an Infinity-Parser2-Flash box to the page"),
                (Some(2), "Infinity-Parser2-Flash box corners are reversed"),
            ]
        );
    }

    #[test]
    fn unparseable_answers_become_markdown_and_fences_are_stripped() {
        let page = json_page("```json\n[{\"bbox\": [1, 2, 3, 4], \"text\": \"\\(x\\)\"}]\n```");
        assert!(page.blocks.is_empty());
        assert_eq!(
            page.markdown.as_deref(),
            Some("[{\"bbox\": [1, 2, 3, 4], \"text\": \"\\(x\\)\"}]")
        );
        assert_eq!(page.diagnostics.len(), 1);

        assert_eq!(clean_markdown("```markdown\n\n# A\n\nB\n```\n"), "# A\n\nB");
        assert_eq!(clean_markdown("```\n# A```"), "# A");
    }
}
