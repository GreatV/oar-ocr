//! The official package's output handling (`typhoon_ocr2/output.py`, Apache-2.0; see `NOTICE`).

use super::MODEL_NAME;
use super::model::TyphoonOcr2Task;
use super::parser::TyphoonOcr2ParseOptions;
use crate::document::page::{DocumentBlock, PageDocument, ParseDiagnostic};
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;

/// Categories the Markdown leaves out unless `keep_header_footer` is set.
const HEADER_FOOTER: [&str; 3] = ["header", "footer", "page_footnote"];

const NOT_ELEMENTS: &str = "the model output is not a JSON list of elements";

/// Post-process a raw answer (see [`TyphoonOcr2::decode_tokens`](super::TyphoonOcr2::decode_tokens))
/// the way the official package does.
///
/// - [`TyphoonOcr2Task::Parse`] yields one block per layout element, with its category and its box
///   normalized to `[0, 1]`, and the element texts joined by blank lines as Markdown, without
///   headers, footers and page footnotes unless `keep_header_footer` is set. When no element can be
///   recovered the Markdown is empty and a diagnostic says why.
/// - The extraction tasks yield the JSON answer, without its code fence, as the Markdown, with a
///   diagnostic when it is not valid JSON.
/// - [`TyphoonOcr2Task::Ask`] yields the trimmed answer as the Markdown.
///
/// The raw answer is not kept in `raw_output`.
pub fn parse_output(raw: &str, options: &TyphoonOcr2ParseOptions) -> PageDocument {
    let mut page = PageDocument::default();
    match &options.task {
        TyphoonOcr2Task::Ask(_) => page.markdown = Some(raw.trim().to_string()),
        TyphoonOcr2Task::ExtractAll | TyphoonOcr2Task::ExtractFields(_) => {
            let text = json_text(raw);
            page.markdown = Some(match decode(text) {
                // Only the JSON the package reads, without text that follows it.
                Ok((_, end)) => text[..end].trim_end().to_string(),
                Err(()) => {
                    diagnose(
                        &mut page,
                        None,
                        format!("The {MODEL_NAME} answer is not valid JSON"),
                    );
                    text.to_string()
                }
            });
        }
        _ => match parse_elements(raw) {
            Ok(elements) => {
                page.markdown = Some(to_markdown(&elements, options.keep_header_footer));
                for element in &elements {
                    push_block(&mut page, element);
                }
            }
            Err(message) => {
                diagnose(&mut page, None, format!("{MODEL_NAME}: {message}"));
                page.markdown = Some(String::new());
            }
        },
    }
    page
}

/// `parse_elements`: the element objects of the answer. Text after the JSON is ignored, an answer cut
/// off at the token limit loses its incomplete last element, and an object holding the element list
/// (or a lone element) is accepted.
fn parse_elements(raw: &str) -> Result<Vec<Map<String, Value>>, &'static str> {
    let text = json_text(raw);
    let data = match decode(text) {
        Ok((data, _)) => data,
        Err(()) => {
            let cut = text
                .rfind(r#"{"bbox":"#)
                .filter(|&cut| cut > 0)
                .ok_or(NOT_ELEMENTS)?;
            let head = text[..cut].trim_end().trim_end_matches(',');
            serde_json::from_str(&format!("{head}]")).map_err(|_| NOT_ELEMENTS)?
        }
    };
    let data = match data {
        Value::Object(object) => {
            let lists: Vec<&Value> = object.values().filter(|v| v.is_array()).collect();
            let lone_element = (object.contains_key("bbox") || object.contains_key("category"))
                && object
                    .iter()
                    .all(|(key, value)| !value.is_array() || key == "bbox");
            if !lone_element && lists.len() == 1 {
                lists[0].clone()
            } else {
                Value::Array(vec![Value::Object(object)])
            }
        }
        data => data,
    };
    let Value::Array(items) = data else {
        return Err(NOT_ELEMENTS);
    };
    let any = !items.is_empty();
    let elements: Vec<_> = items
        .into_iter()
        .filter_map(|item| match item {
            Value::Object(object) => Some(object),
            _ => None,
        })
        .collect();
    if any && elements.is_empty() {
        return Err(NOT_ELEMENTS);
    }
    Ok(elements)
}

/// `to_markdown`: the texts of the elements in reading order, joined by blank lines.
fn to_markdown(elements: &[Map<String, Value>], keep_header_footer: bool) -> String {
    elements
        .iter()
        .filter(|element| {
            keep_header_footer
                || !element
                    .get("category")
                    .and_then(Value::as_str)
                    .is_some_and(|category| HEADER_FOOTER.contains(&category))
        })
        .filter_map(element_text)
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// An element's text as `to_markdown` writes it: a string as is, a list or object as JSON, other
/// values as Python prints them; `None` when Python reads the value as false.
fn element_text(element: &Map<String, Value>) -> Option<String> {
    let text = element.get("text")?;
    let truthy = match text {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(values) => !values.is_empty(),
        Value::Object(values) => !values.is_empty(),
    };
    truthy.then(|| match text {
        Value::String(value) => value.clone(),
        Value::Bool(value) => if *value { "True" } else { "False" }.to_string(),
        value => python_json(value),
    })
}

/// `json.dumps(value, ensure_ascii=False)` (object keys come out sorted rather than in answer order).
fn python_json(value: &Value) -> String {
    match value {
        Value::Number(number) if number.is_f64() => {
            let value = number.as_f64().unwrap_or_default();
            // Python's repr: shortest round trip, scientific below 1e-4 and from 1e16.
            let scientific = format!("{value:e}");
            let exponent: i32 = scientific
                .rsplit_once('e')
                .and_then(|(_, exponent)| exponent.parse().ok())
                .unwrap_or_default();
            if value != 0.0 && !(-4..16).contains(&exponent) {
                let (mantissa, _) = scientific.split_once('e').unwrap_or((&scientific, ""));
                let sign = if exponent < 0 { '-' } else { '+' };
                format!("{mantissa}e{sign}{:02}", exponent.abs())
            } else if value.fract() == 0.0 {
                format!("{value:.1}")
            } else {
                value.to_string()
            }
        }
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_json)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    Value::from(key.as_str()),
                    python_json(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        value => value.to_string(),
    }
}

/// `_json_text`: the body of the first ```` ``` ```` or ```` ```json ```` fence (closed or not), else
/// the answer, trimmed, without a closing fence on its last line.
fn json_text(raw: &str) -> &str {
    // Python's `$` also matches before a final newline.
    static FENCE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?s)```(?:json)?\s*\n(.*?)(?:\n```|\n\z|\z)").unwrap());
    let text = FENCE
        .captures(raw)
        .and_then(|captures| captures.get(1))
        .map_or(raw, |body| body.as_str())
        .trim();
    text.strip_suffix("```").map_or(text, str::trim_end)
}

/// `_decode`: the whole text as JSON, else the object, or the list holding an object, it starts
/// with, provided no more JSON follows. Also returns where the JSON ends.
fn decode(text: &str) -> Result<(Value, usize), ()> {
    if let Ok(value) = serde_json::from_str(text) {
        return Ok((value, text.len()));
    }
    if !text.starts_with(['[', '{']) {
        return Err(());
    }
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let data = values.next().ok_or(())?.map_err(|_| ())?;
    let end = values.byte_offset();
    let rest = text[end..].trim_start();
    let holds_element = match &data {
        Value::Object(_) => true,
        Value::Array(items) => items.iter().any(Value::is_object),
        _ => false,
    };
    if rest.starts_with([',', '[', '{']) || !holds_element {
        return Err(());
    }
    Ok((data, end))
}

/// Add an element with four numeric box coordinates as a page block: corners in order (as the
/// package's `to_pixels` sorts them) and clamped to the page.
fn push_block(page: &mut PageDocument, element: &Map<String, Value>) {
    let Some([x1, y1, x2, y2]) = element.get("bbox").and_then(bbox) else {
        diagnose(
            page,
            None,
            format!("Skipped a {MODEL_NAME} layout element without a valid box"),
        );
        return;
    };
    let normalized = [x1.min(x2), y1.min(y2), x1.max(x2), y1.max(y2)].map(|v| (v / 1000.0) as f32);
    let clamped = normalized.map(|v| v.clamp(0.0, 1.0));
    let message = if x1 > x2 || y1 > y2 {
        Some(format!("Reordered reversed {MODEL_NAME} box corners"))
    } else if clamped != normalized {
        Some(format!("Clamped a {MODEL_NAME} box to the page"))
    } else {
        None
    };
    if let Some(message) = message {
        let index = page.blocks.len();
        diagnose(page, Some(index), message);
    }
    page.blocks.push(DocumentBlock {
        block_type: element
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        bbox: clamped,
        angle: None,
        content: element_text(element),
    });
}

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

    fn parse(raw: &str) -> PageDocument {
        parse_output(raw, &TyphoonOcr2ParseOptions::default())
    }

    #[test]
    fn answers_cut_off_keep_complete_elements_and_skip_margins_in_markdown() {
        let page = parse(concat!(
            "```json\n[",
            r#"{"bbox": [0, 0, 500, 40], "category": "header", "text": "หัวกระดาษ"}, "#,
            r#"{"bbox": [100, 200, 900, 1100], "category": "title", "text": "\\# Title"}, "#,
            r#"{"bbox": [900, 400, 100, 300], "category": "figure", "text": ""}, "#,
            r#"{"bbox": [100, 500, 900, 600], "category": "text", "text": 12.0}, "#,
            r#"{"bbox": [100, 700, 9"#,
        ));
        let types: Vec<_> = page.blocks.iter().map(|b| b.block_type.as_str()).collect();
        assert_eq!(types, ["header", "title", "figure", "text"]);
        assert_eq!(page.blocks[1].bbox, [0.1, 0.2, 0.9, 1.0]);
        assert_eq!(page.blocks[2].bbox, [0.1, 0.3, 0.9, 0.4]);
        assert_eq!(page.markdown.as_deref(), Some("\\# Title\n\n12.0"));
        let indices: Vec<_> = page.diagnostics.iter().map(|d| d.block_index).collect();
        assert_eq!(indices, [Some(1), Some(2)]);
    }

    #[test]
    fn trailing_text_wrapped_lists_and_failures_follow_the_package() {
        // Text after the JSON is ignored, and an object holding the list is unwrapped.
        let page = parse(
            "```\n{\"elements\": [{\"bbox\": [1, 2, 3, 4], \"category\": \"footer\", \"text\": \"9\"}]}\nnote",
        );
        assert_eq!(page.blocks.len(), 1);
        assert_eq!(page.markdown.as_deref(), Some(""));
        let keep = TyphoonOcr2ParseOptions::default().with_keep_header_footer(true);
        let raw = "[{\"bbox\": [1, 2, 3, 4], \"category\": \"footer\", \"text\": \"9\"}]```";
        assert_eq!(parse_output(raw, &keep).markdown.as_deref(), Some("9"));

        // An extraction answer keeps only its JSON, in the order the model wrote it.
        let extract = TyphoonOcr2ParseOptions::default().with_task(TyphoonOcr2Task::ExtractAll);
        let page = parse_output(
            "```json\n{\"total\": \"100\", \"date\": \"\"}\nNote: THB",
            &extract,
        );
        assert_eq!(
            page.markdown.as_deref(),
            Some("{\"total\": \"100\", \"date\": \"\"}")
        );
        assert!(page.diagnostics.is_empty());

        // Prose is not a page: no blocks, empty Markdown and a diagnostic.
        let page = parse("[1] A. Smith, Thai OCR");
        assert!(page.blocks.is_empty());
        assert_eq!(page.markdown.as_deref(), Some(""));
        assert_eq!(page.diagnostics.len(), 1);
    }
}
