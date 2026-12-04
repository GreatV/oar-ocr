use crate::render::doclang::escape;
use crate::render::doclang::xml::{Document, Node};
use crate::{DocumentBlock, PageDocument, ParseDiagnostic};
use std::fmt::Write;

/// Parse a generated page. The original XML, including incomplete generations, is retained.
pub fn parse_output(raw: &str, include_headers_footers: bool) -> PageDocument {
    let mut page = PageDocument {
        raw_output: Some(raw.to_owned()),
        ..Default::default()
    };
    let doc = Document::parse(raw);
    if let Some(message) = &doc.error {
        page.diagnostics.push(ParseDiagnostic {
            block_index: None,
            stage: "doclang".into(),
            message: message.clone(),
        });
    }
    let mut chunks = Vec::new();
    if let Some(root) = doc.root() {
        if root.name() == "doclang" {
            walk(root, &mut page, &mut chunks, include_headers_footers, None);
        } else {
            page.diagnostics.push(ParseDiagnostic {
                block_index: None,
                stage: "doclang".into(),
                message: "Expected a doclang root".into(),
            });
        }
    }
    page.markdown = Some(chunks.join("\n\n"));
    page
}

fn children(n: Node<'_, '_>) -> String {
    n.children().map(inline).collect()
}

fn inline(n: Node<'_, '_>) -> String {
    if n.is_text() {
        return n.text().unwrap_or("").into();
    }
    if !n.is_element() {
        return String::new();
    }
    let (a, b) = match n.name() {
        "location" | "head" | "label" | "src" | "marker" | "layer" => return String::new(),
        "br" => return "\n".into(),
        "bold" => ("**", "**"),
        "italic" => ("*", "*"),
        "underline" => ("<u>", "</u>"),
        "strikethrough" => ("~~", "~~"),
        "subscript" => ("<sub>", "</sub>"),
        "superscript" => ("<sup>", "</sup>"),
        "inline" if n.attribute("class") == Some("formula") => ("$", "$"),
        "inline" if n.attribute("class") == Some("code") => ("`", "`"),
        "checkbox" => (
            if n.attribute("class") == Some("selected") || n.attribute("selected") == Some("true") {
                "[x] "
            } else {
                "[ ] "
            },
            "",
        ),
        "field_item" | "key_value" => {
            return n
                .children()
                .map(inline)
                .filter(|s| !s.trim().is_empty())
                .collect::<Vec<_>>()
                .join(": ");
        }
        "table" | "tabular" | "otsl" => return table(n),
        "list" => return list(n),
        _ => ("", ""),
    };
    format!("{a}{}{b}", children(n))
}

fn bbox(n: Node<'_, '_>) -> [f32; 4] {
    let values: Vec<_> = n
        .children()
        .filter(|c| c.name() == "location")
        .take(4)
        .filter_map(|c| {
            let v = c.attribute("value")?.parse::<u32>().ok()?;
            let res = c
                .attribute("resolution")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(512)
                .max(1);
            Some((v as f32 / res as f32).clamp(0., 1.))
        })
        .collect();
    values.try_into().unwrap_or_default()
}

fn list(n: Node<'_, '_>) -> String {
    let ordered = n.attribute("ordered") == Some("true") || n.attribute("class") == Some("ordered");
    let mut items: Vec<(String, String)> = Vec::new();
    for ch in n.children() {
        if matches!(ch.name(), "ldiv" | "list_text") {
            let marker = ch
                .children()
                .find(|c| c.name() == "marker")
                .map(children)
                .unwrap_or_default();
            items.push((marker, children(ch)));
        } else if let Some((_, body)) = items.last_mut() {
            body.push_str(&inline(ch));
        }
    }
    items
        .into_iter()
        .enumerate()
        .map(|(i, (marker, body))| {
            let marker = if !marker.is_empty() {
                marker
            } else if ordered {
                format!("{}.", i + 1)
            } else {
                "-".into()
            };
            format!("{marker} {}", body.trim())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn table(n: Node<'_, '_>) -> String {
    struct Cell {
        kind: String,
        text: String,
        origin: (usize, usize),
        end: (usize, usize),
    }
    let n = n.children().find(|c| c.name() == "otsl").unwrap_or(n);
    let mut cells = Vec::<Cell>::new();
    let mut rows = vec![Vec::<(Option<usize>, bool)>::new()];
    let mut current = None;
    for ch in n.children() {
        let r = rows.len() - 1;
        let c = rows[r].len();
        let kind = ch.name();
        match kind {
            "nl" => {
                rows.push(Vec::new());
                current = None;
            }
            "fcel" | "ecel" | "ched" | "rhed" | "srow" | "corn" => {
                let owner = cells.len();
                cells.push(Cell {
                    kind: kind.into(),
                    text: children(ch),
                    origin: (r, c),
                    end: (r, c),
                });
                rows[r].push((Some(owner), true));
                current = Some(owner);
            }
            "lcel" | "ucel" | "xcel" => {
                let owner = if kind == "lcel" {
                    rows[r].last()
                } else {
                    r.checked_sub(1).and_then(|i| rows[i].get(c))
                }
                .and_then(|p| p.0);
                if let Some(id) = owner {
                    let end = &mut cells[id].end;
                    end.0 = end.0.max(r);
                    end.1 = end.1.max(c);
                }
                rows[r].push((owner, false));
                current = None;
            }
            "caption" | "footnote" | "location" => {}
            _ => {
                if let Some(id) = current {
                    cells[id].text.push_str(&inline(ch));
                }
            }
        }
    }
    let mut html = String::from("<table>");
    for row in rows.into_iter().filter(|r| !r.is_empty()) {
        html.push_str("<tr>");
        for (id, anchor) in row {
            if !anchor {
                continue;
            }
            let Some(cell) = id.and_then(|id| cells.get(id)) else {
                continue;
            };
            let tag = if matches!(cell.kind.as_str(), "ched" | "rhed" | "corn" | "srow") {
                "th"
            } else {
                "td"
            };
            write!(html, "<{tag}").unwrap();
            if cell.kind == "rhed" {
                html.push_str(" scope=\"row\"");
            }
            let rowspan = cell.end.0 - cell.origin.0 + 1;
            let colspan = cell.end.1 - cell.origin.1 + 1;
            if rowspan > 1 {
                write!(html, " rowspan=\"{rowspan}\"").unwrap();
            }
            if colspan > 1 {
                write!(html, " colspan=\"{colspan}\"").unwrap();
            }
            write!(html, ">{}</{tag}>", escape(cell.text.trim())).unwrap();
        }
        html.push_str("</tr>");
    }
    html.push_str("</table>");
    html
}

fn walk(
    n: Node<'_, '_>,
    page: &mut PageDocument,
    md: &mut Vec<String>,
    furniture: bool,
    caption_label: Option<&str>,
) {
    let tag = n.name();
    let class = n.attribute("class").unwrap_or("");
    let label_value = n
        .children()
        .find(|c| c.name() == "label")
        .and_then(|c| c.attribute("value"))
        .unwrap_or("");
    let label = match tag {
        "title" => "doc_title",
        "heading" if n.attribute("level").is_none() => "doc_title",
        "section" | "heading" => "paragraph_title",
        "text" | "content" => "text",
        "page_header" => "header",
        "page_footer" => "footer",
        "footnote" => "footnote",
        "formula" => "formula",
        "code" => "algorithm",
        "table" | "index" => "table",
        "picture"
            if class.to_ascii_lowercase().contains("chart")
                || label_value.to_ascii_lowercase().contains("chart")
                || n.children().any(|c| c.name() == "tabular") =>
        {
            "chart"
        }
        "picture" => "image",
        "floating_group"
            if n.children()
                .any(|c| matches!(c.name(), "table" | "picture")) =>
        {
            for ch in n.children().filter(Node::is_element) {
                walk(
                    ch,
                    page,
                    md,
                    furniture,
                    Some(if class == "table" {
                        "table_title"
                    } else {
                        "figure_title"
                    }),
                );
            }
            return;
        }
        "floating_group" if class == "table" => "table",
        "floating_group" if class == "picture" => "image",
        "caption" => caption_label.unwrap_or("caption"),
        "list" | "list_text" | "ldiv" => "list",
        "form" | "key_value" | "field_region" | "watermark" => tag,
        "head" | "location" | "src" | "label" | "layer" => return,
        _ => {
            let caption = if n.children().any(|c| c.name() == "table") {
                Some("table_title")
            } else if n.children().any(|c| c.name() == "picture") {
                Some("figure_title")
            } else {
                caption_label
            };
            for ch in n.children().filter(Node::is_element) {
                walk(ch, page, md, furniture, caption);
            }
            return;
        }
    };
    let body = match label {
        "table" => table(n),
        "list" if tag == "list" => list(n),
        "image" | "chart" => n
            .children()
            .filter(|c| !matches!(c.name(), "caption" | "footnote"))
            .map(inline)
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
        "field_region" | "key_value" | "form" => n
            .children()
            .map(inline)
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join(" "),
        _ => children(n),
    };
    let text = body.trim();
    let markdown = match label {
        "doc_title" => format!("# {text}"),
        "paragraph_title" => format!(
            "{} {text}",
            "#".repeat(
                n.attribute("level")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    .clamp(1, 6)
            )
        ),
        "algorithm" => {
            let fence =
                "`".repeat(3.max(text.split(|c| c != '`').map(str::len).max().unwrap_or(0) + 1));
            let language = if label_value.is_empty() {
                class
            } else {
                label_value
            };
            format!("{fence}{language}\n{body}\n{fence}")
        }
        "formula" => format!("$$\n{text}\n$$"),
        "header" | "footer" if !furniture => String::new(),
        _ => text.to_string(),
    };
    page.blocks.push(DocumentBlock {
        block_type: label.into(),
        bbox: bbox(n),
        angle: None,
        content: Some(body),
    });
    if !markdown.is_empty() {
        md.push(markdown);
    }
    if matches!(label, "table" | "image" | "chart") {
        for ch in n
            .children()
            .filter(|c| matches!(c.name(), "caption" | "footnote"))
        {
            walk(
                ch,
                page,
                md,
                furniture,
                Some(if label == "table" {
                    "table_title"
                } else {
                    "figure_title"
                }),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merged_bounds_ignore_orphan_continuations() {
        let page = parse_output(
            "<doclang><table><lcel/><lcel/><ucel/><nl/><fcel/>A<lcel/><nl/><ucel/><ucel/><nl/></table></doclang>",
            false,
        );
        assert!(
            page.blocks[0]
                .content
                .as_ref()
                .unwrap()
                .contains("<td rowspan=\"2\" colspan=\"2\">A</td>")
        );
        let page = parse_output(
            r#"<doclang><heading>Title</heading><code><label value="Rust"/>let x = 1;</code><picture><label value="Bar_Chart"/></picture></doclang>"#,
            false,
        );
        assert_eq!(page.blocks[0].block_type, "doc_title");
        assert!(page.markdown.unwrap().contains("```Rust\nlet x = 1;\n```"));
        assert_eq!(page.blocks[2].block_type, "chart");
    }
    #[test]
    fn native_markup_locations_and_truncation() {
        let raw = r#"<doclang version="0.9"><heading level="3"><location value="1"/><location value="2"/><location value="511"/><location value="256"/>A &amp; B</heading><page_footer>footer</page_footer><text><bold>bold</bold> <inline class="formula">x</inline><br/><![CDATA[a < b]]></text></doclang>"#;
        let page = parse_output(raw, false);
        assert!(page.diagnostics.is_empty());
        assert_eq!(page.to_doclang(), raw);
        assert_eq!(page.markdown.unwrap(), "### A & B\n\n**bold** $x$\na < b");
        assert_eq!(
            page.blocks[0].bbox,
            [1. / 512., 2. / 512., 511. / 512., 0.5]
        );
        let raw = raw.trim_end_matches("</text></doclang>");
        let partial = parse_output(raw, true);
        assert_eq!(partial.raw_output.as_deref(), Some(raw));
        assert_eq!(partial.blocks.len(), 3);
        assert!(partial.markdown.as_ref().unwrap().contains("footer"));
        assert!(!partial.diagnostics.is_empty());
        assert!(crate::render::doclang::page_body(&partial.to_doclang()).is_some());
        for (raw, expected) in [
            ("<doclang><text><![CDATA[a < b", "a < b"),
            ("<doclang><text>A &amp; B &quo", "A & B"),
        ] {
            let page = parse_output(raw, false);
            assert!(!page.diagnostics.is_empty());
            assert_eq!(page.markdown.as_deref(), Some(expected));
        }
    }
    #[test]
    fn native_satellites_spans_and_list_delimiters() {
        let raw = r#"<doclang><group><table><ched/>A &amp; B<lcel/><nl/><rhed/>Row<fcel/>x<nl/></table><caption>T</caption><footnote>note</footnote></group><picture class="chart"><description>A plot</description><tabular><fcel/>5<nl/></tabular><text>Axis</text><caption>C</caption></picture><list class="ordered"><ldiv><marker>1.</marker></ldiv>first<ldiv/>second</list></doclang>"#;
        let page = parse_output(raw, false);
        assert!(page.diagnostics.is_empty());
        assert_eq!(
            page.blocks
                .iter()
                .map(|b| b.block_type.as_str())
                .collect::<Vec<_>>(),
            [
                "table",
                "table_title",
                "footnote",
                "chart",
                "figure_title",
                "list"
            ]
        );
        assert!(
            page.blocks[0]
                .content
                .as_ref()
                .unwrap()
                .contains("<th colspan=\"2\">A &amp; B</th>")
        );
        assert_eq!(
            page.blocks[3].content.as_deref(),
            Some("A plot\n\n<table><tr><td>5</td></tr></table>\n\nAxis")
        );
        assert_eq!(
            page.blocks[5].content.as_deref(),
            Some("1. first\n2. second")
        );
    }
}
