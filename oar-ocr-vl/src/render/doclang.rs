//! DocLang XML serialization for page blocks.
use std::fmt::Write;

mod table;

fn xml_char(c: char) -> bool {
    matches!(c,'\t'|'\n'|'\r'|' '..='\u{d7ff}'|'\u{e000}'..='\u{fffd}'|'\u{10000}'..='\u{10ffff}')
}

pub(crate) fn escape(text: &str) -> String {
    let mut xml = String::new();
    for c in text.chars() {
        match c {
            '&' => xml.push_str("&amp;"),
            '<' => xml.push_str("&lt;"),
            '>' => xml.push_str("&gt;"),
            '"' => xml.push_str("&quot;"),
            '\'' => xml.push_str("&apos;"),
            c if xml_char(c) => xml.push(c),
            _ => xml.push('\u{fffd}'),
        }
    }
    xml
}

fn locations(b: [f32; 4]) -> String {
    let mut xml = String::new();
    if b.iter().all(|v| v.is_finite()) && b[2] > b[0] && b[3] > b[1] {
        for v in b {
            let q = (512.0 * v).round_ties_even().clamp(0.0, 511.0) as u16;
            write!(xml, "<location value=\"{q}\"/>").unwrap();
        }
    }
    xml
}

fn list_item(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    let (marker, body) = s.split_once(char::is_whitespace)?;
    if matches!(marker, "-" | "*" | "+") {
        return Some((marker, body.trim_start()));
    }
    let number = marker.strip_suffix(['.', ')'])?;
    (!number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
        .then_some((marker, body.trim_start()))
}

/// Append one canonical or model-native layout block, using a normalized top-left bounding box.
pub fn push_block(xml: &mut String, label: &str, bbox: [f32; 4], text: &str) {
    let loc = locations(bbox);
    let kind = label.to_ascii_lowercase();
    let (tag, attrs) = match kind.as_str() {
        "doc_title" | "title" => ("heading", ""),
        "paragraph_title" | "heading" | "section_header" => ("heading", " level=\"2\""),
        "formula" | "equation" | "equation_block" | "display_formula" => ("formula", ""),
        "algorithm" | "code" => ("code", ""),
        "header" | "header_image" | "page_header" => ("page_header", ""),
        "footer" | "footer_image" | "page_footer" => ("page_footer", ""),
        "image" | "picture" | "figure" | "seal" => ("picture", ""),
        "chart" => ("picture", ""),
        "footnote" | "table_footnote" | "page_footnote" | "image_footnote" => ("footnote", ""),
        "figure_title"
        | "table_title"
        | "chart_title"
        | "caption"
        | "figure_table_chart_title"
        | "table_caption"
        | "image_caption" => ("caption", ""),
        "watermark" => ("text", ""),
        "form" | "field_region" | "key_value" => ("field_region", ""),
        "table" => {
            write!(xml, "<table>{loc}{}</table>", table::to_otsl(text)).unwrap();
            return;
        }
        "list" => {
            let ordered = text
                .lines()
                .find(|line| !line.trim().is_empty())
                .and_then(list_item)
                .is_some_and(|(m, _)| m.starts_with(|c: char| c.is_ascii_digit()));
            xml.push_str(if ordered {
                "<list class=\"ordered\">"
            } else {
                "<list>"
            });
            for (index, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
                let default_marker = if ordered {
                    format!("{}.", index + 1)
                } else {
                    "-".into()
                };
                let (marker, item) = list_item(line).unwrap_or((&default_marker, line.trim()));
                write!(xml, "<ldiv><marker>{}</marker></ldiv>", escape(marker)).unwrap();
                if index == 0 {
                    xml.push_str(&loc);
                }
                xml.push_str(&escape(item));
            }
            xml.push_str("</list>");
            return;
        }
        _ => ("text", ""),
    };
    write!(xml, "<{tag}{attrs}>").unwrap();
    if kind == "chart" {
        xml.push_str("<label value=\"chart\"/>");
    }
    xml.push_str(&loc);
    if tag == "picture" && !text.is_empty() {
        write!(xml, "<description>{}</description>", escape(text)).unwrap();
    } else if tag == "field_region" && !text.is_empty() {
        write!(xml, "<text>{}</text>", escape(text)).unwrap();
    } else {
        xml.push_str(&escape(text));
    }
    write!(xml, "</{tag}>").unwrap();
}

pub(crate) mod xml;
/// Join complete pages, preserving an individual native page verbatim.
pub(crate) fn join_pages(pages: impl IntoIterator<Item = String>) -> String {
    let mut pages = pages.into_iter();
    let Some(first) = pages.next() else {
        return "<doclang></doclang>".into();
    };
    let mut pages = pages.peekable();
    if pages.peek().is_none() {
        return first;
    }
    let mut xml = format!("<doclang>{}", page_fragment(&first).unwrap_or_default());
    for page in pages {
        xml.push_str("<page_break/>");
        xml.push_str(&page_fragment(&page).unwrap_or_default());
    }
    xml.push_str("</doclang>");
    xml
}

use crate::document::{
    page::{PageDocument, canonical_alias},
    structure::LayoutElementType,
};

/// Prefer the native document, then layout blocks, then structured Markdown.
pub fn serialize(page: &PageDocument) -> String {
    if let Some(raw) = &page.raw_output
        && page_body(raw).is_some()
    {
        return raw.clone();
    }
    if page.blocks.is_empty() {
        return from_markdown(page.markdown.as_deref().unwrap_or(""));
    }
    let mut xml = String::from("<doclang>");
    for block in &page.blocks {
        let label = canonical_alias(&block.block_type);
        let kind = LayoutElementType::from_label(label);
        push_block(
            &mut xml,
            if kind == LayoutElementType::Other {
                label
            } else {
                kind.as_str()
            },
            block.bbox,
            block.content.as_deref().unwrap_or(""),
        );
    }
    xml.push_str("</doclang>");
    xml
}

/// Borrow the original XML inside a well-formed DocLang page.
pub fn page_body(page: &str) -> Option<&str> {
    let doc = xml::Document::parse(page);
    let root = doc.root()?;
    (doc.error.is_none() && root.name() == "doclang").then(|| &page[root.body()])
}

/// Extract a fragment for multi-page output, keeping root namespace declarations in scope.
pub fn page_fragment(page: &str) -> Option<std::borrow::Cow<'_, str>> {
    let doc = xml::Document::parse(page);
    let root = doc.root()?;
    if doc.error.is_some() || root.name() != "doclang" {
        return None;
    }
    let body = &page[root.body()];
    let mut namespaces = root.namespaces().peekable();
    if namespaces.peek().is_none() {
        return Some(body.into());
    }
    let mut xml = String::from("<group");
    for (name, value) in namespaces {
        write!(xml, " {name}=\"{}\"", escape(value)).unwrap();
    }
    write!(xml, ">{body}</group>").unwrap();
    Some(xml.into())
}

/// DocLang uses the Linguist spelling of code labels.
fn language_label(language: &str) -> &str {
    const NAMES: &[&str] = &[
        "Ada",
        "Awk",
        "Bash",
        "C",
        "C#",
        "C++",
        "CMake",
        "COBOL",
        "CSS",
        "Clojure",
        "Crystal",
        "CUDA",
        "Cython",
        "D",
        "Dart",
        "Dockerfile",
        "Elixir",
        "Erlang",
        "Fortran",
        "Go",
        "Haskell",
        "HTML",
        "Java",
        "JavaScript",
        "JSON",
        "Julia",
        "Kotlin",
        "LaTeX",
        "Lisp",
        "Lua",
        "Makefile",
        "MATLAB",
        "Objective-C",
        "OCaml",
        "Pascal",
        "Perl",
        "PHP",
        "Python",
        "R",
        "Racket",
        "Ruby",
        "Rust",
        "Scala",
        "Scheme",
        "Shell",
        "SQL",
        "Swift",
        "TypeScript",
        "XML",
        "YAML",
    ];
    match language {
        "js" => "JavaScript",
        "ts" => "TypeScript",
        "py" => "Python",
        "sh" => "Shell",
        "cpp" => "C++",
        "cs" => "C#",
        other => NAMES
            .iter()
            .copied()
            .find(|name| name.eq_ignore_ascii_case(other))
            .unwrap_or(other),
    }
}
fn heading(s: &str) -> Option<(usize, &str)> {
    let s = s.trim_start();
    let n = s.bytes().take_while(|&b| b == b'#').count();
    (1..=6)
        .contains(&n)
        .then(|| {
            s[n..]
                .strip_prefix(char::is_whitespace)
                .map(|title| (n, title.trim()))
        })
        .flatten()
}
fn fence(s: &str) -> Option<(char, usize, &str)> {
    let s = s.trim_start();
    let c = s.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let n = s.bytes().take_while(|b| *b == c as u8).count();
    (n >= 3).then(|| (c, n, s[n..].trim()))
}
fn html_table(s: &str) -> bool {
    s.trim_start()
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("<table"))
}

/// Render block-level Markdown to DocLang when the parser only supplied Markdown.
pub fn from_markdown(markdown: &str) -> String {
    let lines: Vec<_> = markdown.lines().collect();
    let mut xml = String::from("<doclang>");
    let mut i = 0;
    while i < lines.len() {
        let start = i;
        let s = lines[i].trim();
        i += 1;
        if s.is_empty() {
            continue;
        }
        if let Some((ch, n, lang)) = fence(s) {
            let mut j = i;
            while j < lines.len()
                && !fence(lines[j])
                    .is_some_and(|(c, count, info)| c == ch && count >= n && info.is_empty())
            {
                j += 1;
            }
            xml.push_str("<code>");
            if let Some(language) = lang.split_whitespace().next() {
                write!(
                    xml,
                    "<label value=\"{}\"/>",
                    escape(language_label(language))
                )
                .unwrap();
            }
            xml.push_str(&escape(&lines[i..j].join("\n")));
            xml.push_str("</code>");
            i = (j + 1).min(lines.len());
        } else if let Some(body) = s.strip_prefix("$$") {
            let mut formula = body.to_owned();
            while !formula.trim_end().ends_with("$$") && i < lines.len() {
                formula.push('\n');
                formula.push_str(lines[i]);
                i += 1;
            }
            push_block(
                &mut xml,
                "formula",
                [0.; 4],
                formula.trim_end().trim_end_matches("$$").trim(),
            );
        } else if let Some((level, title)) = heading(s) {
            if level == 1 {
                push_block(&mut xml, "doc_title", [0.; 4], title);
            } else {
                write!(
                    xml,
                    "<heading level=\"{level}\">{}</heading>",
                    escape(title)
                )
                .unwrap();
            }
        } else if html_table(s) {
            while !lines[i - 1].to_ascii_lowercase().contains("</table>") && i < lines.len() {
                i += 1;
            }
            push_block(&mut xml, "table", [0.; 4], &lines[start..i].join("\n"));
        } else if lines.get(i).is_some_and(|l| table::divider(l)) && s.contains('|') {
            i += 1;
            while i < lines.len() && lines[i].contains('|') {
                i += 1;
            }
            push_block(&mut xml, "table", [0.; 4], &lines[start..i].join("\n"));
        } else if let Some((marker, _)) = list_item(s) {
            let ordered = marker.starts_with(|c: char| c.is_ascii_digit());
            while i < lines.len()
                && list_item(lines[i])
                    .is_some_and(|(m, _)| m.starts_with(|c: char| c.is_ascii_digit()) == ordered)
            {
                i += 1;
            }
            push_block(&mut xml, "list", [0.; 4], &lines[start..i].join("\n"));
        } else {
            while i < lines.len() {
                let next = lines[i].trim();
                if next.is_empty()
                    || heading(next).is_some()
                    || fence(next).is_some()
                    || next.starts_with("$$")
                    || list_item(next).is_some()
                    || html_table(next)
                    || lines.get(i + 1).is_some_and(|l| table::divider(l))
                {
                    break;
                }
                i += 1;
            }
            push_block(&mut xml, "text", [0.; 4], &lines[start..i].join("\n"));
        }
    }
    xml.push_str("</doclang>");
    xml
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn markdown_only_page_and_native_xml_join() {
        let markdown = "### Head\n\n```rust\nlet s = \"<table>&\";\n```\n\n$$\nx < y\n$$\n\n1. one\n2. two\n\n| A | B |\n|---|---|\n| a\\|b | |\n\nNext.";
        let page = PageDocument {
            markdown: Some(markdown.into()),
            ..Default::default()
        };
        let xml = page.to_doclang();
        for part in [
            "<heading level=\"3\">Head</heading>",
            "<code><label value=\"Rust\"/>",
            "&lt;table&gt;&amp;",
            "<formula>x &lt; y</formula>",
            "<list class=\"ordered\"><ldiv><marker>1.</marker></ldiv>one",
            "<ched/>A<ched/>B<nl/><fcel/>a|b<ecel/><nl/>",
            "<text>Next.</text>",
        ] {
            assert!(xml.contains(part), "{xml}");
        }
        let native = r#"<?xml version="1.0"?><doclang version="0.9"><!--keep--><text><![CDATA[</doclang>]]></text></doclang>"#;
        let doc = join_pages([native.to_string(), xml.clone()]);
        assert_eq!(
            page_body(&doc).unwrap(),
            format!(
                "<!--keep--><text><![CDATA[</doclang>]]></text><page_break/>{}",
                page_body(&xml).unwrap()
            )
        );
        assert!(page_body("<doclang><text>x</doclang>").is_none());
    }
}
