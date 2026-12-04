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

/// Normalize pixel coordinates against the upright page.
pub fn normalize([x0, y0, x1, y1]: [f32; 4], width: u32, height: u32) -> [f32; 4] {
    let (w, h) = (width.max(1) as f32, height.max(1) as f32);
    [x0 / w, y0 / h, x1 / w, y1 / h]
}
