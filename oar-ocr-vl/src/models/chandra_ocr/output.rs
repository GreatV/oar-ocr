//! The official package's output handling (`chandra/output.py`, Apache-2.0; see `NOTICE`): HTML
//! sanitizing, layout blocks and Markdown.

use super::MODEL_NAME;
use super::html::{Dom, Kind, NodeId, ROOT};
use super::markdown;
use super::parser::ChandraOcr2ParseOptions;
use crate::document::page::{DocumentBlock, PageDocument, ParseDiagnostic};
use regex::Regex;
use std::sync::LazyLock;

/// Post-process a raw answer (see [`ChandraOcr2::decode_tokens`](super::ChandraOcr2::decode_tokens))
/// the way the official package does.
///
/// Every top-level `<div>` of the answer becomes a page block with its `data-label` and its
/// `data-bbox` box normalized to `[0, 1]`; the block content is the block's inner HTML, as in the
/// package's `chunks`. Blank-page blocks are dropped, and a block without a readable box covers the
/// whole page. The Markdown is the package's `parse_markdown`: headers and footers are left out
/// unless `include_headers_footers` is set, image and figure blocks become
/// `![description](<md5>_<n>_img.webp)` references (the names the package gives its crops) unless
/// `include_images` is off, math becomes `$...$` or `$$...$$`, and tables stay HTML. The raw answer
/// is not kept in `raw_output`.
pub fn parse_output(raw: &str, options: &ChandraOcr2ParseOptions) -> PageDocument {
    let mut page = PageDocument {
        markdown: Some(parse_markdown(
            raw,
            options.include_headers_footers,
            options.include_images,
        )),
        ..PageDocument::default()
    };
    let (dom, _, _) = parse_sanitized(raw);
    for div in top_level_divs(&dom) {
        let label = dom.attr(div, "data-label");
        if label.as_deref() == Some("Blank-Page") {
            continue;
        }
        let index = page.blocks.len();
        let coords = dom
            .attr(div, "data-bbox")
            .as_deref()
            .and_then(parse_bbox)
            .unwrap_or_else(|| {
                diagnose(
                    &mut page,
                    Some(index),
                    format!("{MODEL_NAME} block without a readable box covers the whole page"),
                );
                [0.0, 0.0, 1000.0, 1000.0]
            });
        let [x0, y0, x1, y1] = coords.map(|v| (v / 1000.0).clamp(0.0, 1.0) as f32);
        let bbox = [x0, y0, x1.max(x0), y1.max(y0)];
        if coords.iter().any(|c| !(0.0..=1000.0).contains(c))
            || coords[2] < coords[0]
            || coords[3] < coords[1]
        {
            diagnose(
                &mut page,
                Some(index),
                format!("Clamped a {MODEL_NAME} box to the page"),
            );
        }
        // The block content without nested boxes, as the package's chunks keep it.
        let mut content = Dom::parse(&dom.serialize_children(div));
        for id in content.elements(ROOT) {
            content.remove_attr(id, "data-bbox");
        }
        let content = content.serialize(ROOT);
        page.blocks.push(DocumentBlock {
            block_type: label
                .filter(|label| !label.is_empty())
                .unwrap_or_else(|| "block".to_string()),
            bbox,
            angle: None,
            content: (!content.is_empty()).then_some(content),
        });
    }
    page
}

/// `parse_markdown`: the cleaned blocks converted to Markdown.
fn parse_markdown(raw: &str, include_headers_footers: bool, include_images: bool) -> String {
    let html = parse_html(raw, include_headers_footers, include_images);
    markdown::convert(&html).trim().to_string()
}

/// `parse_html`: one `<div>` per kept block, image blocks pointing at their crops.
fn parse_html(raw: &str, include_headers_footers: bool, include_images: bool) -> String {
    static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<.+>").unwrap());
    let (mut dom, stripped, changed) = parse_sanitized(raw);
    let divs = top_level_divs(&dom);
    if divs.is_empty() {
        return if raw.trim().is_empty() {
            String::new()
        } else if changed {
            dom.serialize(ROOT)
        } else {
            stripped
        };
    }
    let mut blocks = String::new();
    for (index, div) in divs.into_iter().enumerate() {
        let label = dom
            .attr(div, "data-label")
            .unwrap_or_default()
            .to_lowercase();
        let image = matches!(label.as_str(), "image" | "figure");
        if label == "blank-page"
            || (!include_headers_footers && matches!(label.as_str(), "page-header" | "page-footer"))
            || (!include_images && image)
        {
            continue;
        }
        if image {
            let name = format!("{}_{}_img.webp", md5_hex(raw.as_bytes()), index + 1);
            match dom.find_all(div, &["img"]).first() {
                Some(&img) => dom.set_attr(img, "src", &name),
                None => dom.append_children(div, &Dom::parse(&format!("<img src='{name}'/>"))),
            }
        } else {
            // Images without a source in other blocks are model hallucinations.
            for img in dom.find_all(div, &["img"]) {
                if dom.attr(img, "src").is_none_or(|src| src.is_empty()) {
                    dom.detach(img);
                }
            }
        }
        if label == "text" {
            let contents = dom.serialize_children(div);
            let contents = contents.trim();
            if !TAG.is_match(contents) {
                dom.replace_children(div, &Dom::parse(&format!("<p>{contents}</p>")));
            }
        }
        blocks.push_str("<div>");
        blocks.push_str(&dom.serialize_children(div));
        blocks.push_str("</div>");
    }
    blocks
}

fn top_level_divs(dom: &Dom) -> Vec<NodeId> {
    dom.children(ROOT)
        .iter()
        .copied()
        .filter(|&id| matches!(dom.kind(id), Kind::Element { name, .. } if name == "div"))
        .collect()
}

/// `_parse_raw_bbox`: exactly four numbers, else `None`.
fn parse_bbox(raw: &str) -> Option<[f64; 4]> {
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"-?[0-9]+(?:\.[0-9]+)?").unwrap());
    let numbers: Vec<f64> = NUMBER
        .find_iter(raw)
        .filter_map(|number| number.as_str().parse().ok())
        .collect();
    numbers.try_into().ok()
}

/// Sanitize an answer and parse it: the package's `sanitize_html` removals of script-like elements
/// and tags on the text, then the attribute checks on the parsed tree (see [`sanitize_dom`]).
/// Returns the tree, the text after the removals, and whether the tree pass changed anything.
fn parse_sanitized(raw: &str) -> (Dom, String, bool) {
    let stripped = strip_dangerous_markup(raw);
    let mut dom = Dom::parse(&stripped);
    let changed = sanitize_dom(&mut dom);
    (dom, stripped, changed)
}

/// Hardening over the package, whose `sanitize_html` also matches event handlers and script URLs
/// with regexes on the raw text: there an entity-encoded scheme (`java&#115;cript:`) slips through
/// and `on...=` in ordinary text is cut out. Here they are checked on the parsed tree: `on...`
/// attributes are removed, `href` and `src` values that decode to a `javascript:`, `vbscript:` or
/// `data:text/html` URL (whitespace and control characters ignored) become `#`, and script-like
/// elements the text pass missed are dropped (`meta`, `link`, `base` and `form` keep their
/// content). Returns whether anything changed.
fn sanitize_dom(dom: &mut Dom) -> bool {
    // Comments, CDATA sections, declarations and processing instructions: a browser reads
    // `<![CDATA[...>` as a comment that ends at the first `>`, so their text could become markup.
    let specials = dom.specials(ROOT);
    let mut changed = !specials.is_empty();
    for id in specials {
        dom.detach(id);
    }
    for id in dom.elements(ROOT) {
        let Some(name) = dom.name(id).map(str::to_string) else {
            continue;
        };
        match name.as_str() {
            // Script-like and foreign containers; none is among the tags the model is asked for,
            // and SVG would carry `xlink:href`, `<use>` and animation into raw HTML tables.
            "script" | "style" | "iframe" | "object" | "embed" | "applet" | "svg" | "template"
            | "noscript" | "noembed" | "noframes" | "frameset" | "frame" | "textarea" | "title"
            | "xmp" | "plaintext" | "listing" | "marquee" | "basefont" | "bgsound" => {
                dom.detach(id);
                changed = true;
                continue;
            }
            "meta" | "link" | "base" | "form" => {
                dom.unwrap(id);
                changed = true;
                continue;
            }
            _ => {}
        }
        for key in dom.attr_names(id) {
            let value = dom.attr(id, &key).unwrap_or_default();
            let event = key.len() > 2
                && key.as_bytes()[..2].eq_ignore_ascii_case(b"on")
                && key[2..].chars().all(|ch| ch.is_ascii_alphabetic());
            let url = matches!(
                key.as_str(),
                "href"
                    | "src"
                    | "action"
                    | "formaction"
                    | "poster"
                    | "cite"
                    | "data"
                    | "background"
                    | "longdesc"
            ) || key.ends_with(":href");
            let remove = event
                || matches!(key.as_str(), "srcdoc" | "ping")
                || (key == "srcset"
                    && value
                        .split(|ch: char| ch == ',' || ch.is_ascii_whitespace())
                        .any(is_script_url))
                || (key == "style" && is_script_style(&value));
            if remove {
                dom.remove_attr(id, &key);
                changed = true;
            } else if url && is_script_url(&value) {
                dom.set_attr(id, &key, "#");
                changed = true;
            }
        }
    }
    changed
}

/// A decoded `style` value that can run script: a script URL, `expression(`, `@import` or
/// `behavior:`, after CSS comments and escapes (`\6a avascript:`) are resolved.
fn is_script_style(value: &str) -> bool {
    let mut decoded = String::with_capacity(value.len());
    let mut chars = value.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut previous = ' ';
                for inner in chars.by_ref() {
                    if previous == '*' && inner == '/' {
                        break;
                    }
                    previous = inner;
                }
            }
            '\\' => {
                let mut hex = String::new();
                while hex.len() < 6 && chars.peek().is_some_and(char::is_ascii_hexdigit) {
                    hex.extend(chars.next());
                }
                if hex.is_empty() {
                    decoded.extend(chars.next());
                } else {
                    if chars.peek().is_some_and(char::is_ascii_whitespace) {
                        chars.next();
                    }
                    decoded.extend(u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32));
                }
            }
            _ => decoded.push(ch),
        }
    }
    let compact: String = decoded
        .chars()
        .filter(|ch| !ch.is_ascii_whitespace() && !ch.is_ascii_control())
        .collect::<String>()
        .to_ascii_lowercase();
    [
        "javascript:",
        "vbscript:",
        "data:text/html",
        "expression(",
        "@import",
        "behavior:",
    ]
    .iter()
    .any(|marker| compact.contains(marker))
}

/// A decoded URL that runs script: `javascript:`, `vbscript:` or `data:text/html`.
fn is_script_url(value: &str) -> bool {
    let compact: String = value
        .chars()
        .filter(|ch| !ch.is_ascii_whitespace() && !ch.is_ascii_control())
        .collect::<String>()
        .to_ascii_lowercase();
    compact.starts_with("javascript:")
        || compact.starts_with("vbscript:")
        || compact
            .strip_prefix("data:text/html")
            .is_some_and(|rest| !rest.starts_with(|ch: char| ch.is_alphanumeric() || ch == '_'))
}

/// The removals of the package's `sanitize_html` that only delete markup: script-like elements
/// with their content, then stray script-like, `meta`, `link`, `base` and `form` tags.
fn strip_dangerous_markup(text: &str) -> String {
    static CONTAINERS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
        ["script", "style", "iframe", "object", "embed", "applet"]
            .iter()
            .map(|name| {
                Regex::new(&format!(
                    r"(?i)<\s*{name}\b[^>]*>[\s\S]*?<\s*/\s*{name}\s*>"
                ))
                .unwrap()
            })
            .collect()
    });
    static TAGS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)<\s*/?\s*(?:script|iframe|object|embed|applet|meta|link|base|form|style)\b[^>]*>",
        )
        .unwrap()
    });
    if text.is_empty() {
        return String::new();
    }
    // The leftmost container of any kind first, as one alternation with a backreference would.
    let mut cleaned = String::with_capacity(text.len());
    let mut pos = 0;
    while let Some(found) = CONTAINERS
        .iter()
        .filter_map(|pattern| pattern.find_at(text, pos))
        .min_by_key(|found| found.start())
    {
        cleaned.push_str(&text[pos..found.start()]);
        pos = found.end();
    }
    cleaned.push_str(&text[pos..]);
    TAGS.replace_all(&cleaned, "").into_owned()
}

fn diagnose(page: &mut PageDocument, block_index: Option<usize>, message: String) {
    page.diagnostics.push(ParseDiagnostic {
        block_index,
        stage: "postprocess".into(),
        message,
    });
}

/// MD5 (RFC 1321) as lowercase hex, for the package's image names.
fn md5_hex(data: &[u8]) -> String {
    const SHIFTS: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const CONSTANTS: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_le_bytes());
    let mut state: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let (blocks, _) = message.as_chunks::<64>();
    for block in blocks {
        let (bytes, _) = block.as_chunks::<4>();
        let words: [u32; 16] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i]));
        let [mut a, mut b, mut c, mut d] = state;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let rotated = a
                .wrapping_add(f)
                .wrapping_add(CONSTANTS[i])
                .wrapping_add(words[g])
                .rotate_left(SHIFTS[i]);
            (a, d, c, b) = (d, c, b, b.wrapping_add(rotated));
        }
        for (value, add) in state.iter_mut().zip([a, b, c, d]) {
            *value = value.wrapping_add(add);
        }
    }
    state
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_urls_and_event_handlers_are_checked_on_the_parsed_tree() {
        let options = ChandraOcr2ParseOptions::default();
        // An entity-encoded scheme inside a table, which reaches the Markdown as HTML.
        let page = parse_output(
            r#"<div data-label="Table" data-bbox="0 0 500 500"><table><tr><td><a href="java&#115;cript:alert(1)">open</a></td></tr></table></div>"#,
            &options,
        );
        let table = r##"<table><tr><td><a href="#">open</a></td></tr></table>"##;
        assert_eq!(page.markdown.as_deref(), Some(table));
        assert_eq!(page.blocks[0].content.as_deref(), Some(table));
        // Control characters and case inside the scheme, and an event handler.
        let page = parse_output(
            r#"<div data-label="Text"><p onclick="x()"><a href=" DATA:text/html;base64,PHM+">x</a> <img src="vb&#x09;script:x" alt="y"></p></div>"#,
            &options,
        );
        assert_eq!(page.markdown.as_deref(), Some("[x](#) ![y](#)"));
        // `on...=` in text is text.
        let page = parse_output(
            r#"<div data-label="Text"><p>Set onchange=true in config</p></div>"#,
            &options,
        );
        assert_eq!(
            page.markdown.as_deref(),
            Some("Set onchange=true in config")
        );
    }

    #[test]
    fn foreign_elements_and_url_and_style_attributes_are_sanitized_in_tables() {
        let table = |cell: &str| {
            let html = format!(
                r#"<div data-label="Table"><table><tr><td style="text-align: center">{cell}</td></tr></table></div>"#
            );
            parse_output(&html, &ChandraOcr2ParseOptions::default())
                .markdown
                .unwrap_or_default()
        };
        let wrap = |cell: &str| {
            format!(r#"<table><tr><td style="text-align: center">{cell}</td></tr></table>"#)
        };
        assert_eq!(
            table(r#"<svg><a xlink:href="javascript:alert(1)"><text>open</text></a></svg>"#),
            wrap("")
        );
        assert_eq!(
            table(r#"<math><a xlink:href="java&#115;cript:alert(1)">x</a></math>"#),
            wrap(r##"<math><a xlink:href="#">x</a></math>"##)
        );
        assert_eq!(
            table(
                r#"<input formaction="javascript:alert(1)" srcdoc="x" style="background:url(javascript:alert(1))">"#
            ),
            wrap(r##"<input formaction="#"/>"##)
        );
        assert_eq!(
            table(
                r#"<img src="a.png" srcset="b.png 1x, javascript:alert(1) 2x" style="color:\72 ed;background:url(\6a avascript:x)">"#
            ),
            wrap(r#"<img src="a.png"/>"#)
        );
    }

    #[test]
    fn special_nodes_and_raw_text_elements_leave_tables() {
        let table = |cell: &str| {
            let html =
                format!(r#"<div data-label="Table"><table><tr><td>{cell}</td></tr></table></div>"#);
            parse_output(&html, &ChandraOcr2ParseOptions::default())
                .markdown
                .unwrap_or_default()
        };
        let empty = "<table><tr><td></td></tr></table>";
        assert_eq!(table("<![CDATA[><img src=x onerror=alert(1)>]]>"), empty);
        assert_eq!(
            table("<textarea><img src=x onerror=alert(1)></textarea>"),
            empty
        );
        // `--!>` ends the comment, so the image is a real element and loses its handler.
        assert_eq!(
            table("<!-- --!><img src=x onerror=alert(1)> -->"),
            r#"<table><tr><td><img src="x"/> --&gt;</td></tr></table>"#
        );
    }

    #[test]
    fn md5_matches_rfc_1321() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            md5_hex(
                b"12345678901234567890123456789012345678901234567890123456789012345678901234567890"
            ),
            "57edf4a22be3c955ac49da2e2107b67a"
        );
    }
}
