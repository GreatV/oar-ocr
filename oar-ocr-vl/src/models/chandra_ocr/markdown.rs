//! A port of `markdownify` 1.2.4 (MIT) with the overrides and options of Chandra's `Markdownify`
//! converter: ATX headings, `-` bullets, escaped `*`, `_` and `$`, `<sub>`/`<sup>` kept, tables
//! kept as HTML, `<math>` as `$...$` or `$$...$$`, and Chandra's own text handling.

use super::html::{Dom, Kind, NodeId, ROOT};
use regex::Regex;
use std::sync::LazyLock;

/// Tags whose inside and outside whitespace-only text is dropped.
const BLOCK: [&str; 17] = [
    "p",
    "blockquote",
    "article",
    "div",
    "section",
    "ol",
    "ul",
    "li",
    "dl",
    "dt",
    "dd",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "tr",
    "td",
];

/// `MarkdownConverter.convert(html)` with Chandra's options, before the final `strip()`.
pub(super) fn convert(html: &str) -> String {
    let dom = Dom::parse(html);
    Converter { dom: &dom }.process_tag(ROOT, &Context::default())
}

#[derive(Debug, Clone, Default)]
struct Context {
    /// Names of the ancestor tags, plus the `_inline` and `_noformat` pseudo-tags.
    tags: Vec<String>,
}

impl Context {
    fn has(&self, tag: &str) -> bool {
        self.tags.iter().any(|name| name == tag)
    }

    fn with(&self, tag: &str) -> Self {
        let mut tags = self.tags.clone();
        tags.push(tag.to_string());
        Self { tags }
    }
}

struct Converter<'a> {
    dom: &'a Dom,
}

fn is_heading(name: &str) -> Option<usize> {
    name.strip_prefix('h')
        .filter(|digits| !digits.is_empty())
        .and_then(|digits| {
            // `re_html_heading.match`: `h` and at least one digit, anything may follow.
            let count = digits.chars().take_while(char::is_ascii_digit).count();
            (count > 0).then(|| digits[..count].parse().ok()).flatten()
        })
}

fn remove_inside(name: Option<&str>) -> bool {
    name.is_some_and(|name| is_heading(name).is_some() || BLOCK.contains(&name) || name == "th")
}

fn remove_outside(name: Option<&str>) -> bool {
    remove_inside(name) || name == Some("pre")
}

/// `chomp`: move one leading and trailing space outside inline markup.
fn chomp(text: &str) -> (&'static str, &'static str, &str) {
    let prefix = if text.starts_with(' ') { " " } else { "" };
    let suffix = if text.ends_with(' ') { " " } else { "" };
    (prefix, suffix, text.trim())
}

/// Python's `str.strip()` with no arguments (Unicode whitespace).
fn strip(text: &str) -> &str {
    text.trim()
}

fn strip_chars<'t>(text: &'t str, chars: &[char]) -> &'t str {
    text.trim_matches(|ch| chars.contains(&ch))
}

const SPACE_CHARS: [char; 4] = [' ', '\t', '\r', '\n'];

impl Converter<'_> {
    fn name(&self, id: NodeId) -> Option<&str> {
        self.dom.name(id)
    }

    fn is_text(&self, id: NodeId) -> bool {
        matches!(
            self.dom.kind(id),
            Kind::Text(_) | Kind::Special { skipped: false, .. }
        )
    }

    fn string(&self, id: NodeId) -> &str {
        match self.dom.kind(id) {
            Kind::Text(text) | Kind::Special { text, .. } => text,
            _ => "",
        }
    }

    /// Content elements in a block context: tags and non-whitespace text.
    fn is_block_content(&self, id: NodeId) -> bool {
        match self.dom.kind(id) {
            Kind::Element { .. } => true,
            Kind::Special { skipped: true, .. } => false,
            _ => !strip(self.string(id)).is_empty(),
        }
    }

    fn next_block_content_sibling(&self, id: NodeId) -> Option<NodeId> {
        let mut node = self.dom.next_sibling(id);
        while let Some(current) = node {
            if self.is_block_content(current) {
                return Some(current);
            }
            node = self.dom.next_sibling(current);
        }
        None
    }

    fn process_tag(&self, node: NodeId, context: &Context) -> String {
        let name = self.name(node).unwrap_or_default().to_string();
        let remove_inside_here = remove_inside(Some(&name));
        let can_ignore = |child: NodeId| match self.dom.kind(child) {
            Kind::Element { .. } => false,
            Kind::Special { skipped: true, .. } => true,
            _ => {
                if !strip(self.string(child)).is_empty() {
                    return false;
                }
                let previous = self.dom.previous_sibling(child);
                let next = self.dom.next_sibling(child);
                (remove_inside_here && (previous.is_none() || next.is_none()))
                    || remove_outside(previous.and_then(|id| self.name(id)))
                    || remove_outside(next.and_then(|id| self.name(id)))
            }
        };

        // A table becomes its own HTML, so its children are never needed.
        if name == "table" {
            // Hardening over Chandra: a blank line would end the Markdown HTML block early and
            // turn the rest of the table into Markdown.
            static BLANK_LINES: LazyLock<Regex> =
                LazyLock::new(|| Regex::new(r"\n(?:[ \t]*\n)+").unwrap());
            let html = self
                .dom
                .serialize(node)
                .replace("\r\n", "\n")
                .replace('\r', "\n");
            return format!("\n\n{}\n\n", BLANK_LINES.replace_all(&html, "\n"));
        }

        let mut child_context = context.with(&name);
        if is_heading(&name).is_some() || name == "td" || name == "th" {
            child_context = child_context.with("_inline");
        }
        if matches!(name.as_str(), "pre" | "code" | "kbd" | "samp") {
            child_context = child_context.with("_noformat");
        }

        let child_strings: Vec<String> = self
            .dom
            .children(node)
            .iter()
            .copied()
            .filter(|&child| !can_ignore(child))
            .map(|child| {
                if self.is_text(child) {
                    self.process_text(child)
                } else {
                    self.process_tag(child, &child_context)
                }
            })
            .filter(|text| !text.is_empty())
            .collect();

        let text = if name == "pre" || self.dom.has_ancestor(node, &["pre"]) {
            child_strings.concat()
        } else {
            // Collapse newlines at child boundaries to at most two.
            let mut parts: Vec<String> = vec![String::new()];
            for child in child_strings {
                let leading = child.len() - child.trim_start_matches('\n').len();
                let trailing = if leading == child.len() {
                    0
                } else {
                    child.len() - child.trim_end_matches('\n').len()
                };
                let content = child[leading..child.len() - trailing].to_string();
                let mut leading_nl = "\n".repeat(leading);
                if !parts.last().is_some_and(String::is_empty) && leading > 0 {
                    let previous = parts.pop().unwrap_or_default();
                    leading_nl = "\n".repeat(previous.len().max(leading).min(2));
                }
                // Keep adjacent backtick runs apart so consecutive code spans cannot merge their
                // delimiters into a longer run and break out of the span.
                if leading_nl.is_empty()
                    && content.starts_with('`')
                    && parts
                        .iter()
                        .rev()
                        .find(|part| !part.is_empty())
                        .is_some_and(|previous| previous.ends_with('`'))
                {
                    parts.push(" ".to_string());
                }
                parts.push(leading_nl);
                parts.push(content);
                parts.push("\n".repeat(trailing));
            }
            parts.concat()
        };

        self.convert(node, &name, text, context)
    }

    /// Chandra's `process_text`: collapse spaces and tabs, escape outside code and math, and trim
    /// the end of the last text in a list item; angle brackets are also escaped inside math.
    fn process_text(&self, id: NodeId) -> String {
        static WHITESPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\t ]+").unwrap());
        let mut text = self.string(id).to_string();
        if !self.dom.has_ancestor(id, &["pre"]) {
            text = WHITESPACE.replace_all(&text, " ").into_owned();
        }
        if !self
            .dom
            .has_ancestor(id, &["pre", "code", "kbd", "samp", "math"])
        {
            // Hardening over `markdownify`: backslashes, then backticks and brackets, so text
            // cannot form a Markdown link (`[x](javascript:...)`, `[x][y]`, `[x]: url`) or pair
            // with the backticks of a generated code span.
            text = escape(
                &text
                    .replace('\\', r"\\")
                    .replace('`', r"\`")
                    .replace('[', r"\[")
                    .replace(']', r"\]"),
            );
        }
        if !self.dom.has_ancestor(id, &["pre", "code", "kbd", "samp"]) {
            text = escape_html_delimiters(&text);
        }
        let parent_is_li = self
            .dom
            .parent(id)
            .is_some_and(|parent| self.name(parent) == Some("li"));
        if parent_is_li {
            let next = self.dom.next_sibling(id);
            if next.is_none() || matches!(next.and_then(|n| self.name(n)), Some("ul" | "ol")) {
                text = text.trim_end().to_string();
            }
        }
        text
    }

    fn convert(&self, node: NodeId, name: &str, text: String, context: &Context) -> String {
        let inline = context.has("_inline");
        let noformat = context.has("_noformat");
        match name {
            "[document]" => text.trim_matches('\n').to_string(),
            "a" => self.convert_a(node, &text, noformat),
            "b" | "strong" => inline_markup("**", &text, noformat),
            "i" | "em" => inline_markup("*", &text, noformat),
            "del" | "s" => inline_markup("~~", &text, noformat),
            "sub" => inline_markup("<sub>", &text, noformat),
            "sup" => inline_markup("<sup>", &text, noformat),
            "blockquote" => {
                let text = strip_chars(&text, &SPACE_CHARS);
                if inline {
                    return format!(" {text} ");
                }
                if text.is_empty() {
                    return "\n".to_string();
                }
                let quoted: Vec<String> = text
                    .split('\n')
                    .map(|line| {
                        if line.is_empty() {
                            ">".to_string()
                        } else {
                            format!("> {line}")
                        }
                    })
                    .collect();
                format!("\n{}\n\n", quoted.join("\n"))
            }
            "br" => {
                if inline {
                    if text.is_empty() {
                        " ".to_string()
                    } else {
                        format!("{text} ")
                    }
                } else {
                    format!("  \n{text}")
                }
            }
            "code" | "kbd" | "samp" => {
                if noformat {
                    return text;
                }
                // Line breaks become spaces, as in a code span, so a blank line cannot end it.
                let text = text.replace(['\r', '\n'], " ");
                let (prefix, suffix, text) = chomp(&text);
                if text.is_empty() {
                    return String::new();
                }
                let longest = text.split(|ch| ch != '`').map(str::len).max().unwrap_or(0);
                let delimiter = "`".repeat(longest + 1);
                let text = if longest > 0 {
                    format!(" {text} ")
                } else {
                    text.to_string()
                };
                format!("{prefix}{delimiter}{text}{delimiter}{suffix}")
            }
            // Chandra's override; `article`, `section` and `dl` keep markdownify's.
            "div" => {
                let text = strip(&text);
                if text.is_empty() {
                    String::new()
                } else {
                    format!("\n\n{text}\n\n")
                }
            }
            "article" | "section" | "dl" => {
                if inline {
                    return format!(" {} ", strip(&text));
                }
                let text = strip(&text);
                if text.is_empty() {
                    String::new()
                } else {
                    format!("\n\n{text}\n\n")
                }
            }
            "dd" => {
                let text = strip(&text);
                if inline {
                    return format!(" {text} ");
                }
                if text.is_empty() {
                    return "\n".to_string();
                }
                let indented: Vec<String> = text
                    .split('\n')
                    .map(|line| {
                        if line.is_empty() {
                            String::new()
                        } else {
                            format!("    {line}")
                        }
                    })
                    .collect();
                let indented = indented.join("\n");
                format!(":{}\n", &indented[1..])
            }
            "dt" => {
                static ALL_WHITESPACE: LazyLock<Regex> =
                    LazyLock::new(|| Regex::new(r"[\t \r\n]+").unwrap());
                let text = ALL_WHITESPACE.replace_all(strip(&text), " ").into_owned();
                if inline {
                    return format!(" {text} ");
                }
                if text.is_empty() {
                    return "\n".to_string();
                }
                format!("\n\n{text}\n")
            }
            "hr" => "\n\n---\n\n".to_string(),
            "img" => {
                let alt = escape_html_delimiters(&self.dom.attr(node, "alt").unwrap_or_default())
                    .replace('\\', r"\\")
                    .replace('`', r"\`")
                    .replace('[', r"\[")
                    .replace(']', r"\]");
                let src = escape_link_destination(&self.dom.attr(node, "src").unwrap_or_default());
                let title = self.dom.attr(node, "title").unwrap_or_default();
                if inline {
                    return alt;
                }
                let title_part = if title.is_empty() {
                    String::new()
                } else {
                    format!(" \"{}\"", escape_link_title(&title))
                };
                format!("![{alt}]({src}{title_part})")
            }
            "ul" | "ol" => {
                let before_paragraph = self
                    .next_block_content_sibling(node)
                    .is_some_and(|next| !matches!(self.name(next), Some("ul" | "ol")));
                if context.has("li") {
                    return format!("\n{}", text.trim_end());
                }
                format!("\n\n{text}{}", if before_paragraph { "\n" } else { "" })
            }
            "li" => self.convert_li(node, &text),
            "p" => {
                if inline {
                    return format!(" {} ", strip_chars(&text, &SPACE_CHARS));
                }
                let text = strip_chars(&text, &SPACE_CHARS);
                if text.is_empty() {
                    String::new()
                } else {
                    format!("\n\n{text}\n\n")
                }
            }
            "pre" => {
                if text.is_empty() {
                    return String::new();
                }
                static LEADING: LazyLock<Regex> =
                    LazyLock::new(|| Regex::new(r"^[ \n]*\n").unwrap());
                let text = LEADING.replace(&text, "");
                let text = text.trim_end_matches([' ', '\n']);
                // A fence longer than any backtick run inside, so the block cannot be closed early.
                let longest = text.split(|ch| ch != '`').map(str::len).max().unwrap_or(0);
                let fence = "`".repeat(longest.max(2) + 1);
                format!("\n\n{fence}\n{text}\n{fence}\n\n")
            }
            "q" => format!("\"{text}\""),
            "script" | "style" => String::new(),
            "caption" => format!("{}\n\n", strip(&text)),
            "figcaption" => format!("\n\n{}\n\n", strip(&text)),
            "td" | "th" => {
                let colspan = self.colspan(node);
                format!(
                    " {}{}",
                    strip(&text).replace('\n', " "),
                    " |".repeat(colspan)
                )
            }
            "tr" => self.convert_tr(node, &text),
            "math" => {
                let block = self.dom.attr(node, "display").as_deref() == Some("block");
                let text = neutralize_math_markdown_links(strip(&text));
                if block {
                    format!("\n$${text}$$\n")
                } else {
                    format!(" ${text}$ ")
                }
            }
            _ => match is_heading(name) {
                Some(level) => {
                    if inline {
                        return text;
                    }
                    static ALL_WHITESPACE: LazyLock<Regex> =
                        LazyLock::new(|| Regex::new(r"[\t \r\n]+").unwrap());
                    let level = level.clamp(1, 6);
                    let text = ALL_WHITESPACE.replace_all(strip(&text), " ").into_owned();
                    format!("\n\n{} {text}\n\n", "#".repeat(level))
                }
                None => text,
            },
        }
    }

    fn convert_a(&self, node: NodeId, text: &str, noformat: bool) -> String {
        static PARENTHESES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([()])").unwrap());
        // Chandra escapes the link text again and escapes its brackets and parentheses; the
        // brackets of its text are already escaped (see `process_text`).
        let text = escape(text);
        let text = PARENTHESES.replace_all(&text, r"\$1").into_owned();
        if noformat {
            return text;
        }
        let (prefix, suffix, text) = chomp(&text);
        if text.is_empty() {
            return String::new();
        }
        let href = self.dom.attr(node, "href");
        let title = self
            .dom
            .attr(node, "title")
            .filter(|title| !title.is_empty());
        // An autolink decodes no entities, so it is used only for URLs that need no escaping.
        if let Some(href) = &href
            && text.replace(r"\_", "_") == *href
            && title.is_none()
            && escape_link_destination(href) == *href
        {
            return format!("<{href}>");
        }
        match href.filter(|href| !href.is_empty()) {
            Some(href) => {
                let title_part = title
                    .map(|title| format!(" \"{}\"", escape_link_title(&title)))
                    .unwrap_or_default();
                let href = escape_link_destination(&href);
                format!("{prefix}[{text}]({href}{title_part}){suffix}")
            }
            None => text.to_string(),
        }
    }

    fn convert_li(&self, node: NodeId, text: &str) -> String {
        static LEADING_NUMBER: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"^\s*\d+[\.\)]\s+").unwrap());
        let parent = self.dom.parent(node);
        let in_ol = parent.is_some_and(|parent| self.name(parent) == Some("ol"));
        let text = if in_ol && !text.is_empty() {
            LEADING_NUMBER.replace(text, "").into_owned()
        } else {
            text.to_string()
        };
        let text = strip(&text);
        if text.is_empty() {
            return "\n".to_string();
        }
        let bullet = match parent {
            Some(parent) if in_ol => {
                let start = self
                    .dom
                    .attr(parent, "start")
                    .filter(|start| {
                        !start.is_empty() && start.chars().all(|ch| ch.is_ascii_digit())
                    })
                    .and_then(|start| start.parse::<usize>().ok())
                    .unwrap_or(1);
                let previous = self
                    .dom
                    .previous_elements(node)
                    .filter(|&sibling| self.name(sibling) == Some("li"))
                    .count();
                format!("{}.", start + previous)
            }
            _ => "-".to_string(),
        };
        let bullet = format!("{bullet} ");
        let indent = " ".repeat(bullet.chars().count());
        let indented: Vec<String> = text
            .split('\n')
            .map(|line| {
                if line.is_empty() {
                    String::new()
                } else {
                    format!("{indent}{line}")
                }
            })
            .collect();
        let indented = indented.join("\n");
        let rest: String = indented.chars().skip(bullet.chars().count()).collect();
        format!("{bullet}{rest}\n")
    }

    fn colspan(&self, cell: NodeId) -> usize {
        self.dom
            .attr(cell, "colspan")
            .filter(|span| !span.is_empty() && span.chars().all(|ch| ch.is_ascii_digit()))
            .and_then(|span| span.parse::<usize>().ok())
            .map_or(1, |span| span.clamp(1, 1000))
    }

    fn convert_tr(&self, node: NodeId, text: &str) -> String {
        let cells = self.dom.find_all(node, &["td", "th"]);
        let parent = self.dom.parent(node);
        let parent_name = parent.and_then(|parent| self.name(parent));
        let is_first_row = self.dom.previous_elements(node).next().is_none();
        let is_headrow = cells.iter().all(|&cell| self.name(cell) == Some("th"))
            || (parent_name == Some("thead")
                && parent.is_some_and(|parent| self.dom.find_all(parent, &["tr"]).len() == 1));
        let is_head_row_missing = (is_first_row && parent_name != Some("tbody"))
            || (is_first_row
                && parent_name == Some("tbody")
                && parent
                    .and_then(|parent| self.dom.parent(parent))
                    .is_some_and(|grand| self.dom.find_all(grand, &["thead"]).is_empty()));
        let full_colspan: usize = cells.iter().map(|&cell| self.colspan(cell)).sum();
        let mut overline = String::new();
        let mut underline = String::new();
        if is_headrow && is_first_row {
            underline = format!("| {} |\n", vec!["---"; full_colspan].join(" | "));
        } else if is_head_row_missing
            || (is_first_row
                && (parent_name == Some("table")
                    || (parent_name == Some("tbody")
                        && parent.is_some_and(|parent| {
                            self.dom.previous_elements(parent).next().is_none()
                        }))))
        {
            overline = format!(
                "| {} |\n| {} |\n",
                vec![""; full_colspan].join(" | "),
                vec!["---"; full_colspan].join(" | ")
            );
        }
        format!("{overline}|{text}\n{underline}")
    }
}

/// `abstract_inline_conversion`: wrap chomped text in the markup.
fn inline_markup(markup: &str, text: &str, noformat: bool) -> String {
    if noformat {
        return text.to_string();
    }
    let close = if markup.starts_with('<') && markup.ends_with('>') {
        format!("</{}", &markup[1..])
    } else {
        markup.to_string()
    };
    let (prefix, suffix, text) = chomp(text);
    if text.is_empty() {
        return String::new();
    }
    format!("{prefix}{markup}{text}{close}{suffix}")
}

/// Hardening over `markdownify`, which writes decoded text as is: `&lt;img onerror=...&gt;` in the
/// HTML would otherwise become a live tag in the Markdown. Applied to text nodes outside code (math
/// included) and to image descriptions, not in [`escape`], which `convert_a` also runs on rendered
/// Markdown that may hold `<sub>` and `<sup>`.
fn escape_html_delimiters(text: &str) -> String {
    text.replace('<', "&lt;").replace('>', "&gt;")
}

/// Percent-encode what could end a Markdown link destination, open HTML or pair with a code span:
/// `<`, `>`, `(`, `)`, quotes, backslashes, backticks, whitespace and control characters; `&` becomes `&amp;`, so the Markdown renderer
/// does not decode an entity the HTML already decoded once. Hardening over `markdownify`, which
/// writes the decoded URL as is; ordinary URLs and the crop names are unchanged.
fn escape_link_destination(url: &str) -> String {
    let mut out = String::with_capacity(url.len());
    for ch in url.chars() {
        if ch == '&' {
            out.push_str("&amp;");
        } else if matches!(ch, '<' | '>' | '(' | ')' | '"' | '\'' | '\\' | '`')
            || ch <= ' '
            || ch == '\x7f'
        {
            out.push_str(&format!("%{:02X}", ch as u32));
        } else {
            out.push(ch);
        }
    }
    out
}

/// A link title that cannot close its quotes, start a new block, pair with a code span or decode an
/// entity twice: ampersands, angle brackets and backticks as entities, backslashes and quotes escaped, line breaks as
/// spaces. Hardening over `markdownify`.
fn escape_link_title(title: &str) -> String {
    title
        .replace('&', "&amp;")
        .replace('\\', r"\\")
        .replace('"', r#"\""#)
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('`', "&#96;")
        .replace(['\r', '\n'], " ")
}

/// A space after every `]` followed by `(`, `[` or `:`, and backticks as `&#96;`, so math read
/// without a math extension cannot form a Markdown link, a link definition or a code span. Hardening over `markdownify`; math mode ignores
/// the space, and LaTeX optional arguments (`\sqrt[3]{x}`) are untouched.
fn neutralize_math_markdown_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '`' {
            out.push_str("&#96;");
            continue;
        }
        out.push(ch);
        if ch == ']' && matches!(chars.peek(), Some('(' | '[' | ':')) {
            out.push(' ');
        }
    }
    out
}

/// Chandra's `escape`: `*`, `_` and `$` get a backslash.
fn escape(text: &str) -> String {
    text.replace('*', r"\*")
        .replace('_', r"\_")
        .replace('$', r"\$")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_destinations_titles_alt_text_and_fences_cannot_open_html() {
        let markdown = |html: &str| strip(&convert(html)).to_string();
        let url = "https://x.test/&lt;img src=x onerror=alert(1)&gt;";
        let encoded = "https://x.test/%3Cimg%20src=x%20onerror=alert%281%29%3E";
        assert_eq!(
            markdown(&format!(r#"<div><p><a href="{url}">open</a></p></div>"#)),
            format!("[open]({encoded})")
        );
        assert_eq!(
            markdown(&format!(
                r#"<div><img src="{url}" alt="a](javascript:alert(1))"></div>"#
            )),
            format!(r"![a\](javascript:alert(1))]({encoded})")
        );
        assert_eq!(
            markdown(
                r#"<div><p><a href="https://x.test" title="t&#10;&#10;&lt;img src=x onerror=1&gt;">x</a></p></div>"#
            ),
            r#"[x](https://x.test "t  &lt;img src=x onerror=1&gt;")"#
        );
        // Entities the HTML encoded twice are not decoded a second time.
        assert_eq!(
            markdown(r#"<div><p><a href="java&amp;#115;cript:alert(1)">open</a></p></div>"#),
            "[open](java&amp;#115;cript:alert%281%29)"
        );
        assert_eq!(
            markdown(r#"<div><img src="java&amp;#115;cript:alert(1)" alt="x"></div>"#),
            "![x](java&amp;#115;cript:alert%281%29)"
        );
        assert_eq!(
            markdown(
                r#"<div><p><a href="https://x.test/?a=1&amp;b=2">https://x.test/?a=1&amp;b=2</a></p></div>"#
            ),
            "[https://x.test/?a=1&b=2](https://x.test/?a=1&amp;b=2)"
        );
        assert_eq!(
            markdown("<div><pre>```\n&lt;img src=x onerror=alert(1)&gt;</pre></div>"),
            "````\n```\n<img src=x onerror=alert(1)>\n````"
        );
    }

    #[test]
    fn text_cannot_pair_with_generated_code_span_backticks() {
        let markdown = |html: &str| strip(&convert(html)).to_string();
        let tag = "&lt;img src=x onerror=alert(1)&gt;";
        assert_eq!(
            markdown(&format!("<div><p>` <code>{tag}</code> `</p></div>")),
            r"\` `<img src=x onerror=alert(1)>` \`"
        );
        assert_eq!(
            markdown(&format!(
                r#"<div><p><a href="https://x.test/`">x</a> <code>{tag}</code> <a href="https://x.test/`">y</a></p></div>"#
            )),
            "[x](https://x.test/%60) `<img src=x onerror=alert(1)>` [y](https://x.test/%60)"
        );
        assert_eq!(
            markdown(
                r#"<div><p><a href="https://x.test" title="a`b">x</a> <math>a`b</math></p></div>"#
            ),
            r#"[x](https://x.test "a&#96;b")  $a&#96;b$"#
        );
        assert_eq!(
            markdown(&format!(
                "<div><p><code>a</code><code>&#96;{tag}</code></p></div>"
            )),
            "`a` `` `<img src=x onerror=alert(1)> ``"
        );
        assert_eq!(
            markdown(&format!(
                "<div><p><code>a</code><span><code>&#96;{tag}</code></span></p></div>"
            )),
            "`a` `` `<img src=x onerror=alert(1)> ``"
        );
        assert_eq!(
            markdown("<div><p><code>a</code><code>b</code><kbd>c</kbd></p></div>"),
            "`a` `b` `c`"
        );
        assert_eq!(
            markdown(&format!("<div><p>`<code>&#96;{tag}</code></p></div>")),
            r"\` `` `<img src=x onerror=alert(1)> ``"
        );
        assert_eq!(
            markdown(
                "<div><table><tr><td>a\r\n \n\n[open](javascript:alert(1))</td></tr></table></div>"
            ),
            "<table><tr><td>a\n[open](javascript:alert(1))</td></tr></table>"
        );
    }

    #[test]
    fn text_cannot_form_markdown_links() {
        let markdown = |html: &str| strip(&convert(html)).to_string();
        assert_eq!(
            markdown("<div><p>[open](javascript:alert(1))</p></div>"),
            r"\[open\](javascript:alert(1))"
        );
        assert_eq!(
            markdown(r"<div><p>[open\](javascript:alert(1))</p></div>"),
            r"\[open\\\](javascript:alert(1))"
        );
        assert_eq!(
            markdown("<div><p>[open]: javascript:alert(1)</p></div>"),
            r"\[open\]: javascript:alert(1)"
        );
        assert_eq!(
            markdown(r#"<div><p><a href="https://x.org">[open](y)</a></p></div>"#),
            r"[\[open\]\(y\)](https://x.org)"
        );
        assert_eq!(
            markdown(r#"<div><img src="a.png" alt="a\](javascript:alert(1))"></div>"#),
            r"![a\\\](javascript:alert(1))](a.png)"
        );
        // Math keeps its brackets but cannot join them into a link.
        assert_eq!(
            markdown("<div><p><math>[open](javascript:alert(1))</math></p></div>"),
            "$[open] (javascript:alert(1))$"
        );
        assert_eq!(
            markdown("<div><p><math><span>[open]</span>(javascript:alert(1))</math></p></div>"),
            "$[open] (javascript:alert(1))$"
        );
        assert_eq!(
            markdown(
                r#"<div><p><math display="block">[open]: javascript:alert(1)</math></p></div>"#
            ),
            "$$[open] : javascript:alert(1)$$"
        );
        assert_eq!(
            markdown("<div><p><math>[open][ref]</math></p></div>"),
            "$[open] [ref]$"
        );
        assert_eq!(
            markdown(r"<div><p><math>\sqrt[3]{x_1^2}</math></p></div>"),
            r"$\sqrt[3]{x_1^2}$"
        );
    }

    #[test]
    fn decoded_angle_brackets_stay_text() {
        let markdown = |html: &str| strip(&convert(html)).to_string();
        let tag = "&lt;img src=x onerror=alert(1)&gt;";
        assert_eq!(markdown(&format!("<div><p>{tag}</p></div>")), tag);
        assert_eq!(markdown(&format!("<div>{tag}</div>")), tag);
        assert_eq!(
            markdown(&format!("<div><p><code>{tag}</code></p></div>")),
            "`<img src=x onerror=alert(1)>`"
        );
        assert_eq!(
            markdown(&format!("<div><p><math>{tag}</math></p></div>")),
            format!("${tag}$")
        );
        assert_eq!(
            markdown(&format!("<div><p><code>a\n\n{tag}</code></p></div>")),
            "`a  <img src=x onerror=alert(1)>`"
        );
        assert_eq!(
            markdown(r#"<div><p><a href="https://x.org">x<sup>2</sup></a></p></div>"#),
            "[x<sup>2</sup>](https://x.org)"
        );
        assert_eq!(
            markdown(&format!(r#"<div><img alt="{tag}" src="a.png"></div>"#)),
            format!("![{tag}](a.png)")
        );
    }

    #[test]
    fn layout_html_converts_like_chandras_markdownify() {
        let html = concat!(
            "<div><h2>Results  and_notes</h2></div>",
            "<div><p>Price: $5 * 2 <math>x_1^2</math> and <b> bold </b><br/>next<sup>2</sup></p></div>",
            "<div><ol><li>1. first</li><li>second<ul><li>nested</li></ul></li></ol></div>",
            "<div><table><tr><td colspan=\"2\">a &amp; b</td></tr></table></div>",
            "<div><p><a href=\"https://x.org/a_b\">https://x.org/a_b</a> <math display=\"block\">E=mc^2</math></p></div>",
        );
        assert_eq!(
            strip(&convert(html)),
            "## Results and\\_notes\n\nPrice: \\$5 \\* 2  $x_1^2$  and  **bold**   \nnext<sup>2</sup>\n\n1. first\n2. second\n   - nested\n\n<table><tr><td colspan=\"2\">a &amp; b</td></tr></table>\n\n[https://x.org/a\\\\_b](https://x.org/a_b) \n$$E=mc^2$$"
        );
    }
}
