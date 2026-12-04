//! A small non-validating XML reader for generated DocLang. Keeps byte offsets for lossless export and the parsed prefix on error.
use super::xml_char;
use regex::Regex;
use std::{borrow::Cow, ops::Range, sync::LazyLock};

static DECLARATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^xml[ \t\n\r]+version\s*=\s*(?:"1\.[01]"|'1\.[01]')(?:\s+encoding\s*=\s*(?:"[A-Za-z][A-Za-z0-9._-]*"|'[A-Za-z][A-Za-z0-9._-]*'))?(?:\s+standalone\s*=\s*(?:"(?:yes|no)"|'(?:yes|no)'))?\s*$"#).unwrap()
});

#[derive(Default)]
struct Element<'a> {
    name: &'a str,
    attrs: Vec<(&'a str, Cow<'a, str>)>,
    text: Option<Cow<'a, str>>,
    children: Vec<usize>,
    body: Range<usize>,
}
pub(crate) struct Document<'a> {
    nodes: Vec<Element<'a>>,
    pub error: Option<String>,
}
#[derive(Clone, Copy)]
pub(crate) struct Node<'a, 's> {
    doc: &'a Document<'s>,
    id: usize,
}
impl<'a, 's> Node<'a, 's> {
    pub fn name(self) -> &'s str {
        self.doc.nodes[self.id].name
    }
    pub fn text(self) -> Option<&'a str> {
        self.doc.nodes[self.id].text.as_deref()
    }
    pub fn attribute(self, key: &str) -> Option<&'a str> {
        self.doc.nodes[self.id]
            .attrs
            .iter()
            .find(|(k, _)| *k == key)
            .map(|p| p.1.as_ref())
    }
    pub fn namespaces(self) -> impl Iterator<Item = (&'s str, &'a str)> {
        self.doc.nodes[self.id]
            .attrs
            .iter()
            .filter(|(k, _)| *k == "xmlns" || k.starts_with("xmlns:"))
            .map(|(k, v)| (*k, v.as_ref()))
    }
    pub fn children(self) -> impl Iterator<Item = Self> + 'a {
        self.doc.nodes[self.id]
            .children
            .iter()
            .map(move |&id| Self { doc: self.doc, id })
    }
    pub fn is_element(&self) -> bool {
        !self.name().is_empty()
    }
    pub fn is_text(self) -> bool {
        self.text().is_some()
    }
    pub fn body(self) -> Range<usize> {
        self.doc.nodes[self.id].body.clone()
    }
}

fn name_start(c: char) -> bool {
    matches!(c,':'|'_'|'a'..='z'|'A'..='Z'|'\u{c0}'..='\u{d6}'|'\u{d8}'..='\u{f6}'|'\u{f8}'..='\u{2ff}'|'\u{370}'..='\u{37d}'|'\u{37f}'..='\u{1fff}'|'\u{200c}'..='\u{200d}'|'\u{2070}'..='\u{218f}'|'\u{2c00}'..='\u{2fef}'|'\u{3001}'..='\u{d7ff}'|'\u{f900}'..='\u{fdcf}'|'\u{fdf0}'..='\u{fffd}'|'\u{10000}'..='\u{effff}')
}
fn read_name(s: &str) -> Option<(&str, &str)> {
    if !s.starts_with(name_start) {
        return None;
    }
    let end=s.find(|c| {
        let continuation = matches!(c, '-' | '.' | '0'..='9' | '\u{b7}' | '\u{300}'..='\u{36f}' | '\u{203f}'..='\u{2040}');
        !name_start(c) && !continuation
    }).unwrap_or(s.len());
    Some(s.split_at(end))
}
fn space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}
fn decode(s: &str) -> Result<Cow<'_, str>, &'static str> {
    if !s.chars().all(xml_char) {
        return Err("invalid XML character");
    }
    if !s.contains('&') {
        return Ok(Cow::Borrowed(s));
    }
    let mut out = String::new();
    let mut rest = s;
    while let Some((before, after)) = rest.split_once('&') {
        out.push_str(before);
        let (entity, tail) = after.split_once(';').ok_or("unterminated XML entity")?;
        let c = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let val = if let Some(hex) = entity.strip_prefix("#x") {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    entity.strip_prefix('#').and_then(|n| n.parse::<u32>().ok())
                };
                val.and_then(char::from_u32)
                    .filter(|c| xml_char(*c))
                    .ok_or("invalid XML entity")?
            }
        };
        out.push(c);
        rest = tail;
    }
    out.push_str(rest);
    Ok(Cow::Owned(out))
}

impl<'s> Document<'s> {
    pub fn parse(raw: &'s str) -> Self {
        let mut doc = Self {
            nodes: vec![Element::default()],
            error: None,
        };
        let mut stack = vec![0];
        let mut pos = usize::from(raw.starts_with('\u{feff}')) * 3;
        let result = (|| -> Result<(), &'static str> {
            while pos < raw.len() {
                let tail = &raw[pos..];
                let parent = *stack.last().unwrap();
                let mut node = Element::default();
                if let Some(after) = tail.strip_prefix("<!--") {
                    let (comment, rest) = after.split_once("-->").ok_or("unterminated comment")?;
                    if comment.contains("--")
                        || comment.ends_with('-')
                        || !comment.chars().all(xml_char)
                    {
                        return Err("invalid comment");
                    }
                    pos = raw.len() - rest.len();
                    continue;
                } else if let Some(after) = tail.strip_prefix("<?") {
                    let (pi, rest) = after
                        .split_once("?>")
                        .ok_or("unterminated processing instruction")?;
                    let (target, data) = read_name(pi).ok_or("invalid processing instruction")?;
                    if !data.is_empty() && !data.starts_with(space) || !data.chars().all(xml_char) {
                        return Err("invalid processing instruction");
                    }
                    if target.eq_ignore_ascii_case("xml")
                        && (!DECLARATION.is_match(pi)
                            || !raw[..pos].trim_start_matches('\u{feff}').is_empty())
                    {
                        return Err("misplaced XML declaration");
                    }
                    pos = raw.len() - rest.len();
                    continue;
                } else if let Some(after) = tail.strip_prefix("<![CDATA[") {
                    // A generation can stop inside CDATA. Keep its text and let the open
                    // element at end of input report the truncation.
                    let (data, rest) = after.split_once("]]>").unwrap_or((after, ""));
                    if parent == 0 || !data.chars().all(xml_char) {
                        return Err("invalid CDATA");
                    }
                    node.text = Some(Cow::Borrowed(data));
                    pos = raw.len() - rest.len();
                } else if let Some(after) = tail.strip_prefix("</") {
                    let (tag, rest) = read_name(after).ok_or("invalid end tag")?;
                    let rest = rest
                        .trim_start_matches(space)
                        .strip_prefix('>')
                        .ok_or("unterminated end tag")?;
                    if parent == 0 || tag != doc.nodes[parent].name {
                        return Err("mismatched end tag");
                    }
                    doc.nodes[parent].body.end = pos;
                    stack.pop();
                    pos = raw.len() - rest.len();
                    continue;
                } else if let Some(after) = tail.strip_prefix('<') {
                    let (name, mut rest) = read_name(after).ok_or("invalid element name")?;
                    if parent == 0 && !doc.nodes[0].children.is_empty() {
                        return Err("multiple XML roots");
                    }
                    node.name = name;
                    loop {
                        let spaced = rest.trim_start_matches(space);
                        if spaced.starts_with('>') || spaced.starts_with("/>") {
                            rest = spaced;
                            break;
                        }
                        if spaced.len() == rest.len() {
                            return Err("missing attribute separator");
                        }
                        let (key, after) = read_name(spaced).ok_or("invalid attribute name")?;
                        let after = after
                            .trim_start_matches(space)
                            .strip_prefix('=')
                            .ok_or("missing attribute value")?
                            .trim_start_matches(space);
                        let q = after
                            .chars()
                            .next()
                            .filter(|c| matches!(c, '\'' | '"'))
                            .ok_or("unquoted attribute")?;
                        let (value, after) =
                            after[1..].split_once(q).ok_or("unterminated attribute")?;
                        if value.contains('<') || node.attrs.iter().any(|(k, _)| *k == key) {
                            return Err("invalid or duplicate attribute");
                        }
                        node.attrs.push((key, decode(value)?));
                        rest = after;
                    }
                    let empty = rest.starts_with("/>");
                    pos = raw.len() - rest.len() + if empty { 2 } else { 1 };
                    node.body = pos..pos;
                    if !empty {
                        if stack.len() > 256 {
                            return Err("excessive XML nesting");
                        }
                        stack.push(doc.nodes.len());
                    }
                } else {
                    let len = tail.find('<').unwrap_or(tail.len());
                    let s = &tail[..len];
                    if s.contains("]]>") {
                        return Err("CDATA terminator outside CDATA");
                    }
                    if parent == 0 {
                        if !s.chars().all(space) {
                            return Err("text outside XML root");
                        }
                        pos += len;
                        continue;
                    }
                    let complete = if len == tail.len() {
                        // Keep the text before a trailing, incomplete entity reference.
                        s.rsplit_once('&')
                            .filter(|(_, suffix)| !suffix.contains(';'))
                            .map_or(s, |(prefix, _)| prefix)
                    } else {
                        s
                    };
                    node.text = Some(decode(complete)?);
                    pos += len;
                }
                let id = doc.nodes.len();
                doc.nodes.push(node);
                doc.nodes[parent].children.push(id);
            }
            if stack.len() > 1 {
                return Err("truncated XML element");
            }
            if doc.nodes[0].children.is_empty() {
                return Err("missing XML root");
            }
            Ok(())
        })();
        if let Err(message) = result {
            doc.error = Some(format!("{message} at byte {pos}"));
        }
        doc
    }
    pub fn root(&self) -> Option<Node<'_, 's>> {
        self.nodes[0]
            .children
            .first()
            .map(|&id| Node { doc: self, id })
    }
}
