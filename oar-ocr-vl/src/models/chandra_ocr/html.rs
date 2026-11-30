//! The HTML handling Chandra's output code runs on, ported for byte-identical results: Python's
//! `html.parser` tokenizer (CPython 3.11) feeding BeautifulSoup's tree builder (4.14), which
//! nests tags exactly as written (no implied end tags or table fix-ups), and BeautifulSoup's
//! default ("minimal") serializer.

use std::collections::HashMap;

pub(super) type NodeId = usize;

/// The document node of every [`Dom`].
pub(super) const ROOT: NodeId = 0;

/// Void elements BeautifulSoup closes as soon as they open.
const VOID: [&str; 24] = [
    "area", "base", "basefont", "bgsound", "br", "col", "command", "embed", "frame", "hr", "image",
    "img", "input", "isindex", "keygen", "link", "menuitem", "meta", "nextid", "param", "source",
    "spacer", "track", "wbr",
];

/// Elements whose text keeps its whitespace.
const PRESERVE_WHITESPACE: [&str; 2] = ["pre", "textarea"];

/// Entities `html.unescape` also accepts without the closing semicolon.
const LEGACY_ENTITIES: [&str; 106] = [
    "AElig", "AMP", "Aacute", "Acirc", "Agrave", "Aring", "Atilde", "Auml", "COPY", "Ccedil",
    "ETH", "Eacute", "Ecirc", "Egrave", "Euml", "GT", "Iacute", "Icirc", "Igrave", "Iuml", "LT",
    "Ntilde", "Oacute", "Ocirc", "Ograve", "Oslash", "Otilde", "Ouml", "QUOT", "REG", "THORN",
    "Uacute", "Ucirc", "Ugrave", "Uuml", "Yacute", "aacute", "acirc", "acute", "aelig", "agrave",
    "amp", "aring", "atilde", "auml", "brvbar", "ccedil", "cedil", "cent", "copy", "curren", "deg",
    "divide", "eacute", "ecirc", "egrave", "eth", "euml", "frac12", "frac14", "frac34", "gt",
    "iacute", "icirc", "iexcl", "igrave", "iquest", "iuml", "laquo", "lt", "macr", "micro",
    "middot", "nbsp", "not", "ntilde", "oacute", "ocirc", "ograve", "ordf", "ordm", "oslash",
    "otilde", "ouml", "para", "plusmn", "pound", "quot", "raquo", "reg", "sect", "shy", "sup1",
    "sup2", "sup3", "szlig", "thorn", "times", "uacute", "ucirc", "ugrave", "uml", "uuml",
    "yacute", "yen", "yuml",
];

/// An attribute value; the multi-valued attributes (`class`, ...) hold their words.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Attr {
    Str(String),
    List(Vec<String>),
}

impl Attr {
    fn text(&self) -> String {
        match self {
            Self::Str(value) => value.clone(),
            Self::List(words) => words.join(" "),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Kind {
    Document,
    Element {
        name: String,
        attrs: Vec<(String, Attr)>,
    },
    Text(String),
    /// Comments, doctypes, CDATA sections, declarations and processing instructions, serialized as
    /// `prefix + text + suffix`; only comments and doctypes are skipped by the Markdown converter.
    Special {
        text: String,
        prefix: &'static str,
        suffix: &'static str,
        skipped: bool,
    },
}

#[derive(Debug, Clone)]
struct NodeData {
    kind: Kind,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
}

/// A parsed document.
#[derive(Debug, Clone)]
pub(super) struct Dom {
    nodes: Vec<NodeData>,
}

impl Dom {
    /// `BeautifulSoup(html, "html.parser")`.
    pub(super) fn parse(html: &str) -> Self {
        let mut builder = Builder::new();
        let mut tokenizer = Tokenizer::new(html);
        tokenizer.goahead(&mut builder, false);
        tokenizer.goahead(&mut builder, true);
        builder.finish()
    }

    pub(super) fn kind(&self, id: NodeId) -> &Kind {
        &self.nodes[id].kind
    }

    pub(super) fn name(&self, id: NodeId) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Element { name, .. } => Some(name),
            Kind::Document => Some("[document]"),
            _ => None,
        }
    }

    pub(super) fn children(&self, id: NodeId) -> &[NodeId] {
        &self.nodes[id].children
    }

    pub(super) fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[id].parent
    }

    /// An attribute value, multi-valued attributes joined by spaces.
    pub(super) fn attr(&self, id: NodeId, key: &str) -> Option<String> {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => attrs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.text()),
            _ => None,
        }
    }

    pub(super) fn set_attr(&mut self, id: NodeId, key: &str, value: &str) {
        if let Kind::Element { attrs, .. } = &mut self.nodes[id].kind {
            match attrs.iter_mut().find(|(name, _)| name == key) {
                Some((_, slot)) => *slot = Attr::Str(value.to_string()),
                None => attrs.push((key.to_string(), Attr::Str(value.to_string()))),
            }
        }
    }

    pub(super) fn remove_attr(&mut self, id: NodeId, key: &str) {
        if let Kind::Element { attrs, .. } = &mut self.nodes[id].kind {
            attrs.retain(|(name, _)| name != key);
        }
    }

    fn sibling(&self, id: NodeId, offset: isize) -> Option<NodeId> {
        let siblings = &self.nodes[self.parent(id)?].children;
        let index = siblings.iter().position(|&child| child == id)?;
        siblings.get(index.checked_add_signed(offset)?).copied()
    }

    pub(super) fn previous_sibling(&self, id: NodeId) -> Option<NodeId> {
        self.sibling(id, -1)
    }

    pub(super) fn next_sibling(&self, id: NodeId) -> Option<NodeId> {
        self.sibling(id, 1)
    }

    /// The previous sibling elements, nearest first (`find_previous_siblings`).
    pub(super) fn previous_elements(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        let siblings: &[NodeId] = self
            .parent(id)
            .map_or(&[], |parent| &self.nodes[parent].children);
        let index = siblings.iter().position(|&child| child == id).unwrap_or(0);
        siblings[..index]
            .iter()
            .rev()
            .copied()
            .filter(|&sibling| matches!(self.kind(sibling), Kind::Element { .. }))
    }

    /// Whether an ancestor element has one of `names` (`find_parent`).
    pub(super) fn has_ancestor(&self, id: NodeId, names: &[&str]) -> bool {
        let mut node = self.parent(id);
        while let Some(current) = node {
            if matches!(&self.nodes[current].kind, Kind::Element { name, .. } if names.contains(&name.as_str()))
            {
                return true;
            }
            node = self.parent(current);
        }
        false
    }

    /// Descendant elements with one of `names`, in document order (`find_all`).
    pub(super) fn find_all(&self, id: NodeId, names: &[&str]) -> Vec<NodeId> {
        let mut found = Vec::new();
        let mut stack: Vec<NodeId> = self.children(id).iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            if matches!(&self.nodes[node].kind, Kind::Element { name, .. } if names.contains(&name.as_str()))
            {
                found.push(node);
            }
            stack.extend(self.children(node).iter().rev());
        }
        found
    }

    /// Every descendant element, in document order.
    pub(super) fn elements(&self, id: NodeId) -> Vec<NodeId> {
        let mut found = Vec::new();
        let mut stack: Vec<NodeId> = self.children(id).iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            if matches!(self.nodes[node].kind, Kind::Element { .. }) {
                found.push(node);
            }
            stack.extend(self.children(node).iter().rev());
        }
        found
    }

    /// The attribute names of an element.
    pub(super) fn attr_names(&self, id: NodeId) -> Vec<String> {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => attrs.iter().map(|(name, _)| name.clone()).collect(),
            _ => Vec::new(),
        }
    }

    /// Replace an element by its children (`unwrap`).
    pub(super) fn unwrap(&mut self, id: NodeId) {
        let Some(parent) = self.nodes[id].parent.take() else {
            return;
        };
        let children = std::mem::take(&mut self.nodes[id].children);
        for &child in &children {
            self.nodes[child].parent = Some(parent);
        }
        let siblings = &mut self.nodes[parent].children;
        if let Some(index) = siblings.iter().position(|&child| child == id) {
            siblings.splice(index..=index, children);
        }
    }

    /// Every descendant comment, doctype, CDATA section, declaration and processing instruction.
    pub(super) fn specials(&self, id: NodeId) -> Vec<NodeId> {
        let mut found = Vec::new();
        let mut stack: Vec<NodeId> = self.children(id).iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            if matches!(self.nodes[node].kind, Kind::Special { .. }) {
                found.push(node);
            }
            stack.extend(self.children(node).iter().rev());
        }
        found
    }

    /// Detach a node from the tree (`decompose`).
    pub(super) fn detach(&mut self, id: NodeId) {
        if let Some(parent) = self.nodes[id].parent.take() {
            self.nodes[parent].children.retain(|&child| child != id);
        }
    }

    /// Replace a node's children with the top-level nodes of `other`.
    pub(super) fn replace_children(&mut self, id: NodeId, other: &Dom) {
        for child in std::mem::take(&mut self.nodes[id].children) {
            self.nodes[child].parent = None;
        }
        self.append_children(id, other);
    }

    /// Append the top-level nodes of `other` to a node.
    pub(super) fn append_children(&mut self, id: NodeId, other: &Dom) {
        for &child in other.children(ROOT) {
            self.graft(id, other, child);
        }
    }

    fn graft(&mut self, parent: NodeId, other: &Dom, node: NodeId) {
        let id = self.push(parent, other.nodes[node].kind.clone());
        for &child in other.children(node) {
            self.graft(id, other, child);
        }
    }

    fn push(&mut self, parent: NodeId, kind: Kind) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(NodeData {
            kind,
            parent: Some(parent),
            children: Vec::new(),
        });
        self.nodes[parent].children.push(id);
        id
    }

    /// `str(node)`: the node serialized.
    pub(super) fn serialize(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.write(id, &mut out);
        out
    }

    /// `node.decode_contents()`: the children serialized.
    pub(super) fn serialize_children(&self, id: NodeId) -> String {
        let mut out = String::new();
        for &child in self.children(id) {
            self.write(child, &mut out);
        }
        out
    }

    fn write(&self, id: NodeId, out: &mut String) {
        match &self.nodes[id].kind {
            Kind::Document => {
                for &child in self.children(id) {
                    self.write(child, out);
                }
            }
            Kind::Text(text) => out.push_str(&escape(text)),
            Kind::Special {
                text,
                prefix,
                suffix,
                ..
            } => {
                out.push_str(prefix);
                out.push_str(text);
                out.push_str(suffix);
            }
            Kind::Element { name, attrs } => {
                out.push('<');
                out.push_str(name);
                let mut sorted: Vec<_> = attrs.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                for (key, value) in sorted {
                    out.push(' ');
                    out.push_str(key);
                    out.push('=');
                    out.push_str(&quote_attribute(&escape(&value.text())));
                }
                let children = self.children(id);
                if children.is_empty() && VOID.contains(&name.as_str()) {
                    out.push_str("/>");
                    return;
                }
                out.push('>');
                for &child in children {
                    self.write(child, out);
                }
                out.push_str("</");
                out.push_str(name);
                out.push('>');
            }
        }
    }
}

/// The "minimal" formatter: escape `&`, `<` and `>`.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Double quotes, single quotes when the value holds `"` but no `'`, else `&quot;` escapes.
fn quote_attribute(value: &str) -> String {
    match (value.contains('"'), value.contains('\'')) {
        (true, false) => format!("'{value}'"),
        (true, true) => format!("\"{}\"", value.replace('"', "&quot;")),
        _ => format!("\"{value}\""),
    }
}

fn named_entity(name: &str) -> Option<&'static str> {
    html_escape::NAMED_ENTITIES
        .binary_search_by(|(entity, _)| (*entity).cmp(name.as_bytes()))
        .ok()
        .map(|index| html_escape::NAMED_ENTITIES[index].1)
}

/// BeautifulSoup's tree construction from parser events.
struct Builder {
    dom: Dom,
    stack: Vec<NodeId>,
    open: HashMap<String, usize>,
    data: Option<String>,
    preserve: Vec<NodeId>,
    already_closed: Vec<String>,
}

enum DataKind {
    Text,
    Special {
        prefix: &'static str,
        suffix: &'static str,
        skipped: bool,
    },
}

impl Builder {
    fn new() -> Self {
        Self {
            dom: Dom {
                nodes: vec![NodeData {
                    kind: Kind::Document,
                    parent: None,
                    children: Vec::new(),
                }],
            },
            stack: vec![ROOT],
            open: HashMap::new(),
            data: None,
            preserve: Vec::new(),
            already_closed: Vec::new(),
        }
    }

    fn current(&self) -> NodeId {
        *self.stack.last().unwrap_or(&ROOT)
    }

    fn data(&mut self, text: &str) {
        self.data.get_or_insert_with(String::new).push_str(text);
    }

    fn end_data(&mut self, kind: DataKind) {
        let Some(mut data) = self.data.take() else {
            return;
        };
        // Whitespace-only text becomes one newline or space outside <pre> and <textarea>.
        if self.preserve.is_empty() && data.chars().all(|ch| " \n\t\x0c\r".contains(ch)) {
            data = if data.contains('\n') { "\n" } else { " " }.to_string();
        }
        let kind = match kind {
            DataKind::Text => Kind::Text(data),
            DataKind::Special {
                prefix,
                suffix,
                skipped,
            } => Kind::Special {
                text: data,
                prefix,
                suffix,
                skipped,
            },
        };
        let parent = self.current();
        self.dom.push(parent, kind);
    }

    fn special(&mut self, text: &str, prefix: &'static str, suffix: &'static str, skipped: bool) {
        self.end_data(DataKind::Text);
        self.data(text);
        self.end_data(DataKind::Special {
            prefix,
            suffix,
            skipped,
        });
    }

    fn comment(&mut self, text: &str) {
        self.special(text, "<!--", "-->", true);
    }

    fn decl(&mut self, text: &str) {
        let text: String = text.chars().skip("DOCTYPE ".len()).collect();
        self.special(&text, "<!DOCTYPE ", ">\n", true);
    }

    fn unknown_decl(&mut self, text: &str) {
        if text.to_uppercase().starts_with("CDATA[") {
            let text: String = text.chars().skip("CDATA[".len()).collect();
            self.special(&text, "<![CDATA[", "]]>", false);
        } else {
            self.special(text, "<?", "?>", false);
        }
    }

    fn pi(&mut self, text: &str) {
        self.special(text, "<?", ">", false);
    }

    fn charref(&mut self, name: &str) {
        let number = match name.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex.trim_start_matches(['x', 'X']), 16).ok(),
            None => name.parse::<u32>().ok(),
        };
        let text = match number {
            Some(number) if number < 256 => windows_1252(number as u8)
                .or_else(|| char::from_u32(number))
                .map(String::from),
            Some(number) => char::from_u32(number).map(String::from),
            None => None,
        };
        self.data(&text.unwrap_or_else(|| '\u{FFFD}'.to_string()));
    }

    fn entityref(&mut self, name: &str) {
        match named_entity(name) {
            Some(text) => self.data(text),
            None => self.data(&format!("&{name}")),
        }
    }

    fn start_tag(&mut self, name: &str, attrs: Vec<(String, String)>, close_void: bool) {
        let mut merged: Vec<(String, Attr)> = Vec::new();
        for (key, value) in attrs {
            let value = if multi_valued(name, &key) {
                Attr::List(value.split_whitespace().map(str::to_string).collect())
            } else {
                Attr::Str(value)
            };
            match merged.iter_mut().find(|(existing, _)| *existing == key) {
                Some((_, slot)) => *slot = value,
                None => merged.push((key, value)),
            }
        }
        self.end_data(DataKind::Text);
        let parent = self.current();
        let id = self.dom.push(
            parent,
            Kind::Element {
                name: name.to_string(),
                attrs: merged,
            },
        );
        self.stack.push(id);
        *self.open.entry(name.to_string()).or_default() += 1;
        if PRESERVE_WHITESPACE.contains(&name) {
            self.preserve.push(id);
        }
        if close_void && VOID.contains(&name) {
            self.end_tag(name, false);
            self.already_closed.push(name.to_string());
        }
    }

    fn end_tag(&mut self, name: &str, check_already_closed: bool) {
        if check_already_closed
            && let Some(index) = self.already_closed.iter().position(|tag| tag == name)
        {
            self.already_closed.remove(index);
            return;
        }
        self.end_data(DataKind::Text);
        // Pop up to and including the most recent open tag of this name, if there is one.
        while self.stack.len() > 1 && self.open.get(name).copied().unwrap_or(0) > 0 {
            let popped = self.pop();
            if self.dom.name(popped) == Some(name) {
                break;
            }
        }
    }

    fn pop(&mut self) -> NodeId {
        let id = self.stack.pop().unwrap_or(ROOT);
        if let Some(name) = self.dom.name(id).map(str::to_string)
            && let Some(count) = self.open.get_mut(&name)
        {
            *count = count.saturating_sub(1);
        }
        if self.preserve.last() == Some(&id) {
            self.preserve.pop();
        }
        id
    }

    fn finish(mut self) -> Dom {
        self.end_data(DataKind::Text);
        self.dom
    }
}

/// BeautifulSoup's multi-valued attributes, split on whitespace.
fn multi_valued(tag: &str, attr: &str) -> bool {
    matches!(attr, "class" | "accesskey" | "dropzone")
        || matches!(
            (tag, attr),
            ("a" | "link", "rel" | "rev")
                | ("td" | "th", "headers")
                | ("form", "accept-charset")
                | ("object", "archive")
                | ("area", "rel")
                | ("icon", "sizes")
                | ("iframe", "sandbox")
                | ("output", "for")
        )
}

/// `bytes([byte]).decode("windows-1252")`; the five undefined bytes fail.
fn windows_1252(byte: u8) -> Option<char> {
    const HIGH: [u16; 32] = [
        0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039,
        0x0152, 0, 0x017D, 0, 0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC,
        0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178,
    ];
    match byte {
        0x80..=0x9F => match HIGH[usize::from(byte - 0x80)] {
            0 => None,
            code => char::from_u32(u32::from(code)),
        },
        _ => Some(char::from(byte)),
    }
}

/// Python's `html.unescape`, applied to attribute values.
pub(super) fn unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '&' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        match unescape_ref(&chars[i + 1..]) {
            Some((replacement, consumed)) => {
                out.push_str(&replacement);
                i += 1 + consumed;
            }
            None => {
                out.push('&');
                i += 1;
            }
        }
    }
    out
}

/// One `&...` reference of `html.unescape`: the replacement and the characters it consumed after
/// the `&`, or `None` when the pattern does not match there.
fn unescape_ref(rest: &[char]) -> Option<(String, usize)> {
    if rest.first() == Some(&'#') {
        let hex = matches!(rest.get(1), Some('x' | 'X'));
        let start = if hex { 2 } else { 1 };
        let digits = rest[start..]
            .iter()
            .take_while(|ch| {
                if hex {
                    ch.is_ascii_hexdigit()
                } else {
                    ch.is_ascii_digit()
                }
            })
            .count();
        if digits == 0 {
            // `&#` alone does not match the numeric forms, and `#` cannot start a name.
            return None;
        }
        let end = start + digits;
        let consumed = end + usize::from(rest.get(end) == Some(&';'));
        let digits: String = rest[start..end].iter().collect();
        let number = u32::from_str_radix(&digits, if hex { 16 } else { 10 }).unwrap_or(u32::MAX);
        let replacement = match number {
            0 => "\u{FFFD}".to_string(),
            13 => "\r".to_string(),
            0x80..=0x9F => windows_1252(number as u8)
                .map_or_else(|| char::from(number as u8).to_string(), String::from),
            0xD800..=0xDFFF | 0x110000.. => "\u{FFFD}".to_string(),
            number if invalid_codepoint(number) => String::new(),
            number => char::from_u32(number).map(String::from).unwrap_or_default(),
        };
        return Some((replacement, consumed));
    }
    // `[^\t\n\f <&#;]{1,32};?`
    let len = rest
        .iter()
        .take(32)
        .take_while(|ch| !matches!(ch, '\t' | '\n' | '\x0c' | ' ' | '<' | '&' | '#' | ';'))
        .count();
    if len == 0 {
        return None;
    }
    let name: String = rest[..len].iter().collect();
    let semicolon = rest.get(len) == Some(&';');
    let consumed = len + usize::from(semicolon);
    if semicolon && let Some(text) = named_entity(&name) {
        return Some((text.to_string(), consumed));
    }
    if !semicolon && LEGACY_ENTITIES.contains(&name.as_str()) {
        return Some((
            named_entity(&name).unwrap_or_default().to_string(),
            consumed,
        ));
    }
    // The longest legacy entity the name starts with; the rest stays as written.
    let whole: String = rest[..consumed].iter().collect();
    for prefix_len in (2..consumed).rev() {
        let prefix: String = whole.chars().take(prefix_len).collect();
        if LEGACY_ENTITIES.contains(&prefix.as_str()) {
            let tail: String = whole.chars().skip(prefix_len).collect();
            return Some((
                format!("{}{tail}", named_entity(&prefix).unwrap_or_default()),
                consumed,
            ));
        }
    }
    Some((format!("&{whole}"), consumed))
}

fn invalid_codepoint(number: u32) -> bool {
    matches!(number, 0x1..=0x8 | 0xB | 0xE..=0x1F | 0x7F..=0x9F | 0xFDD0..=0xFDEF)
        || (number & 0xFFFE) == 0xFFFE
}

fn is_ws(ch: char) -> bool {
    matches!(ch, '\t' | '\n' | '\r' | '\x0c' | ' ')
}

/// `html.parser.HTMLParser` with `convert_charrefs=False`, as BeautifulSoup drives it.
struct Tokenizer {
    raw: Vec<char>,
    pos: usize,
    cdata: Option<(String, bool)>,
}

impl Tokenizer {
    fn new(html: &str) -> Self {
        Self {
            raw: html.chars().collect(),
            pos: 0,
            cdata: None,
        }
    }

    fn starts(&self, i: usize, prefix: &str) -> bool {
        prefix
            .chars()
            .enumerate()
            .all(|(offset, ch)| self.raw.get(i + offset) == Some(&ch))
    }

    fn text(&self, from: usize, to: usize) -> String {
        self.raw[from..to.min(self.raw.len())].iter().collect()
    }

    fn find(&self, ch: char, from: usize) -> Option<usize> {
        self.raw
            .get(from..)?
            .iter()
            .position(|&c| c == ch)
            .map(|index| from + index)
    }

    fn letter_at(&self, i: usize) -> bool {
        self.raw.get(i).is_some_and(char::is_ascii_alphabetic)
    }

    /// The next `<` or `&`, or in a raw-text element its end tag (and `&` when escapable).
    fn interesting(&self, from: usize) -> Option<usize> {
        match &self.cdata {
            None => (from..self.raw.len()).find(|&i| matches!(self.raw[i], '<' | '&')),
            Some((elem, escapable)) => {
                let close: Vec<char> = format!("</{elem}").chars().collect();
                (from..self.raw.len()).find(|&i| {
                    (*escapable && self.raw[i] == '&')
                        || (i + close.len() < self.raw.len()
                            && self.raw[i..i + close.len()]
                                .iter()
                                .zip(&close)
                                .all(|(a, b)| a.eq_ignore_ascii_case(b))
                            && matches!(
                                self.raw[i + close.len()],
                                '\t' | '\n' | '\r' | '\x0c' | ' ' | '/' | '>'
                            ))
                })
            }
        }
    }

    fn goahead(&mut self, b: &mut Builder, end: bool) {
        let n = self.raw.len();
        let mut i = self.pos;
        while i < n {
            let j = match self.interesting(i) {
                Some(j) => j,
                None if self.cdata.is_some() => break,
                None => n,
            };
            if i < j {
                b.data(&self.text(i, j));
            }
            i = j;
            if i == n {
                break;
            }
            if self.raw[i] == '<' {
                let k = if self.letter_at(i + 1) {
                    self.parse_starttag(i, b)
                } else if self.starts(i, "</") {
                    self.parse_endtag(i, b)
                } else if self.starts(i, "<!--") {
                    self.parse_comment(i, b)
                } else if self.starts(i, "<?") {
                    self.parse_pi(i, b)
                } else if self.starts(i, "<!") {
                    self.parse_html_declaration(i, b)
                } else if i + 1 < n || end {
                    b.data("<");
                    Some(i + 1)
                } else {
                    break;
                };
                let k = match k {
                    Some(k) => k,
                    None if !end => break,
                    None => {
                        if self.letter_at(i + 1) {
                        } else if self.starts(i, "</") {
                            if i + 2 == n {
                                b.data("</");
                            } else if !self.letter_at(i + 2) {
                                b.comment(&self.text(i + 2, n));
                            }
                        } else if self.starts(i, "<!--") {
                            let mut j = n;
                            for suffix in ["--!", "--", "-"] {
                                if n >= i + 4 + suffix.len()
                                    && self.starts(n - suffix.len(), suffix)
                                {
                                    j -= suffix.len();
                                    break;
                                }
                            }
                            b.comment(&self.text(i + 4, j));
                        } else if self.starts(i, "<![CDATA[") {
                            b.unknown_decl(&self.text(i + 3, n));
                        } else if self.text(i, i + 9).to_lowercase() == "<!doctype" {
                            b.decl(&self.text(i + 2, n));
                        } else if self.starts(i, "<!") {
                            b.comment(&self.text(i + 2, n));
                        } else if self.starts(i, "<?") {
                            b.pi(&self.text(i + 2, n));
                        }
                        n
                    }
                };
                i = k;
            } else if self.starts(i, "&#") {
                match self.charref(i) {
                    Some((name, k)) => {
                        b.charref(&name);
                        i = k;
                        continue;
                    }
                    None => {
                        if self.find(';', i).is_some() {
                            b.data("&#");
                            i += 2;
                        }
                        break;
                    }
                }
            } else {
                // '&'
                if let Some((name, k)) = self.entityref(i) {
                    b.entityref(&name);
                    i = k;
                    continue;
                }
                if self
                    .raw
                    .get(i + 1)
                    .is_some_and(|ch| ch.is_ascii_alphabetic() || *ch == '#')
                {
                    if end && i + 2 == n {
                        i += 1;
                    }
                    break;
                } else if i + 1 < n {
                    b.data("&");
                    i += 1;
                } else {
                    break;
                }
            }
        }
        if end && i < n {
            b.data(&self.text(i, n));
            i = n;
        }
        self.pos = i;
    }

    /// `&#(?:[0-9]+|[xX][0-9a-fA-F]+)[^0-9a-fA-F]`: the reference and where parsing resumes.
    fn charref(&self, i: usize) -> Option<(String, usize)> {
        let hex = matches!(self.raw.get(i + 2), Some('x' | 'X'));
        let start = if hex { i + 3 } else { i + 2 };
        let mut end = start;
        while self.raw.get(end).is_some_and(|ch| {
            if hex {
                ch.is_ascii_hexdigit()
            } else {
                ch.is_ascii_digit()
            }
        }) {
            end += 1;
        }
        let terminator = *self.raw.get(end)?;
        if end == start || terminator.is_ascii_hexdigit() {
            return None;
        }
        let name = self.text(i + 2, end);
        Some((name, if terminator == ';' { end + 1 } else { end }))
    }

    /// `&([a-zA-Z][-.a-zA-Z0-9]*)[^a-zA-Z0-9]`, backtracking over trailing `-` and `.`.
    fn entityref(&self, i: usize) -> Option<(String, usize)> {
        if !self.letter_at(i + 1) {
            return None;
        }
        let mut end = i + 2;
        while self
            .raw
            .get(end)
            .is_some_and(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '.'))
        {
            end += 1;
        }
        // The longest name followed by a character that is not a letter or digit.
        let mut name_end = end;
        loop {
            match self.raw.get(name_end) {
                Some(ch) if !ch.is_ascii_alphanumeric() => {
                    let next = if *ch == ';' { name_end + 1 } else { name_end };
                    return Some((self.text(i + 1, name_end), next));
                }
                _ => {}
            }
            if name_end <= i + 2 {
                return None;
            }
            name_end -= 1;
        }
    }

    /// Where a tag that starts at `from` (its name) would end, as `locatetagend` matches.
    fn locate_tag_end(&self, from: usize) -> usize {
        let mut pos = from + 1;
        while self
            .raw
            .get(pos)
            .is_some_and(|&ch| !is_ws(ch) && ch != '/' && ch != '>')
        {
            pos += 1;
        }
        loop {
            while self.raw.get(pos).is_some_and(|&ch| is_ws(ch) || ch == '/') {
                pos += 1;
            }
            match self.attribute(pos) {
                Some((_, _, end)) => pos = end,
                None => break,
            }
        }
        if self.raw.get(pos) == Some(&'>') {
            pos += 1;
        }
        pos
    }

    /// One attribute (`name`, optional raw value with its quotes) starting at `pos`, and where it
    /// ends, before any trailing whitespace.
    fn attribute(&self, pos: usize) -> Option<(String, Option<String>, usize)> {
        let prev = *self.raw.get(pos.checked_sub(1)?)?;
        let first = *self.raw.get(pos)?;
        if !(matches!(prev, '\'' | '"' | '/') || is_ws(prev))
            || is_ws(first)
            || matches!(first, '/' | '>')
        {
            return None;
        }
        let mut end = pos + 1;
        while self
            .raw
            .get(end)
            .is_some_and(|&ch| !is_ws(ch) && !matches!(ch, '/' | '=' | '>'))
        {
            end += 1;
        }
        let name = self.text(pos, end);
        // Optional `[\t\n\r\f ]*=[\t\n\r\f ]*value`.
        let mut probe = end;
        while self.raw.get(probe).copied().is_some_and(is_ws) {
            probe += 1;
        }
        if self.raw.get(probe) != Some(&'=') {
            return Some((name, None, end));
        }
        let after_eq = probe + 1;
        let mut value_start = after_eq;
        while self.raw.get(value_start).copied().is_some_and(is_ws) {
            value_start += 1;
        }
        match self.raw.get(value_start) {
            Some(&quote @ ('\'' | '"')) => match self.find(quote, value_start + 1) {
                Some(close) => Some((name, Some(self.text(value_start, close + 1)), close + 1)),
                // An unclosed quote: the value is empty at the last whitespace before it, or
                // there is no value when the quote follows `=` directly.
                None if value_start > after_eq => {
                    Some((name, Some(String::new()), value_start - 1))
                }
                None => Some((name, None, end)),
            },
            _ => {
                let mut value_end = value_start;
                while self
                    .raw
                    .get(value_end)
                    .is_some_and(|&ch| ch != '>' && !is_ws(ch))
                {
                    value_end += 1;
                }
                Some((name, Some(self.text(value_start, value_end)), value_end))
            }
        }
    }

    fn parse_starttag(&mut self, i: usize, b: &mut Builder) -> Option<usize> {
        let endpos = self.locate_tag_end(i + 1);
        if self.raw.get(endpos - 1) != Some(&'>') {
            return None;
        }
        // `tagfind_tolerant`: the name, then whitespace and `/` not followed by `>`.
        let mut k = i + 2;
        while self
            .raw
            .get(k)
            .is_some_and(|&ch| !is_ws(ch) && ch != '/' && ch != '>')
        {
            k += 1;
        }
        let tag = self.text(i + 1, k).to_lowercase();
        k = self.skip_attribute_space(k);
        let mut attrs = Vec::new();
        while k < endpos {
            let Some((name, value, end)) = self.attribute(k) else {
                break;
            };
            let value = value.map(|value| {
                let unquoted = if value.len() >= 2
                    && (value.starts_with('\'') && value.ends_with('\'')
                        || value.starts_with('"') && value.ends_with('"'))
                {
                    value[1..value.len() - 1].to_string()
                } else {
                    value
                };
                unescape(&unquoted)
            });
            attrs.push((name.to_lowercase(), value.unwrap_or_default()));
            k = self.skip_attribute_space(end);
        }
        let rest = self.text(k, endpos);
        match rest.trim() {
            "/>" => {
                b.start_tag(&tag, attrs, false);
                b.end_tag(&tag, true);
            }
            ">" => {
                b.start_tag(&tag, attrs, true);
                if matches!(
                    tag.as_str(),
                    "script" | "style" | "xmp" | "iframe" | "noembed" | "noframes" | "plaintext"
                ) {
                    self.cdata = Some((tag, false));
                } else if matches!(tag.as_str(), "textarea" | "title") {
                    self.cdata = Some((tag, true));
                }
            }
            _ => b.data(&self.text(i, endpos)),
        }
        Some(endpos)
    }

    /// `(?:[\t\n\r\f ]|/(?!>))*`
    fn skip_attribute_space(&self, mut k: usize) -> usize {
        while let Some(&ch) = self.raw.get(k) {
            if is_ws(ch) || (ch == '/' && self.raw.get(k + 1) != Some(&'>')) {
                k += 1;
            } else {
                break;
            }
        }
        k
    }

    fn parse_endtag(&mut self, i: usize, b: &mut Builder) -> Option<usize> {
        self.find('>', i + 2)?;
        if !self.letter_at(i + 2) {
            if self.raw.get(i + 2) == Some(&'>') {
                return Some(i + 3);
            }
            return self.parse_bogus_comment(i, b);
        }
        let j = self.locate_tag_end(i + 2);
        if self.raw.get(j - 1) != Some(&'>') {
            return None;
        }
        let mut name_end = i + 3;
        while self
            .raw
            .get(name_end)
            .is_some_and(|&ch| !is_ws(ch) && ch != '/' && ch != '>')
        {
            name_end += 1;
        }
        let tag = self.text(i + 2, name_end).to_lowercase();
        b.end_tag(&tag, true);
        self.cdata = None;
        Some(j)
    }

    fn parse_comment(&mut self, i: usize, b: &mut Builder) -> Option<usize> {
        let close = (i + 4..self.raw.len()).find_map(|p| {
            if self.starts(p, "--!>") {
                Some((p, p + 4))
            } else if self.starts(p, "-->") {
                Some((p, p + 3))
            } else {
                None
            }
        });
        let (start, end) = match close {
            Some(found) => found,
            None if self.starts(i + 4, ">") => (i + 4, i + 5),
            None if self.starts(i + 4, "->") => (i + 4, i + 6),
            None => return None,
        };
        b.comment(&self.text(i + 4, start));
        Some(end)
    }

    fn parse_bogus_comment(&mut self, i: usize, b: &mut Builder) -> Option<usize> {
        let pos = self.find('>', i + 2)?;
        b.comment(&self.text(i + 2, pos));
        Some(pos + 1)
    }

    fn parse_pi(&mut self, i: usize, b: &mut Builder) -> Option<usize> {
        let j = self.find('>', i + 2)?;
        b.pi(&self.text(i + 2, j));
        Some(j + 1)
    }

    fn parse_html_declaration(&mut self, i: usize, b: &mut Builder) -> Option<usize> {
        if self.starts(i, "<!--") {
            self.parse_comment(i, b)
        } else if self.starts(i, "<![CDATA[") {
            let close: Vec<char> = "]]>".chars().collect();
            let j = (i + 9..self.raw.len()).find(|&p| self.raw[p..].starts_with(&close))?;
            b.unknown_decl(&self.text(i + 3, j));
            Some(j + 3)
        } else if self.text(i, i + 9).to_lowercase() == "<!doctype" {
            let gt = self.find('>', i + 9)?;
            b.decl(&self.text(i + 2, gt));
            Some(gt + 1)
        } else if self.starts(i, "<![") {
            let j = self.find('>', i + 3)?;
            if self.raw[j - 1] == ']' {
                b.unknown_decl(&self.text(i + 3, j - 1));
            } else {
                b.comment(&self.text(i + 2, j));
            }
            Some(j + 1)
        } else {
            self.parse_bogus_comment(i, b)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markup_round_trips_like_beautifulsoup() {
        // Lenient nesting, void tags, sorted and requoted attributes, entities in text and
        // attributes, and an unknown entity that loses its semicolon.
        let dom = Dom::parse(
            "<div data-label=\"Text\" class=\" a  b \" data-bbox='1 2 3 4'><p>x &amp;&lt; &#150; &bogus; &#x41;<br>y<td>z</div>\n \n<img alt='say \"hi\"' src=a.png>",
        );
        assert_eq!(
            dom.serialize(ROOT),
            "<div class=\"a b\" data-bbox=\"1 2 3 4\" data-label=\"Text\"><p>x &amp;&lt; – &amp;bogus A<br/>y<td>z</td></p></div>\n<img alt='say \"hi\"' src=\"a.png\"/>"
        );
        assert_eq!(unescape("&ampx &#x41; &notin &#0;"), "&x A ¬in \u{FFFD}");
    }
}
