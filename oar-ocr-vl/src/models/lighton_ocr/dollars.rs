//! Escaped math-delimiter repair, ported from `fix_escaped_dollars.py` in the LightOnOCR client.
//!
//! The model sometimes escapes the dollars around inline math (`\$x\$`); the official client turns
//! such pairs back into `$x$` on every output. Code, HTML, links, URLs and existing math stay
//! untouched, and only pairs whose body reads as math are changed. Python's `re` patterns with
//! backreferences and lookbehind are reproduced by hand-written scanners with the same
//! leftmost-first semantics.

use regex::Regex;
use std::sync::LazyLock;

static ATOM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\\(?:[A-Za-z]+|[^\r\n])|(?:\d+(?:\.\d*)?|\.\d+)|[^\W\d_]\w*|[-−–—+*/=<>:;,.'!|_^%&()\[\]{}]",
    )
    .expect("static regex")
});
static WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[^\W\d_]\w*$").expect("static regex"));
static LETTERS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[^\W\d_]{2,}$").expect("static regex"));
static BRACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\.|[{}]").expect("static regex"));
static BRACKETS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\.|[()\[\]]").expect("static regex"));
static TEXT_COMMAND: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\text\{[^{}]*\}").expect("static regex"));
static WORD_OR_BACKSLASH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\w\\]").expect("static regex"));
static NUMERIC_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[+\-−]?\s*(?:\d|[.,]\d)").expect("static regex"));
static BLANK_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n[ \t]*\n").expect("static regex"));

/// Python's `str.isspace`, which also counts the ASCII separators `\x1c`..`\x1f`.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// Repair escaped dollar delimiters around inline math (`\$x\$` → `$x$`); everything else is kept.
pub fn fix_escaped_dollars(text: &str) -> String {
    let mut edits = Vec::new();
    let mut previous = 0;
    for (start, end) in protected_ranges(text) {
        scan(text, previous, start, &mut edits);
        previous = end;
    }
    scan(text, previous, text.len(), &mut edits);
    let mut output = text.to_string();
    for (start, end, replacement) in edits.into_iter().rev() {
        output.replace_range(start..end, &replacement);
    }
    output
}

/// Conservative lexical evidence that `body` is a math expression.
fn math_body(body: &str) -> bool {
    let body = strip(body);
    if body.is_empty() || body.to_lowercase().contains("<td") || body.contains("</") {
        return false;
    }
    let mut depth = 0i32;
    for token in BRACES.find_iter(body) {
        match token.as_str() {
            "{" => depth += 1,
            "}" => depth -= 1,
            _ => {}
        }
        if depth < 0 {
            return false;
        }
    }
    if depth != 0 {
        return false;
    }
    // Mask balanced command arguments for the lexical checks.
    let chars: Vec<char> = body.chars().collect();
    let mut clean = String::with_capacity(body.len());
    let mut pos = 0;
    while pos < chars.len() {
        let command = if chars[pos] == '\\' {
            chars[pos + 1..]
                .iter()
                .take_while(|c| c.is_ascii_alphabetic())
                .count()
        } else {
            0
        };
        if command > 0 {
            clean.extend(&chars[pos..pos + 1 + command]);
            pos += 1 + command;
            while pos < chars.len() && chars[pos] == '{' {
                let mut depth = 1;
                pos += 1;
                while pos < chars.len() && depth > 0 {
                    if chars[pos] == '\\' {
                        pos += 2;
                        continue;
                    }
                    depth += i32::from(chars[pos] == '{') - i32::from(chars[pos] == '}');
                    pos += 1;
                }
                if depth > 0 {
                    return false;
                }
                clean.push_str("{}");
            }
        } else {
            clean.push(chars[pos]);
            pos += 1;
        }
    }
    let mut previous: Option<&str> = None;
    let mut pos = 0;
    for atom in ATOM.find_iter(&clean) {
        if !strip(&clean[pos..atom.start()]).is_empty() {
            return false;
        }
        let word = WORD.is_match(atom.as_str());
        if word
            && previous.is_some_and(|previous| {
                atom.as_str().chars().count() > 1 || previous.chars().count() > 1
            })
        {
            return false;
        }
        previous = word.then_some(atom.as_str());
        pos = atom.end();
    }
    strip(&clean[pos..]).is_empty()
}

fn plausible_math(body: &str) -> bool {
    let stripped = strip(body);
    if !math_body(body) || LETTERS.is_match(stripped) {
        return false;
    }
    if body != stripped && !WORD_OR_BACKSLASH.is_match(stripped) {
        return false;
    }
    if stripped.chars().count() > 1 && stripped.starts_with([',', ';']) {
        return false;
    }
    // Escaped delimiters and `\text{}` arguments do not count; `[a,b)` intervals balance.
    let simple = TEXT_COMMAND.replace_all(stripped, "");
    let mut level = 0i32;
    for token in BRACKETS.find_iter(&simple) {
        match token.as_str() {
            "(" | "[" => level += 1,
            ")" | "]" => level -= 1,
            _ => {}
        }
        if level < 0 {
            return false;
        }
    }
    level == 0
}

fn at_line_start(bytes: &[u8], pos: usize) -> bool {
    pos == 0 || bytes[pos - 1] == b'\n'
}

fn starts_with_ignore_case(text: &str, pos: usize, prefix: &str) -> bool {
    text.as_bytes()
        .get(pos..pos + prefix.len())
        .is_some_and(|bytes| bytes.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// `^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\1[ \t]*(?:\n|$)|\Z)`: a fenced code block.
fn fenced_code(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if !at_line_start(bytes, pos) {
        return None;
    }
    let mut q = pos;
    while q < bytes.len() && matches!(bytes[q], b' ' | b'\t') {
        q += 1;
    }
    let fence_char = *bytes.get(q).filter(|c| matches!(c, b'`' | b'~'))?;
    let fence_len = bytes[q..].iter().take_while(|&&c| c == fence_char).count();
    if fence_len < 3 {
        return None;
    }
    let body = q + fence_len + bytes[q + fence_len..].iter().position(|&c| c == b'\n')? + 1;
    let mut line = body;
    loop {
        if line == bytes.len() {
            return Some(line);
        }
        let mut s = line;
        while s < bytes.len() && matches!(bytes[s], b' ' | b'\t') {
            s += 1;
        }
        if bytes[s..].len() >= fence_len && bytes[s..s + fence_len].iter().all(|&c| c == fence_char)
        {
            let mut t = s + fence_len;
            while t < bytes.len() && matches!(bytes[t], b' ' | b'\t') {
                t += 1;
            }
            if t == bytes.len() {
                return Some(t);
            }
            if bytes[t] == b'\n' {
                return Some(t + 1);
            }
        }
        line = match bytes[line..].iter().position(|&c| c == b'\n') {
            Some(offset) => line + offset + 1,
            None => bytes.len(),
        };
    }
}

/// ``(`+)[^`\n]*\1``: an inline code span, with the regex's backtracking over the opening run.
fn inline_code(bytes: &[u8], pos: usize) -> Option<usize> {
    let run = bytes[pos..].iter().take_while(|&&c| c == b'`').count();
    if run == 0 {
        return None;
    }
    let mut s = pos + run;
    while s < bytes.len() && !matches!(bytes[s], b'`' | b'\n') {
        s += 1;
    }
    if bytes[s..].len() >= run && bytes[s..s + run].iter().all(|&c| c == b'`') {
        return Some(s + run);
    }
    // A shorter opening run is followed by backticks, so it can only close on the run itself.
    let half = run / 2;
    (half >= 1).then_some(pos + 2 * half)
}

/// `^(?: {4}|\t)[^\n]*(?:\n|$)`: an indented code line.
fn indented_code(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if !at_line_start(bytes, pos) || !(text[pos..].starts_with("    ") || bytes[pos] == b'\t') {
        return None;
    }
    Some(line_end(bytes, pos, true))
}

fn line_end(bytes: &[u8], pos: usize, with_newline: bool) -> usize {
    match bytes[pos..].iter().position(|&c| c == b'\n') {
        Some(offset) => pos + offset + usize::from(with_newline),
        None => bytes.len(),
    }
}

/// `<(?:pre|code|script|style)\b[^>]*>.*?(?:</(?:pre|code|script|style)\s*>|\Z)`, case-insensitive.
fn raw_html_element(text: &str, pos: usize) -> Option<usize> {
    const NAMES: [&str; 4] = ["pre", "code", "script", "style"];
    let name = NAMES
        .iter()
        .find(|name| starts_with_ignore_case(text, pos + 1, name))?;
    let after = pos + 1 + name.len();
    if text[after..].chars().next().is_some_and(is_word_char) {
        return None;
    }
    let open_end = after + text[after..].find('>')? + 1;
    let mut search = open_end;
    while let Some(offset) = text[search..].find("</") {
        let start = search + offset;
        if let Some(name) = NAMES
            .iter()
            .find(|name| starts_with_ignore_case(text, start + 2, name))
        {
            let rest = &text[start + 2 + name.len()..];
            let trimmed = rest.trim_start_matches(is_space);
            if trimmed.starts_with('>') {
                return Some(text.len() - trimmed.len() + 1);
            }
        }
        search = start + 2;
    }
    Some(text.len())
}

/// Python's `\w`: alphanumerics and the underscore.
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `<[/!?A-Za-z](?:"[^"]*"|'[^']*'|[^'">])*>`: an HTML tag, quoted attributes included.
fn html_tag(bytes: &[u8], pos: usize) -> Option<usize> {
    if !bytes
        .get(pos + 1)
        .is_some_and(|c| matches!(c, b'/' | b'!' | b'?') || c.is_ascii_alphabetic())
    {
        return None;
    }
    let mut q = pos + 2;
    loop {
        match *bytes.get(q)? {
            b'>' => return Some(q + 1),
            quote @ (b'"' | b'\'') => {
                q += 1 + bytes[q + 1..].iter().position(|&c| c == quote)? + 1;
            }
            _ => q += 1,
        }
    }
}

/// `(?:https?://|mailto:|www\.)[^\s<>]+`, case-insensitive.
fn url(text: &str, pos: usize) -> Option<usize> {
    let prefix = ["https://", "http://", "mailto:", "www."]
        .into_iter()
        .find(|prefix| starts_with_ignore_case(text, pos, prefix))?;
    let start = pos + prefix.len();
    let len: usize = text[start..]
        .chars()
        .take_while(|&c| !is_space(c) && c != '<' && c != '>')
        .map(char::len_utf8)
        .sum();
    (len > 0).then_some(start + len)
}

/// `^[ \t]{0,3}\[[^\]\n]+\]:[^\n]*`: a link reference definition.
fn link_definition(bytes: &[u8], pos: usize) -> Option<usize> {
    if !at_line_start(bytes, pos) {
        return None;
    }
    let indent = bytes[pos..]
        .iter()
        .take(3)
        .take_while(|c| matches!(c, b' ' | b'\t'))
        .count();
    let open = pos + indent;
    if bytes.get(open) != Some(&b'[') {
        return None;
    }
    let close = open
        + 1
        + bytes[open + 1..]
            .iter()
            .position(|c| matches!(c, b']' | b'\n'))?;
    if close == open + 1 || bytes[close] != b']' || bytes.get(close + 1) != Some(&b':') {
        return None;
    }
    Some(line_end(bytes, close + 2, false))
}

/// `(?<!\\)\$\$.*?(?<!\\)\$\$`, `\\\[.*?\\\]` and `\\\(.*?\\\)`: delimited display or inline math.
fn delimited_math(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if text[pos..].starts_with("$$") && (pos == 0 || bytes[pos - 1] != b'\\') {
        let mut search = pos + 2;
        while let Some(offset) = text[search..].find("$$") {
            let close = search + offset;
            if bytes[close - 1] != b'\\' {
                return Some(close + 2);
            }
            search = close + 1;
        }
        return None;
    }
    for (open, close) in [("\\[", "\\]"), ("\\(", "\\)")] {
        if text[pos..].starts_with(open) {
            return text[pos + 2..]
                .find(close)
                .map(|offset| pos + 2 + offset + 2);
        }
    }
    None
}

/// The `PROTECTED` alternatives, tried in order at one position.
fn protected_at(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    fenced_code(text, pos)
        .or_else(|| inline_code(bytes, pos))
        .or_else(|| indented_code(text, pos))
        .or_else(|| {
            text[pos..].starts_with("<!--").then(|| {
                text[pos + 4..]
                    .find("-->")
                    .map_or(text.len(), |i| pos + 4 + i + 3)
            })
        })
        .or_else(|| {
            (bytes[pos] == b'<')
                .then(|| raw_html_element(text, pos))
                .flatten()
        })
        .or_else(|| (bytes[pos] == b'<').then(|| html_tag(bytes, pos)).flatten())
        .or_else(|| url(text, pos))
        .or_else(|| link_definition(bytes, pos))
        .or_else(|| delimited_math(text, pos))
}

/// `(?<![\\$])\$(?!\$)((?:\\.|[^$\\\n])*)(?<!\\)\$(?!\$)` at one position: the end of a complete
/// inline math span and its body.
fn inline_math(text: &str, pos: usize) -> Option<(usize, &str)> {
    let bytes = text.as_bytes();
    if bytes[pos] != b'$'
        || (pos > 0 && matches!(bytes[pos - 1], b'\\' | b'$'))
        || bytes.get(pos + 1) == Some(&b'$')
    {
        return None;
    }
    let mut q = pos + 1;
    loop {
        match *bytes.get(q)? {
            b'\\' => match text[q + 1..].chars().next() {
                Some(c) if c != '\n' => q += 1 + c.len_utf8(),
                _ => return None,
            },
            b'\n' => return None,
            b'$' => {
                return (bytes[q - 1] != b'\\' && bytes.get(q + 1) != Some(&b'$'))
                    .then(|| (q + 1, &text[pos + 1..q]));
            }
            _ => q += text[q..].chars().next().map_or(1, char::len_utf8),
        }
    }
}

/// Spans no repair may touch: code, HTML, URLs, link targets, delimited math, and complete
/// inline math spans (a literal dollar inside one is not a broken delimiter).
fn protected_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        match protected_at(text, pos) {
            Some(end) => {
                spans.push((pos, end));
                pos = end;
            }
            None => pos += text[pos..].chars().next().map_or(1, char::len_utf8),
        }
    }
    let bytes = text.as_bytes();
    let mut search = 0;
    while let Some(offset) = text[search..].find("](") {
        let start = search + offset;
        let mut pos = start + 2;
        let mut depth = 1;
        while pos < bytes.len() && bytes[pos] != b'\n' && depth > 0 {
            match bytes[pos] {
                b'\\' => {
                    pos += 2;
                    continue;
                }
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            pos += 1;
        }
        if depth == 0 {
            spans.push((start, pos));
        }
        search = start + 2;
    }
    let mut pos = 0;
    while pos < text.len() {
        match inline_math(text, pos) {
            Some((end, body)) => {
                if plausible_math(body) {
                    spans.push((pos, end));
                }
                pos = end;
            }
            None => pos += text[pos..].chars().next().map_or(1, char::len_utf8),
        }
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

/// `(?<![\\$])\\?\$(?!\$)` within `part`: dollar tokens as `(start, end, escaped)`.
fn dollar_tokens(part: &str) -> Vec<(usize, usize, bool)> {
    let bytes = part.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let free = i == 0 || !matches!(bytes[i - 1], b'\\' | b'$');
        if free
            && bytes[i] == b'\\'
            && bytes.get(i + 1) == Some(&b'$')
            && bytes.get(i + 2) != Some(&b'$')
        {
            tokens.push((i, i + 2, true));
            i += 2;
        } else if free && bytes[i] == b'$' && bytes.get(i + 1) != Some(&b'$') {
            tokens.push((i, i + 1, false));
            i += 1;
        } else {
            i += 1;
        }
    }
    tokens
}

/// `\s*\\begin\{([A-Za-z*]+)\}.*\\end\{\1\}\s*`: a whole LaTeX environment.
fn is_environment(body: &str) -> bool {
    let trimmed = strip(body);
    let Some(rest) = trimmed.strip_prefix("\\begin{") else {
        return false;
    };
    let name_len = rest
        .bytes()
        .take_while(|c| c.is_ascii_alphabetic() || *c == b'*')
        .count();
    if name_len == 0 || rest.as_bytes().get(name_len) != Some(&b'}') {
        return false;
    }
    let end = format!("\\end{{{}}}", &rest[..name_len]);
    rest[name_len + 1..].ends_with(&end)
}

/// `(?<!\w)[A-Z]{1,3}$`: a currency code such as `US` or `HK` right before an escaped dollar.
fn ends_with_currency_code(before: &str) -> bool {
    let before = before.strip_suffix('\n').unwrap_or(before);
    let run = before
        .bytes()
        .rev()
        .take_while(|c| c.is_ascii_uppercase())
        .count();
    (1..=3).contains(&run)
        && !before[..before.len() - run]
            .chars()
            .next_back()
            .is_some_and(is_word_char)
}

fn scan(text: &str, start: usize, end: usize, edits: &mut Vec<(usize, usize, String)>) {
    let part = &text[start..end];
    let tokens = dollar_tokens(part);
    let mut i = 0;
    while i + 1 < tokens.len() {
        let (left, right) = (tokens[i], tokens[i + 1]);
        let body = &part[left.1..right.0];
        let (escaped_left, escaped_right) = (left.2, right.2);
        if !escaped_left && !escaped_right {
            i += if plausible_math(body) { 2 } else { 1 };
            continue;
        }
        let numeric = NUMERIC_START.is_match(strip(body));
        let after = &part[right.1..];
        let ambiguous = (body.contains(['\n', '\r']) && !is_environment(body))
            || BLANK_LINE.is_match(body)
            || (escaped_left && ends_with_currency_code(&part[..left.0]))
            || (escaped_left && !escaped_right && numeric)
            || (numeric && NUMERIC_START.is_match(after.trim_start_matches([' ', '\t'])))
            || LETTERS.is_match(strip(body))
            || !plausible_math(body);
        if ambiguous {
            i += 1;
            continue;
        }
        edits.push((start + left.0, start + right.1, format!("${body}$")));
        i += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::fix_escaped_dollars;

    #[test]
    fn escaped_math_pairs_are_repaired_and_everything_else_is_kept() {
        // Cases checked against the reference `fix_escaped_dollars` of the LightOnOCR client.
        for (input, expected) in [
            (r"area \$x^2 + y\$ here", "area $x^2 + y$ here"),
            (r"\$\alpha\$ and \$\beta_1\$", r"$\alpha$ and $\beta_1$"),
            // Prices, currency codes and prose stay escaped.
            (r"costs \$5 and \$6", r"costs \$5 and \$6"),
            (r"US\$x\$ rate", r"US\$x\$ rate"),
            (r"\$hello world\$", r"\$hello world\$"),
            // Code, links and existing math are protected.
            (
                "`\\$x\\$` and\n```\n\\$y\\$\n```",
                "`\\$x\\$` and\n```\n\\$y\\$\n```",
            ),
            (
                r"[a](http://x.org/\$x\$) \$z\$",
                r"[a](http://x.org/\$x\$) $z$",
            ),
            (r"$$a \$b\$ c$$ and $p$", r"$$a \$b\$ c$$ and $p$"),
            ("<td>\\$x\\$</td>", "<td>$x$</td>"),
        ] {
            assert_eq!(fix_escaped_dollars(input), expected, "{input}");
        }
    }
}
