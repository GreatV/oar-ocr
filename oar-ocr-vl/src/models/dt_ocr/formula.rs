//! Structural validation precedes retry. Display-only repairs are atomic.
use regex::{Captures, Regex};

fn tokens() -> &'static Regex {
    re!(
        r"\\(?:(begin|end)\s*\{\s*([A-Za-z][\w*@-]*)\s*\}|[A-Za-z]+|[^\n])|\$\$|[{}$]|%[^\n]*|[×÷±∓≤≥≠∴∵−％]"
    )
}

fn close(token: &str) -> Option<&'static str> {
    match token {
        r"\[" => Some(r"\]"),
        r"\(" => Some(r"\)"),
        "$" => Some("$"),
        "$$" => Some("$$"),
        _ => None,
    }
}

fn delimiter(token: &str) -> bool {
    close(token).is_some() || matches!(token, r"\]" | r"\)")
}

fn text_command(t: &str) -> bool {
    matches!(
        t,
        r"\text"
            | r"\textnormal"
            | r"\textrm"
            | r"\textsf"
            | r"\texttt"
            | r"\textbf"
            | r"\textit"
            | r"\textup"
            | r"\textsl"
            | r"\textsc"
            | r"\mbox"
            | r"\hbox"
            | r"\operatorname"
    )
}

/// Outermost text arguments, with escaped braces and comments handled by the tokenizer.
pub(super) fn text_groups(s: &str) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut iter = tokens().find_iter(s);
    std::iter::from_fn(move || {
        let command = iter.find(|m| {
            (text_command(m.as_str()) || m.as_str().starts_with(r"\text"))
                && re!(r"^\s*\*?\s*\{").is_match(&s[m.end()..])
        })?;
        let mut depth = 0;
        for token in iter.by_ref() {
            match token.as_str() {
                "{" => depth += 1,
                "}" if depth == 1 => return Some(command.start()..token.end()),
                "}" => depth -= 1,
                _ => {}
            }
        }
        // An incomplete OCR result can leave the last text argument open.
        Some(command.start()..s.len())
    })
}

fn body(input: &str) -> &str {
    let s = input.trim();
    if let Some(first) = tokens().find(s).filter(|m| m.start() == 0)
        && let Some(right) = close(first.as_str())
    {
        let mut depth = 0;
        for m in tokens().find_iter(&s[first.end()..]) {
            match m.as_str() {
                "{" => depth += 1,
                "}" => depth -= 1,
                t if t == right && depth == 0 => {
                    if first.end() + m.end() == s.len() {
                        return s[first.end()..first.end() + m.start()].trim();
                    }
                    break;
                }
                _ => {}
            }
        }
    }
    let stripped = s
        .strip_prefix(r"\[")
        .or_else(|| s.strip_prefix(r"\("))
        .or_else(|| {
            tokens()
                .find_iter(s)
                .last()
                .filter(|m| m.end() == s.len() && matches!(m.as_str(), r"\]" | r"\)"))
                .map(|m| &s[..m.start()])
        });
    stripped.map(str::trim).filter(|s| valid(s)).unwrap_or(s)
}

pub(super) fn syntax_issue(input: &str) -> bool {
    !valid(body(input))
}

fn valid(s: &str) -> bool {
    let mut groups = Vec::new();
    let mut env = Vec::new();
    let mut pending = false;
    for c in tokens().captures_iter(s) {
        let t = &c[0];
        let text = groups.last().copied().unwrap_or(false);
        if delimiter(t) && !text {
            return false;
        }
        match t {
            "{" => groups.push(text || pending),
            "}" if groups.pop().is_none() => return false,
            r"\begin" | r"\end" => return false,
            _ => {}
        }
        let name = c.get(2).map(|m| m.as_str());
        match c.get(1).map(|m| m.as_str()) {
            Some("begin") => env.push(name),
            Some("end") if env.pop() != Some(name) => return false,
            _ => {}
        }
        pending = text_command(t);
    }
    !s.is_empty() && groups.is_empty() && env.is_empty()
}

pub(super) fn normalized(raw: &str) -> String {
    let mut groups = vec![];
    let mut pending = false;
    let s = tokens().replace_all(body(raw), |c: &Captures<'_>| {
        let t = &c[0];
        let text = groups.last().copied().unwrap_or(false);
        if t == "{" {
            groups.push(text || pending);
        } else if t == "}" {
            groups.pop();
        }
        pending = text_command(t);
        if text {
            return t.to_string();
        }
        match t {
            "×" => r"\times ",
            "÷" => r"\div ",
            "±" => r"\pm ",
            "∓" => r"\mp ",
            "≤" => r"\leq ",
            "≥" => r"\geq ",
            "≠" => r"\neq ",
            "∴" => r"\therefore ",
            "∵" => r"\because ",
            "−" => "-",
            "％" => r"\%",
            _ => t,
        }
        .to_string()
    });
    re!(r"(\\text\s*\{)([^{}]*)(\})")
        .replace_all(s.trim_end(), |c: &Captures<'_>| {
            if !re!(r"[\u3400-\u4dbf\u4e00-\u9fff]").is_match(&c[2]) {
                return c[0].to_owned();
            }
            format!(
                "{}{}{}",
                &c[1],
                re!(r"（([A-Za-z]+(?:/[A-Za-z]+)?)）").replace_all(&c[2], "($1)"),
                &c[3]
            )
        })
        .into_owned()
}

fn repair_tokens() -> &'static Regex {
    re!(r"(?s)\\(?:(begin|end)\s*\{\s*([a-zA-Z]+\*?)\s*\}|[a-zA-Z]+|.)|\$\$|[{}$%&]")
}
fn alignment(name: &str) -> bool {
    matches!(
        name.trim_end_matches('*'),
        "array"
            | "aligned"
            | "alignedat"
            | "align"
            | "gather"
            | "gathered"
            | "split"
            | "cases"
            | "matrix"
            | "pmatrix"
            | "bmatrix"
            | "Bmatrix"
            | "vmatrix"
            | "Vmatrix"
            | "smallmatrix"
    )
}

fn close_cells(s: &str) -> Option<String> {
    let mut balance = 0;
    let mut envs = vec![];
    for cap in repair_tokens().captures_iter(s) {
        match &cap[0] {
            "{" => balance += 1,
            "}" => balance -= 1,
            _ => {}
        }
        if cap.get(1).is_some() {
            envs.push(cap);
        }
    }
    if balance <= 0 {
        return Some(s.to_owned());
    }
    let [open, close] = envs.as_slice() else {
        return None;
    };
    let name = &open[2];
    let end = close.get(0)?.start();
    let mut start = open.get(0)?.end();
    if open.get(0)?.start() != 0
        || &open[1] != "begin"
        || &close[1] != "end"
        || name != &close[2]
        || !alignment(name)
        || !re!(r"^\s*(?:\\tag\*?\s*\{[^{}\\%]*\}\s*)*$").is_match(&s[close.get(0)?.end()..])
    {
        return None;
    }
    start += match name.trim_end_matches('*') {
        "array" => re!(r"^\s*\{[clr|\s]+\}").find(&s[start..end])?.end(),
        "alignedat" => re!(r"^\s*\{\s*\d+\s*\}").find(&s[start..end])?.end(),
        _ => 0,
    };
    let mut rows = vec![];
    let mut row = vec![];
    for m in repair_tokens()
        .find_iter(s)
        .filter(|m| matches!(m.as_str(), r"\\" | "&"))
    {
        if m.start() < start || m.start() >= end {
            continue;
        }
        row.push((start, m.start()));
        start = m.end();
        if m.as_str() == r"\\" {
            rows.push(std::mem::take(&mut row));
        }
    }
    if !row.is_empty() || !s[start..end].trim().is_empty() {
        row.push((start, end));
        rows.push(row);
    }
    if rows.len() < 2 || rows.iter().any(|r| r.len() != rows[0].len()) {
        return None;
    }
    let mut support = vec![0; rows[0].len()];
    let mut fixes = vec![];
    for row in rows {
        for (col, (i, j)) in row.into_iter().enumerate() {
            let cell = s[i..j].trim();
            let mut stack = vec![];
            for m in repair_tokens().find_iter(cell) {
                match m.as_str() {
                    "{" => stack.push(m.start()),
                    "}" => {
                        stack.pop()?;
                    }
                    _ => {}
                }
            }
            let leading = cell.strip_prefix('{').is_some_and(|s| !s.trim().is_empty());
            support[col] += usize::from(leading);
            if !stack.is_empty() {
                if stack != [0] || !leading || cell.ends_with(['^', '_', '\\']) {
                    return None;
                }
                fixes.push((i + s[i..j].trim_end().len(), col));
            }
        }
    }
    if fixes.is_empty() || fixes.iter().any(|&(_, col)| support[col] < 2) {
        return None;
    }
    let mut result = s.to_string();
    for (pos, _) in fixes.into_iter().rev() {
        result.insert(pos, '}');
    }
    Some(result)
}

// A paired sizing command must stay within one group and one alignment cell.
fn orphan(s: &str) -> Option<Option<std::ops::Range<usize>>> {
    let mut scopes = vec![("root", vec![])];
    let mut missing = Vec::new();
    for c in repair_tokens().captures_iter(s) {
        let t = &c[0];
        if delimiter(t) {
            return None;
        }
        let name = c.get(2).map_or("{", |m| m.as_str());
        let env = c.get(1).map(|m| m.as_str());
        if t == "{" || env == Some("begin") {
            scopes.push((name, vec![]));
            continue;
        }
        let (scope, left) = scopes.last_mut()?;
        if t == "}" || env == Some("end") {
            if *scope != name {
                return None;
            }
            missing.append(left);
            scopes.pop();
        } else if matches!(t, r"\\" | "&") && alignment(scope) {
            missing.append(left);
        } else if t == r"\left" {
            left.push(c.get(0)?.range());
        } else if t == r"\right" && left.pop().is_none() {
            missing.push(c.get(0)?.range());
        }
    }
    if scopes.len() != 1 {
        return None;
    }
    missing.append(&mut scopes.pop()?.1);
    let visible_delimiter = re!(
        r"^\s*(?:[()\[\]|/<>]|\\[{}|]|\\(?:langle|rangle|lceil|rceil|lfloor|rfloor|vert|Vert|lvert|rvert|lVert|rVert)\b)"
    );
    match missing.as_slice() {
        [] => Some(None),
        [m] if visible_delimiter.is_match(&s[m.end..]) => Some(Some(m.clone())),
        _ => None,
    }
}

fn repaired(s: &str) -> Option<String> {
    if s.is_empty()
        || s.chars().count() > 65536
        || repair_tokens().find_iter(s).any(|m| {
            matches!(
                m.as_str(),
                "%" | r"\verb"
                    | r"\def"
                    | r"\newcommand"
                    | r"\let"
                    | r"\catcode"
                    | r"\middle"
                    | r"\begin"
                    | r"\end"
                    | r"\multicolumn"
                    | r"\intertext"
                    | r"\cr"
                    | r"\over"
            )
        })
    {
        return None;
    }
    let mut inner = s;
    let mut suffix = "";
    if [r"\[", r"\(", "$"].iter().any(|t| s.starts_with(t))
        && let Some(tag) = re!(r"(?:\s*\\tag\*?\s*\{[^{}\\%]*\})+\s*$").find(s)
    {
        suffix = tag.as_str();
        inner = s[..tag.start()].trim_end();
    }
    for layer in 0..=4 {
        let mut math = repair_tokens()
            .find_iter(inner)
            .filter(|m| delimiter(m.as_str()));
        let Some(first) = math.next().filter(|m| m.start() == 0) else {
            break;
        };
        let Some(right) = close(first.as_str()) else {
            break;
        };
        let last = math.find(|m| m.as_str() == first.as_str() || m.as_str() == right)?;
        if layer == 4 || last.end() != inner.len() {
            return None;
        }
        inner = inner[first.end()..last.start()].trim();
        if inner.is_empty() {
            return None;
        }
    }
    let mut out = close_cells(inner)?;
    if let Some(range) = orphan(&out)? {
        out.replace_range(range, "");
    }
    out.push_str(suffix);
    if out == s || out.trim().is_empty() || orphan(&out)?.is_some() {
        return None;
    }
    Some(out)
}

pub(super) fn display(raw: &str, inline: bool) -> String {
    let mut s = normalized(raw);
    if !inline && let Some(new) = repaired(&s) {
        s = new;
    }
    if s.is_empty() {
        s
    } else {
        format!("$$\n{s}\n$$")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_groups_escapes_comments_and_environments() {
        for value in [
            r"\[a\]",
            r"\(a",
            r"a\)",
            r"$\text{a {$b$}}\$$",
            "x% }\n",
            r"\begin{align*}x\end{align*}",
        ] {
            assert!(!syntax_issue(value), "{value}");
        }
        for value in [
            "",
            r"\[x$y$\]",
            r"{x",
            r"x}",
            r"\begin{x}\end{y}",
            r"\end",
            r"$x$ $y$",
        ] {
            assert!(syntax_issue(value), "{value}");
        }
        assert_eq!(
            normalized(r"\[a×b≤\text{长（m）×宽}\]"),
            r"a\times b\leq \text{长(m)×宽}"
        );
    }
    #[test]
    fn repairs_are_atomic_and_require_column_support() {
        assert_eq!(
            repaired(r"$\left(x$ \tag{2}").as_deref(),
            Some(r"(x \tag{2}")
        );
        assert_eq!(
            repaired(r"\begin{array}{cc}{a & b\\{c} & d\end{array}").as_deref(),
            Some(r"\begin{array}{cc}{a} & b\\{c} & d\end{array}")
        );
        for s in [
            r"\begin{array}{cc}{a & b\\c & d\end{array}",
            r"$\left.x$",
            r"$\left(\left(x$",
            r"$x%$",
            r"\left(x\right)",
        ] {
            assert_eq!(repaired(s), None, "{s}");
        }
    }
}
