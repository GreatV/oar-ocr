//! Page-level refinements. Operate on Markdown only, never on recognition results.
use super::{
    code, formula,
    region::{grid, label, paragraphs, raw},
    table,
};
use crate::LayoutElement;
use regex::{Captures, Regex};

fn tables() -> &'static Regex {
    re!(r"(?s)<table>.*?</table>")
}
fn rows() -> &'static Regex {
    re!(r"(?s)<tr>(.*?)</tr>")
}
fn cells() -> &'static Regex {
    re!(r"(?s)(<td\b[^>]*>)(.*?)(</td>)")
}
fn display() -> &'static Regex {
    re!(r"\$\$([^$]*)\$\$")
}
fn values(row: &str) -> Vec<&str> {
    cells()
        .captures_iter(row)
        .map(|c| c.get(2).unwrap().as_str())
        .collect()
}
fn matrix(s: &str) -> Vec<Vec<&str>> {
    rows()
        .captures_iter(s)
        .map(|c| values(c.get(1).unwrap().as_str()))
        .collect()
}

fn restore(mut md: String, layout: &[&LayoutElement]) -> String {
    let mut missing = vec![];
    for e in layout {
        let text = raw(e);
        if label(e) != "header" {
            if missing.len() == 1
                && label(e) == "paragraph_title"
                && !text.is_empty()
                && md.starts_with(&format!("## {}", text.trim_start_matches(['#', ' '])))
            {
                md = format!("{}\n\n{md}", missing[0]);
            }
            break;
        }
        if re!(r"(?i)\.(?:pdf|docx?|pptx?)\b").is_match(text) && !md.contains(text) {
            missing.push(text);
        }
    }
    let has_display = layout.iter().any(|e| label(e) == "display_formula");
    for e in layout {
        let s = raw(e);
        if has_display
            && label(e) == "paragraph_title"
            && re!(r"^(?:[A-Z]{1,3}[,\s]+){4,}[A-Z]{1,3}\.?$").is_match(s)
        {
            let title = format!("## {}", paragraphs(s));
            let block = format!("$$\n{}\n$$", s.split_whitespace().collect::<String>());
            let padded =
                format!("\n{md}\n").replace(&format!("\n{title}\n"), &format!("\n{block}\n"));
            md = padded
                .strip_prefix('\n')
                .and_then(|s| s.strip_suffix('\n'))
                .expect("title replacement preserves the surrounding newlines")
                .to_owned();
        }
    }
    for e in layout {
        let s = raw(e);
        if label(e) == "inline_formula"
            && ((s.starts_with(r"\(") && s.ends_with(r"\)"))
                || (s.starts_with(r"\[") && s.ends_with(r"\]")))
        {
            let body = formula::normalized(s);
            let block = format!("$$\n{body}\n$$");
            if !body.is_empty()
                && !body.contains('$')
                && !body.contains(r"\begin")
                && !body.contains(r"\tag")
                && md.matches(&block).count() == 1
            {
                md = md.replace(&block, &format!("${body}$"));
            }
        }
    }
    md
}

fn complete(fragment: &str) -> bool {
    if re!(r"^(?:[=<>+*/]|\\(?:div|times|leq|geq|quad|qquad)\b)").is_match(fragment) {
        return false;
    }
    let mut depth = 0;
    for (i, c) in fragment.char_indices() {
        if fragment[..i].ends_with('\\') {
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
        }
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

fn chinese_lead(cap: &Captures<'_>) -> String {
    let s = cap[1].trim();
    let text = re!(r"\\text\s*\{([^{}]*[一-鿿][^{}]*)\}");
    let lead =
        re!(r"^(?:若|即|则|当|设|如果|因为|所以|因此|故|于是|由此可得|可得|[^{}]{1,30}[：:])$");
    if s.contains(r"\begin")
        || s.contains(r"\tag")
        || !text
            .captures(s)
            .is_some_and(|c| c.get(0).unwrap().start() == 0 && lead.is_match(c[1].trim()))
    {
        return cap[0].to_owned();
    }
    let mut parts = vec![];
    let mut cursor = 0;
    let mut math = false;
    for c in text.captures_iter(s) {
        let m = c.get(0).unwrap();
        let fragment = s[cursor..m.start()].trim();
        if !fragment.is_empty() {
            if !complete(fragment) {
                return cap[0].to_owned();
            }
            math = true;
            parts.push(format!("${fragment}$"));
        }
        parts.push(c[1].trim().to_owned());
        cursor = m.end();
    }
    let tail = s[cursor..].trim();
    if !tail.is_empty() && complete(tail) {
        parts.push(format!("${tail}$"));
    } else if !tail.is_empty() || !math {
        return cap[0].to_owned();
    }
    parts.join(" ")
}

fn contents(s: &str) -> String {
    let rows: Vec<_> = rows()
        .captures_iter(s)
        .map(|c| c.get(1).unwrap().as_str())
        .collect();
    if rows.len() < 4 || rows.iter().any(|r| !re!(r"^<td>[^<>]+</td>$").is_match(r)) {
        return s.to_owned();
    }
    let entry = re!(r"^<td>(.+?)(\.{2,}|…+)\s*([A-Z]?\d{1,4})</td>$");
    let count = rows.iter().filter(|r| entry.is_match(r)).count();
    if count < 3 || count * 100 < rows.len() * 45 {
        return s.to_owned();
    }
    let mut out = String::from("<table>");
    for r in rows {
        let row = if let Some(c) = entry.captures(r) {
            format!("<td>{}{}</td><td>{}</td>", &c[1], &c[2], &c[3])
        } else {
            r.replace("<td>", r#"<td colspan="2">"#)
        };
        out.push_str(&format!("<tr>{row}</tr>"));
    }
    out + "</table>"
}

fn arrays_and_titles(s: &str) -> String {
    let data = matrix(s);
    let width = data.iter().map(Vec::len).max().unwrap_or(0);
    if !s.contains("span=")
        && (2..=10).contains(&data.len())
        && (2..=10).contains(&width)
        && data
            .iter()
            .all(|row| row.len() == width && row.iter().all(|v| re!(r"^\$[^$&]+\$$").is_match(v)))
    {
        let body = data
            .iter()
            .map(|row| {
                row.iter()
                    .map(|c| &c[1..c.len() - 1])
                    .collect::<Vec<_>>()
                    .join(" & ")
            })
            .collect::<Vec<_>>()
            .join(r" \\ ");
        return format!(
            "$$\n\\begin{{array}}{{{}}} {body} \\end{{array}}\n$$",
            "c".repeat(width)
        );
    }
    let span = format!(r#"<td colspan="{width}">"#);
    if data.len() < 6
        || width < 4
        || !rows().captures_iter(s).any(|c| {
            c[1].strip_prefix(&span)
                .and_then(|v| v.strip_suffix("</td>"))
                .is_some_and(|v| !v.is_empty() && !v.contains(['<', '>']))
        })
    {
        return s.to_string();
    }
    rows()
        .replace_all(s, |c: &Captures<'_>| {
            let row = values(&c[1]);
            if row.len() == width
                && row[1..].iter().all(|v| v.is_empty())
                && !c[1].contains("span=")
                && row[0].chars().count() <= 20
                && re!(r"[一-鿿]").is_match(row[0])
            {
                format!("<tr>{span}{}</td></tr>", row[0])
            } else {
                c[0].to_string()
            }
        })
        .into_owned()
}

fn format_table(s: &str) -> String {
    if !rows().is_match(s)
        || s[7..].contains("<table>")
        || !rows().replace_all(&s[7..s.len() - 8], "").trim().is_empty()
        || rows()
            .captures_iter(s)
            .any(|c| !cells().replace_all(&c[1], "").trim().is_empty())
    {
        return s.to_owned();
    }
    let s = contents(s);
    let s = re!(r"_{1,3}([▲△])_{1,3}").replace_all(&s, |c: &Captures<'_>| {
        let m = c.get(0).unwrap();
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if s[..m.start()].ends_with(word)
            || s[..m.start()].ends_with('\\')
            || s[m.end()..].starts_with(word)
        {
            c[0].to_string()
        } else {
            format!("____{}____", &c[1])
        }
    });
    let s = re!(r"<td>(?:√是\s*□否|□是\s*√否)</td>").replace_all(&s, |c: &Captures<'_>| {
        c[0].replace('√', r"$\surd$").replace('□', r"$\square$")
    });
    let s = re!(r"\s*[(（]\s*[)）]\s*").replace_all(&s, |c: &Captures<'_>| {
        let m = c.get(0).unwrap();
        let is_cjk = |ch| ('一'..='鿿').contains(&ch);
        if s[..m.start()].ends_with(is_cjk) && s[m.end()..].starts_with(is_cjk) {
            " ( ) ".to_owned()
        } else {
            m.as_str().to_owned()
        }
    });
    let s = cells().replace_all(&s, |c: &Captures<'_>| {
        let value = &c[2];
        if value.contains(r"\(")
            && value.contains(['<', '>'])
            && !re!(r"</?[a-zA-Z]+[ />]").is_match(value)
        {
            format!("{}{}{}", &c[1], table::inline_math(value), &c[3])
        } else {
            c[0].to_owned()
        }
    });
    let stat = re!(r"(<td>[-+]?\d+\.\d+)\s+(\([-+]?\d+\.\d+\)</td>)");
    let s = if stat.find_iter(&s).count() * 3 >= cells().find_iter(&s).count() {
        stat.replace_all(&s, "$1$2")
    } else {
        s
    };
    let s = cells().replace_all(&s, |c: &Captures<'_>| {
        let body = c[2].trim();
        if body.starts_with(['•', '●', '·']) && !body.contains(['<', '>']) {
            let items: Vec<_> = body
                .split(['•', '●', '·'])
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .collect();
            if items.len() >= 2 && items.iter().all(|v| v.chars().count() >= 4) {
                return format!(
                    "{}<ul><li>{}</li></ul>{}",
                    &c[1],
                    items.join("</li><li>"),
                    &c[3]
                );
            }
        }
        c[0].to_owned()
    });
    let s = arrays_and_titles(&s);
    re!(r"(<td>[-+]?\d+(?:\.\d+)?)[–—](\d+(?:\.\d+)?%?</td>)")
        .replace_all(&s, "$1-$2")
        .into_owned()
}

fn valuation(md: String) -> String {
    let spans: Vec<_> = tables().find_iter(&md).collect();
    let [a, b] = spans.as_slice() else {
        return md;
    };
    if !md[a.end()..b.start()].trim().is_empty() {
        return md;
    }
    let (first, second) = (matrix(a.as_str()), matrix(b.as_str()));
    if !(2..=12).contains(&first.len()) || !(2..=3).contains(&second.len()) {
        return md;
    }
    let n = first[0].len();
    if n < 4
        || first.iter().chain(&second).any(|row| row.len() != n)
        || first[0][1..] != second[0][1..]
        || !first[0][1..]
            .iter()
            .all(|v| re!(r"^20\d\d[AE]$").is_match(v))
        || !first[0][1..].iter().any(|v| v.ends_with('E'))
        || !second[1..]
            .iter()
            .all(|r| re!(r"^[A-Z]/[A-Z]+$").is_match(r[0]))
    {
        return md;
    }
    format!(
        "{}<tr><td colspan=\"{n}\"></td></tr>{}",
        &md[..a.end() - 8],
        &md[b.start() + 7..]
    )
}

fn arithmetic(mut md: String, layout: &[&LayoutElement], size: (u32, u32)) -> String {
    let mut changed = false;
    let hits: Vec<_> = layout
        .iter()
        .map(|e| {
            if label(e) != "display_formula" {
                return None;
            }
            let value = raw(e).strip_prefix(r"\[")?.strip_suffix(r"\]")?.trim();
            let [x, y, r, b] = grid(e, size);
            (r > x
                && b > y
                && re!(r"^(?:\d+\. )?[\d\s.]+(?:[+\-]|\\div|\\times)[\d\s.]+=$").is_match(value))
            .then_some((y + b, x, b - y, value))
        })
        .collect();
    for run in hits.split(Option::is_none).filter(|r| r.len() >= 6) {
        let mut sorted: Vec<_> = run.iter().flatten().copied().collect();
        sorted.sort_by_key(|t| t.0);
        let mut rows: Vec<Vec<(i32, i32, i32, &str)>> = vec![];
        for item in sorted {
            if rows
                .last()
                .is_none_or(|r| (item.0 - r[0].0) * 10 > item.2 * 9)
            {
                rows.push(vec![]);
            }
            rows.last_mut().unwrap().push(item);
        }
        let width = rows[0].len();
        if rows.len() < 3 || !(2..=5).contains(&width) || rows.iter().any(|r| r.len() != width) {
            continue;
        }
        for r in &mut rows {
            r.sort_by_key(|t| t.1);
        }
        if (0..width).any(|i| {
            let xs = rows.iter().map(|r| r[i].1);
            xs.clone().max().unwrap() - xs.min().unwrap() > 35
        }) {
            continue;
        }
        let before = run
            .iter()
            .flatten()
            .map(|t| format!("$$\n{}\n$$", t.3))
            .collect::<Vec<_>>()
            .join("\n\n");
        if md.matches(&before).count() != 1 {
            continue;
        }
        let after = rows
            .iter()
            .map(|r| {
                format!(
                    "$$\n{}\n$$",
                    r.iter().map(|t| t.3).collect::<Vec<_>>().join(r" \qquad ")
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        md = md.replace(&before, &after);
        changed = true;
    }
    if !changed {
        return md;
    }
    re!(r"\$\$\n([0-9 .\\a-z+\-]+?=) \\qquad ([0-9 .\\a-z+\-]+?=)\n\$\$")
        .replace_all(&md, |c: &Captures<'_>| {
            format!(
                "$$\n\\begin{{array}}{{cc}} {} & {} \\end{{array}}\n$$",
                &c[1], &c[2]
            )
        })
        .into_owned()
}

fn answers(md: &str) -> String {
    let pattern = re!(r"(?m)^(\d+\.) +(a .+? b .+)$");
    if !md.contains(r"\textcircled{") || pattern.find_iter(md).count() < 4 {
        return md.to_owned();
    }
    pattern
        .replace_all(md, |c: &Captures<'_>| {
            let body = &c[2];
            let labels: Vec<_> = re!(r"(?:^| )([abcd]) ").captures_iter(body).collect();
            let keys = labels.iter().map(|m| &m[1]).collect::<String>();
            if !matches!(keys.as_str(), "ab" | "abc" | "abcd") {
                return c[0].to_owned();
            }
            let mut out = vec![];
            for (i, key) in labels.iter().enumerate() {
                let end = labels
                    .get(i + 1)
                    .map_or(body.len(), |m| m.get(0).unwrap().start());
                let mut v = &body[key.get(0).unwrap().end()..end];
                if re!(r"^\\\([^$]+\\\)$").is_match(v) {
                    v = v[2..v.len() - 2].trim();
                } else if !re!(r"^[-+]?[\d.,]+$").is_match(v) {
                    return c[0].to_owned();
                }
                out.push(format!(r"\textcircled{{{}}} {v}", &key[1]));
            }
            format!("{}\n\n$$\n{}\n$$", &c[1], out.join(r"\quad "))
        })
        .into_owned()
}

fn english_tail(c: &Captures<'_>) -> String {
    let Some(a) = re!(
        r"^(.+?)\s*\\q?quad\s*\\text\s*\{\s*((?:[A-Za-z]+\s+){3,}[A-Za-z]+)\s*\}\s*(\w+)([.,]?)$"
    )
    .captures(c[1].trim()) else {
        return c[0].to_owned();
    };
    if a[1].contains(r"\begin") || a[1].matches('{').count() != a[1].matches('}').count() {
        return c[0].to_owned();
    }
    format!(
        "$$\n{}\n$$\n\n{} ${}${}",
        &a[1],
        a[2].split_whitespace().collect::<Vec<_>>().join(" "),
        &a[3],
        &a[4]
    )
}

fn scripts(s: &str) -> String {
    re!(r"([a-zA-Z0-9)])([₀-₉]+|[⁰¹²³⁴-⁹]+)")
        .replace_all(s, |c: &Captures<'_>| {
            if s[c.get(0).unwrap().end()..]
                .starts_with(|ch| "₀₁₂₃₄₅₆₇₈₉₊₋⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻".contains(ch))
            {
                return c[0].to_owned();
            }
            let sub = "₀₁₂₃₄₅₆₇₈₉";
            let (op, digits) = if sub.contains(c[2].chars().next().unwrap()) {
                ('_', sub)
            } else {
                ('^', "⁰¹²³⁴⁵⁶⁷⁸⁹")
            };
            let n = c[2]
                .chars()
                .map(|ch| digits.chars().position(|v| v == ch).unwrap().to_string())
                .collect::<String>();
            format!(r"{}\({{}}{op}{{{n}}}\)", &c[1])
        })
        .into_owned()
}

fn math_spans(md: &str) -> impl Iterator<Item = regex::Match<'_>> {
    let pattern = re!(r"(?s)\$\$.*?\$\$|\\\(.*?\\\)|\$[^$\n]+\$");
    let mut pos = 0;
    std::iter::from_fn(move || {
        loop {
            let m = pattern.find_at(md, pos)?;
            let span = m.as_str();
            if span.starts_with('$')
                && !span.starts_with("$$")
                && (md[..m.start()].ends_with(['\\', '$'])
                    || span.ends_with(r"\$")
                    || md[m.end()..].starts_with('$'))
            {
                // The rejected span can contain a valid opener, including its last dollar.
                pos = m.start() + 1;
                continue;
            }
            pos = m.end();
            return Some(m);
        }
    })
}

fn safe_scripts(md: &str) -> String {
    fn outside_math(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut start = 0;
        for m in math_spans(text) {
            out.push_str(&scripts(&text[start..m.start()]));
            out.push_str(m.as_str());
            start = m.end();
        }
        out + &scripts(&text[start..])
    }

    // Table cells keep their original scripts, but math primes still apply.
    let mut out = String::new();
    let mut start = 0;
    for table in tables().find_iter(md) {
        out.push_str(&outside_math(&md[start..table.start()]));
        out.push_str(table.as_str());
        start = table.end();
    }
    out + &outside_math(&md[start..])
}

fn math_primes(md: String) -> String {
    if !md.contains('\'') {
        return md;
    }
    let mut out = String::with_capacity(md.len());
    let mut start = 0;
    for m in math_spans(&md) {
        out.push_str(&md[start..m.start()]);
        out.push_str(&table::primes(m.as_str(), false));
        start = m.end();
    }
    out + &md[start..]
}

pub(super) fn apply(md: String, layout: &[&LayoutElement], size: (u32, u32)) -> String {
    code::protect_page(md, |prose| apply_prose(prose, layout, size))
}

fn apply_prose(md: String, layout: &[&LayoutElement], size: (u32, u32)) -> String {
    let md = restore(md, layout);
    let md = display().replace_all(&md, chinese_lead);
    let md = re!(r"\$\$\s*(\d+(?:\.\d+)*\.)\s*\$([^$\n]+)\$\s*\$\$")
        .replace_all(&md, |c: &Captures<'_>| {
            format!("{}\n\n$$\n{}\n$$", &c[1], &c[2])
        });
    let md = re!(r"\\tag\{\(mod\s*\\\((\w+)\\\)\)\.\}").replace_all(&md, r"\pmod{$1}.");
    let md = tables().replace_all(&md, |c: &Captures<'_>| format_table(&c[0]));
    let mut md = arithmetic(md.into_owned(), layout, size);
    if re!(
        r"\\Delta\s*[A-Z]\s*[A-Z]\s*[A-Z]\s*\\(?:sim|cong)\s*\\Delta\b|(?:\\triangle|△)\s*[A-Z]{3}"
    )
    .is_match(&md)
    {
        md = display()
            .replace_all(&md, |c: &Captures<'_>| {
                re!(r"\\Delta(\s*[A-Z]\s*[A-Z]\s*[A-Z]\b)")
                    .replace_all(&c[0], r"\triangle$1")
                    .into_owned()
            })
            .into_owned();
    }
    let md = answers(&md);
    let md = display().replace_all(&md, english_tail);
    let md = tables().replace_all(&md, |c: &Captures<'_>| {
        let t = re!(r"<td>([↑↓]{1,3})</td>").replace_all(&c[0], |a: &Captures<'_>| {
            format!(
                "<td>${}$</td>",
                a[1].chars()
                    .map(|v| if v == '↑' {
                        r"\uparrow"
                    } else {
                        r"\downarrow"
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        });
        re!(r"([一-鿿])([A-Za-z](?:_\{?\d\}?)?/[A-Za-z]{1,3}</td>)")
            .replace_all(&t, "$1 $2")
            .into_owned()
    });
    valuation(math_primes(safe_scripts(&md)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_cjk_blanks_share_a_neighbor() {
        assert_eq!(
            format_table(
                "<table><tr><td>甲（）乙（）丙</td><td>甲 ( ) 乙()A（）丙</td></tr></table>"
            ),
            "<table><tr><td>甲 ( ) 乙 ( ) 丙</td><td>甲 ( ) 乙()A（）丙</td></tr></table>"
        );
    }

    #[test]
    fn escaped_prices_are_prose_even_before_real_math() {
        assert_eq!(
            apply(
                r"Cost is \$5 and f'(x) and H₂O costs \$10, see $g'(x²)$".into(),
                &[],
                (1, 1)
            ),
            r"Cost is \$5 and f'(x) and H\({}_{2}\)O costs \$10, see $g^{\prime}(x²)$"
        );
        assert_eq!(
            apply(r"$ f'(x) H₂O \$5".into(), &[], (1, 1)),
            r"$ f'(x) H\({}_{2}\)O \$5"
        );
    }

    #[test]
    fn math_primes_skip_only_latex_text_groups() {
        for (input, expected) in [
            (r"$\text{for } f'(x)$", r"$\text{for } f^{\prime}(x)$"),
            (r"$\text{f'(x)} + g'(x)$", r"$\text{f'(x)} + g^{\prime}(x)$"),
            (
                r"\(f'(x) + \mbox{g'(x)} + \hbox{h'(x)}\)",
                r"\(f^{\prime}(x) + \mbox{g'(x)} + \hbox{h'(x)}\)",
            ),
            (
                r"$$\operatorname* {f'(x)} + \frac{\textsf{g'(x)}}{h''(x)}$$",
                r"$$\operatorname* {f'(x)} + \frac{\textsf{g'(x)}}{h^{\prime \prime}(x)}$$",
            ),
            (
                r"$\text{例 \} {\textbf{f'(x)}} g'(x) \{} + h'(x)$",
                r"$\text{例 \} {\textbf{f'(x)}} g'(x) \{} + h^{\prime}(x)$",
            ),
            (
                "$$\\textmd{f'(x) % }\ng'(x)} + h'(x)$$",
                "$$\\textmd{f'(x) % }\ng'(x)} + h^{\\prime}(x)$$",
            ),
            (
                r"$\text{unfinished f'(x)$ and $g'(x)$",
                r"$\text{unfinished f'(x)$ and $g^{\prime}(x)$",
            ),
        ] {
            assert_eq!(apply(input.into(), &[], (1, 1)), expected);
        }
    }

    #[test]
    fn stray_dollars_do_not_steal_display_delimiters() {
        assert_eq!(
            apply(r"$ f'(x) H₂O $$g'(x²)$$".into(), &[], (1, 1)),
            r"$ f'(x) H\({}_{2}\)O $$g^{\prime}(x²)$$"
        );
        assert_eq!(
            apply(r"$$ f'(x) H₂O $".into(), &[], (1, 1)),
            r"$$ f'(x) H\({}_{2}\)O $"
        );
    }

    #[test]
    fn symbol_lists_preserve_outer_newlines() {
        let title = LayoutElement::new(
            crate::BoundingBox::from_coords(0., 0., 100., 10.),
            crate::LayoutElementType::Text,
            1.,
        )
        .with_label("paragraph_title")
        .with_text("A B C D E");
        let formula = title.clone().with_label("display_formula").with_text("x");
        assert_eq!(
            restore("\n\n## A B C D E\n\n".into(), &[&title, &formula]),
            "\n\n$$\nABCDE\n$$\n\n"
        );
    }

    #[test]
    fn cell_body_formatting_preserves_identical_attribute_text() {
        let input = r#"<table><tr><td title="\(x<2\)">\(x<2\)</td><td>1.2 (3.4)</td><td title="•first•second">•first•second</td></tr></table>"#;
        assert_eq!(
            format_table(input),
            r#"<table><tr><td title="\(x<2\)">$x<2$</td><td>1.2(3.4)</td><td title="•first•second"><ul><li>first</li><li>second</li></ul></td></tr></table>"#
        );
    }

    #[test]
    fn code_is_literal_during_display_math_and_table_rewrites() {
        let math = r"$$\text{若}x=1\text{则}y=2$$";
        let html = table::to_html("<fcel>$x$<fcel>$y$<nl><fcel>$z$<fcel>$w$");
        let literal =
            format!("```latex\n{math}\n```\n\n~~~html\n{html}\n~~~\n\n`{math}` ```a ` {html}```");
        let input = format!("{literal}\n\n{math}\n\n{html}");
        assert_eq!(
            apply(input, &[], (1, 1)),
            format!("{literal}\n\n若 $x=1$ 则 $y=2$\n\n{}", format_table(&html))
        );
        let unclosed = format!("```latex\n{math}\n{html}");
        assert_eq!(apply(unclosed.clone(), &[], (1, 1)), unclosed);
    }

    #[test]
    fn restore_counts_only_unprotected_copies_of_formulas_and_titles() {
        let block = |label: &str, value: &str| {
            LayoutElement::new(
                crate::BoundingBox::from_coords(0., 0., 100., 10.),
                crate::LayoutElementType::from_label(label),
                1.,
            )
            .with_label(label)
            .with_text(value)
        };
        let title = block("paragraph_title", "A B C D E");
        let display = block("display_formula", "z");
        let inline = block("inline_formula", r"\(x\)");
        let example = "## A B C D E\n\n$$\nx\n$$";
        let literal = format!("\u{e000}\u{e001}\n```md\n{example}\n```");
        assert_eq!(
            apply(
                format!("{literal}\n\n{example}"),
                &[&title, &display, &inline],
                (100, 100)
            ),
            format!("{literal}\n\n$$\nABCDE\n$$\n\n$x$")
        );
    }

    #[test]
    fn page_predicates_ignore_code_but_share_evidence_across_prose() {
        let triangle = r"$$\Delta ABC$$";
        let answers = "1. a 1 b 2\n2. a 3 b 4\n3. a 5 b 6\n4. a 7 b 8";
        let cues = r"\triangle XYZ \textcircled{a}";
        let hidden = format!("`{cues}`\n\n{triangle}\n\n{answers}");
        assert_eq!(apply(hidden.clone(), &[], (1, 1)), hidden);
        let code = format!("```\n{triangle}\n{answers}\n```");
        let visible = format!("{cues}\n\n{code}\n\n{triangle}\n\n{answers}");
        let result = apply(visible, &[], (1, 1));
        assert!(result.contains(&code));
        assert!(result.contains(r"$$\triangle ABC$$"));
        assert_eq!(result.matches(r"\textcircled{b}").count(), 4);
        let few = format!("{cues}\n\n{code}\n\n1. a 1 b 2");
        assert_eq!(apply(few.clone(), &[], (1, 1)), few);
    }

    #[test]
    fn inline_code_requires_matching_backtick_runs() {
        for code in ["`$f'(x)$`", "``a ` $f'(x)$ H₂O ``", "`a `` H₂O $f'(x)$`"] {
            let input = format!("{code} H₂O $g'(x)$");
            assert_eq!(
                apply(input, &[], (1, 1)),
                format!(r"{code} H\({{}}_{{2}}\)O $g^{{\prime}}(x)$")
            );
        }
        assert_eq!(
            apply("`unclosed $g'(x)$".into(), &[], (1, 1)),
            "`unclosed $g^{\\prime}(x)$"
        );
    }

    #[test]
    fn code_fences_protect_math_and_scripts_without_hiding_table_math() {
        for code in [
            "```\n$f'(x)$\n```",
            "````md\n```\n$f'(x)$ H₂O\n`````",
            "~~~tex\n` $f'(x)$ H₂O\n~~~",
        ] {
            let table = "<table><tr><td>$g'(x)$ H₂O</td></tr></table>";
            let input = format!("{code}\n\n{table}\n\n$h'(x)$");
            assert_eq!(
                apply(input, &[], (1, 1)),
                format!(
                    "{code}\n\n<table><tr><td>$g^{{\\prime}}(x)$ H₂O</td></tr></table>\n\n$h^{{\\prime}}(x)$"
                )
            );
        }
    }

    #[test]
    fn math_and_protected_spans() {
        let md = "H₂O x² Fe³⁺ \x60x²\x60 $f'(x²)$\n\n$$\n\\text{若}x=1\\text{则}y=2\n$$";
        assert_eq!(
            apply(md.into(), &[], (1, 1)),
            "H\\({}_{2}\\)O x\\({}^{2}\\) Fe³⁺ \x60x²\x60 $f^{\\prime}(x²)$\n\n若 $x=1$ 则 $y=2$"
        );
    }
    #[test]
    fn arithmetic_uses_geometry_and_requires_a_complete_grid() {
        let layout: Vec<_> = (0..6)
            .map(|i| {
                let x = (i / 3) as f32 * 250.;
                let y = (i % 3) as f32 * 50.;
                LayoutElement::new(
                    crate::BoundingBox::from_coords(x, y, x + 100., y + 20.),
                    crate::LayoutElementType::Formula,
                    0.9,
                )
                .with_label("display_formula")
                .with_text(format!(r"\[{i}+1=\]"))
            })
            .collect();
        let refs: Vec<_> = layout.iter().collect();
        let input = (0..6)
            .map(|i| format!("$$\n{i}+1=\n$$"))
            .collect::<Vec<_>>()
            .join("\n\n");
        assert_eq!(apply(input.clone(), &refs[..5], (1000, 1000)), input);
        let result = apply(input.clone(), &refs, (1000, 1000));
        assert_eq!(result.matches(r"\begin{array}").count(), 3);
        assert!(result.contains(r"\begin{array}{cc} 0+1= & 3+1= \end{array}"));
        let code = format!("```latex\n{input}\n```");
        assert_eq!(
            apply(format!("{code}\n\n{input}"), &refs, (1000, 1000)),
            format!("{code}\n\n{result}")
        );
    }

    #[test]
    fn valuation_merge_requires_matching_year_columns() {
        let left = table::to_html(
            "<fcel>Revenue<fcel>2024A<fcel>2025E<fcel>2026E<nl><fcel>Sales<fcel>1<fcel>2<fcel>3",
        );
        let right = table::to_html(
            "<fcel>Valuation<fcel>2024A<fcel>2025E<fcel>2026E<nl><fcel>P/E<fcel>4<fcel>5<fcel>6",
        );
        let md = format!("{left}\n\n{right}");
        let result = apply(md.clone(), &[], (1, 1));
        assert!(result.contains(r#"<tr><td colspan="4"></td></tr>"#));
        assert_eq!(result.matches("<table>").count(), 1);
        let code = format!("```html\n{left}\n```");
        assert_eq!(
            apply(format!("{code}\n\n{md}"), &[], (1, 1)),
            format!("{code}\n\n{result}")
        );
        let separated = format!("{left}\n\n`note`\n\n{right}");
        assert_eq!(apply(separated.clone(), &[], (1, 1)), separated);
        let three = format!("{left}\n\n`note`\n\n{md}");
        assert_eq!(apply(three.clone(), &[], (1, 1)), three);
        let mismatch = md.replacen("2026E", "2027E", 1);
        assert_eq!(apply(mismatch.clone(), &[], (1, 1)), mismatch);
    }

    #[test]
    fn tables_keep_spans_and_recover_arrays() {
        let s = table::to_html("<fcel>$x$<fcel>$y$<nl><fcel>$z$<fcel>$w$");
        assert_eq!(
            format_table(&s),
            "$$\n\\begin{array}{cc} x & y \\\\ z & w \\end{array}\n$$"
        );
        assert_eq!(
            apply(table::to_html("<fcel>↑↓<fcel>速度m/s"), &[], (1, 1)),
            r"<table><tr><td>$\uparrow \downarrow$</td><td>速度 m/s</td></tr></table>"
        );
    }
}
