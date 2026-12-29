//! Table conversion and conservative normalization of plain HTML cells.
use crate::render::table::{
    CellMarkup, HtmlInput, NoTokens, OtslOptions, SpanSearch, convert_otsl_to_html_with_options,
};
use regex::Captures;

pub(super) fn to_html(s: &str) -> String {
    convert_otsl_to_html_with_options(
        s,
        &OtslOptions {
            cell_markup: CellMarkup::Verbatim,
            span_search: SpanSearch::Ownership,
            html_input: HtmlInput::Tokenize,
            no_tokens: NoTokens::Empty,
            empty_fcel_is_anchor: true,
            emit_unowned_cells: true,
            ..Default::default()
        },
    )
}

pub(super) fn inline_math(value: &str) -> String {
    re!(r"\\\(((?:[^$\\]|\\[^()\[\]])+?)\\\)|\$((?:[^$\\]|\\[^()\[\]])+?)\$")
        .replace_all(value, |c: &Captures<'_>| {
            let m = c.get(0).unwrap();
            let after = &value[m.end()..];
            if value[..m.start()].ends_with(['\\', '$'])
                || after.starts_with('$')
                || (c.get(1).is_some() && after.starts_with(r"\("))
            {
                return c[0].to_owned();
            }
            let body = c.get(1).map_or_else(|| &c[2], |m| m.as_str().trim());
            if re!(r"\\(?:text[A-Za-z]*|mbox|hbox|operatorname)\b").is_match(body) {
                return format!("${body}$");
            }
            let body = re!(r"([_^])([A-Za-z0-9])").replace_all(body, |cap: &Captures<'_>| {
                let script = cap.get(0).unwrap();
                if body[..script.start()].ends_with('\\')
                    || body
                        .as_bytes()
                        .get(script.end())
                        .is_some_and(u8::is_ascii_alphanumeric)
                {
                    cap[0].to_string()
                } else {
                    format!("{}{{{}}}", &cap[1], &cap[2])
                }
            });
            format!("${body}$")
        })
        .into_owned()
}

fn strip_dollars(s: &str) -> &str {
    let s = s.trim();
    s.strip_prefix('$')
        .and_then(|v| v.strip_suffix('$'))
        .map_or(s, str::trim)
}

fn canonical(s: &str, probability: bool) -> String {
    if let Some(c) = re!(r"^([0-9]+\.[0-9]+)\s*[–—]\s*([0-9]+\.[0-9]+)$").captures(s) {
        return format!("{}-{}", &c[1], &c[2]);
    }
    let scientific = re!(
        r"^(\{[+-]?[0-9]+(?:\.[0-9]+)?\}|[+-]?[0-9]+(?:\.[0-9]+)?)\s*(?:×|\\times)\s*(?:10|\{10\})\s*\^\s*\{([+-]?[0-9]+)\}$"
    );
    if let Some(c) = scientific.captures(s) {
        return format!("{} × 10^{{{}}}", c[1].trim_matches(['{', '}']), &c[2]);
    }
    let s = inline_math(s);
    if probability && let Some(c) = re!(r"^([0-9]+)\s*/\s*([0-9]+)$").captures(strip_dollars(&s)) {
        let (n, d) = (c[1].trim_start_matches('0'), c[2].trim_start_matches('0'));
        if !d.is_empty() && (n.len(), n) <= (d.len(), d) {
            return format!(r"$\frac{{{}}}{{{}}}$", &c[1], &c[2]);
        }
    }
    s
}

fn label(row: &str) -> &str {
    re!(r"(?i)^\s*<t[dh]\b[^>]*>([^<>]*)</t[dh]\s*>")
        .captures(row)
        .and_then(|c| c.get(1))
        .map_or("", |m| strip_dollars(m.as_str()))
}

pub(super) fn normalize(s: &str) -> String {
    let rows = re!(r"(?is)(<tr\b[^>]*>)(.*?)(</tr\s*>)");
    let variable = rows
        .captures_iter(s)
        .any(|c| matches!(label(&c[2]), "X" | "x" | "取值"));
    rows.replace_all(s, |row: &Captures<'_>| {
        let key = label(&row[2]);
        let probability = re!(r"(?i)^(?:概率(?:质量)?|probability(?:\s+mass)?|Pr\s*\([^()]+\))$")
            .is_match(key)
            || (variable && re!(r"^P(?:\s*\([^()]+\))?$").is_match(key));
        let cells = re!(r"(?i)(<t[dh]\b[^>]*>)([^<>]*)(</t[dh]\s*>)").replace_all(
            &row[2],
            |c: &Captures<'_>| {
                let core = c[2].trim();
                let normalized = c[2].replacen(core, &canonical(core, probability), 1);
                format!("{}{}{}", &c[1], normalized, &c[3])
            },
        );
        format!("{}{}{}", &row[1], cells, &row[3])
    })
    .into_owned()
}

pub(super) fn unwrap(s: &str) -> Option<String> {
    if !s.starts_with("<table")
        || !s.ends_with("</table>")
        || re!(r"(?i)<t[dh]\b").find_iter(s).count() != 1
    {
        return None;
    }
    let cell = re!(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]\s*>").captures(s)?;
    let body = re!(r"(?i)<br\s*/?>").replace_all(&cell[1], "\n");
    let inner = super::region::clean(
        &re!(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s+[^<>]*)?/?>").replace_all(&body, ""),
    );
    (!inner.is_empty()).then_some(inner)
}

pub(super) fn primes(s: &str, table: bool) -> String {
    // Verbatim arguments use arbitrary delimiters, so brace matching isn't safe.
    if !s.contains('\'') || re!(r"\\verb\b").is_match(s) {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut start = 0;
    for group in super::formula::text_groups(s) {
        out.push_str(&primes_in_math(&s[start..group.start], table));
        start = group.end;
        out.push_str(&s[group]);
    }
    out + &primes_in_math(&s[start..], table)
}

fn primes_in_math(s: &str, table: bool) -> std::borrow::Cow<'_, str> {
    re!(r"([A-Za-z])('+)(\s*(?:\\left\s*)?\()").replace_all(s, |c: &Captures<'_>| {
        let before = &s[..c.get(0).unwrap().start()];
        if before.ends_with(|ch: char| ch == '\\' || ch.is_ascii_alphabetic())
            || (!table && c[2].len() > 3)
        {
            return c[0].to_string();
        }
        format!(
            "{}^{{{}}}{}",
            &c[1],
            vec![r"\prime"; c[2].len()].join(" "),
            &c[3]
        )
    })
}

pub(super) fn finish(s: &str) -> String {
    re!(r"(?i)(<td\b[^>]*>)([^<>]*)(</td>)")
        .replace_all(s, |c: &Captures<'_>| {
            let value = &c[2];
            if value.contains('\x60') {
                return c[0].to_string();
            }
            let text = if !value.contains(['$', '/', '@', '\\']) {
                re!(r"___").replace_all(value, |c: &Captures<'_>| {
                    let m = c.get(0).unwrap();
                    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
                    if value[..m.start()].ends_with(word) || value[m.end()..].starts_with(word) {
                        "___"
                    } else {
                        "____"
                    }
                })
            } else if !value.contains("$$")
                && !value.contains(r"\$")
                && value.matches('$').count().is_multiple_of(2)
            {
                re!(r"\$[^$\n]+\$").replace_all(value, |c: &Captures<'_>| primes(&c[0], true))
            } else {
                return c[0].to_string();
            };
            format!("{}{}{}", &c[1], text, &c[3])
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_cells_preserve_literal_comparisons_and_line_breaks() {
        for (html, expected) in [
            ("<table><tr><td>$x<2$</td></tr></table>", "$x<2$"),
            (
                "<table><tr><td>$x<y$ and $y>z$</td></tr></table>",
                "$x<y$ and $y>z$",
            ),
            (
                "<table><tr><td>a < b<br/>c > d</td></tr></table>",
                "a < b\nc > d",
            ),
            (
                r#"<table><caption>Title</caption><tr><th colspan="2"><b>one</b><BR />two</th></tr></table>"#,
                "one\ntwo",
            ),
        ] {
            assert_eq!(unwrap(html).as_deref(), Some(expected));
        }
        assert_eq!(unwrap("<table><tr><td>a</td><td>b</td></tr></table>"), None);
        assert_eq!(unwrap("<table><tr><td>unfinished</tr></table>"), None);
    }

    #[test]
    fn otsl_uses_final_ownership_and_verbatim_content() {
        assert_eq!(
            to_html("<fcel> A&B <lcel><nl><ucel><xcel><nl>"),
            r#"<table><tr><td rowspan="2" colspan="2">A&B</td></tr><tr></tr></table>"#
        );
        assert_eq!(
            to_html("<fcel>A<lcel><nl><ucel><fcel>B"),
            r#"<table><tr><td colspan="2">A</td></tr><tr><td></td><td>B</td></tr></table>"#
        );
        assert_eq!(
            to_html("<fcel><fcel>B<nl><fcel>C"),
            "<table><tr><td></td><td>B</td></tr><tr><td>C</td><td></td></tr></table>"
        );
        assert_eq!(to_html("no cells"), "");
    }

    #[test]
    fn table_primes_skip_only_latex_text_groups() {
        assert_eq!(
            finish(r"<td>$\operatorname{f'(x)} + g'(x)$</td>"),
            r"<td>$\operatorname{f'(x)} + g^{\prime}(x)$</td>"
        );
    }

    #[test]
    fn table_derivatives_allow_spaces_after_left() {
        assert_eq!(
            finish(r"<table><tr><td>$f'\left (x\right)$</td></tr></table>"),
            r"<table><tr><td>$f^{\prime}\left (x\right)$</td></tr></table>"
        );
    }

    #[test]
    fn only_probability_rows_get_fractions() {
        let s = to_html(
            r"<fcel>X<fcel>1/2<fcel>___<nl><fcel>P<fcel>1/2<fcel>3/2<nl><fcel>\(x_i\)<fcel>$f''(x)$<fcel>2.0—3.0",
        );
        assert_eq!(
            finish(&normalize(&s)),
            r"<table><tr><td>X</td><td>1/2</td><td>____</td></tr><tr><td>P</td><td>$\frac{1}{2}$</td><td>3/2</td></tr><tr><td>$x_{i}$</td><td>$f^{\prime \prime}(x)$</td><td>2.0-3.0</td></tr></table>"
        );
    }
}
