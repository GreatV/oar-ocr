//! Project raw recognition blocks to Markdown in reading order.
use super::{code, formula, page_rules, table};
use crate::api::recognition::FormulaNumberComposition;
use crate::render::{
    markdown::assembly,
    text::{RepeatAlgorithm, RepetitionOptions, clean_repetition},
};
use crate::{LayoutElement, LayoutElementType};
use regex::Captures;

pub(super) fn label(e: &LayoutElement) -> &str {
    e.label.as_deref().unwrap_or(e.element_type.as_str())
}
pub(super) fn raw(e: &LayoutElement) -> &str {
    e.text.as_deref().unwrap_or("").trim()
}
pub(super) fn grid(e: &LayoutElement, (w, h): (u32, u32)) -> [i32; 4] {
    let b = &e.bbox;
    let norm =
        |x: f32, n: u32| (f64::from(x.clamp(0., n as f32)) / f64::from(n.max(1)) * 1000.) as i32;
    [
        norm(b.x_min(), w),
        norm(b.y_min(), h),
        norm(b.x_max(), w),
        norm(b.y_max(), h),
    ]
}

fn merge_fonts(s: &str) -> String {
    let font =
        re!(r"(\\(?:mathfrak|mathcal|mathrm|mathbf|mathbb|mathsf|mathit|text))\{([A-Za-z0-9])\}");
    let mut output = String::new();
    let mut last = 0;
    let mut previous = "";
    for cap in font.captures_iter(s) {
        let m = cap.get(0).unwrap();
        let cmd = cap.get(1).unwrap().as_str();
        if previous == cmd && s[last..m.start()].trim().is_empty() {
            output.pop();
            output.push_str(&cap[2]);
            output.push('}');
        } else {
            output.push_str(&s[last..m.end()]);
        }
        previous = cmd;
        last = m.end();
    }
    output.push_str(&s[last..]);
    output
}

fn clean_math(s: &str) -> String {
    let display = re!(r"(?s)\\\[(.*?)\\\]");
    let mut text = s.to_owned();
    if s.contains(r"\[") && !display.replace_all(s, "").trim().is_empty() {
        text = display
            .replace_all(s, |c: &Captures<'_>| {
                if c[1].contains('\n') {
                    c[0].to_owned()
                } else {
                    format!(r"\({}\)", c[1].trim())
                }
            })
            .into_owned();
    }
    let text = re!(r"\$(.*?)\$|\\\((.*?)\\\)").replace_all(&text, |c: &Captures<'_>| {
        let (l, body, r) = if c.get(1).is_some() {
            ("$", &c[1], "$")
        } else {
            (r"\(", &c[2], r"\)")
        };
        let escapes = re!(r"\\[\\_&%^]");
        if !escapes.replace_all(body, "").contains(['\\', '^', '_']) {
            return c[0].to_string();
        }
        let mut body = merge_fonts(body);
        if escapes.replace_all(&body, "").trim().chars().count() > 128 {
            body = re!(r"\s*,\s*(\\(?:therefore|because)\b)")
                .replace_all(body.trim(), |m: &Captures<'_>| format!("{r}, {l}{}", &m[1]))
                .into_owned();
        }
        format!("{l}{body}{r}")
    });
    re!(r"\$((?:[^$\\]|\\.)+?)\$")
        .replace_all(&text, |c: &Captures<'_>| {
            let m = c.get(0).unwrap();
            let (before, after) = (&text[..m.start()], &text[m.end()..]);
            if before.ends_with('$') || after.starts_with('$') || c[1].trim().is_empty() {
                return c[0].to_owned();
            }
            let space = |v: bool| if v { " " } else { "" };
            format!(
                "{}${}${}",
                space(before.ends_with(char::is_alphanumeric)),
                c[1].trim(),
                space(after.starts_with(char::is_alphanumeric))
            )
        })
        .into_owned()
}

pub(super) fn clean(s: &str) -> String {
    let s = s.trim_start_matches(r"\t").trim_start();
    code::outside(s, clean_prose).trim().to_owned()
}

fn clean_prose(s: &str) -> String {
    let s = s.trim_end_matches(r"\t");
    // Keep the next fence on its own line even if repetition cleanup cuts the prose short.
    let (s, newlines) = s.split_at(s.trim_end_matches('\n').len());
    let s = re!(r"\.{3,}|·{3,}|_{3,}|(?:\\_){3,}").replace_all(s, |c: &Captures<'_>| {
        match c[0].chars().next() {
            Some('.') => "...",
            Some('·') => "···",
            Some('_') => "____",
            _ => r"\_\_\_\_",
        }
    });
    let text = clean_repetition(
        &s,
        false,
        &RepetitionOptions {
            algorithm: RepeatAlgorithm::Content,
            min_period: 10,
            minimum_chars: 2048,
            ..Default::default()
        },
    );
    clean_math(&text) + newlines
}

pub(super) fn paragraphs(s: &str) -> String {
    code::outside(s, |prose| {
        re!(r"\n+")
            .replace_all(prose, |c: &Captures<'_>| {
                if c[0].len() == 1 {
                    "\n\n".to_string()
                } else {
                    c[0].to_string()
                }
            })
            .into_owned()
    })
}

fn formatted(e: &LayoutElement, has_title: bool, size: (u32, u32)) -> Option<LayoutElement> {
    let name = label(e);
    let s = raw(e);
    if s.is_empty() {
        return None;
    }
    let mut block = e.clone();
    let content = match name {
        "chart" | "image" | "footer_image" | "header_image" | "footer" | "number"
        | "aside_text" | "reference" => return None,
        "header"
            if has_title || e.confidence >= 0.75 || {
                let [_, y, _, b] = grid(e, size);
                b - y < 20
            } =>
        {
            return None;
        }
        "table" if s.starts_with("<table") && s.ends_with("</table>") => {
            let html = table::normalize(s);
            if let Some(inner) = table::unwrap(&html) {
                block.element_type = LayoutElementType::Text;
                inner
            } else {
                table::finish(&html)
            }
        }
        "table" => clean(s),
        // Standalone equation numbers are not list markers.
        "formula_number" => clean(s),
        "display_formula" | "inline_formula" => {
            // The shared adjacent-tag composer recognizes display formulas.
            block.label = Some("display_formula".into());
            formula::display(s, name == "inline_formula")
        }
        _ => {
            let mut s = clean(s);
            if matches!(name, "doc_title" | "paragraph_title") {
                if name == "paragraph_title" && (s.starts_with("- ") || s.starts_with("* ")) {
                    s = s[2..].trim_start().to_owned();
                }
                let prefix = if name == "doc_title" { "#" } else { "##" };
                s = format!("{prefix} {}", s.trim_start_matches('#').trim_start());
            }
            paragraphs(&assembly::normalize_bullet(&s))
        }
    };
    (!content.trim().is_empty()).then(|| block.with_text(content))
}

pub(super) fn markdown(
    elements: &[LayoutElement],
    size: (u32, u32),
    ignored: &[String],
    formula_numbers: FormulaNumberComposition,
    page_rules: bool,
) -> String {
    let layout: Vec<_> = elements
        .iter()
        .filter(|e| !ignored.iter().any(|name| name == label(e)))
        .collect();
    let has_title = layout.iter().any(|e| label(e) == "doc_title");
    let formatted: Vec<_> = layout
        .iter()
        .filter_map(|e| formatted(e, has_title, size))
        .collect();
    let tagged = assembly::compose_formula_numbers(&formatted, formula_numbers);
    let merged = assembly::prepare_text(
        &tagged,
        Some(assembly::HyphenTarget::NextLowercaseText),
        Some(assembly::BulletAlignment {
            page_width: size.0.max(1) as f32,
            grid: 1000,
            tolerance: 10.,
        }),
    );
    let md = merged
        .iter()
        .filter_map(|e| e.text.as_deref())
        .collect::<Vec<_>>()
        .join("\n\n");
    if page_rules && !md.is_empty() {
        page_rules::apply(md, &layout, size)
    } else {
        md
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn render(items: &[(&str, &str)], rules: bool) -> String {
        let items: Vec<_> = items
            .iter()
            .map(|&(name, s)| {
                LayoutElement::new(
                    crate::BoundingBox::from_coords(5., 2., 50., 23.),
                    LayoutElementType::from_label(name),
                    0.7,
                )
                .with_label(name)
                .with_text(s)
            })
            .collect();
        markdown(
            &items,
            (1000, 1000),
            &[],
            FormulaNumberComposition::AdjacentTag,
            rules,
        )
    }
    #[test]
    fn assembles_regions_without_mutating_the_blocks() {
        let items = [
            ("header", "Title"),
            ("text", "ex-"),
            ("display_formula", r"\[x\]"),
            ("formula_number", "（2）"),
            ("text", "ample here"),
            ("footer", "footer"),
            ("table", "<table><tr><td>box<br/>two</td></tr></table>"),
        ];
        assert_eq!(
            render(&items, false),
            "Title\n\nexample here\n\n$$\nx \\tag{2}\n$$\n\nbox\ntwo"
        );
        assert_eq!(
            render(
                &[
                    ("header", "hidden"),
                    ("doc_title", "## Title"),
                    ("text", "• A"),
                    ("text", "B"),
                    ("text", "* C")
                ],
                true
            ),
            "# Title\n\n- A\n\n- B\n\n- C"
        );
    }
    #[test]
    fn joins_across_uppercase_blocks_but_rejects_bad_word_shapes() {
        assert_eq!(
            render(
                &[
                    ("text", "inter-"),
                    ("text", "Figure A"),
                    ("text", "national law")
                ],
                false
            ),
            "international law\n\nFigure A"
        );
        assert_eq!(
            render(&[("text", "123-"), ("text", "abc")], false),
            "123-\n\nabc"
        );
    }

    #[test]
    fn filename_header_restored_only_by_page_rules() {
        let items = [("header", "report.pdf"), ("paragraph_title", "Summary")];
        let layout: Vec<_> = items
            .iter()
            .map(|&(name, s)| {
                LayoutElement::new(
                    crate::BoundingBox::from_coords(0., 0., 100., 15.),
                    LayoutElementType::from_label(name),
                    0.99,
                )
                .with_label(name)
                .with_text(s)
            })
            .collect();
        let render_header = |rules| {
            markdown(
                &layout,
                (1000, 1000),
                &[],
                FormulaNumberComposition::AdjacentTag,
                rules,
            )
        };
        assert_eq!(render_header(false), "## Summary");
        assert_eq!(render_header(true), "report.pdf\n\n## Summary");
    }

    #[test]
    fn inline_code_preserves_literals_through_region_and_page_formatting() {
        let code = r"`.....` `___` `$x$` ``a ` A$ x $b \[x\]`` `$$\text{若}x=1\text{则}y=2$$`";
        let text = format!("..... {code} ___ A$ x $b");
        for rules in [false, true] {
            assert_eq!(
                render(&[("text", &text)], rules),
                format!("... {code} ____ A $x$ b")
            );
        }
        let multiline = "start\n``a\nb``\nend";
        assert_eq!(paragraphs(multiline), "start\n\n``a\nb``\n\nend");
    }

    #[test]
    fn fenced_code_preserves_multiline_strings_and_only_expands_prose() {
        let code = "```python\ns = \"\"\"a\nb\"\"\"\n\nprint(s)\n```";
        let text = format!("Before\nExample\n{code}\nAfter\nEnd");
        let expected = format!("Before\n\nExample\n\n{code}\n\nAfter\n\nEnd");
        assert_eq!(paragraphs(&text), expected);
        for rules in [false, true] {
            assert_eq!(render(&[("text", &text)], rules), expected);
        }
    }

    #[test]
    fn fenced_literals_skip_punctuation_repetition_and_math_cleanup() {
        let literals = r"..... ····· ______ \_\_\_ A$ x $b \[x\]";
        let code = format!(
            "~~~~text\n{literals}\n~~~\n{}~~~~",
            "0123456789\n".repeat(200)
        );
        let text = format!("{literals}\n{code}\n{literals}");
        let prose = r"... ··· ____ \_\_\_\_ A $x$ b \(x\)";
        assert_eq!(clean(&text), format!("{prose}\n{code}\n{prose}"));
        assert_eq!(
            render(&[("text", &text)], true),
            format!("{prose}\n\n{code}\n\n{prose}")
        );
    }

    #[test]
    fn truncating_repetitive_prose_keeps_the_next_fence_on_its_own_line() {
        let code = "```python\nx = 1\ny = 2\n```";
        let text = format!("{}\n{code}", "abcdefghij".repeat(210));
        assert_eq!(
            render(&[("text", &text)], true),
            format!("abcdefghij\n\n{code}")
        );
    }

    #[test]
    fn unclosed_fences_protect_the_remaining_lines() {
        for fence in ["```python", "~~~python"] {
            let code = format!("{fence}\nvalue = '''a\nb'''\n_____ ..... A$ x $b\\t");
            let text = format!("Intro\nExample\n{code}");
            assert_eq!(clean(&text), text);
            assert_eq!(paragraphs(&text), format!("Intro\n\nExample\n\n{code}"));
            assert_eq!(
                render(&[("text", &text)], true),
                format!("Intro\n\nExample\n\n{code}")
            );
        }
        // The shared text formatter closes a leading backtick fence.
        let code = "```python\ns = '''a\nb'''";
        assert_eq!(render(&[("text", code)], true), format!("{code}\n```"));
    }

    #[test]
    fn long_math_trims_each_clause_before_splitting() {
        let prefix = "x".repeat(129);
        assert_eq!(
            clean_math(&format!(r"\({prefix}   ,  \therefore y  ,\because z\)")),
            format!(r"\({prefix}\), \(\therefore y\), \(\because z\)")
        );
        assert_eq!(clean_math(r"\(x  ,\because y\)"), r"\(x  ,\because y\)");
    }

    #[test]
    fn inline_formula_restoration_is_a_page_rule() {
        let items = [
            ("formula_number", "(1)"),
            ("display_formula", "a"),
            ("inline_formula", r"\(x\)"),
        ];
        assert_eq!(render(&items, false), "$$\na \\tag{1}\n$$\n\n$$\nx\n$$");
        assert_eq!(render(&items, true), "$$\na \\tag{1}\n$$\n\n$x$");
        assert_eq!(clean(r"A$ \mathbb{X}\mathbb{Y} $b"), r"A $\mathbb{XY}$ b");
    }
}
