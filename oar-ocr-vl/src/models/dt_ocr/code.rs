//! Markdown code boundaries shared by region cleanup and whole-page rules.
use crate::render::text::{code_fences, outside_code_fences};
use std::ops::Range;

// A backtick run closes only a span opened with exactly as many backticks.
fn inline_spans(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    let ticks = re!(r"\x60+");
    let mut pos = 0;
    std::iter::from_fn(move || {
        while let Some(open) = ticks.find_at(text, pos) {
            pos = open.end();
            if let Some(close) = ticks
                .find_iter(&text[pos..])
                .find(|m| m.len() == open.len())
            {
                pos += close.end();
                return Some(open.start()..pos);
            }
        }
        None
    })
}

pub(super) fn outside(text: &str, render: impl Fn(&str) -> String) -> String {
    outside_code_fences(text, |prose| {
        let mut out = String::new();
        let mut start = 0;
        for span in inline_spans(prose) {
            out.push_str(&render(&prose[start..span.start]));
            start = span.end;
            out.push_str(&prose[span]);
        }
        if start == 0 {
            return render(prose);
        }
        out + &render(&prose[start..])
    })
}

// A page-wide predicate must see all prose at once. Keep a non-whitespace
// boundary at each literal so tables on opposite sides cannot become adjacent.
pub(super) fn protect_page(md: String, render: impl FnOnce(String) -> String) -> String {
    if !md.contains('`') && !md.contains("~~~") {
        return render(md);
    }
    let mut boundary = String::from("\u{e000}\u{e001}");
    while md.contains(&boundary) {
        boundary.insert(0, '\u{e000}');
    }
    let mut prose = String::with_capacity(md.len());
    let mut literals = Vec::new();
    let mut start = 0;
    for fence in code_fences(&md).chain(std::iter::once(md.len()..md.len())) {
        let part = &md[start..fence.start];
        let mut cursor = 0;
        for span in inline_spans(part) {
            prose.push_str(&part[cursor..span.start]);
            prose.push_str(&boundary);
            cursor = span.end;
            literals.push(&part[span]);
        }
        prose.push_str(&part[cursor..]);
        start = fence.end;
        if !fence.is_empty() {
            prose.push_str(&boundary);
            literals.push(&md[fence]);
        }
    }
    if literals.is_empty() {
        return render(md);
    }
    let rendered = render(prose);
    let mut parts = rendered.split(&boundary);
    let mut out = String::from(parts.next().unwrap());
    for literal in literals {
        let Some(next) = parts.next() else { return md };
        out.push_str(literal);
        out.push_str(next);
    }
    if parts.next().is_some() { md } else { out }
}
