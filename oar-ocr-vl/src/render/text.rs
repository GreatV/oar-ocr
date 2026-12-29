mod mermaid;
pub(crate) use mermaid::format_mermaid;
mod paragraph;
mod structured_math;
pub(crate) use paragraph::{
    has_mixed_inline_math, normalize_crop_text, split_protected_paragraphs,
};
pub(crate) use structured_math::repair_display_math;
mod formula;
mod repetition;
pub(crate) use formula::{
    BracketMatching, DelimiterOptions, FormulaOptions, FormulaRepair, MathStripping,
    ensure_math_wrappers, format_formula_with_options, has_bracket_math, map_html_equations,
    normalize_math_delimiters, repair_math_in_text,
};
pub(crate) use repetition::{
    RepeatAlgorithm, RepetitionOptions, clean_repetition, has_repeated_lines,
};

use regex::Regex;
use std::sync::LazyLock;

// Shared regex patterns
pub static UNDERSCORE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"_{4,}").expect("static regex"));
pub static DOTS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.{4,}").expect("static regex"));
pub static LATEX_BRACKETS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\\(big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggr|biggl|Biggl|Biggr)\{(\\?[{{}}\[\]()|])\}",
    )
    .expect("static regex")
});
pub static TABLE_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"</?(table|tr|th|td|thead|tbody|tfoot)[^>]*>").expect("static regex")
});
pub static TAG_NEWLINES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r">\s*\n+\s*").expect("static regex"));

/// Byte ranges of Markdown fences, including an unclosed fence through end of input.
pub(crate) fn code_fences(text: &str) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    static FENCE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^ {0,3}(`{3,}|~{3,})([^\n]*)").unwrap());
    let mut lines = FENCE.captures_iter(text);
    std::iter::from_fn(move || {
        let open = lines.find(|m| !m[1].starts_with('`') || !m[2].contains('`'))?;
        let end = lines
            .find(|m| m[1].starts_with(&open[1]) && m[2].trim().is_empty())
            .map_or(text.len(), |m| m.get(0).unwrap().end());
        Some(open.get(0).unwrap().start()..end)
    })
}

/// Render the prose between Markdown fences, copying fenced examples verbatim.
pub(crate) fn outside_code_fences(text: &str, render: impl Fn(&str) -> String) -> String {
    if !text.contains("```") && !text.contains("~~~") {
        return render(text);
    }
    let mut output = String::new();
    let mut start = 0;
    for fence in code_fences(text) {
        output.push_str(&render(&text[start..fence.start]));
        start = fence.end;
        output.push_str(&text[fence]);
    }
    if start < text.len() {
        output.push_str(&render(&text[start..]));
    }
    output
}

/// Markdown delimiter longer than every run of backticks in the content.
pub(crate) fn backtick_delimiter(text: &str, minimum: usize) -> String {
    let longest = text.split(|ch| ch != '`').map(str::len).max().unwrap_or(0);
    "`".repeat(minimum.max(longest + 1))
}

/// Clean special tokens from text.
pub fn clean_special_tokens(text: &str) -> String {
    text.replace("-<|sn|>", "")
        .replace("<|sn|>", " ")
        .replace("<|unk|>", "")
        .replace('\u{FFFF}', "")
}

/// Process text for common OCR artifacts (underscores, dots).
pub fn process_text(text: &str) -> String {
    let mut result = text.to_string();
    result = UNDERSCORE_RE.replace_all(&result, "___").to_string();
    result = DOTS_RE.replace_all(&result, "...").to_string();
    result.trim().to_string()
}

/// Format formula text with LaTeX delimiters.
pub fn format_formula(text: &str) -> String {
    format_formula_with_options(text, &FormulaOptions::default())
}

/// Format table HTML content.
pub fn format_table(text: &str) -> String {
    let mut result = text.to_string();
    // Fix common OCR attribute errors
    result = result.replace("<tdcolspan=", "<td colspan=");
    result = result.replace("<tdrowspan=", "<td rowspan=");
    result = result.replace("\"colspan=", "\" colspan=");

    result = clean_special_tokens(&result);

    // Fix LaTeX delimiters
    result = normalize_math_delimiters(
        &result,
        &DelimiterOptions {
            matching: BracketMatching::All,
            inline: ("$", "$"),
            display: ("$$", "$$"),
            ..Default::default()
        },
    );

    // Collapse newlines between tags
    result = TAG_NEWLINES_RE.replace_all(&result, ">").to_string();

    result
}

/// Format regular text output with LaTeX normalization.
pub fn format_text(text: &str) -> String {
    let mut result = clean_special_tokens(text);
    result = normalize_math_delimiters(&result, &DelimiterOptions::default());
    result = result.replace(r"$\bullet$", "•");
    // Strip HTML table tags if present in text mode
    if result.contains("<table>") {
        result = TABLE_TAG_RE.replace_all(&result, "").to_string();
    }

    // Normalize inline math spacing
    result = tighten_inline_dollar_math(&result);
    result = collapse_consecutive_spaces(&result);
    result = remove_space_before_punctuation(&result);

    process_text(&result)
}

pub fn fix_latex_brackets(text: &str) -> String {
    LATEX_BRACKETS_RE.replace_all(text, r"\$1$2").to_string()
}

pub fn strip_math_wrappers(input: &str) -> &str {
    let mut trimmed = input.trim();
    trimmed = trimmed
        .strip_prefix("$$")
        .and_then(|s| s.strip_suffix("$$"))
        .unwrap_or(trimmed);
    trimmed = trimmed
        .strip_prefix('$')
        .and_then(|s| s.strip_suffix('$'))
        .unwrap_or(trimmed);
    trimmed.trim()
}

pub fn collapse_consecutive_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.chars() {
        if ch == ' ' {
            if prev_space {
                continue;
            }
            prev_space = true;
            out.push(' ');
        } else {
            prev_space = false;
            out.push(ch);
        }
    }
    out
}

pub fn tighten_inline_dollar_math(text: &str) -> String {
    // Trim whitespace inside *single* `$...$` blocks, while leaving `$$...$$` untouched.
    let mut result = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        if chars[i] != '$' {
            result.push(chars[i]);
            i += 1;
            continue;
        }

        // Check if this '$' is part of '$$' (display math)
        let prev_is_dollar = i > 0 && chars[i - 1] == '$';
        let next_is_dollar = i + 1 < chars.len() && chars[i + 1] == '$';

        if prev_is_dollar || next_is_dollar {
            result.push('$');
            i += 1;
            continue;
        }

        // Find the closing single '$'
        let mut close_idx = None;
        let mut j = i + 1;
        while j < chars.len() {
            if chars[j] == '$' {
                let prev_d = j > 0 && chars[j - 1] == '$';
                let next_d = j + 1 < chars.len() && chars[j + 1] == '$';
                if prev_d || next_d {
                    j += 1;
                    continue;
                }
                close_idx = Some(j);
                break;
            }
            j += 1;
        }

        if let Some(end_idx) = close_idx {
            let inner: String = chars[i + 1..end_idx].iter().collect();
            result.push('$');
            result.push_str(inner.trim());
            result.push('$');
            i = end_idx + 1;
        } else {
            // Unmatched '$' (e.g., currency); keep it.
            result.push('$');
            i += 1;
        }
    }

    result
}

pub fn remove_space_before_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == ' '
            && let Some(&next) = chars.peek()
            && matches!(next, ',' | '.' | ';' | ':' | '!' | '?' | ')')
        {
            continue;
        }
        out.push(ch);
    }
    out
}

/// Detect and truncate repetitive content.
pub fn truncate_repetitive_content(
    content: &str,
    line_threshold: usize,
    char_threshold: usize,
    min_len: usize,
) -> String {
    clean_repetition(
        content,
        false,
        &RepetitionOptions {
            line_threshold,
            char_threshold,
            min_len,
            ..Default::default()
        },
    )
}

/// Collapse a repeated tail after 8000 characters, retaining its partial period.
pub fn clean_truncated_repeats(text: &str) -> String {
    clean_repetition(
        text,
        false,
        &RepetitionOptions {
            algorithm: RepeatAlgorithm::PartialSuffix,
            minimum_chars: 8000,
            max_period: Some(200),
            min_repeats: 5,
            min_repeat_chars: 100,
            ..Default::default()
        },
    )
}

/// Normalize printed prose and model-generated list bullets while preserving literal code and formulas.
pub(crate) fn normalize_printed_text(class: &str, text: &str) -> String {
    let mut value = String::new();
    let prose = matches!(
        class,
        "Text"
            | "List-item"
            | "Caption"
            | "Section-header"
            | "Page-header"
            | "Page-footer"
            | "Footnote"
            | "Title"
    );
    if prose && !["`", "$", r"\(", r"\["].iter().any(|v| text.contains(v)) {
        let mut prev = None;
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch != '\u{ad}'
                || !(prev.is_some_and(char::is_alphabetic)
                    && chars.peek().is_some_and(|c| c.is_alphabetic()))
            {
                value.push(ch);
            }
            prev = Some(ch);
        }
    } else {
        value.push_str(text);
    }
    if class == "List-item" {
        let trimmed = value.trim_start_matches([' ', '\t']);
        if let Some(rest) = trimmed.strip_prefix(['•', '◦', '▪', '●', '‣', '⁃', '–', '—'])
            && rest.starts_with([' ', '\t'])
        {
            return format!("- {}", rest.trim_start_matches([' ', '\t']));
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::repetition::find_shortest_repeating_substring;
    use super::*;

    #[test]
    fn test_tighten_inline_dollar_math_basic() {
        assert_eq!(tighten_inline_dollar_math("$ x $"), "$x$");
        assert_eq!(tighten_inline_dollar_math("$  y  $"), "$y$");
        assert_eq!(tighten_inline_dollar_math("$x$"), "$x$");
    }

    #[test]
    fn test_tighten_inline_dollar_math_display_math_untouched() {
        assert_eq!(tighten_inline_dollar_math("$$ x $$"), "$$ x $$");
        assert_eq!(tighten_inline_dollar_math("$$  y  $$"), "$$  y  $$");
    }

    #[test]
    fn test_tighten_inline_dollar_math_unmatched() {
        assert_eq!(tighten_inline_dollar_math("$100"), "$100");
        assert_eq!(tighten_inline_dollar_math("price is $50"), "price is $50");
    }

    #[test]
    fn test_tighten_inline_dollar_math_utf8_safety() {
        // Multi-byte characters inside inline math should not cause panic
        assert_eq!(tighten_inline_dollar_math("$€$"), "$€$");
        assert_eq!(tighten_inline_dollar_math("$ €100 $"), "$€100$");
        assert_eq!(tighten_inline_dollar_math("$ α + β $"), "$α + β$");
        assert_eq!(tighten_inline_dollar_math("$中文$"), "$中文$");
        assert_eq!(tighten_inline_dollar_math("$ 数学 $"), "$数学$");
        // Mixed content
        assert_eq!(
            tighten_inline_dollar_math("price $100€$ and $ α $"),
            "price $100€$ and $α$"
        );
    }

    #[test]
    fn test_tighten_inline_dollar_math_mixed() {
        assert_eq!(
            tighten_inline_dollar_math("text $ x $ more $$ y $$ end"),
            "text $x$ more $$ y $$ end"
        );
    }

    #[test]
    fn test_format_formula() {
        let numbered = FormulaOptions {
            opening: "$$\n",
            closing: "\n$$\n",
            stripping: MathStripping::Dollars,
            repair: FormulaRepair::EquationNumber,
            normalize_mu: false,
            newline_to_break: false,
            clean_tokens: false,
        };
        assert_eq!(
            format_formula_with_options(
                r"$$\begin{aligned}x=1\quad\quad\quad\quad\quad\quad (3)\end{aligned}$$",
                &numbered
            ),
            "$$\n\\begin{aligned}\nx=1\n\\end{aligned}\n$$\n3"
        );
        assert_eq!(
            format_formula_with_options(r"x=1\tag{4}", &numbered),
            "$$\nx=1\n$$\n4"
        );
        assert_eq!(format_formula("x + y = z"), "$$x + y = z$$");
        assert_eq!(format_formula("\\[x^2\\]"), "$$x^2$$");
    }

    #[test]
    fn test_clean_special_tokens() {
        assert_eq!(clean_special_tokens("hello<|sn|>world"), "hello world");
        assert_eq!(clean_special_tokens("test<|unk|>"), "test");
    }

    #[test]
    fn test_truncate_repetitive_content() {
        let text = "hello\nhello\nhello\nhello\nhello\nhello\nhello\nhello\nhello\nhello\nhello";
        let result = truncate_repetitive_content(text, 10, 10, 10);
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_find_shortest_repeating() {
        let s1: Vec<char> = "abcabcabc".chars().collect();
        let u1: Vec<char> = "abc".chars().collect();
        assert_eq!(find_shortest_repeating_substring(&s1), Some(u1.as_slice()));

        let s2: Vec<char> = "綠洲綠洲綠洲".chars().collect();
        let u2: Vec<char> = "綠洲".chars().collect();
        assert_eq!(find_shortest_repeating_substring(&s2), Some(u2.as_slice()));

        let s3: Vec<char> = "hello".chars().collect();
        assert_eq!(find_shortest_repeating_substring(&s3), None);
    }

    #[test]
    fn short_text_is_not_repeat_cleaned() {
        let text = "abc".repeat(100);
        assert_eq!(clean_truncated_repeats(&text), text);
    }

    #[test]
    fn long_repetitive_tail_is_cleaned() {
        let prefix = "x".repeat(8_000);
        let text = format!("{prefix}{}", "abcdef".repeat(30));
        let cleaned = clean_truncated_repeats(&text);
        assert!(cleaned.len() < text.len());
        assert!(cleaned.starts_with(&prefix));
        let options = RepetitionOptions {
            algorithm: RepeatAlgorithm::StrongestSuffix,
            max_period: Some(512),
            min_repeats: 3,
            min_repeat_chars: 80,
            search_window: Some(4096),
            retain_partial_tail: false,
            ..Default::default()
        };
        let prefix = "正文: ";
        assert_eq!(
            clean_repetition(
                &format!("{prefix}{}甲", "甲乙丙".repeat(40)),
                false,
                &options
            ),
            format!("{prefix}甲乙丙")
        );
    }
}
