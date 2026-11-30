//! Thai canonicalization and line filtering from OpenThai2.0-OCR-Text 2.1.3, with the 2.2 rules opt-in.
use regex::Regex;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

const VOWELS: &str = "ัิีึืฺุู็";
const TONES: &str = "่้๊๋์๎";
const LEGACY: &str = "ฐิีึื่้๊๋์่้๊๋์ญัํ็่้๊๋์ฺุู";
static SARA_AM: LazyLock<Regex> = LazyLock::new(|| Regex::new("([่-๋]?)ํ([่-๋]?)า").unwrap());
static SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t\x0c\x0b]+").unwrap());

fn group(c: char) -> u8 {
    if VOWELS.contains(c) {
        1
    } else if TONES.contains(c) {
        2
    } else if c == 'ํ' {
        3
    } else {
        0
    }
}
pub(crate) fn canonical(text: &str) -> String {
    let norm: Vec<_> = text
        .chars()
        .filter_map(|c| match c {
            '\u{f700}'..='\u{f71a}' => LEGACY.chars().nth(c as usize - 0xf700),
            '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{2060}' | '\u{00ad}' | '\u{feff}' => None,
            '\u{a0}' => Some(' '),
            other => Some(other),
        })
        .nfc()
        .collect();
    let mut ordered = String::new();
    let mut i = 0;
    while i < norm.len() {
        if group(norm[i]) == 0 {
            ordered.push(norm[i]);
            i += 1;
            continue;
        }
        let start = i;
        while i < norm.len() && group(norm[i]) != 0 {
            i += 1;
        }
        let mut marks = norm[start..i].to_vec();
        marks.sort_by_key(|&c| group(c));
        marks.dedup();
        ordered.extend(marks);
    }
    let joined = SARA_AM
        .replace_all(&ordered, "${1}${2}ำ")
        .replace("เเ", "แ")
        .replace("ำำ", "ำ")
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let text = joined
        .split('\n')
        .map(|line| SPACES.replace_all(line, " ").trim().to_string())
        .collect::<Vec<_>>()
        .join("\n");
    let chars: Vec<_> = text.trim().chars().collect();
    let mut out = String::new();
    for (i, &ch) in chars.iter().enumerate() {
        let prev = i
            .checked_sub(1)
            .and_then(|p| chars.get(p))
            .copied()
            .unwrap_or(' ');
        let next = chars.get(i + 1).copied().unwrap_or(' ');
        let thai = if next == '.' {
            chars.get(i + 2).copied().unwrap_or(' ')
        } else {
            next
        };
        let ch = if matches!(ch, 'w' | 'W')
            && !prev.is_ascii_alphabetic()
            && matches!(thai,'ก'..='ฮ'|'เ'..='ไ')
        {
            'พ'
        } else if matches!(ch, 'o' | 'O' | '0')
            && (matches!(prev, '๐'..='๙') || matches!(next, '๐'..='๙'))
        {
            '๐'
        } else {
            ch
        };
        out.push(ch);
    }
    out
}

/// Python's `\d` (a Unicode decimal digit).
fn decimal(c: char) -> bool {
    c.is_ascii_digit() || (!c.is_ascii() && c.general_category() == GeneralCategory::DecimalNumber)
}

/// OpenThai 2.2's `decimal_comma`: an amount whose last comma has exactly two digits after it gets a decimal point
/// ("88,226,21" to "88,226.21", "280,00" to "280.00"). Matches `(?<![\d.,])(\d{1,3}(?:,\d{3})*),(\d{2})(?![\d.,])` the
/// way Python's backtracking engine does.
pub(crate) fn decimal_commas(text: &str) -> String {
    let cs: Vec<char> = text.chars().collect();
    let stop = |i: usize| {
        cs.get(i)
            .is_some_and(|&c| decimal(c) || c == '.' || c == ',')
    };
    let digits_at =
        |i: usize, n: usize| i + n <= cs.len() && cs[i..i + n].iter().all(|&c| decimal(c));
    // The comma position of the match starting at `i`, preferring the most digits and groups.
    let matched = |i: usize| {
        (1..=3).rev().filter(|&n| digits_at(i, n)).find_map(|n| {
            let mut ends = vec![i + n];
            while let Some(&end) = ends.last() {
                if cs.get(end) != Some(&',') || !digits_at(end + 1, 3) {
                    break;
                }
                ends.push(end + 4);
            }
            ends.into_iter()
                .rev()
                .find(|&q| cs.get(q) == Some(&',') && digits_at(q + 1, 2) && !stop(q + 3))
        })
    };
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        if (i == 0 || !stop(i - 1))
            && let Some(q) = matched(i)
        {
            out.extend(&cs[i..q]);
            out.push('.');
            out.extend(&cs[q + 1..q + 3]);
            i = q + 3;
            continue;
        }
        out.push(cs[i]);
        i += 1;
    }
    out
}

/// Whether `new` differs from `old` only by ๕ read again as ๙.
pub(crate) fn only_nines(old: &str, new: &str) -> bool {
    old.chars().count() == new.chars().count()
        && old
            .chars()
            .zip(new.chars())
            .all(|(a, b)| a == b || (a, b) == ('๕', '๙'))
}

pub(crate) fn digits(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '๐'..='๙')
}
pub(crate) fn mixed(s: &str) -> usize {
    s.split_whitespace()
        .filter(|s| s.chars().any(|c| matches!(c, 'ก'..='๎')))
        .map(|s| s.bytes().filter(u8::is_ascii_alphabetic).count())
        .sum()
}

/// Why a line is dropped. A line of one character survives at line height when it is a digit or, with `latin`
/// (OpenThai 2.2), a Latin letter.
pub(crate) fn drop_reason(
    text: &str,
    conf: f64,
    threshold: f32,
    height: Option<f32>,
    latin: bool,
) -> Option<&'static str> {
    if text.is_empty() {
        return Some("empty");
    }
    if conf < f64::from(threshold) {
        return Some("low_confidence");
    }
    let mut bare = text.chars().filter(|&c| c != ' ');
    let count = bare.clone().count();
    let lone = |c: char| digits(c) || (latin && c.is_ascii_alphabetic());
    if count < 2 && !(count == 1 && bare.all(lone) && height.is_some_and(|h| h as f64 >= 0.62)) {
        return Some("too_short");
    }
    if conf < 0.9 {
        let cs: Vec<_> = text.chars().collect();
        let mut thai = 0;
        let mut bad = 0;
        let cons = |c: Option<&char>| matches!(c, Some('ก'..='ฮ'));
        for (i, &c) in cs.iter().enumerate() {
            if !('\u{e00}'..='\u{e7f}').contains(&c) {
                continue;
            }
            thai += 1;
            let prev = i.checked_sub(1).and_then(|j| cs.get(j));
            let valid = cons(prev)
                || (prev.is_some_and(|&c| group(c) > 0)
                    && cons(i.checked_sub(2).and_then(|j| cs.get(j))));
            if (group(c) > 0 && !valid) || (matches!(c, 'เ'..='ไ') && !cons(cs.get(i + 1))) {
                bad += 1;
            }
        }
        if thai > 0 && bad as f64 / thai as f64 > 0.05 {
            return Some("invalid_thai");
        }
    }
    None
}
pub(crate) fn base(text: &str) -> String {
    text.chars()
        .filter(|&c| !matches!(c,'ั'|'ิ'..='ฺ'|'็'..='๎') && !c.is_whitespace())
        .map(|c| if c == 'ำ' { 'า' } else { c })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_digits_survive_only_at_line_height() {
        assert_eq!(drop_reason("๗", 0.95, 0.8, Some(0.63), false), None);
        assert_eq!(
            drop_reason("7", 0.95, 0.8, Some(0.61), false),
            Some("too_short")
        );
        assert_eq!(
            drop_reason("ก", 0.99, 0.8, Some(1.), true),
            Some("too_short")
        );
        assert_eq!(
            drop_reason("M", 0.99, 0.8, Some(1.), false),
            Some("too_short")
        );
        assert_eq!(drop_reason("M", 0.99, 0.8, Some(1.), true), None);
    }

    #[test]
    fn decimal_commas_follow_the_lookaround_pattern() {
        for (text, expected) in [
            ("88,226,21 บาท", "88,226.21 บาท"),
            ("280,00", "280.00"),
            ("๑,๒๓๔,๕๖", "๑,๒๓๔.๕๖"),
            ("1,234,567", "1,234,567"),
            ("12,345,678", "12,345,678"),
            ("1,23.4", "1,23.4"),
            ("x1,234,56,7", "x1,234,56,7"),
            ("a 9,99, b 10,5", "a 9,99, b 10,5"),
        ] {
            assert_eq!(decimal_commas(text), expected, "{text}");
        }
    }

    #[test]
    fn script_fixes_respect_word_and_digit_context() {
        assert_eq!(canonical("W.ศ. ๗o.๘๒ New York"), "พ.ศ. ๗๐.๘๒ New York");
        assert_eq!(canonical("นํ้า\u{200b}"), "น้ำ");
    }
}
