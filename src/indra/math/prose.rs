//! Recover non-ASCII prose from the CTC draft without changing LaTeX.
use super::{LazyLock, Regex};
use crate::indra::rtl::is_letter;
use unicode_normalization::UnicodeNormalization;

pub(super) static ACCENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*\\(?:hat|bar|dot|ddot|tilde|acute|grave|breve|check)\s*\{\s*\\?[A-Za-z]{1,8}\s*\}\s*$").unwrap()
});
// SequenceMatcher with autojunk disabled. Recursively match the longest
// common contiguous run, preferring the earliest offsets on ties.
pub(super) fn alignment<T: Eq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let mut stack = vec![(0, a.len(), 0, b.len())];
    let mut pairs = Vec::new();
    while let Some((lo, hi, start, end)) = stack.pop() {
        let mut lengths = vec![0; end - start];
        let (mut ai, mut bj, mut best) = (0, 0, 0);
        for (i, x) in a.iter().enumerate().take(hi).skip(lo) {
            let mut prev = 0;
            for (j, y) in b[start..end].iter().enumerate() {
                let n = if x == y { prev + 1 } else { 0 };
                prev = std::mem::replace(&mut lengths[j], n);
                if n > best {
                    (ai, bj, best) = (i + 1 - n, start + j + 1 - n, n);
                }
            }
        }
        if best == 0 {
            continue;
        }
        pairs.extend((0..best).map(|i| (ai + i, bj + i)));
        if lo < ai && start < bj {
            stack.push((lo, ai, start, bj));
        }
        if ai + best < hi && bj + best < end {
            stack.push((ai + best, hi, bj + best, end));
        }
    }
    pairs.sort_unstable();
    pairs
}

fn fold(c: char) -> char {
    std::iter::once(c)
        .nfkd()
        .next()
        .unwrap_or(c)
        .to_lowercase()
        .next()
        .unwrap_or(c)
}
pub(super) fn accent(c: char) -> bool {
    is_letter(c) && Some(fold(c)) != c.to_lowercase().next()
}

fn restore_accents(text: &str, draft: &str) -> String {
    if draft.is_ascii() {
        return text.to_owned();
    }
    let mut chars: Vec<_> = text.chars().collect();
    let mut math = false;
    let mut positions = Vec::new();
    let mut a = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        if c == '$' {
            math = !math;
        }
        if !math && is_letter(c) {
            positions.push(i);
            a.push(fold(c));
        }
    }
    let raw: Vec<_> = draft.chars().filter(|&c| is_letter(c)).collect();
    let b: Vec<_> = raw.iter().copied().map(fold).collect();
    let (mut l, mut r) = (0, 0);
    for (i, j) in alignment(&a, &b).into_iter().chain([(a.len(), b.len())]) {
        if i - l == j - r && i - l <= 2 {
            for k in 0..i - l {
                if accent(raw[r + k]) {
                    chars[positions[l + k]] = raw[r + k];
                }
            }
        }
        if i < a.len() && accent(raw[j]) {
            chars[positions[i]] = raw[j];
        }
        l = i + 1;
        r = j + 1;
    }
    chars.into_iter().collect()
}

// Only compare look-alikes during alignment. The result uses the original glyphs.
fn look(c: char) -> char {
    let c = fold(c);
    if c.is_ascii() {
        return c;
    }
    "авсеһіјкмнорѕтухьԁԛԝгєαβεηικνορτυχωϲϳıȷłđðħŧøœæßþƿəɛɔ"
        .chars()
        .zip("abcehijkmhopstyxbdqwreabenikvoptuxwcjijlddhtooabppeeo".chars())
        .find_map(|(from, to)| (c == from).then_some(to))
        .unwrap_or(c)
}

// A command occupies one unit. Ignore styling, braces and script markers.
fn units(text: &str) -> impl Iterator<Item = (String, std::ops::Range<usize>)> + '_ {
    static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[A-Za-z]+|\S").unwrap());
    const GREEK: &str = "alpha beta gamma delta epsilon zeta eta theta iota kappa lamda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega";
    TOKEN.find_iter(text).filter_map(|m| {
        let s = m.as_str();
        let key = if let Some(name) = s.strip_prefix('\\') {
            if matches!(
                name,
                "mathrm"
                    | "mathbf"
                    | "mathit"
                    | "mathsf"
                    | "mathtt"
                    | "mathcal"
                    | "mathbb"
                    | "boldsymbol"
                    | "textbf"
                    | "textit"
                    | "textrm"
                    | "text"
                    | "operatorname"
                    | "quad"
                    | "qquad"
            ) {
                return None;
            }
            GREEK
                .split_whitespace()
                .zip("αβγδεζηθικλμνξοπρστυφχψω".chars())
                .find_map(|(n, c)| {
                    (n == name.trim_start_matches("var")).then(|| look(c).to_string())
                })
                .unwrap_or_else(|| s.to_string())
        } else if "{}^_~".contains(s) {
            return None;
        } else {
            look(s.chars().next()?).to_string()
        };
        Some((key, m.range()))
    })
}

pub(super) fn merge(reading: &str, draft: &str, restore: bool) -> String {
    let fallback = if restore {
        restore_accents(reading, draft)
    } else {
        reading.to_owned()
    };
    if !draft.chars().any(|c| !c.is_ascii() && is_letter(c))
        || !reading.matches('$').count().is_multiple_of(2)
    {
        return fallback;
    }
    let accented = draft.chars().any(accent);
    let mut parts = vec![String::new()];
    let mut output = vec![String::new()];
    // An accent rendered as a standalone formula is one missing prose glyph.
    for (i, (s, t)) in reading.split('$').zip(fallback.split('$')).enumerate() {
        let k = parts.len() - 1;
        if i % 2 == 0 {
            parts[k].push_str(s);
            output[k].push_str(t);
        } else if accented && ACCENT.is_match(s) {
            parts[k].push('\0');
            output[k].push_str(&format!("${t}$"));
        } else {
            parts.extend([s.into(), String::new()]);
            output.extend([format!("${t}$"), String::new()]);
        }
    }

    let mut keys = Vec::new();
    let mut prose = Vec::new();
    let mut ranges = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let start = keys.len();
        if i % 2 == 0 {
            keys.extend(
                part.chars()
                    .filter(|c| !c.is_whitespace())
                    .map(|c| look(c).to_string()),
            );
            ranges.push(start..keys.len());
        } else {
            keys.extend(units(part).map(|p| p.0));
        }
        prose.resize(keys.len(), i % 2 == 0);
    }
    let (plain, offsets): (Vec<_>, Vec<_>) = units(draft).unzip();
    let pairs = alignment(&keys, &plain);
    let total = prose.iter().filter(|&&b| b).count();
    let hits = pairs.iter().filter(|&&(i, _)| prose[i]).count();
    if total == 0 || 5 * hits < 3 * total {
        return fallback;
    }

    let mut map = vec![0..0; keys.len()];
    let mut matched = vec![false; keys.len()];
    let (mut l, mut r) = (0, 0);
    for (i, j) in pairs.into_iter().chain([(keys.len(), plain.len())]) {
        // At one formula boundary, allocate a character per missing prose
        // glyph at the edge and leave the rest to the formula.
        let kinds = &prose[l..i];
        let boundary = kinds.windows(2).filter(|w| w[0] != w[1]).count() == 1;
        for k in l..i {
            if !prose[k] {
                continue;
            }
            let at = |p: usize| {
                if !boundary {
                    r + (p - l) * (j - r) / (i - l)
                } else if kinds[0] {
                    (r + p - l).min(j)
                } else {
                    j.saturating_sub(i - p).max(r)
                }
            };
            map[k] = at(k)..at(k + 1);
        }
        if i < keys.len() {
            map[i] = j..j + 1;
            matched[i] = true;
        }
        (l, r) = (i + 1, j + 1);
    }
    for (k, range) in ranges
        .into_iter()
        .enumerate()
        .filter(|(_, r)| !r.is_empty())
    {
        let a = map[range.start].start;
        let b = map[range.end - 1].end;
        if b <= a {
            continue;
        }
        let sub = &draft[offsets[a].start..offsets[b - 1].end];
        let current = &mut output[k * 2];
        let missing = sub
            .chars()
            .filter(|&c| !c.is_ascii() && is_letter(c))
            .any(|c| sub.matches(c).count() > current.matches(c).count());
        if !missing {
            continue;
        }
        let hits = matched[range.clone()].iter().filter(|&&b| b).count();
        if hits * 2 < range.len() || (b - a) * 2 < range.len() || b - a > 2 * range.len() {
            return fallback;
        }
        let part = &parts[k * 2];
        let left = &part[..part.len() - part.trim_start().len()];
        let right = &part[part.trim_end().len()..];
        *current = format!("{left}{sub}{right}");
    }
    output.concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prose_preserves_draft_letters_and_decoder_formula() {
        assert_eq!(
            merge("Ta co $x ^ 2$ og pa fast", "Ta có x² og þá fæst", true),
            "Ta có $x ^ 2$ og þá fæst"
        );
        assert_eq!(merge("$x _ 1$", "x₁ và ký tự", true), "$x _ 1$");
    }
}
