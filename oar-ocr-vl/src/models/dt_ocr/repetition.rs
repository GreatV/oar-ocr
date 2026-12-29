//! DT-OCR's repetition guard runs on decoded Unicode, before OTSL conversion.
use std::collections::HashMap;

pub(super) fn suspicious(text: &str, length: bool) -> bool {
    if length {
        return true;
    }
    let mut previous = None;
    let (mut run, mut longest, mut total) = (0, 0, 0);
    for c in text.chars() {
        if c.is_whitespace() {
            previous = None;
            continue;
        }
        total += 1;
        run = if previous == Some(c) { run + 1 } else { 1 };
        previous = Some(c);
        longest = longest.max(run);
    }
    if longest >= 128 && (longest >= 512 || longest * 2 >= total) {
        return true;
    }
    let normalized: Vec<_> = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .collect();
    if normalized.len() < 512 {
        return false;
    }
    for width in 1..=256.min(normalized.len() / 8) {
        let unit = &normalized[normalized.len() - width..];
        let count = normalized
            .rchunks_exact(width)
            .take_while(|chunk| *chunk == unit)
            .count();
        if count >= 8 && width * count >= 512 && width * count * 2 >= normalized.len() {
            return true;
        }
    }
    let mut counts = HashMap::new();
    let mut lines = 0;
    for line in text.lines().map(str::trim).filter(|s| !s.is_empty()) {
        lines += 1;
        *counts.entry(line).or_insert(0usize) += 1;
    }
    counts
        .into_iter()
        .any(|(line, n)| n >= 8 && n * 5 >= lines * 4 && line.chars().count() * n >= 512)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard_counts_characters_and_checks_density() {
        assert!(suspicious("a", true));
        assert!(!suspicious(&"字".repeat(127), false));
        assert!(suspicious(&"字".repeat(128), false));
        assert!(!suspicious(
            &format!("{}{}", "字".repeat(128), "ab".repeat(65)),
            false
        ));
        assert!(suspicious(&"甲乙".repeat(256), false));
        assert!(!suspicious(&"甲乙".repeat(255), false));
        let row = "ab".repeat(32);
        assert!(suspicious(
            &format!("{}other\nend", format!("{row}\n").repeat(8)),
            false
        ));
        assert!(!suspicious(
            &format!("{}other\nend\nmore", format!("{row}\n").repeat(8)),
            false
        ));
    }
}
