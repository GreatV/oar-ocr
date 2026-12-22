//! Candidate selection, learned read/accept gates and alignment with the text reader.
use super::prose::{ACCENT, accent, alignment, merge};
use super::{LazyLock, LineText, MATH_MIN_CONF, OCRError, Path, Regex, has_math};
use crate::indra::{order::is_digit, rtl::is_letter};
use serde::Deserialize;
use std::collections::HashSet;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

#[derive(Debug, Deserialize)]
struct ReadGate {
    w: [f64; 16],
    b: f64,
    z_min: f64,
}
#[derive(Debug, Deserialize)]
struct Acceptance {
    w: Vec<f64>,
    mu: Vec<f64>,
    sd: Vec<f64>,
    tau: f64,
}

#[derive(Debug)]
pub(super) struct Filters {
    chars: HashSet<char>,
    read: Option<ReadGate>,
    accept: Option<Acceptance>,
}

impl Filters {
    pub fn load(dir: &Path, tokens: &[String]) -> Result<Self, OCRError> {
        fn optional<T: serde::de::DeserializeOwned>(
            dir: &Path,
            name: &str,
        ) -> Result<Option<T>, OCRError> {
            let path = dir.join(name);
            if !path.is_file() {
                return Ok(None);
            }
            serde_json::from_value(crate::indra::read_json(&path)?)
                .map(Some)
                .map_err(|e| OCRError::config_error(format!("{name}: {e}")))
        }
        let accept: Option<Acceptance> = optional(dir, "math_accept.json")?;
        if let Some(h) = &accept
            && (!(7..=8).contains(&h.mu.len())
                || h.w.len() != h.mu.len() + 1
                || h.sd.len() != h.mu.len()
                || h.sd.contains(&0.))
        {
            return Err(OCRError::config_error(
                "Invalid math_accept.json feature dimensions or scale",
            ));
        }
        Ok(Self {
            chars: tokens
                .iter()
                .filter(|s| s.chars().count() == 1)
                .filter_map(|s| s.chars().next())
                .collect(),
            read: optional(dir, "math_gate.json")?,
            accept,
        })
    }
    pub fn can_read(&self, text: &str) -> bool {
        static LATIN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\p{Latin}").unwrap());
        let (mut latin, mut other, mut run, mut covered, mut letters) = (0, 0, 0, 0, 0);
        for c in text.chars().chain([' ']) {
            if c.general_category_group() == GeneralCategoryGroup::Mark {
                if run > 0 {
                    run += 1;
                }
                continue;
            }
            if is_letter(c) {
                letters += 1;
                covered += usize::from(self.chars.contains(&c));
                if !LATIN.is_match(c.encode_utf8(&mut [0; 4])) {
                    run += 1;
                    continue;
                }
                latin += 1;
            }
            if run >= 2 {
                other += run
            }
            run = 0;
        }
        other == 0 || latin > other || (letters > 0 && covered * 10 >= letters * 9)
    }
    pub fn read(&self, d: &str, p: f32, count: usize, max: f32, candidates: usize) -> bool {
        let Some(g) = &self.read else { return true };
        let len = d.chars().count();
        let ratio = |test: fn(char) -> bool| {
            d.chars().filter(|&c| test(c)).count() as f64 / len.max(1) as f64
        };
        let x = [
            p as f64,
            (len as f64).ln_1p(),
            ratio(is_digit),
            ratio(is_letter),
            ratio(|c| "=+-*/<>^_∑∫√≤≥±×÷∂∞≈≠∈∀∃→←|".contains(c)),
            ratio(|c| "$€£¥%".contains(c)),
            ratio(|c| c == ' '),
            d.split_whitespace().count() as f64,
            ratio(|c| ('\u{370}'..='\u{3ff}').contains(&c)),
            f64::from(d.contains('=')),
            ratio(char::is_uppercase),
            (count as f64).ln_1p(),
            max as f64,
            (candidates as f64).ln_1p(),
            1.,
            0.,
        ];
        g.b + g.w.iter().zip(x).map(|(w, v)| w * v).sum::<f64>() >= g.z_min
    }

    pub fn accept(&self, text: String, conf: f64, line: &LineText) -> Option<(String, bool)> {
        static COMMAND: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[a-zA-Z]+").unwrap());
        if !text.contains('$') {
            return None;
        }
        let parts: Vec<_> = text.split('$').collect();
        if parts.iter().step_by(2).any(|p| {
            COMMAND.is_match(p) || (self.accept.is_some() && p.contains(['^', '_', '{', '}']))
        }) {
            return None;
        }
        let draft = &line.text;
        let accented = draft.chars().any(accent);
        let ok = parts
            .iter()
            .skip(1)
            .step_by(2)
            .any(|p| !(accented && ACCENT.is_match(p)) && has_math(&format!("${}$", p)));
        let Some(h) = &self.accept else {
            return (ok && conf >= MATH_MIN_CONF).then(|| (merge(&text, draft, true), true));
        };
        let signature = |c: &char| c.is_ascii_alphanumeric() || "+-=<>()/".contains(*c);
        let a: Vec<_> = draft.nfkc().filter(signature).collect();
        let b: Vec<_> = COMMAND
            .replace_all(&text, " ")
            .chars()
            .filter(signature)
            .collect();
        let agreement = if a.is_empty() && b.is_empty() {
            1.
        } else {
            2. * alignment(&a, &b).len() as f64 / (a.len() + b.len()) as f64
        };
        let inside = parts
            .iter()
            .skip(1)
            .step_by(2)
            .map(|s| s.chars().count())
            .sum::<usize>() as f64
            / text.chars().filter(|&c| c != '$').count().max(1) as f64;
        let ok = f64::from(ok);
        let pass = |table: f64| {
            let x = [
                conf,
                line.conf,
                ok,
                inside,
                agreement,
                (text.split_whitespace().count() as f64).ln_1p(),
                ok * conf,
                table,
            ];
            let z = h.w[0]
                + h.w[1..]
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w * (x[i] - h.mu[i]) / h.sd[i])
                    .sum::<f64>();
            1. / (1. + (-z).exp()) >= h.tau
        };
        pass(0.).then(|| (merge(&text, draft, ok > 0.), pass(1.)))
    }
}
