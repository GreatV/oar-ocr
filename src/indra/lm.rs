//! Beam search with a token n-gram language model, for lines a recognizer
//! is unsure of.
//!
//! A recognizer reads greedily, one best class per step. On a line under
//! the gate confidence, a CTC prefix beam search keeps several readings and
//! the language model breaks close calls between them:
//! `log P_ctc + alpha * log P_lm + beta * tokens`.
//!
//! `lm.npz` (and `lm_<group>.npz`) holds a backoff table: per history
//! length `n`, sorted keys of the (history, token) pairs seen in training
//! with their log-probabilities (`k<n>`, `v<n>`), and sorted history keys
//! with their backoff weights (`hk<n>`, `hb<n>`). A key packs tokens
//! `bits` bits each (0 = line start, `t + 1` = token `t`).

use oar_ocr_core::core::OCRError;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// Bits per token unless the archive says more.
const BITS: u32 = 11;
/// A step whose blank probability is above this only extends every beam
/// with the blank.
const BLANK_SKIP: f64 = 0.999;

/// Sorted keys for a single history length.
struct Table {
    keys: Vec<u64>,
    values: Vec<f32>,
}

impl Table {
    fn get(&self, key: u64) -> Option<f64> {
        self.keys
            .binary_search(&key)
            .ok()
            .map(|i| f64::from(self.values[i]))
    }
}

pub(super) struct NgramLm {
    order: usize,
    uniform: f64,
    bits: u32,
    probabilities: Vec<Table>,
    histories: Vec<Table>,
    /// An upper bound of every log-probability [`Self::logp`] returns.
    max_logp: f64,
}

impl std::fmt::Debug for NgramLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NgramLm")
            .field("order", &self.order)
            .field(
                "entries",
                &self
                    .probabilities
                    .iter()
                    .map(|t| t.keys.len())
                    .sum::<usize>(),
            )
            .finish()
    }
}

impl NgramLm {
    pub(super) fn load(path: &Path) -> Result<Self, OCRError> {
        let fail = |what: String| OCRError::config_error(format!("{}: {what}", path.display()));
        let file = std::fs::File::open(path).map_err(|e| {
            OCRError::model_load_error(path, "cannot open", Some("check the model folder"), Some(e))
        })?;
        let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
            .map_err(|e| fail(format!("not an .npz archive: {e}")))?;
        let mut array = |name: &str| -> Result<Option<Npy>, OCRError> {
            let mut entry = match zip.by_name(&format!("{name}.npy")) {
                Ok(entry) => entry,
                Err(zip::result::ZipError::FileNotFound) => return Ok(None),
                Err(e) => return Err(fail(format!("{name}: {e}"))),
            };
            let mut bytes = Vec::with_capacity(entry.size() as usize);
            entry
                .read_to_end(&mut bytes)
                .map_err(|e| fail(format!("{name}: {e}")))?;
            Npy::parse(&bytes)
                .map(Some)
                .ok_or_else(|| fail(format!("{name} is not a 1-D little-endian .npy array")))
        };
        let need = |a: Option<Npy>, name: &str| a.ok_or_else(|| fail(format!("no {name}")));
        let scalar = |a: Npy, name: &str| {
            if let Npy::Int(v) = a
                && let [value] = v[..]
                && value > 0
            {
                Ok(value as usize)
            } else {
                Err(fail(format!("{name} must be a positive integer")))
            }
        };
        let order = scalar(need(array("order")?, "order")?, "order")?;
        let vocab_size = scalar(need(array("vocab_size")?, "vocab_size")?, "vocab_size")?;
        let bits = match array("bits")? {
            Some(a) => scalar(a, "bits")? as u32,
            None => BITS,
        };
        if order > 7 || bits > 61 / order as u32 {
            return Err(fail(format!(
                "order {order} x {bits} bits do not fit a key"
            )));
        }
        let mut table = |key: &str, val: &str| -> Result<Vec<Table>, OCRError> {
            (0..order)
                .map(|n| {
                    let name = format!("{key}{n}");
                    let Npy::Uint(keys) = need(array(&name)?, &name)? else {
                        return Err(fail(format!("{name} must be uint64")));
                    };
                    let name = format!("{val}{n}");
                    let invalid = || fail(format!("{name} must be float32 like {key}{n}"));
                    let Npy::Float(vals) = need(array(&name)?, &name)? else {
                        return Err(invalid());
                    };
                    if keys.len() != vals.len() {
                        return Err(invalid());
                    }
                    let (keys, values) = if keys.is_sorted() {
                        (keys, vals)
                    } else {
                        let mut pairs: Vec<_> = keys.into_iter().zip(vals).collect();
                        pairs.sort_unstable_by_key(|p| p.0);
                        pairs.into_iter().unzip()
                    };
                    Ok(Table { keys, values })
                })
                .collect()
        };
        let probabilities = table("k", "v")?;
        let histories = table("hk", "hb")?;
        let uniform = -(vocab_size as f64).ln();
        let maximum = |t: &Table| t.values.iter().copied().reduce(f32::max).map(f64::from);
        let top = probabilities
            .iter()
            .filter_map(maximum)
            .fold(uniform, f64::max);
        let backoff: f64 = histories
            .iter()
            .filter_map(maximum)
            .map(|v| v.max(0.0))
            .sum();
        Ok(Self {
            order,
            uniform,
            bits,
            probabilities,
            histories,
            max_logp: top + backoff,
        })
    }

    /// The log-probability of a (history, token) pair packed in one key: the
    /// last `order - 1` history tokens, then the token. The value comes from
    /// the longest seen history that saw the token, plus the backoff weights
    /// of the longer seen histories; with none, all backoffs and a uniform
    /// floor.
    fn logp(&self, key: u64) -> f64 {
        let mut backoffs = [0.0; 7];
        let mut seen = 0;
        for (n, table) in self.histories.iter().enumerate() {
            let history = (key >> self.bits) & ((1 << (self.bits * n as u32)) - 1);
            match table.get(history) {
                Some(weight) => backoffs[n] = weight,
                None if n > 0 => break,
                None => {}
            }
            seen = n + 1;
        }
        let mut sum = 0.0;
        for n in (0..seen).rev() {
            let suffix = key & ((1 << (self.bits * (n as u32 + 1))) - 1);
            if let Some(p) = self.probabilities[n].get(suffix) {
                return sum + p;
            }
            // The longest history initializes the reverse cumulative sum.
            sum = if n + 1 == self.order {
                backoffs[n]
            } else {
                sum + backoffs[n]
            };
        }
        sum + self.uniform
    }
}

/// A 1-D array of an `.npy` file.
enum Npy {
    Int(Vec<i64>),
    Uint(Vec<u64>),
    Float(Vec<f32>),
}

impl Npy {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let rest = bytes.strip_prefix(b"\x93NUMPY")?;
        let (&major, rest) = rest.split_at_checked(2).map(|(v, r)| (&v[0], r))?;
        let (len, rest) = if major == 1 {
            let (l, r) = rest.split_at_checked(2)?;
            (u16::from_le_bytes([l[0], l[1]]) as usize, r)
        } else {
            let (l, r) = rest.split_at_checked(4)?;
            (u32::from_le_bytes([l[0], l[1], l[2], l[3]]) as usize, r)
        };
        let (header, data) = rest.split_at_checked(len)?;
        let header = std::str::from_utf8(header).ok()?;
        if header.contains("'fortran_order': True") {
            return None;
        }
        let descr = header.split("'descr':").nth(1)?.split('\'').nth(1)?;
        let shape = header.split("'shape':").nth(1)?;
        let open = shape.find('(')?;
        let close = shape[open + 1..].find(')')?;
        let shape = &shape[open + 1..open + 1 + close];
        let dims: Vec<usize> = shape
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().ok())
            .collect::<Option<_>>()?;
        if dims.len() > 1 {
            return None;
        }
        let n = dims.first().copied().unwrap_or(1);
        let width = match descr {
            "<i8" | "<u8" => 8,
            "<f4" => 4,
            _ => return None,
        };
        let data = data.get(..n.checked_mul(width)?)?;
        fn decode<const N: usize, T>(data: &[u8], from_le: fn([u8; N]) -> T) -> Vec<T> {
            data.as_chunks::<N>()
                .0
                .iter()
                .copied()
                .map(from_le)
                .collect()
        }
        Some(match descr {
            "<i8" => Self::Int(decode(data, i64::from_le_bytes)),
            "<u8" => Self::Uint(decode(data, u64::from_le_bytes)),
            _ => Self::Float(decode(data, f32::from_le_bytes)),
        })
    }
}

/// `log(exp(a) + exp(b))`.
fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Prefix identity is independent of alignment. When a prefix drops out and
/// later re-enters, it can have a new sequence of emission steps.
#[derive(Clone, Copy)]
struct Beam {
    edge: (usize, i64),
    id: usize,
    path: usize,
    hist: u64,
    b: f64,
    nb: f64,
    s: f64,
}

impl Beam {
    fn score(&self) -> f64 {
        lse(self.b, self.nb) + self.s
    }
}

/// A line's language-model inputs: per step, the blank log-probability and
/// the `k` best classes (blank included) with their log-probabilities.
pub(super) struct Steps<'a> {
    pub blank: &'a [f32],
    pub topv: &'a [f32],
    pub topi: &'a [i64],
    pub k: usize,
}

/// Language-model weights: `alpha` weighs the LM, `beta` rewards each token,
/// and a class under `cand_floor` probability at a step is not tried there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Weights {
    pub alpha: f64,
    pub beta: f64,
    pub beam: usize,
    pub cand_floor: f64,
}

/// CTC prefix beam search over a line's steps: the token ids and the step
/// where each was first emitted.
pub(super) fn beam_search(steps: &Steps, lm: &NgramLm, w: Weights) -> (Vec<i64>, Vec<usize>) {
    let bits = lm.bits;
    let hmask = (1u64 << (bits * (lm.order as u32 - 1))) - 1;
    let log_skip = BLANK_SKIP.ln();
    let log_floor = w.cand_floor.ln();
    let reach = w.beta + w.alpha * lm.max_logp;
    const NEW: usize = usize::MAX;
    let root = Beam {
        edge: (0, 0),
        id: 0,
        path: 0,
        hist: 0,
        b: 0.0,
        nb: f64::NEG_INFINITY,
        s: 0.0,
    };
    let mut beams = vec![root];
    let mut prefixes = HashMap::new();
    let mut paths = vec![(0, 0, 0)];
    let mut next = Vec::new();
    let mut index = HashMap::new();
    let mut ranked = Vec::new();
    for (t, &blank) in steps.blank.iter().enumerate() {
        let blank = f64::from(blank);
        if blank > log_skip {
            for beam in &mut beams {
                beam.b = lse(beam.b, beam.nb) + blank;
                beam.nb = f64::NEG_INFINITY;
            }
            continue;
        }
        let range = t * steps.k..(t + 1) * steps.k;
        let candidates = steps.topi[range.clone()]
            .iter()
            .copied()
            .zip(steps.topv[range].iter().copied().map(f64::from))
            .filter(|&(c, p)| c != 0 && p >= log_floor);
        next.clear();
        index.clear();
        // Insert all incumbents first, keeping their original alignments.
        for beam in &beams {
            let b = lse(beam.b, beam.nb) + blank;
            let nb = candidates
                .clone()
                .filter(|&(c, _)| c == beam.edge.1)
                .fold(f64::NEG_INFINITY, |sum, (_, p)| lse(sum, beam.nb + p));
            index.insert(beam.edge, next.len());
            next.push(Beam { b, nb, ..*beam });
        }
        let floor = if beams.len() >= w.beam {
            next.iter().map(Beam::score).fold(f64::INFINITY, f64::min)
        } else {
            f64::NEG_INFINITY
        };
        for beam in &beams {
            let total = lse(beam.b, beam.nb);
            for (c, p) in candidates.clone() {
                let mass = if c == beam.edge.1 { beam.b } else { total } + p;
                if mass == f64::NEG_INFINITY {
                    continue;
                }
                let edge = (beam.id, c);
                let existing = index.get(&edge).copied();
                let reaches_floor = mass + beam.s + reach >= floor - 1e-9;
                if existing.is_none_or(|i| i >= beams.len()) && !reaches_floor {
                    continue;
                }
                if let Some(i) = existing {
                    next[i].nb = lse(next[i].nb, mass);
                } else {
                    let key = (beam.hist << bits) | (c as u64 + 1);
                    index.insert(edge, next.len());
                    next.push(Beam {
                        edge,
                        id: NEW,
                        path: beam.path,
                        hist: key & hmask,
                        b: f64::NEG_INFINITY,
                        nb: mass,
                        s: beam.s + w.alpha * lm.logp(key) + w.beta,
                    });
                }
            }
        }
        // Stable ties retain insertion order. Only survivors need persistent trie nodes.
        ranked.clear();
        ranked.extend(next.iter().map(|b| (b.score(), *b)));
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        beams.clear();
        for &(_, mut beam) in ranked.iter().take(w.beam) {
            if beam.id == NEW {
                let id = prefixes.len() + 1;
                beam.id = *prefixes.entry(beam.edge).or_insert(id);
                paths.push((beam.path, beam.edge.1, t));
                beam.path = paths.len() - 1;
            }
            beams.push(beam);
        }
    }
    let mut best = &beams[0];
    for beam in &beams[1..] {
        if beam.score() > best.score() {
            best = beam;
        }
    }
    let (mut tokens, mut emitted) = (Vec::new(), Vec::new());
    let mut node = best.path;
    while node != 0 {
        let (parent, token, step) = paths[node];
        tokens.push(token);
        emitted.push(step);
        node = parent;
    }
    tokens.reverse();
    emitted.reverse();
    (tokens, emitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> NgramLm {
        let table = |entries: &[(u64, f32)]| {
            let (keys, values) = entries.iter().copied().unzip();
            Table { keys, values }
        };
        NgramLm {
            bits: 2,
            order: 3,
            uniform: -4f64.ln(),
            max_logp: 0.6,
            probabilities: vec![
                table(&[(2, -0.5), (3, -1.0)]),
                table(&[(11, -0.2)]),
                table(&[(46, -0.1)]),
            ],
            histories: vec![
                table(&[(0, 0.3)]),
                table(&[(2, -0.15), (3, 0.2)]),
                table(&[(9, 0.1), (11, -0.1)]),
            ],
        }
    }

    /// Build all suffix lookups first, then apply the original reverse cumulative backoff.
    fn reference_logp(lm: &NgramLm, key: u64) -> f64 {
        let mut backoff = Vec::new();
        let mut probs = Vec::new();
        for n in 0..lm.order {
            let mask = (1 << (lm.bits * n as u32)) - 1;
            backoff.push(lm.histories[n].get((key >> lm.bits) & mask));
            probs.push(lm.probabilities[n].get(key & ((mask << lm.bits) | ((1 << lm.bits) - 1))));
        }
        let count = (1..lm.order)
            .find(|&n| backoff[n].is_none())
            .unwrap_or(lm.order);
        let mut sum = 0.0;
        for n in (0..count).rev() {
            if let Some(p) = probs[n] {
                return sum + p;
            }
            sum += backoff[n].unwrap_or(0.0);
        }
        sum + lm.uniform
    }

    #[test]
    fn indexed_backoff_matches_all_suffix_lookups() {
        let mut lm = model();
        for _ in 0..2 {
            for key in 0..64 {
                assert_eq!(lm.logp(key).to_bits(), reference_logp(&lm, key).to_bits());
            }
            lm.histories[0].keys.clear();
        }
    }

    #[test]
    fn trie_matches_vec_prefixes_and_emission_steps() {
        let lm = model();
        let blank = [-2., -1., 0., -3., -4., -0.8, -1., -2., -2., 0.];
        let topi = [1, 2, 0].repeat(blank.len());
        let topv: Vec<_> = (0..blank.len())
            .flat_map(|t| match t % 4 {
                0 => [-0.4, -0.4, -2.],
                1 => [-1., -0.1, -2.],
                2 => [-0.2, -4., -2.],
                _ => [-0.1, -0.8, -2.],
            })
            .collect();
        let decode = |beam| {
            let w = Weights {
                alpha: 0.3,
                beta: 0.25,
                beam,
                cand_floor: 0.03,
            };
            let steps = Steps {
                blank: &blank,
                topi: &topi,
                topv: &topv,
                k: 3,
            };
            beam_search(&steps, &lm, w)
        };
        // Golden tokens and emission steps from the original Vec-keyed prefix search.
        // Widths 4 and 12 agree on text but retain different first-insertion alignments.
        assert_eq!(decode(1), (vec![1, 2, 1, 2, 1, 2], vec![0, 1, 3, 4, 6, 8]));
        assert_eq!(decode(4), (vec![2, 1, 2, 1, 2], vec![0, 1, 4, 6, 7]));
        assert_eq!(decode(12), (vec![2, 1, 2, 1, 2], vec![0, 1, 3, 5, 7]));
    }
}
