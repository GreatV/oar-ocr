//! Common utilities for oar-ocr-vl examples.

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum Dtype {
    Auto,
    Bf16,
    F16,
    F32,
}

impl From<Dtype> for oar_ocr_vl::DTypePolicy {
    fn from(value: Dtype) -> Self {
        use oar_ocr_vl::DType;
        match value {
            Dtype::Auto => Self::Auto,
            Dtype::Bf16 => Self::Fixed(DType::BF16),
            Dtype::F16 => Self::Fixed(DType::F16),
            Dtype::F32 => Self::Fixed(DType::F32),
        }
    }
}

#[allow(dead_code)]
pub mod structure_match;

/// Initializes the tracing subscriber for logging in examples.
#[allow(dead_code)]
pub fn init_tracing() {
    use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    tracing_subscriber::registry()
        .with(env_filter)
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .init();
}

/// Stable FNV-1a fingerprint used to compare generated token streams.
#[allow(dead_code)]
pub fn token_fingerprint(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0xcbf29ce484222325_u64, |hash, token| {
        (hash ^ u64::from(*token)).wrapping_mul(0x100000001b3)
    })
}

#[allow(dead_code)]
pub fn print_preview(tag: &str, text: &str) {
    let preview: String = text.chars().take(400).collect();
    let preview_chars = preview.chars().count();
    let total_chars = text.chars().count();
    println!("--- {tag} (first {preview_chars} chars) ---");
    println!("{preview}");
    if total_chars > preview_chars {
        println!("... [{} more chars]", total_chars - preview_chars);
    }
}

#[allow(dead_code)]
pub fn print_diff(baseline: &str, other: &str) {
    let common = baseline
        .chars()
        .zip(other.chars())
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "Lengths: baseline={}, other={}, common prefix={}",
        baseline.len(),
        other.len(),
        common
    );
    let snippet =
        |s: &str, start: usize| -> String { s.chars().skip(start).take(80).collect::<String>() };
    eprintln!("baseline[{common}..]:  {:?}", snippet(baseline, common));
    eprintln!("other[{common}..]:     {:?}", snippet(other, common));
}
