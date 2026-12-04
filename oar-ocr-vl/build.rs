use std::{fs, path::Path, process::Command};

const MIN_CUDA_COMPUTE_CAP: u32 = 80;
const MODEL_MODULES: &[&str] = &[
    "chandra_ocr",
    "glmocr",
    "granite_docling",
    "hpd_parsing",
    "hunyuanocr",
    "infinity_parser2",
    "jina_ocr",
    "lighton_ocr",
    "mineru",
    "mineru_diffusion",
    "minicpm_ocr",
    "monkeyocrv2",
    "ocria",
    "ovisocr2",
    "ovisocr3",
    "oxr",
    "paddleocr_vl",
    "pp_doclayout",
    "teleocr",
    "typhoon_ocr",
    "unlimited_ocr",
    "venusocr",
    "wevisdoc",
    "xiaomi_ocr",
    "youtu_parsing_omni",
];

fn collect_rust_sources(dir: &Path, sources: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("failed to scan Rust source directory {dir:?}: {error}"))
    {
        let path = entry.expect("failed to read Rust source entry").path();
        if path.is_dir() {
            collect_rust_sources(&path, sources);
        } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
            sources.push(path);
        }
    }
}

fn validate_architecture() {
    let mut sources = Vec::new();
    collect_rust_sources(Path::new("src"), &mut sources);
    sources.sort();
    for path in sources {
        println!("cargo:rerun-if-changed={}", path.display());
        let relative = path.strip_prefix("src").expect("source is under src");
        let components: Vec<_> = relative
            .components()
            .filter_map(|component| component.as_os_str().to_str())
            .collect();
        let owner = components.first().copied().unwrap_or_default();
        let guarded_layer = matches!(owner, "backbones" | "pipeline" | "runtime");
        let model_owner = if owner == "models" {
            components
                .get(1)
                .copied()
                .filter(|module| MODEL_MODULES.contains(module))
        } else {
            MODEL_MODULES.contains(&owner).then_some(owner)
        };
        if !guarded_layer && model_owner.is_none() {
            continue;
        }
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("failed to read {path:?}: {error}"));
        if guarded_layer {
            assert!(
                !source.contains("crate::utils"),
                "architecture violation: {path:?} depends on the compatibility utils facade; import the owning runtime, pipeline, or render layer directly"
            );
        }
        for model in MODEL_MODULES {
            if model_owner == Some(*model) {
                continue;
            }
            // OvisOCR3 is a prompt/protocol wrapper around the OvisOCR2 engine, and OCRia-1 around the Xiaomi-OCR-0 one.
            if matches!(
                (model_owner, *model),
                (Some("ovisocr3"), "ovisocr2") | (Some("ocria"), "xiaomi_ocr")
            ) {
                continue;
            }
            let dependency = format!("crate::{model}::");
            assert!(
                !source.contains(&dependency),
                "architecture violation: {path:?} depends on concrete model module {model:?}; move shared code to runtime/backbones or add an API adapter"
            );
        }
    }
}

fn parse_compute_cap(value: &str) -> Option<(String, u32)> {
    let value = value.trim().to_ascii_lowercase();
    let value = value
        .strip_prefix("compute_")
        .or_else(|| value.strip_prefix("sm_"))
        .unwrap_or(&value)
        .replace('.', "");
    let digit_count = value.bytes().take_while(u8::is_ascii_digit).count();
    if digit_count == 0 {
        return None;
    }
    let (digits, suffix) = value.split_at(digit_count);
    if !matches!(suffix, "" | "a" | "f") {
        return None;
    }
    let mut base = digits.parse::<u32>().ok()?;
    if base < 20 {
        base *= 10;
    }
    Some((format!("{base}{suffix}"), base))
}

fn detect_local_compute_cap() -> Option<u32> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| parse_compute_cap(line).map(|(_, base)| base))
        // PTX compiled for the oldest GPU reported by nvidia-smi remains
        // loadable on newer GPUs in a heterogeneous machine.
        .min()
}

fn cuda_compute_arch() -> String {
    if let Ok(value) = std::env::var("CUDA_COMPUTE_CAP") {
        let (arch, base) = parse_compute_cap(&value).unwrap_or_else(|| {
            panic!(
                "invalid CUDA_COMPUTE_CAP={value:?}; expected values such as 89, 8.9, sm_89, or compute_89"
            )
        });
        assert!(
            base >= MIN_CUDA_COMPUTE_CAP,
            "oar-ocr-vl CUDA kernels require compute capability 8.0 or newer; got CUDA_COMPUTE_CAP={value:?}"
        );
        return format!("compute_{arch}");
    }

    match detect_local_compute_cap() {
        Some(base) if base >= MIN_CUDA_COMPUTE_CAP => format!("compute_{base}"),
        Some(base) => {
            println!(
                "cargo:warning=detected GPU compute capability {base} is below the oar-ocr-vl CUDA kernel minimum; compiling forward-compatible compute_{MIN_CUDA_COMPUTE_CAP} PTX"
            );
            format!("compute_{MIN_CUDA_COMPUTE_CAP}")
        }
        None => {
            println!(
                "cargo:warning=could not detect a CUDA GPU; compiling compute_{MIN_CUDA_COMPUTE_CAP} PTX (set CUDA_COMPUTE_CAP to override for cross/headless builds)"
            );
            format!("compute_{MIN_CUDA_COMPUTE_CAP}")
        }
    }
}

fn collect_cuda_sources(dir: &Path, sources: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("failed to scan CUDA source directory {dir:?}: {error}"))
    {
        let path = entry.expect("failed to read CUDA source entry").path();
        if path.is_dir() {
            collect_cuda_sources(&path, sources);
        } else if path.extension().and_then(|extension| extension.to_str()) == Some("cu") {
            sources.push(path);
        }
    }
}

fn validate_cuda_aggregator(sources: &[std::path::PathBuf]) {
    let aggregator_path = Path::new("src/cuda_kernels.cu");
    let aggregator = fs::read_to_string(aggregator_path)
        .unwrap_or_else(|error| panic!("failed to read {aggregator_path:?}: {error}"));
    for source in sources {
        if source == aggregator_path {
            continue;
        }
        let relative = source
            .strip_prefix("src")
            .expect("CUDA sources are collected under src")
            .to_string_lossy()
            .replace('\\', "/");
        let include = format!("#include \"{relative}\"");
        assert!(
            aggregator.lines().any(|line| line.trim() == include),
            "{aggregator_path:?} must include CUDA source {source:?} as {include:?}"
        );
    }
}

fn nvcc_major_version(nvcc: &std::ffi::OsStr) -> Option<u32> {
    let output = Command::new(nvcc).arg("--version").output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    // The last line reads "Cuda compilation tools, release 13.2, V13.2.78".
    let release = stdout
        .lines()
        .find_map(|line| line.split("release ").nth(1).map(str::to_owned))?;
    release
        .split([',', ' '])
        .next()?
        .split('.')
        .next()?
        .parse()
        .ok()
}

fn main() {
    validate_architecture();
    let mut cuda_sources = Vec::new();
    collect_cuda_sources(Path::new("src"), &mut cuda_sources);
    cuda_sources.sort();
    for source in &cuda_sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    validate_cuda_aggregator(&cuda_sources);
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo:rerun-if-env-changed=NVCC");
    let metal_enabled = std::env::var_os("CARGO_FEATURE_METAL").is_some();
    let cuda_enabled = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    // The build host triple (e.g. x86_64-pc-windows-msvc): -Xcompiler options
    // go to the *host* compiler, so gate MSVC-only flags on HOST, not target.
    let host_is_msvc = std::env::var("HOST")
        .map(|host| host.ends_with("-msvc"))
        .unwrap_or_default();

    if metal_enabled && target_os != "macos" {
        panic!("oar-ocr-vl feature `metal` is only supported on macOS targets");
    }

    if cuda_enabled {
        let cuda_arch = cuda_compute_arch();
        let nvcc = std::env::var_os("NVCC").unwrap_or_else(|| "nvcc".into());
        let out_dir = std::path::PathBuf::from(
            std::env::var_os("OUT_DIR").expect("Cargo always sets OUT_DIR"),
        );
        let mut command = Command::new(&nvcc);
        command
            .args(["--ptx", "--std=c++17", "-O3"])
            .arg(format!("--gpu-architecture={cuda_arch}"));
        // CUDA 13 CCCL headers fatal out (MSVC C1189) under cl.exe's
        // traditional preprocessor; request the conforming one.
        if host_is_msvc && nvcc_major_version(&nvcc).is_some_and(|major| major >= 13) {
            command.arg("-Xcompiler").arg("/Zc:preprocessor");
        }
        let output = command
            .arg("-o")
            .arg(out_dir.join("oar_vl_kernels.ptx"))
            .arg("src/cuda_kernels.cu")
            .output()
            .unwrap_or_else(|error| {
                panic!(
                    "failed to invoke {:?} for oar-ocr-vl CUDA kernels; install the CUDA toolkit or set NVCC to the compiler path: {error}",
                    nvcc
                )
            });
        if !output.status.success() {
            panic!(
                "{:?} failed for oar-ocr-vl CUDA kernels ({cuda_arch}):\n{}",
                nvcc,
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
