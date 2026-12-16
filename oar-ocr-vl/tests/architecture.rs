use std::{
    fs,
    path::{Path, PathBuf},
};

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
    "nemotron_parse",
    "ocria",
    "openocrv2",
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

fn collect_rust_sources(dir: &Path, sources: &mut Vec<PathBuf>) {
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

#[test]
fn guarded_layers_and_models_respect_module_boundaries() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut sources = Vec::new();
    collect_rust_sources(&src_root, &mut sources);
    sources.sort();

    for path in sources {
        let relative = path.strip_prefix(&src_root).expect("source is under src");
        let components: Vec<_> = relative
            .components()
            .filter_map(|component| component.as_os_str().to_str())
            .collect();
        let owner = components.first().copied().unwrap_or_default();
        let guarded_layer = matches!(owner, "backbones" | "document" | "pipeline" | "runtime");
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
            // OvisOCR3 is a prompt/protocol wrapper around the OvisOCR2 engine,
            // and OCRia-1 around the Xiaomi-OCR-0 one.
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
