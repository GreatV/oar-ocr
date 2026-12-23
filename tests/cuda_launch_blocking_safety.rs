use std::process::Command;

const VARIABLE: &str = "CUDA_LAUNCH_BLOCKING";

#[test]
#[allow(deprecated)]
fn preserves_inherited_value() {
    let before = std::env::var_os(VARIABLE);
    oar_ocr::core::inference::ensure_cuda_launch_blocking();
    assert_eq!(std::env::var_os(VARIABLE), before);
}

#[test]
fn check_unset_disabled_and_enabled_in_fresh_processes() {
    for value in [None, Some("0"), Some("1")] {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "preserves_inherited_value"]);
        if let Some(value) = value {
            child.env(VARIABLE, value);
        } else {
            child.env_remove(VARIABLE);
        }
        let output = child.output().unwrap();
        assert!(output.status.success(), "{VARIABLE}={value:?}: {output:?}");
    }
}
