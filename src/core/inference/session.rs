//! Helpers for working directly with ONNX Runtime sessions.

use super::initialize_ort_environment;
use crate::core::errors::OCRError;
use crate::core::inference::ModelSource;
use ort::logging::LogLevel;
use ort::session::{Session, builder::SessionBuilder};
use std::path::Path;

const SESSION_CREATION_FAILURE: &str = "failed to create ONNX session";

/// Loads a session with default logging configuration.
pub fn load_session(model_source: impl Into<ModelSource>) -> Result<Session, OCRError> {
    load_session_with(
        model_source,
        |builder| Ok(builder.with_log_level(LogLevel::Error)?),
        Some("verify model file exists and is readable"),
    )
}

/// Creates a [`SessionBuilder`] with a deterministic CPU baseline when
/// `ort/api-22` is enabled.
///
/// Under `ort/api-22`, `SessionBuilder::new()` defaults to
/// `AutoDevicePolicy::MaxEfficiency`, which automatically registers CoreML on
/// macOS even when no accelerator was requested. Resetting the policy to
/// `AutoDevicePolicy::PreferCPU` keeps default and CPU-only sessions on CPU
/// without interfering with explicitly registered execution providers.
pub(super) fn new_session_builder(
    environment: &ort::environment::Environment,
) -> ort::Result<SessionBuilder> {
    let builder = Session::builder(environment)?;
    #[cfg(feature = "ort-api-22")]
    let builder = builder.with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)?;
    Ok(builder)
}

/// Builds a session using a caller-provided builder configuration.
pub(crate) fn load_session_with<F>(
    model_source: impl Into<ModelSource>,
    configure_builder: F,
    suggestion: Option<&str>,
) -> Result<Session, OCRError>
where
    F: FnOnce(SessionBuilder) -> Result<SessionBuilder, ort::Error>,
{
    let source = model_source.into();
    let environment = initialize_ort_environment().map_err(OCRError::session)?;
    let builder = new_session_builder(&environment).map_err(OCRError::session)?;
    let mut builder = configure_builder(builder).map_err(OCRError::session)?;
    let session = match &source {
        ModelSource::Path(path) => builder.commit_from_file(path).map_err(|e| {
            OCRError::model_load_error(path, SESSION_CREATION_FAILURE, suggestion, Some(e))
        })?,
        ModelSource::Memory(bytes) => builder.commit_from_memory(bytes).map_err(|e| {
            OCRError::model_load_error(
                Path::new("<in-memory model>"),
                SESSION_CREATION_FAILURE,
                suggestion,
                Some(e),
            )
        })?,
    };
    Ok(session)
}
