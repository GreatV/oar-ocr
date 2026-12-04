//! Task-level adapters.
//!
//! This module contains task-specific adapters that use models and adapt their
//! outputs to specific task formats. Adapters bridge the gap between pure model
//! implementations and task requirements.

// Builder utilities
pub mod builder_config;

// Detection task adapters
pub mod layout_detection_adapter;
mod pp_doclayout_v4;
pub mod seal_text_detection_adapter;
pub mod table_cell_detection_adapter;
pub mod text_detection_adapter;

// Recognition task adapters
pub mod text_recognition_adapter;

// Classification adapters
pub mod document_orientation_adapter;
pub mod preprocessing;
pub mod table_classification_adapter;
pub mod table_structure_recognition_adapter;
pub mod text_line_orientation_adapter;

// Formula recognition adapters
pub mod formula_recognition_adapter;

// Rectification adapters
pub mod document_rectification_adapter;

// Re-export detection adapters
pub use seal_text_detection_adapter::{SealTextDetectionAdapter, SealTextDetectionAdapterBuilder};
pub use text_detection_adapter::{
    LineDetections, TextDetectionAdapter, TextDetectionAdapterBuilder,
};

// Re-export layout detection adapters
pub use layout_detection_adapter::{
    LayoutDetectionAdapter, LayoutDetectionAdapterBuilder, LayoutModelConfig, PPDocLayoutAdapter,
    PPDocLayoutAdapterBuilder, PicoDetLayoutAdapter, PicoDetLayoutAdapterBuilder,
    RTDetrLayoutAdapter, RTDetrLayoutAdapterBuilder,
};
pub use table_cell_detection_adapter::{
    RTDetrTableCellAdapterBuilder, TableCellDetectionAdapter, TableCellDetectionAdapterBuilder,
    TableCellModelConfig,
};

// Re-export recognition adapters
pub use text_recognition_adapter::{TextRecognitionAdapter, TextRecognitionAdapterBuilder};

// Re-export classification adapters
pub use document_orientation_adapter::{
    DocumentOrientationAdapter, DocumentOrientationAdapterBuilder,
};
pub use table_classification_adapter::{
    TableClassificationAdapter, TableClassificationAdapterBuilder,
};
pub use table_structure_recognition_adapter::{
    SLANetWiredAdapterBuilder, SLANetWirelessAdapterBuilder, TableStructureRecognitionAdapter,
};
pub use text_line_orientation_adapter::{
    TextLineOrientationAdapter, TextLineOrientationAdapterBuilder,
};

// Re-export formula recognition adapters
pub use formula_recognition_adapter::{
    FormulaModelConfig, FormulaRecognitionAdapter, PPFormulaNetAdapter, PPFormulaNetAdapterBuilder,
    UniMERNetAdapterBuilder, UniMERNetFormulaAdapter,
};

// Re-export rectification adapters
pub use document_rectification_adapter::{UVDocRectifierAdapter, UVDocRectifierAdapterBuilder};

/// Defaults an unset CUDA `cudnn_conv_algo_search` to `Heuristic` for fixed-shape
/// models (layout detection, table cells, table structure, table classification).
///
/// The crate's global `Default` choice exists for variable-size OCR inputs, where
/// every new width re-runs cuDNN 9 plan selection. Fixed-shape models always resize
/// to one constant spatial shape, so heuristic selection runs once. Explicit
/// provider settings take precedence.
pub(super) fn prefer_heuristic_cudnn_search(
    mut config: crate::core::config::OrtSessionConfig,
) -> crate::core::config::OrtSessionConfig {
    use crate::core::config::OrtExecutionProvider;
    for provider in config.execution_providers.iter_mut().flatten() {
        if let OrtExecutionProvider::CUDA {
            cudnn_conv_algo_search: search @ None,
            ..
        } = provider
        {
            *search = Some("Heuristic".to_string());
        }
    }
    config
}
