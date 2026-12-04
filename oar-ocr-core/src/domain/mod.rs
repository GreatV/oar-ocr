//! OCR tasks, model adapters, text regions and document structure.

pub mod adapters;
pub mod doclang;
pub mod structure;
pub mod tasks;
pub mod text_region;

pub use text_region::TextRegion;
// Note: structure module is not re-exported with * to keep explicit separation.
// Tasks exports: LayoutDetectionElement, TableCellDetection (detection outputs)
// Structure exports: LayoutElement, TableCell (enriched results)
// Use domain::structure::* explicitly when needed.
pub use tasks::*;
