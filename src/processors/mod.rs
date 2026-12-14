//! Image processing utilities for ONNX OCR systems.
//!
//! Re-exports geometric primitives and layout overlap helpers from
//! `oar-ocr-core` alongside classic pre/post-processing kernels.

pub mod db_postprocess;
mod decode;
pub mod formula_preprocess;
pub mod layout_postprocess;
pub mod layout_sorting;
mod normalization;
pub mod resize_detection;
pub mod resize_recognition;
pub mod simd;
mod sorting;
pub mod table_ocr_split;
pub mod table_structure_decode;
pub mod types;
pub mod unimernet_preprocess;
pub mod uvdoc_postprocess;
mod vector;

// Re-export shared pure-Rust geometry and layout utilities from oar-ocr-core.
pub use oar_ocr_core::processors::layout_utils;
pub use oar_ocr_core::processors::{BoundingBox, MinAreaRect, Point, get_overlap_removal_indices};

// Shared implementation detail of DB geometry and the high-level reading pipeline.
#[doc(hidden)]
pub use vector::Vector2;

pub use crate::utils::{Topk, TopkResult};
pub use db_postprocess::*;
pub(crate) use decode::CTCArgmaxOutput;
pub use decode::*;
pub use formula_preprocess::{FormulaPreprocessParams, FormulaPreprocessor, normalize_latex};
pub use layout_postprocess::*;
pub use normalization::*;
pub use resize_detection::*;
pub use resize_recognition::*;
pub use sorting::{
    SortDirection, calculate_overlap_ratio, quad_box_order, sort_by_xycut, sort_quad_boxes,
};
pub use table_ocr_split::{
    CrossCellDetection, SplitConfig, SplitOcrResult, SplitSegment, create_expanded_ocr_for_table,
    detect_cross_cell_ocr_boxes, split_ocr_box_at_cell_boundaries, split_text_by_ratio,
};
pub use table_structure_decode::{
    CellGridInfo, TableBoxNormalization, TableStructureDecode, TableStructureDecodeOutput,
    parse_cell_grid_info, wrap_table_html, wrap_table_html_with_content,
};
pub use types::*;
pub use unimernet_preprocess::{UniMERNetPreprocessParams, UniMERNetPreprocessor};
pub use uvdoc_postprocess::*;

mod contours;
mod ctc_frames;
mod db_opencv;
pub(crate) mod line_kernels;
pub mod raster;
pub use ctc_frames::{CtcFrame, CtcReading};
