//! Shared pure-Rust geometric primitives and layout overlap helpers.

mod geometry;
pub mod layout_utils;

pub use geometry::*;
pub use layout_utils::get_overlap_removal_indices;
