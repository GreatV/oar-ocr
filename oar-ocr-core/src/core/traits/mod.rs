//! Traits for OCR tasks and their model adapters.

pub mod adapter;
pub mod task;
pub mod task_def;

pub use adapter::{AdapterBuilder, AdapterInfo, ModelAdapter, OrtConfigurable};
pub use task::{ImageTaskInput, Task, TaskType};
pub use task_def::TaskDefinition;
