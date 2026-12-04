use super::*;
use crate::core::inference::TensorOutput;
use ort::session::SessionInputs;
use ort::value::TensorRef;
use std::borrow::Cow;

/// Represents a tensor input of various dimensions for generic inference.
///
/// This enum allows passing tensors of different dimensions to the inference engine
/// without hardcoding specific tensor types or input semantics.
#[derive(Debug)]
pub enum TensorInput<'a> {
    /// A 2D tensor reference (e.g., scale_factor, im_shape)
    Array2(&'a ndarray::Array2<f32>),
    /// A 3D tensor reference
    Array3(&'a ndarray::Array3<f32>),
    /// A 4D tensor reference (e.g., image batch)
    Array4(&'a ndarray::Array4<f32>),
}

impl<'a> TensorInput<'a> {
    /// Converts the tensor input to an ONNX Runtime TensorRef.
    fn to_tensor_ref(&self) -> Result<TensorRef<'a, f32>, OCRError> {
        match self {
            TensorInput::Array2(arr) => {
                let dims: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
                let data = arr.as_slice().ok_or_else(|| OCRError::InvalidInput {
                    message: "Array2 tensor is not contiguous in memory".to_string(),
                })?;
                TensorRef::from_array_view((dims, data)).map_err(|e| OCRError::InvalidInput {
                    message: format!("Failed to create Array2 TensorRef: {}", e),
                })
            }
            TensorInput::Array3(arr) => {
                let dims: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
                let data = arr.as_slice().ok_or_else(|| OCRError::InvalidInput {
                    message: "Array3 tensor is not contiguous in memory".to_string(),
                })?;
                TensorRef::from_array_view((dims, data)).map_err(|e| OCRError::InvalidInput {
                    message: format!("Failed to create Array3 TensorRef: {}", e),
                })
            }
            TensorInput::Array4(arr) => {
                let dims: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
                let data = arr.as_slice().ok_or_else(|| OCRError::InvalidInput {
                    message: "Array4 tensor is not contiguous in memory".to_string(),
                })?;
                TensorRef::from_array_view((dims, data)).map_err(|e| OCRError::InvalidInput {
                    message: format!("Failed to create Array4 TensorRef: {}", e),
                })
            }
        }
    }

    /// Returns the shape of the tensor as a vector.
    fn shape(&self) -> Vec<usize> {
        match self {
            TensorInput::Array2(arr) => arr.shape().to_vec(),
            TensorInput::Array3(arr) => arr.shape().to_vec(),
            TensorInput::Array4(arr) => arr.shape().to_vec(),
        }
    }
}

impl OrtInfer {
    /// Retains a single float output on the registered CUDA device. Multi-output
    /// models keep the normal path so binding cannot prune other outputs.
    #[cfg(feature = "cuda")]
    pub(crate) fn infer_cuda_output(
        &self,
        input: &ort::value::Tensor<f32>,
    ) -> Result<Option<ort::value::Tensor<f32>>, OCRError> {
        let Some(device) = self.cuda_device else {
            return Ok(None);
        };
        let idx = self
            .next_idx
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut session = self.get_session(idx)?;
        if session.outputs().len() != 1 {
            return Ok(None);
        }
        let mut run = || -> ort::Result<ort::value::Tensor<f32>> {
            use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
            let name = session.outputs()[0].name().to_owned();
            let mut binding = session.create_binding()?;
            binding.bind_input(self.input_name(), input)?;
            let memory = MemoryInfo::new(
                AllocationDevice::CUDA,
                device,
                AllocatorType::Device,
                MemoryType::Default,
            )?;
            binding.bind_output_to_device(&name, &memory)?;
            binding.synchronize_inputs()?;
            let mut outputs = match &self.run_options {
                Some(options) => session.run_binding_with_options(&binding, options)?,
                None => session.run_binding(&binding)?,
            };
            binding.synchronize_outputs()?;
            outputs
                .remove(&name)
                .ok_or_else(|| ort::Error::new("missing bound output"))?
                .downcast()
        };
        run().map(Some).map_err(|e| OCRError::Inference {
            model_name: self.model_name.clone(),
            context: "CUDA output binding".into(),
            source: Box::new(e),
        })
    }

    /// Runs one inference, applying the instance's run options (CUDA arena
    /// shrinkage) when configured.
    fn run_session<'s>(
        &'s self,
        session: &'s mut ort::session::Session,
        inputs: SessionInputs<'_, '_, 0>,
    ) -> ort::Result<ort::session::SessionOutputs<'s>> {
        match &self.run_options {
            Some(options) => session.run_with_options(inputs, options),
            None => session.run(inputs),
        }
    }

    /// Returns the model path associated with this inference engine.
    pub fn model_path(&self) -> &std::path::Path {
        &self.model_path
    }

    /// Returns the model name associated with this inference engine.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Unified inference method: multi-input -> multi-output.
    ///
    /// This is the only public inference method. It accepts arbitrary named inputs
    /// and returns all model outputs without making assumptions about their semantic
    /// meaning, shape, or type.
    ///
    /// # Responsibilities
    ///
    /// This method is responsible for:
    /// - Managing the session pool (round-robin selection)
    /// - Converting inputs to ONNX Runtime format
    /// - Executing inference
    /// - Extracting raw outputs
    ///
    /// This method is NOT responsible for:
    /// - Validating output shapes
    /// - Converting outputs to specific dimensions
    /// - Interpreting the semantic meaning of outputs
    ///
    /// # Arguments
    ///
    /// * `inputs` - A slice of (name, tensor) pairs specifying the model inputs
    ///
    /// # Returns
    ///
    /// A vector of (name, TensorOutput) pairs representing all model outputs.
    /// The caller (model layer) is responsible for interpreting and validating
    /// these outputs according to the model's requirements.
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Single input
    /// let inputs = vec![("image", TensorInput::Array4(&batch))];
    /// let outputs = inference.infer(&inputs)?;
    /// let result = outputs[0].1.try_into_array2_f32()?;
    ///
    /// // Multiple inputs
    /// let inputs = vec![
    ///     ("image", TensorInput::Array4(&batch)),
    ///     ("scale_factor", TensorInput::Array2(&scale)),
    ///     ("im_shape", TensorInput::Array2(&shape)),
    /// ];
    /// let outputs = inference.infer(&inputs)?;
    /// ```
    pub fn infer(
        &self,
        inputs: &[(&str, TensorInput)],
    ) -> Result<Vec<(String, TensorOutput)>, OCRError> {
        if inputs.is_empty() {
            return Err(OCRError::InvalidInput {
                message: "No inputs provided for inference".to_string(),
            });
        }

        // Get primary input shape for error reporting (use first input)
        let input_shape = inputs[0].1.shape();

        // Build context string for error messages
        let input_names: Vec<&str> = inputs.iter().map(|(name, _)| *name).collect();
        let context = format!(
            "ONNX Runtime inference failed with inputs: {}",
            input_names.join(", ")
        );

        // Acquire session lock (round-robin)
        let idx = self
            .next_idx
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % self.sessions.len();
        let mut session_guard = self.sessions[idx]
            .lock()
            .map_err(|_| OCRError::InvalidInput {
                message: format!(
                    "Model '{}': Failed to acquire session lock for session {}/{}",
                    self.model_name,
                    idx,
                    self.sessions.len()
                ),
            })?;

        // Collect declared output names before running
        let output_names: Vec<String> = session_guard
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        // Convert inputs to TensorRef and build the inputs
        let tensor_refs: Result<Vec<_>, _> = inputs
            .iter()
            .map(|(name, tensor_input)| {
                tensor_input
                    .to_tensor_ref()
                    .map(|tensor_ref| (Cow::Borrowed(*name), tensor_ref.into()))
            })
            .collect();

        let tensor_refs = tensor_refs?;

        // Run inference
        let ort_inputs: SessionInputs<'_, '_, 0> = SessionInputs::ValueMap(tensor_refs);
        let outputs = self
            .run_session(&mut session_guard, ort_inputs)
            .map_err(|e| {
                OCRError::model_inference_error_builder(&self.model_name, "forward_pass")
                    .input_shape(&input_shape)
                    .context(&context)
                    .build(e)
            })?;

        // Extract all outputs without making assumptions
        let mut results = Vec::new();
        for name in &output_names {
            let value = &outputs[name.as_str()];

            // Try to extract as different types (prioritize f32 for most ML models)
            let tensor = if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
                TensorOutput::F32 {
                    shape: shape.iter().copied().collect(),
                    data: data.to_vec(),
                }
            } else if let Ok((shape, data)) = value.try_extract_tensor::<i64>() {
                TensorOutput::I64 {
                    shape: shape.iter().copied().collect(),
                    data: data.to_vec(),
                }
            } else if let Ok((shape, data)) = value.try_extract_tensor::<i32>() {
                TensorOutput::I64 {
                    shape: shape.iter().copied().collect(),
                    data: data.iter().map(|&v| v as i64).collect(),
                }
            } else {
                return Err(OCRError::InvalidInput {
                    message: format!(
                        "Model '{}': Unsupported output type for tensor '{}'. Only f32, i64, and i32 are supported.",
                        self.model_name, name
                    ),
                });
            };

            results.push((name.clone(), tensor));
        }

        Ok(results)
    }

    /// Runs inference and hands the **first** output's f32 data to `f` as a
    /// borrowed slice, without copying it out of ONNX Runtime.
    ///
    /// `infer()` copies every output via `to_vec()` so it can return owned data
    /// after the session lock is dropped. For text recognition that copy is
    /// ruinous: the `(batch, time, vocab)` logits tensor can total **gigabytes**
    /// per pipeline run (vocab is 6.9k–18.7k), and the copy alone can exceed the
    /// inference time. This variant retains the first output's owned ORT value
    /// without copying its tensor data, releases the session lock, then borrows
    /// its buffer for `f`. Postprocessing does not hold up the next session run.
    ///
    /// `f` receives `(shape, data)` where `data` is row-major contiguous.
    pub fn infer_first_output_f32<R>(
        &self,
        inputs: &[(&str, TensorInput)],
        f: impl FnOnce(&[usize], &[f32]) -> Result<R, OCRError>,
    ) -> Result<R, OCRError> {
        let outputs = self.run_owned_outputs(inputs, Some(0))?;
        let value = outputs.first().ok_or_else(|| OCRError::InvalidInput {
            message: format!("Model '{}': no output returned", self.model_name),
        })?;
        let (shape, data) =
            value
                .try_extract_tensor::<f32>()
                .map_err(|e| OCRError::InvalidInput {
                    message: format!(
                        "Model '{}': failed to extract f32 first output: {}",
                        self.model_name, e
                    ),
                })?;
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        f(&shape, data)
    }

    /// Runs inference and hands every output, in declared order, to `f`
    /// without copying tensor data, like
    /// [`infer_first_output_f32`](Self::infer_first_output_f32) does for the
    /// first one. The session lock is released before `f` runs.
    pub(crate) fn infer_with_outputs<R>(
        &self,
        inputs: &[(&str, TensorInput)],
        f: impl FnOnce(&[ort::value::DynValue]) -> Result<R, OCRError>,
    ) -> Result<R, OCRError> {
        let outputs = self.run_owned_outputs(inputs, None)?;
        f(&outputs)
    }

    /// Runs one session and moves its owned output values out, in declared
    /// order, before unlocking it.
    fn run_owned_outputs(
        &self,
        inputs: &[(&str, TensorInput)],
        selected: Option<usize>,
    ) -> Result<Vec<ort::value::DynValue>, OCRError> {
        if inputs.is_empty() {
            return Err(OCRError::InvalidInput {
                message: "No inputs provided for inference".to_string(),
            });
        }

        let idx = self
            .next_idx
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % self.sessions.len();
        let mut session_guard = self.sessions[idx]
            .lock()
            .map_err(|_| OCRError::InvalidInput {
                message: format!(
                    "Model '{}': Failed to acquire session lock for session {}/{}",
                    self.model_name,
                    idx,
                    self.sessions.len()
                ),
            })?;

        if session_guard.outputs().is_empty() {
            return Err(OCRError::InvalidInput {
                message: format!("Model '{}': no declared outputs", self.model_name),
            });
        }

        let tensor_refs: Result<Vec<_>, _> = inputs
            .iter()
            .map(|(name, tensor_input)| {
                tensor_input
                    .to_tensor_ref()
                    .map(|tensor_ref| (Cow::Borrowed(*name), tensor_ref.into()))
            })
            .collect();
        let tensor_refs = tensor_refs?;

        let ort_inputs: SessionInputs<'_, '_, 0> = SessionInputs::ValueMap(tensor_refs);
        // Build the error context lazily: formatting the input names only matters
        // when `run` fails, so keep it out of the happy path's allocations.
        let outputs = if let Some(index) = selected
            && session_guard.outputs().len() > 1
        {
            use ort::session::{OutputSelector, RunOptions};
            let options = (|| -> ort::Result<_> {
                let mut options = RunOptions::new()?;
                if let Some(device) = self.shrink_device {
                    options.set(
                        "memory.enable_memory_arena_shrinkage",
                        format!("gpu:{device}"),
                    )?;
                }
                Ok(options.with_outputs(
                    OutputSelector::no_default().with(session_guard.outputs()[index].name()),
                ))
            })();
            options.and_then(|options| {
                session_guard
                    .run_with_options(ort_inputs, &options)
                    .map(|outputs| outputs.into_iter().map(|(_, v)| v).collect())
            })
        } else {
            self.run_session(&mut session_guard, ort_inputs)
                .map(|outputs| outputs.into_iter().map(|(_, v)| v).collect())
        }
        .map_err(|e| {
            let input_shape = inputs[0].1.shape();
            let input_names: Vec<&str> = inputs.iter().map(|(name, _)| *name).collect();
            let context = format!(
                "ONNX Runtime inference failed with inputs: {}",
                input_names.join(", ")
            );
            OCRError::model_inference_error_builder(&self.model_name, "forward_pass")
                .input_shape(&input_shape)
                .context(&context)
                .build(e)
        })?;

        Ok(outputs)
    }

    /// Retry an owned CUDA recognizer input with an ordinary host output.
    #[cfg(feature = "cuda")]
    pub(crate) fn host_logits(
        &self,
        input: &ort::value::Tensor<f32>,
    ) -> Result<ort::value::Tensor<f32>, OCRError> {
        let mut session = self.get_session(
            self.next_idx
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        )?;
        let inputs =
            SessionInputs::ValueMap(vec![(Cow::Borrowed(self.input_name()), input.into())]);
        self.run_session(&mut session, inputs)
            .and_then(|outputs| {
                outputs
                    .into_iter()
                    .next()
                    .ok_or_else(|| ort::Error::new("missing recognizer logits"))?
                    .1
                    .downcast()
            })
            .map_err(|e| OCRError::tensor_operation("CRNN host logits", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_fetch_drops_siblings_and_preserves_output_order() -> Result<(), OCRError> {
        let inference = OrtInfer::new(
            include_bytes!("../../models/recognition/ctc_reduce.onnx").as_slice(),
            Some("x"),
        )?;
        let x = ndarray::array![[[4., 2., 1.]]];
        let inputs = [("x", TensorInput::Array3(&x))];
        let full = inference.run_owned_outputs(&inputs, None)?;
        assert_eq!(full.len(), 3);
        let selected = inference.run_owned_outputs(&inputs, Some(1))?;
        assert_eq!(selected.len(), 1);
        assert_eq!(
            selected[0].try_extract_tensor::<f32>().unwrap(),
            full[1].try_extract_tensor::<f32>().unwrap()
        );
        Ok(())
    }
}
