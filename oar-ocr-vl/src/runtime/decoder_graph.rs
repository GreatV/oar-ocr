//! Shared single-token decoder CUDA-graph plumbing.
//!
//! Model-specific decoder code owns capture and replay because each model has
//! a different layer stack. This module centralizes the storage lifetime and
//! cache-bucket rules that must remain identical across those implementations.

#[cfg(feature = "cuda")]
pub(crate) mod mmvq;
#[cfg(feature = "cuda")]
pub(crate) mod slots;
#[cfg(feature = "cuda")]
pub(crate) use mmvq::prewarm_quantized_mmvq;

#[cfg(any(feature = "cuda", test))]
pub(crate) const QUANTIZED_GRAPH_MAX_BATCH: usize = 8;
#[cfg(any(feature = "cuda", test))]
pub(crate) const QUANTIZED_GRAPH_MAX_K: usize = 65_536;

#[cfg(any(feature = "cuda", test))]
pub(crate) fn supports_graph_rows(quant: crate::Quantization, rows: usize) -> bool {
    quant == crate::Quantization::None || (1..=QUANTIZED_GRAPH_MAX_BATCH).contains(&rows)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn quantized_graph_shape(rows: usize, k: usize) -> bool {
    (1..=QUANTIZED_GRAPH_MAX_BATCH).contains(&rows)
        && (1..=QUANTIZED_GRAPH_MAX_K).contains(&k)
        && k.is_multiple_of(32)
}

/// Select a bounded power-of-two KV-cache bucket for single-token decoding.
///
/// Returning `None` means the request should stay on the eager path. A request
/// whose declared maximum exceeds `limit` may still use the largest bucket;
/// replay drops the graph and falls back to eager before the cache grows past
/// that bucket.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn decoder_cache_capacity(
    prompt_len: usize,
    max_new_tokens: usize,
    limit: usize,
) -> Option<usize> {
    if max_new_tokens == 0 || prompt_len >= limit || limit == 0 {
        return None;
    }
    let required = prompt_len.saturating_add(max_new_tokens).min(limit);
    Some(required.max(1).next_power_of_two().min(limit))
}

/// Inputs a decoder graph captures, named and typed. Shared by the
/// decode-shaped captures; graphs with different shapes (draft heads,
/// auxiliary taps) define their own bundle with equally concrete fields.
#[cfg(feature = "cuda")]
pub(crate) struct CudaGraphInputs {
    pub(crate) hidden: Tensor,
    pub(crate) positions: Tensor,
    pub(crate) query_lengths: Tensor,
    pub(crate) kv_lengths: CudaGraphKvLengths,
    /// Optional static `[0, cache_len)` slot positions retained for the graph's lifetime.
    pub(crate) kv_positions: Option<Tensor>,
    /// The LM head read inside the captured region; the graph holds this
    /// clone so the body never needs an outer borrow.
    pub(crate) lm_head: crate::runtime::layers::LinearLayer,
}

#[cfg(feature = "cuda")]
impl CudaGraphInputs {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model_name: &str,
        hidden_size: usize,
        query_len: usize,
        pos_axes: usize,
        pos_dtype: DType,
        dtype: DType,
        kv_len: usize,
        kv_positions: Option<Tensor>,
        lm_head: crate::runtime::layers::LinearLayer,
        device: &Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            hidden: Tensor::zeros((1, query_len, hidden_size), dtype, device)
                .map_err(|e| candle_to_ocr_inference(model_name, "graph hidden input", e))?,
            positions: Tensor::zeros((pos_axes, 1, query_len), pos_dtype, device)
                .map_err(|e| candle_to_ocr_inference(model_name, "graph position input", e))?,
            query_lengths: Tensor::new(&[0u32, query_len as u32], device)
                .map_err(|e| candle_to_ocr_inference(model_name, "graph query lengths", e))?,
            kv_lengths: CudaGraphKvLengths::new(kv_len, device)
                .map_err(|e| candle_to_ocr_inference(model_name, "graph KV lengths", e))?,
            kv_positions,
            lm_head,
        })
    }
}

/// Field-wise teardown for a graph's input bundle.
///
/// Dropping the bundle whole would let one field's destructor stash a CUDA
/// error that the next field's destructor overwrites before either is
/// drained. `dispose` releases each field separately, draining the context
/// after every drop, matching the per-field teardown the handwritten
/// graph structs did inline.
#[cfg(feature = "cuda")]
pub(crate) trait DecoderGraphInputs {
    fn dispose(self, device: &Device);
}

#[cfg(feature = "cuda")]
impl DecoderGraphInputs for CudaGraphInputs {
    fn dispose(self, device: &Device) {
        let Self {
            hidden,
            positions,
            query_lengths,
            kv_lengths,
            kv_positions,
            lm_head,
        } = self;
        drop_and_drain(kv_lengths, device);
        drop_and_drain(query_lengths, device);
        drop_and_drain(kv_positions, device);
        drop_and_drain(positions, device);
        drop_and_drain(hidden, device);
        drop_and_drain(lm_head, device);
    }
}

/// A captured decoder graph over a model-defined input bundle `I`.
///
/// Owning `inputs` retains every tensor the bundle holds for the graph's
/// whole lifetime; the capture body is a bare `fn` pointer, so nothing
/// outside the model (whose weights it owns) and the bundle can reach the
/// captured region.
#[cfg(feature = "cuda")]
pub(crate) struct DecoderCudaGraph<I> {
    pub(crate) graph: candle_core::cuda_backend::cudarc::driver::CudaGraph,
    mmvq_scratch: Option<candle_core::cuda_backend::cudarc::driver::CudaSlice<u8>>,
    pub(crate) inputs: I,
    pub(crate) outputs: Vec<Tensor>,
    pub(crate) device: Device,
    pub(crate) cache_len: usize,
}

#[cfg(feature = "cuda")]
impl<I: DecoderGraphInputs> DecoderCudaGraph<I> {
    pub(crate) fn dispose(self) {
        let Self {
            graph,
            mmvq_scratch,
            inputs,
            outputs,
            device,
            cache_len: _,
        } = self;
        report_stashed_cuda_error(&device, "decoder CUDA graph disposal");
        drop_and_drain(graph, &device);
        drop_and_drain(mmvq_scratch, &device);
        for tensor in outputs {
            drop_and_drain(tensor, &device);
        }
        // The bundle tears itself down field by field, draining after each
        // drop, so one field's stashed error cannot overwrite another's.
        inputs.dispose(&device);
    }
}

#[cfg(feature = "cuda")]
impl DecoderCudaGraph<CudaGraphInputs> {
    /// Copy `inputs_embeds` and `position_ids` into the graph's input buffers,
    /// update `kv_len`, and launch. Returns `Ok(false)` when input shapes do not match.
    pub(crate) fn replay(
        &self,
        model_name: &str,
        inputs_embeds: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<bool, Error> {
        if inputs_embeds.shape() != self.inputs.hidden.shape()
            || position_ids.shape() != self.inputs.positions.shape()
        {
            return Ok(false);
        }
        let positions = if position_ids.is_contiguous() {
            position_ids.clone()
        } else {
            position_ids
                .contiguous()
                .map_err(|e| candle_to_ocr_inference(model_name, "contiguous graph positions", e))?
        };
        self.inputs
            .positions
            .slice_set(&positions, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "copy graph positions", e))?;
        self.launch_hidden(model_name, inputs_embeds, kv_len)?;
        Ok(true)
    }

    /// Copy `inputs_embeds`, update `kv_len`, and launch after the caller has
    /// already populated `self.inputs.positions`.
    pub(crate) fn launch_hidden(
        &self,
        model_name: &str,
        inputs_embeds: &Tensor,
        kv_len: usize,
    ) -> Result<(), Error> {
        let hidden = if inputs_embeds.is_contiguous() {
            inputs_embeds.clone()
        } else {
            inputs_embeds
                .contiguous()
                .map_err(|e| candle_to_ocr_inference(model_name, "contiguous graph hidden", e))?
        };
        self.inputs
            .hidden
            .slice_set(&hidden, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "copy graph hidden", e))?;
        self.inputs
            .kv_lengths
            .update(kv_len)
            .map_err(|e| candle_to_ocr_inference(model_name, "update graph KV lengths", e))?;
        self.graph
            .launch()
            .map_err(|e| cuda_graph_error(model_name, "launch decoder CUDA graph", e))
    }
}

/// Shared CUDA-graph input bundle for single-token Multi-Token Prediction (MTP)
/// draft heads (GLM-OCR and JinaOCR).
#[cfg(feature = "cuda")]
pub(crate) struct MtpGraphInputs {
    pub(crate) token: Tensor,
    pub(crate) previous_hidden: Tensor,
    pub(crate) positions: Tensor,
    pub(crate) query_lengths: Tensor,
    pub(crate) kv_lengths: CudaGraphKvLengths,
}

#[cfg(feature = "cuda")]
impl MtpGraphInputs {
    pub(crate) fn new(
        model_name: &'static str,
        hidden_size: usize,
        dtype: DType,
        position_axes: usize,
        position_dtype: DType,
        device: &Device,
    ) -> Result<Self, Error> {
        let err = |ctx: &'static str| move |e| candle_to_ocr_inference(model_name, ctx, e);
        Ok(Self {
            token: Tensor::zeros((1, 1), DType::U32, device).map_err(err("MTP graph token"))?,
            previous_hidden: Tensor::zeros((1, 1, hidden_size), dtype, device)
                .map_err(err("MTP graph hidden input"))?,
            positions: Tensor::zeros((position_axes, 1, 1), position_dtype, device)
                .map_err(err("MTP graph positions"))?,
            query_lengths: Tensor::new(&[0u32, 1u32], device).map_err(err("MTP query lengths"))?,
            kv_lengths: CudaGraphKvLengths::new(1, device).map_err(err("MTP KV lengths"))?,
        })
    }
}

#[cfg(feature = "cuda")]
impl DecoderGraphInputs for MtpGraphInputs {
    fn dispose(self, device: &Device) {
        let Self {
            token,
            previous_hidden,
            positions,
            query_lengths,
            kv_lengths,
        } = self;
        drop_and_drain(kv_lengths, device);
        drop_and_drain(query_lengths, device);
        drop_and_drain(positions, device);
        drop_and_drain(previous_hidden, device);
        drop_and_drain(token, device);
    }
}

#[cfg(feature = "cuda")]
impl DecoderCudaGraph<MtpGraphInputs> {
    /// Copy MTP inputs into the captured buffers, update `kv_len`, and launch.
    /// Returns `Ok(false)` on shape mismatch so the caller can fall back to eager.
    pub(crate) fn replay_mtp(
        &self,
        model_name: &str,
        input_id: &Tensor,
        previous_hidden_state: &Tensor,
        position_ids: &Tensor,
        kv_len: usize,
    ) -> Result<bool, Error> {
        if input_id.shape() != self.inputs.token.shape()
            || previous_hidden_state.shape() != self.inputs.previous_hidden.shape()
            || position_ids.shape() != self.inputs.positions.shape()
        {
            return Ok(false);
        }
        self.inputs
            .token
            .slice_set(input_id, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "copy MTP token", e))?;
        self.inputs
            .previous_hidden
            .slice_set(previous_hidden_state, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "copy MTP hidden", e))?;
        let positions = if position_ids.is_contiguous() {
            position_ids.clone()
        } else {
            position_ids
                .contiguous()
                .map_err(|e| candle_to_ocr_inference(model_name, "contiguous MTP positions", e))?
        };
        self.inputs
            .positions
            .slice_set(&positions, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "copy MTP positions", e))?;
        self.inputs
            .kv_lengths
            .update(kv_len)
            .map_err(|e| candle_to_ocr_inference(model_name, "update MTP KV lengths", e))?;
        self.graph
            .launch()
            .map_err(|e| cuda_graph_error(model_name, "launch MTP CUDA graph", e))?;
        Ok(true)
    }
}

#[cfg(feature = "cuda")]
impl<I> std::fmt::Debug for DecoderCudaGraph<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoderCudaGraph")
            .field("cache_len", &self.cache_len)
            .field("outputs", &self.outputs.len())
            .finish_non_exhaustive()
    }
}

/// Graph handle whose teardown must go through explicit drain-per-drop disposal
/// rather than a plain `Drop`.
#[cfg(feature = "cuda")]
pub(crate) trait DisposableGraph {
    fn dispose(self);
}

#[cfg(feature = "cuda")]
impl<I: DecoderGraphInputs> DisposableGraph for DecoderCudaGraph<I> {
    fn dispose(self) {
        DecoderCudaGraph::dispose(self);
    }
}

/// Owning `RefCell<Option<G>>` slot that disposes its captured CUDA graph on
/// replacement, clear, and drop.
///
/// Declare graph slots before the model's weights/KV-cache fields so field
/// drops dispose graphs before graph-referenced buffers are freed, and keep
/// [`CudaGraphDrainGuard`] last.
#[cfg(feature = "cuda")]
pub(crate) struct GraphSlot<G: DisposableGraph>(RefCell<Option<G>>);

#[cfg(feature = "cuda")]
impl<G: DisposableGraph> Default for GraphSlot<G> {
    fn default() -> Self {
        Self(RefCell::new(None))
    }
}

#[cfg(feature = "cuda")]
impl<G: DisposableGraph> std::fmt::Debug for GraphSlot<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("GraphSlot");
        match self.0.try_borrow() {
            Ok(guard) => s.field("captured", &guard.is_some()),
            Err(_) => s.field("captured", &"<borrowed>"),
        };
        s.finish()
    }
}

#[cfg(feature = "cuda")]
impl<G: DisposableGraph> Drop for GraphSlot<G> {
    fn drop(&mut self) {
        if let Some(graph) = self.0.get_mut().take() {
            graph.dispose();
        }
    }
}

#[cfg(feature = "cuda")]
impl<G: DisposableGraph> GraphSlot<G> {
    pub(crate) fn clear(&self) {
        if let Some(graph) = self.0.borrow_mut().take() {
            graph.dispose();
        }
    }

    pub(crate) fn replace(&self, graph: G) {
        if let Some(old) = self.0.borrow_mut().replace(graph) {
            old.dispose();
        }
    }

    pub(crate) fn is_some(&self) -> bool {
        self.0.borrow().is_some()
    }

    pub(crate) fn is_none(&self) -> bool {
        self.0.borrow().is_none()
    }

    pub(crate) fn borrow(&self) -> std::cell::Ref<'_, Option<G>> {
        self.0.borrow()
    }
}

/// Owning `RefCell<BTreeMap<K, G>>` map that disposes cached CUDA graphs on
/// replacement, removal, clear, and drop.
///
/// Declare before weights/KV-cache fields and keep [`CudaGraphDrainGuard`] last.
#[cfg(feature = "cuda")]
pub(crate) struct GraphMap<K: Ord, G: DisposableGraph>(RefCell<std::collections::BTreeMap<K, G>>);

#[cfg(feature = "cuda")]
impl<K: Ord, G: DisposableGraph> Default for GraphMap<K, G> {
    fn default() -> Self {
        Self(RefCell::new(std::collections::BTreeMap::new()))
    }
}

#[cfg(feature = "cuda")]
impl<K: Ord, G: DisposableGraph> std::fmt::Debug for GraphMap<K, G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("GraphMap");
        match self.0.try_borrow() {
            Ok(guard) => s.field("len", &guard.len()),
            Err(_) => s.field("len", &"<borrowed>"),
        };
        s.finish()
    }
}

#[cfg(feature = "cuda")]
impl<K: Ord, G: DisposableGraph> Drop for GraphMap<K, G> {
    fn drop(&mut self) {
        for (_, graph) in std::mem::take(self.0.get_mut()) {
            graph.dispose();
        }
    }
}

#[cfg(feature = "cuda")]
impl<K: Ord, G: DisposableGraph> GraphMap<K, G> {
    pub(crate) fn clear(&self) {
        for (_, graph) in std::mem::take(&mut *self.0.borrow_mut()) {
            graph.dispose();
        }
    }

    pub(crate) fn insert(&self, key: K, graph: G) {
        if let Some(old) = self.0.borrow_mut().insert(key, graph) {
            old.dispose();
        }
    }

    pub(crate) fn remove(&self, key: &K) {
        if let Some(old) = self.0.borrow_mut().remove(key) {
            old.dispose();
        }
    }

    pub(crate) fn borrow(&self) -> std::cell::Ref<'_, std::collections::BTreeMap<K, G>> {
        self.0.borrow()
    }

    pub(crate) fn get_ref(&self, key: &K) -> Option<std::cell::Ref<'_, G>> {
        std::cell::Ref::filter_map(self.0.borrow(), |m| m.get(key)).ok()
    }
}

/// Per-batch row geometry for a batched decode step: the device write
/// offsets for this step and the left-padding lengths that bound each
/// row's live span. Both are rewritten on the device before every graph
/// replay, so a reused graph never sees a previous batch's rows.
#[cfg(feature = "cuda")]
pub(crate) struct BatchDecodeRows<'a> {
    pub(crate) row_starts: &'a [u32],
    pub(crate) pad_lens: &'a [u32],
}

/// Capture a decoder graph.
///
/// `body` computes this step's outputs from the registered inputs; it must
/// be a function item (no closures) so the captured region can only read
/// model-owned state and the input bundle. The helper runs the warmup,
/// allocates and primes one output buffer per returned tensor, captures,
/// launches and synchronizes the warm launch, and assembles the graph.
#[cfg(feature = "cuda")]
pub(crate) fn capture_decoder_graph<M, I: DecoderGraphInputs>(
    device: &Device,
    model_name: &'static str,
    model: &M,
    inputs: I,
    body: fn(&M, &I) -> Result<Vec<Tensor>, Error>,
    cache_len: usize,
) -> Result<DecoderCudaGraph<I>, Error> {
    use candle_core::cuda_backend::cudarc::driver::sys::{
        CUgraphInstantiate_flags_enum, CUstreamCaptureMode_enum,
    };

    let Device::Cuda(cuda) = device else {
        return Err(Error::Config {
            message: format!("{model_name} decoder graphs require a CUDA device"),
        });
    };
    let stream = cuda.cuda_stream();
    let _htod_cache = cuda.enable_cuda_graph_htod_cache();

    // Every error path from here on releases the output buffers and the
    // input bundle through the drain path rather than a plain drop: once a
    // buffer has been referenced by a capture, a plain drop can stash
    // CUDA_ERROR_INVALID_VALUE on the context, and the caller's state
    // rollback or eager fallback would read that stale error. The warmup
    // stage (before begin_capture) does not reference anything in a graph,
    // but takes the same path for uniformity.
    let mut outputs: Vec<Tensor> = Vec::new();
    macro_rules! bail_drained {
        ($error:expr) => {{
            for output in outputs.drain(..) {
                drop_and_drain(output, device);
            }
            // The bundle tears itself down field by field, draining after
            // each drop.
            inputs.dispose(device);
            return Err($error);
        }};
    }

    let mmvq = match mmvq::Scope::enter(device) {
        Ok(scope) => scope,
        Err(error) => bail_drained!(error.into()),
    };
    let warm_outputs = match body(model, &inputs) {
        Ok(warm_outputs) => warm_outputs,
        Err(error) => bail_drained!(error),
    };
    let mut synced = Vec::with_capacity(warm_outputs.len());
    for (index, output) in warm_outputs.iter().enumerate() {
        if let Err(error) = sync_graph_tensor(
            model_name,
            output,
            output_context(index, "warm decoder CUDA graph"),
        ) {
            bail_drained!(error);
        }
        synced.push(output.clone());
    }
    // Allocate the output buffers before capture so they belong to the
    // regular stream-ordered pool; a capture-time allocation lives in the
    // graph's private pool and can never be returned to the allocator
    // safely. Prime the copies so the captured run sees warm kernels.
    outputs = match synced
        .iter()
        .map(|warm| {
            warm.zeros_like()
                .map_err(|e| candle_to_ocr_inference(model_name, "graph output buffer", e))
        })
        .collect::<Result<Vec<Tensor>, Error>>()
    {
        Ok(buffers) => buffers,
        Err(error) => bail_drained!(error),
    };
    for (buffer, warm) in outputs.iter().zip(&synced) {
        if let Err(error) = buffer
            .slice_set(warm, 0, 0)
            .map_err(|e| candle_to_ocr_inference(model_name, "prime graph output copy", e))
        {
            bail_drained!(error);
        }
    }

    if let Err(error) = mmvq.prepare() {
        bail_drained!(error.into());
    }
    // Thread-local mode: only this thread's unsafe calls (allocations,
    // synchronization) can invalidate the capture. Global mode would let
    // another parser replica's allocation on a different thread abort it.
    if let Err(error) = stream
        .begin_capture(CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(|e| cuda_graph_error(model_name, "begin decoder CUDA graph capture", e))
    {
        bail_drained!(error);
    }
    let captured_output: Result<(), Error> = (|| {
        let produced = body(model, &inputs)?;
        if produced.len() != outputs.len() {
            return Err(Error::Config {
                message: format!(
                    "{model_name} capture produced {} outputs after {} in warmup",
                    produced.len(),
                    outputs.len()
                ),
            });
        }
        for (buffer, value) in outputs.iter().zip(&produced) {
            buffer
                .slice_set(value, 0, 0)
                .map_err(|e| candle_to_ocr_inference(model_name, "record graph output copy", e))?;
        }
        Ok(())
    })();
    if let Err(error) = captured_output {
        // end_capture may still hand back an instantiated graph even though
        // the body failed; a plain drop of it can poison the context, so
        // release it through the drain path like every other teardown.
        if let Ok(Some(graph)) = stream.end_capture(
            CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        ) {
            drop_and_drain(graph, device);
        }
        bail_drained!(error);
    }
    let graph = match stream
        .end_capture(CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
    {
        Ok(Some(graph)) => graph,
        Ok(None) => bail_drained!(Error::Config {
            message: format!("{model_name} decoder capture returned no graph"),
        }),
        Err(error) => {
            bail_drained!(cuda_graph_error(
                model_name,
                "end decoder CUDA graph capture",
                error
            ));
        }
    };
    if let Err(error) = graph
        .launch()
        .map_err(|e| cuda_graph_error(model_name, "warm decoder CUDA graph", e))
    {
        // The instantiated graph is itself graph-bound state: drain after
        // dropping it before releasing the buffers it referenced.
        drop_and_drain(graph, device);
        bail_drained!(error);
    }
    for (index, buffer) in outputs.iter().enumerate() {
        if let Err(error) = sync_graph_tensor(
            model_name,
            buffer,
            output_context(index, "sync decoder CUDA graph"),
        ) {
            drop_and_drain(graph, device);
            bail_drained!(error);
        }
    }
    Ok(DecoderCudaGraph {
        graph,
        mmvq_scratch: mmvq.finish(),
        inputs,
        outputs,
        device: Device::Cuda(cuda.clone()),
        cache_len,
    })
}

/// For decoders whose dynamic warmup only writes uncommitted KV. A projection
/// rejected during preflight (including an oversized internal MLP) must leave
/// the eager route available. Stateful decoders handle capture errors themselves.
#[cfg(feature = "cuda")]
pub(crate) fn try_capture_decoder_graph<M, I: DecoderGraphInputs>(
    device: &Device,
    model_name: &'static str,
    model: &M,
    inputs: I,
    body: fn(&M, &I) -> Result<Vec<Tensor>, Error>,
    cache_len: usize,
) -> Option<DecoderCudaGraph<I>> {
    match capture_decoder_graph(device, model_name, model, inputs, body, cache_len) {
        Ok(graph) => Some(graph),
        Err(error) => {
            tracing::warn!("{model_name} graph capture failed, continuing eager: {error}");
            None
        }
    }
}

/// Static context labels for graph output synchronization.
#[cfg(feature = "cuda")]
fn output_context(index: usize, stage: &'static str) -> &'static str {
    match (stage, index) {
        ("warm decoder CUDA graph", 0) => "warm decoder CUDA graph output 0",
        ("warm decoder CUDA graph", 1) => "warm decoder CUDA graph output 1",
        ("warm decoder CUDA graph", 2) => "warm decoder CUDA graph output 2",
        ("sync decoder CUDA graph", 0) => "sync decoder CUDA graph output 0",
        ("sync decoder CUDA graph", 1) => "sync decoder CUDA graph output 1",
        ("sync decoder CUDA graph", 2) => "sync decoder CUDA graph output 2",
        _ => "decoder CUDA graph output",
    }
}

/// Initial decode bucket for a prompt under the growth ladder: the next
/// power of two covering the prompt plus one decode step. Capturing just
/// past the prompt keeps the graph's masked attention proportional to what
/// the generation actually needs; replay doubles the bucket when the
/// sequence outgrows it. `None` keeps prompts at or over `limit` on the
/// eager path entirely — their KV can never fit a bucket.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn prompt_decode_bucket(prompt_len: usize, limit: usize) -> Option<usize> {
    if prompt_len >= limit || limit == 0 {
        return None;
    }
    Some(prompt_len.saturating_add(1).next_power_of_two().min(limit))
}

/// Bucket the ladder grows to once a generation reaches the end of
/// `cache_len`: fourfold, capped at the graph's `ceiling`. One jump to the
/// ceiling keeps the re-capture and KV-copy cost of a climb to a single
/// step; `None` means the ladder is at its ceiling and an overflowing
/// generation falls back to eager.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn next_decode_bucket(cache_len: usize, ceiling: usize) -> Option<usize> {
    if cache_len == 0 || cache_len >= ceiling {
        return None;
    }
    Some(cache_len.saturating_mul(4).min(ceiling))
}

/// Match eager decoder attention: a single query has no future token to mask,
/// while verification blocks must remain causal within the block.
#[cfg(any(feature = "cuda", test))]
pub(crate) const fn decoder_attention_is_causal(query_len: usize) -> bool {
    query_len > 1
}

#[cfg(feature = "cuda")]
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::errors::candle_to_ocr_inference;
#[cfg(feature = "cuda")]
use candle_core::{CpuStorage, DType, Device, InplaceOp1, Layout, Tensor};
#[cfg(feature = "cuda")]
use std::cell::RefCell;

#[cfg(feature = "cuda")]
pub(crate) fn cuda_graph_error(
    model_name: &str,
    context: impl Into<String>,
    source: impl std::error::Error + Send + Sync + 'static,
) -> Error {
    Error::Inference {
        model_name: model_name.to_string(),
        context: context.into(),
        source: Box::new(source),
    }
}

/// Surface a CUDA error that drop glue stashed on the context *before* graph
/// teardown runs, so preexisting failures are reported rather than silently
/// overwritten or cleared by the teardown drain below.
#[cfg(feature = "cuda")]
pub(crate) fn report_stashed_cuda_error(device: &Device, context: &'static str) {
    let Device::Cuda(cuda) = device else {
        return;
    };
    if let Err(error) = cuda.cuda_stream().context().check_err() {
        tracing::warn!("stashed CUDA error before {context}: {error}");
    }
}

/// Drain a CudaContext by `check_err`ing until it comes back clean. cudarc
/// may record several errors in a row, so a single drain would drop all but
/// the last one. The expected graph-bound free failure (stashed as
/// CUDA_ERROR_INVALID_VALUE) is suppressed; anything else is reported.
#[cfg(feature = "cuda")]
pub(crate) fn drain_cuda_context_errors(device: &Device) {
    use candle_core::cuda_backend::cudarc::driver::{result::DriverError, sys::CUresult};

    let Device::Cuda(cuda) = device else {
        return;
    };
    let stream = cuda.cuda_stream();
    let context = stream.context().clone();
    loop {
        match context.check_err() {
            Ok(()) => break,
            Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE)) => {}
            Err(error) => {
                tracing::warn!("stashed CUDA error during CUDA graph teardown: {error}");
            }
        }
    }
}

/// Drop one graph-bound value and immediately drain whatever its destructor
/// stashed. cudarc records at most one error on the context, so draining
/// after every drop keeps teardown failures from overwriting each other.
#[cfg(feature = "cuda")]
pub(crate) fn drop_and_drain<T>(value: T, device: &Device) {
    drop(value);
    drain_cuda_context_errors(device);
}

/// Last-field guard for graph-owning model structs: the model's `Drop`
/// disposes cached graphs, but Rust frees the remaining fields (KV caches,
/// weights, embeddings) only afterwards, and those frees can also stash
/// errors. Declared last so it drops last and drains whatever they left.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct CudaGraphDrainGuard {
    device: Device,
}

#[cfg(feature = "cuda")]
impl CudaGraphDrainGuard {
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaGraphDrainGuard {
    fn drop(&mut self) {
        drain_cuda_context_errors(&self.device);
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn sync_graph_tensor(
    model_name: &str,
    tensor: &Tensor,
    operation: &'static str,
) -> Result<(), Error> {
    tensor
        .flatten_all()
        .and_then(|x| x.narrow(0, 0, 1))
        .and_then(|x| x.to_dtype(DType::F32))
        .and_then(|x| x.to_vec1::<f32>())
        .map(|_| ())
        .map_err(|e| candle_to_ocr_inference(model_name, operation, e))
}

/// Persistent device/host pair used to update `[0, kv_len]` before replay.
///
/// Keeping both allocations alive avoids constructing a temporary CUDA tensor
/// on every generated token. The page-locked host buffer also lets the tiny
/// copy remain ordered on the decoder stream without a whole-stream sync.
#[cfg(feature = "cuda")]
pub(crate) struct CudaGraphKvLengths {
    tensor: Tensor,
    host: RefCell<candle_core::cuda_backend::cudarc::driver::PinnedHostSlice<u32>>,
    copy_done: candle_core::cuda_backend::cudarc::driver::CudaEvent,
}

#[cfg(feature = "cuda")]
impl Drop for CudaGraphKvLengths {
    fn drop(&mut self) {
        let _ = self.copy_done.synchronize();
    }
}

#[cfg(feature = "cuda")]
struct CopyPinnedKvLengths<'a> {
    source: &'a candle_core::cuda_backend::cudarc::driver::PinnedHostSlice<u32>,
    copy_done: &'a candle_core::cuda_backend::cudarc::driver::CudaEvent,
}

/// Per-row u32 device values for a batched decode graph: one u32 per row,
/// refreshed from pinned memory before each replay. Backs both the row
/// write offsets and the per-row padding bounds — any batch-dependent value
/// the captured graph reads must live here so replays see the current batch.
#[cfg(feature = "cuda")]
pub(crate) struct CudaGraphPerRowU32 {
    tensor: Tensor,
    host: RefCell<candle_core::cuda_backend::cudarc::driver::PinnedHostSlice<u32>>,
    copy_done: candle_core::cuda_backend::cudarc::driver::CudaEvent,
}

#[cfg(feature = "cuda")]
impl Drop for CudaGraphPerRowU32 {
    fn drop(&mut self) {
        let _ = self.copy_done.synchronize();
    }
}

#[cfg(feature = "cuda")]
impl CudaGraphPerRowU32 {
    /// `shape` fixes how the graph broadcasts the row values: row starts
    /// use one flat slot per row, pad bounds broadcast against a rank-4
    /// attention mask.
    pub(crate) fn new(shape: &[usize], device: &Device) -> candle_core::Result<Self> {
        use candle_core::cuda_backend::WrapErr;

        let Device::Cuda(cuda) = device else {
            candle_core::bail!("CUDA-graph per-row values require a CUDA device")
        };
        let len = shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| candle_core::Error::Msg("per-row shape overflows".to_string()))
        })?;
        let values = vec![0u32; len];
        let tensor = Tensor::new(values.as_slice(), device)?.reshape(shape)?;
        let stream = cuda.cuda_stream();
        // SAFETY: the slice is initialized immediately below before the
        // page-locked allocation can be read or copied.
        let mut host = unsafe { stream.context().alloc_pinned::<u32>(len) }.w()?;
        let copy_done = stream.context().new_event(None).w()?;
        let host_ptr = host.as_mut_ptr().w()?;
        // SAFETY: `host` owns `len` properly aligned u32 slots.
        unsafe {
            for (slot, value) in
                std::iter::zip(std::slice::from_raw_parts_mut(host_ptr, len), &values)
            {
                *slot = *value;
            }
        }
        Ok(Self {
            tensor,
            host: RefCell::new(host),
            copy_done,
        })
    }

    pub(crate) fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub(crate) fn update(&self, values: &[u32]) -> candle_core::Result<()> {
        use candle_core::cuda_backend::WrapErr;

        if values.len() != self.tensor.elem_count() {
            candle_core::bail!(
                "CUDA-graph per-row values need {} entries, got {}",
                self.tensor.elem_count(),
                values.len()
            );
        }
        let mut host = self.host.borrow_mut();
        self.copy_done.synchronize().w()?;
        let host_ptr = host.as_mut_ptr().w()?;
        // SAFETY: `copy_done.synchronize()` completed the previous async H2D
        // copy out of `host`; the slice spans exactly the owned slots.
        unsafe {
            for (slot, value) in std::iter::zip(
                std::slice::from_raw_parts_mut(host_ptr, values.len()),
                values,
            ) {
                *slot = *value;
            }
        }
        self.tensor.inplace_op1(&CopyPinnedKvLengths {
            source: &host,
            copy_done: &self.copy_done,
        })
    }
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for CudaGraphPerRowU32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaGraphPerRowU32").finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl InplaceOp1 for CopyPinnedKvLengths<'_> {
    fn name(&self) -> &'static str {
        "copy-pinned-cuda-graph-kv-lengths"
    }

    fn cpu_fwd(&self, _storage: &mut CpuStorage, _layout: &Layout) -> candle_core::Result<()> {
        candle_core::bail!("CUDA-graph KV lengths are CUDA-only")
    }

    fn cuda_fwd(
        &self,
        storage: &mut candle_core::CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<()> {
        use candle_core::cuda_backend::WrapErr;

        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("CUDA-graph KV lengths must be contiguous")
        };
        if end.saturating_sub(start) != self.source.len() {
            candle_core::bail!(
                "CUDA-graph KV lengths destination has {} slots for {} values",
                end.saturating_sub(start),
                self.source.len()
            )
        }
        let device = storage.device.clone();
        let destination = storage.as_cuda_slice_mut::<u32>()?;
        let mut destination = destination.slice_mut(start..end);
        device.memcpy_htod(self.source, &mut destination)?;
        // Record unconditionally: cudarc skips recording `PinnedHostSlice`'s
        // internal event in single-stream mode, so without an explicit event
        // back-to-back updates can overwrite pinned host memory while the
        // previous async H2D copy is still queued on the decoder stream.
        self.copy_done.record(&device.cuda_stream()).w()
    }
}

#[cfg(feature = "cuda")]
impl CudaGraphKvLengths {
    pub(crate) fn new(initial_kv_len: usize, device: &Device) -> candle_core::Result<Self> {
        use candle_core::cuda_backend::WrapErr;

        let Device::Cuda(cuda) = device else {
            candle_core::bail!("CUDA-graph KV lengths require a CUDA device")
        };
        let initial_kv_len = u32::try_from(initial_kv_len)
            .map_err(|_| candle_core::Error::Msg("KV length exceeds u32".to_string()))?;
        let tensor = Tensor::new(&[0u32, initial_kv_len], device)?;
        let stream = cuda.cuda_stream();
        // SAFETY: both u32 elements are initialized immediately below before
        // the page-locked allocation can be read or copied.
        let mut host = unsafe { stream.context().alloc_pinned::<u32>(2) }.w()?;
        let copy_done = stream.context().new_event(None).w()?;
        let host_ptr = host.as_mut_ptr().w()?;
        // SAFETY: `host` owns two properly aligned u32 slots.
        unsafe {
            host_ptr.write(0);
            host_ptr.add(1).write(initial_kv_len);
        }
        Ok(Self {
            tensor,
            host: RefCell::new(host),
            copy_done,
        })
    }

    pub(crate) fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub(crate) fn update(&self, kv_len: usize) -> candle_core::Result<()> {
        use candle_core::cuda_backend::WrapErr;

        let kv_len = u32::try_from(kv_len)
            .map_err(|_| candle_core::Error::Msg("KV length exceeds u32".to_string()))?;
        let mut host = self.host.borrow_mut();
        self.copy_done.synchronize().w()?;
        let host_ptr = host.as_mut_ptr().w()?;
        // SAFETY: `host` owns two properly aligned u32 slots, and
        // `copy_done.synchronize()` completed the previous asynchronous copy.
        unsafe {
            host_ptr.write(0);
            host_ptr.add(1).write(kv_len);
        }
        self.tensor.inplace_op1(&CopyPinnedKvLengths {
            source: &host,
            copy_done: &self.copy_done,
        })
    }
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for CudaGraphKvLengths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaGraphKvLengths").finish_non_exhaustive()
    }
}

/// Captured storage for a batch-1, query-length-1 decoder graph.
///
/// The graph owns raw pointers into every tensor below, the model's fixed KV
/// storage, its weights, and the external LM head. Dispose through
/// [`Self::dispose`] rather than a plain drop: freeing buffers that are bound
/// to a CUDA graph fails inside cudarc's drop glue, which *stashes* the error
/// on the context; the next unrelated fallible CUDA call would then return
/// that stale CUDA_ERROR_INVALID_VALUE. `dispose` drops everything and then
/// drains the stashed error so nothing leaks and no context state is kept
/// alive by forgotten tensors.
#[cfg(test)]
mod tests {
    use super::{
        decoder_attention_is_causal, decoder_cache_capacity, next_decode_bucket,
        prompt_decode_bucket,
    };

    #[test]
    fn cache_capacity_uses_bounded_power_of_two_buckets() {
        const LIMIT: usize = 16_384;
        assert_eq!(decoder_cache_capacity(1500, 256, LIMIT), Some(2048));
        assert_eq!(decoder_cache_capacity(2000, 4096, LIMIT), Some(8192));
        assert_eq!(decoder_cache_capacity(10_000, 20_000, LIMIT), Some(LIMIT));
        assert_eq!(decoder_cache_capacity(100, 0, LIMIT), None);
        assert_eq!(decoder_cache_capacity(LIMIT, 1, LIMIT), None);
        assert_eq!(decoder_cache_capacity(1, 1, 0), None);
    }

    #[test]
    fn prompt_bucket_covers_the_prompt_and_the_ladder_doubles() {
        const LIMIT: usize = 16_384;
        assert_eq!(prompt_decode_bucket(1500, LIMIT), Some(2048));
        assert_eq!(prompt_decode_bucket(2047, LIMIT), Some(2048));
        assert_eq!(prompt_decode_bucket(2048, LIMIT), Some(4096));
        assert_eq!(prompt_decode_bucket(LIMIT, LIMIT), None);
        assert_eq!(prompt_decode_bucket(1, 0), None);
        assert_eq!(next_decode_bucket(512, LIMIT), Some(2048));
        assert_eq!(next_decode_bucket(8_192, 8_192), None);
        assert_eq!(next_decode_bucket(0, LIMIT), None);
    }

    #[test]
    fn single_token_decode_is_not_causal_but_verification_blocks_are() {
        assert!(!decoder_attention_is_causal(1));
        assert!(decoder_attention_is_causal(2));
        assert!(decoder_attention_is_causal(16));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn persistent_kv_lengths_update_device_storage() -> candle_core::Result<()> {
        use super::CudaGraphKvLengths;

        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            return Ok(());
        };
        let lengths = CudaGraphKvLengths::new(1, &device)?;
        lengths.update(12_345)?;
        assert_eq!(lengths.tensor().to_vec1::<u32>()?, [0, 12_345]);
        Ok(())
    }
}
