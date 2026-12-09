#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

// Copy one fixed-size verification block into a preallocated KV cache.  The
// destination offset is read from a device-side cumulative-length tensor, so
// the same kernel node can be replayed inside a CUDA graph for every decode
// round without patching graph parameters on the host.
extern "C" __global__ void append_kv_f16(
    half* cache,
    const half* source,
    const uint32_t* cumulative_lengths,
    uint32_t query_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t cache_len) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t head = index / head_stride;
  const uint32_t within_head = index - head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t end = cumulative_lengths[1];
  if (end < query_len) {
    return;
  }
  const uint32_t start = end - query_len;
  if (start >= cache_len || token >= cache_len - start) {
    return;
  }
  cache[(size_t(head) * cache_len + start + token) * head_dim + lane] = source[index];
}

extern "C" __global__ void append_kv_bf16(
    __nv_bfloat16* cache,
    const __nv_bfloat16* source,
    const uint32_t* cumulative_lengths,
    uint32_t query_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t cache_len) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t head = index / head_stride;
  const uint32_t within_head = index - head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t end = cumulative_lengths[1];
  if (end < query_len) {
    return;
  }
  const uint32_t start = end - query_len;
  if (start >= cache_len || token >= cache_len - start) {
    return;
  }
  cache[(size_t(head) * cache_len + start + token) * head_dim + lane] = source[index];
}

extern "C" __global__ void append_kv_f32(
    float* cache,
    const float* source,
    const uint32_t* cumulative_lengths,
    uint32_t query_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t cache_len) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t head = index / head_stride;
  const uint32_t within_head = index - head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t end = cumulative_lengths[1];
  if (end < query_len) {
    return;
  }
  const uint32_t start = end - query_len;
  if (start >= cache_len || token >= cache_len - start) {
    return;
  }
  cache[(size_t(head) * cache_len + start + token) * head_dim + lane] = source[index];
}

// Write head-major [head, query, lane] data into the token-major physical
// layout consumed by FlashAttention's paged split-KV kernel. Blocks are stored
// in identity order, so the flattened destination is [token, head, lane].
extern "C" __global__ void append_paged_kv_bf16(
    __nv_bfloat16* cache,
    const __nv_bfloat16* source,
    const uint32_t* cumulative_lengths,
    uint32_t query_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t cache_len) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t head = index / head_stride;
  const uint32_t within_head = index - head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t end = cumulative_lengths[1];
  if (end < query_len) {
    return;
  }
  const uint32_t start = end - query_len;
  const uint32_t destination_token = start + token;
  if (start < cache_len && token < cache_len - start) {
    cache[(size_t(destination_token) * num_heads + head) * head_dim + lane] = source[index];
  }
}

// Candle 0.11.1 evaluates usilu_bf16 in F32 and rounds once to BF16.
// Its bmul_bf16 then multiplies the rounded activation in BF16.
extern "C" __global__ void silu_mul_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* output,
    uint32_t count,
    uint32_t ncols,
    uint32_t gate_row_stride,
    uint32_t up_row_stride) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }
  const uint32_t row = index / ncols;
  const uint32_t col = index - row * ncols;
  const uint32_t gate_index = row * gate_row_stride + col;
  const uint32_t up_index = row * up_row_stride + col;
  const float gate_f = __bfloat162float(gate[gate_index]);
  const __nv_bfloat16 activated = __float2bfloat16(gate_f / (1.0f + expf(-gate_f)));
  output[index] = activated * up[up_index];
}

// Apply HuggingFace's repetition-penalty rule sparsely. token_ids contains one
// deduplicated row per logits row; UINT32_MAX pads rows to a common width. The
// logits are F32 so this has the same rounding points as the previous CPU
// implementation while avoiding a full-vocabulary device-to-host copy.
extern "C" __global__ void repetition_penalty_f32(
    float* logits,
    const uint32_t* token_ids,
    uint32_t token_stride,
    uint32_t token_rows,
    uint32_t rows,
    uint32_t vocab_size,
    float penalty) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = rows * token_stride;
  if (index >= count) {
    return;
  }
  const uint32_t row = index / token_stride;
  const uint32_t col = index - row * token_stride;
  const uint32_t token_row = token_rows == 1 ? 0 : row;
  const uint32_t token = token_ids[token_row * token_stride + col];
  if (token >= vocab_size) {
    return;
  }
  const uint32_t offset = row * vocab_size + token;
  const float value = logits[offset];
  logits[offset] = value > 0.0f ? __fdiv_rn(value, penalty)
                                : __fmul_rn(value, penalty);
}

// Maintain a device-resident presence map for generated tokens. Repetition
// penalty is set-based, so duplicate ids may race while writing the same byte
// value without changing the result.
extern "C" __global__ void mark_repetition_history_u8(
    uint8_t* history,
    const uint32_t* token_ids,
    uint32_t token_count,
    uint32_t vocab_size) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= token_count) {
    return;
  }
  const uint32_t token = token_ids[index];
  if (token < vocab_size) {
    history[token] = 1;
  }
}

// Apply a common sparse banned-token list to every logits row. This is used
// by exact greedy processors such as no-repeat-ngram without copying the full
// vocabulary to the host.
extern "C" __global__ void mask_token_ids_bf16(
    __nv_bfloat16* logits,
    const uint32_t* token_ids,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t token_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = rows * token_count;
  if (index >= count) {
    return;
  }
  const uint32_t row = index / token_count;
  const uint32_t token = token_ids[index - row * token_count];
  if (token < vocab_size) {
    logits[row * vocab_size + token] = __float2bfloat16(-CUDART_INF_F);
  }
}

extern "C" __global__ void mask_token_ids_f32(
    float* logits,
    const uint32_t* token_ids,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t token_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = rows * token_count;
  if (index >= count) {
    return;
  }
  const uint32_t row = index / token_count;
  const uint32_t token = token_ids[index - row * token_count];
  if (token < vocab_size) {
    logits[row * vocab_size + token] = -CUDART_INF_F;
  }
}

extern "C" __global__ void argmax_first_bf16_stage1(
    const __nv_bfloat16* logits,
    float* partial_values,
    uint32_t* partial_indices,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t partitions_per_row) {
  const uint32_t row = blockIdx.x / partitions_per_row;
  const uint32_t partition = blockIdx.x - row * partitions_per_row;
  const uint32_t lane = threadIdx.x;
  if (row >= rows) {
    return;
  }

  float best_value = -CUDART_INF_F;
  uint32_t best_index = UINT32_MAX;
  const uint32_t global_lane = partition * blockDim.x + lane;
  const uint32_t global_stride = partitions_per_row * blockDim.x;
  for (uint32_t col = global_lane; col < vocab_size; col += global_stride) {
    const float value = __bfloat162float(logits[row * vocab_size + col]);
    if (value > best_value || (value == best_value && col < best_index)) {
      best_value = value;
      best_index = col;
    }
  }

  __shared__ float values[256];
  __shared__ uint32_t indices[256];
  values[lane] = best_value;
  indices[lane] = best_index;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      const float other_value = values[lane + width];
      const uint32_t other_index = indices[lane + width];
      if (other_value > values[lane] ||
          (other_value == values[lane] && other_index < indices[lane])) {
        values[lane] = other_value;
        indices[lane] = other_index;
      }
    }
  }
  if (lane == 0) {
    partial_values[blockIdx.x] = values[0];
    partial_indices[blockIdx.x] = indices[0];
  }
}

// Candle fast_argmax scans strided columns per lane, then halves its
// reduction width with a strict comparison. Equal values are ordered by
// bit-reversed lane id, then by column within the lane (up to 1024 lanes).
__device__ uint32_t candle_argmax_rank(uint32_t col) {
  return __brev(col & 1023u) | (col >> 10);
}

// A NaN in a Candle lane's first column survives every strict comparison
// on the left of its reduction subtree. Later NaNs in that lane are ignored.
// Each partition scans with a stride divisible by 1024, so all of a thread's
// candidates have the same lane and the same ancestors.
__device__ bool candle_lane_visible(const __nv_bfloat16* row, uint32_t col) {
  uint32_t lane = col & 1023u;
  while (!isnan(__bfloat162float(row[lane]))) {
    if (lane == 0) return true;
    lane ^= 1u << (31 - __clz(lane));
  }
  return false;
}

// Fuse BF16-to-F32 conversion, set-based repetition penalty, and stable
// argmax for autoregressive sampling.
extern "C" __global__ void repetition_argmax_bf16_stage1(
    const __nv_bfloat16* logits,
    const uint8_t* history,
    float* partial_values,
    uint32_t* partial_indices,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t partitions_per_row,
    float penalty,
    uint32_t candle_ties) {
  const uint32_t row = blockIdx.x / partitions_per_row;
  const uint32_t partition = blockIdx.x - row * partitions_per_row;
  const uint32_t lane = threadIdx.x;
  if (row >= rows) {
    return;
  }

  float best_value = -CUDART_INF_F;
  uint32_t best_index = UINT32_MAX;
  const uint32_t global_lane = partition * blockDim.x + lane;
  const uint32_t global_stride = partitions_per_row * blockDim.x;
  for (uint32_t col = global_lane; col < vocab_size; col += global_stride) {
    float value = __bfloat162float(logits[row * vocab_size + col]);
    if (history[row * vocab_size + col] != 0) {
      value = value > 0.0f ? __fdiv_rn(value, penalty)
                           : __fmul_rn(value, penalty);
    }
    const uint32_t rank = candle_ties ? candle_argmax_rank(col) : col;
    if (value > best_value || (value == best_value && rank < best_index)) {
      best_value = value;
      best_index = rank;
    }
  }

  if (candle_ties && best_index != UINT32_MAX &&
      !candle_lane_visible(logits + row * vocab_size, global_lane)) {
    best_value = -CUDART_INF_F;
    best_index = UINT32_MAX;
  }
  __shared__ float values[256];
  __shared__ uint32_t indices[256];
  values[lane] = best_value;
  indices[lane] = best_index;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      const float other_value = values[lane + width];
      const uint32_t other_index = indices[lane + width];
      if (other_value > values[lane] ||
          (other_value == values[lane] && other_index < indices[lane])) {
        values[lane] = other_value;
        indices[lane] = other_index;
      }
    }
  }
  if (lane == 0) {
    partial_values[blockIdx.x] = values[0];
    partial_indices[blockIdx.x] = indices[0];
  }
}

// Verification row r sees the common history plus proposals [0, r).
extern "C" __global__ void dflash_repetition_argmax_bf16_stage1(
    const __nv_bfloat16* logits,
    const uint8_t* history,
    const uint32_t* proposals,
    float* partial_values,
    uint32_t* partial_indices,
    uint32_t proposal_count,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t partitions_per_row,
    float penalty,
    uint32_t candle_ties) {
  const uint32_t row = blockIdx.x / partitions_per_row;
  const uint32_t partition = blockIdx.x - row * partitions_per_row;
  const uint32_t lane = threadIdx.x;
  if (row >= rows) {
    return;
  }

  extern __shared__ uint32_t proposal_ids[];
  for (uint32_t i = lane; i < proposal_count; i += blockDim.x) {
    proposal_ids[i] = proposals[i];
  }
  __syncthreads();

  const uint32_t prefix_len = row < proposal_count ? row : proposal_count;
  float best_value = -CUDART_INF_F;
  uint32_t best_index = UINT32_MAX;
  const uint32_t global_lane = partition * blockDim.x + lane;
  const uint32_t global_stride = partitions_per_row * blockDim.x;
  for (uint32_t col = global_lane; col < vocab_size; col += global_stride) {
    bool seen = history[col] != 0;
    for (uint32_t i = 0; !seen && i < prefix_len; ++i) {
      seen = proposal_ids[i] == col;
    }
    float value = __bfloat162float(logits[row * vocab_size + col]);
    if (seen) {
      value = value > 0.0f ? __fdiv_rn(value, penalty)
                           : __fmul_rn(value, penalty);
    }
    const uint32_t rank = candle_ties ? candle_argmax_rank(col) : col;
    if (value > best_value || (value == best_value && rank < best_index)) {
      best_value = value;
      best_index = rank;
    }
  }

  if (candle_ties && best_index != UINT32_MAX &&
      !candle_lane_visible(logits + row * vocab_size, global_lane)) {
    best_value = -CUDART_INF_F;
    best_index = UINT32_MAX;
  }
  __shared__ float values[256];
  __shared__ uint32_t indices[256];
  values[lane] = best_value;
  indices[lane] = best_index;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      const float other_value = values[lane + width];
      const uint32_t other_index = indices[lane + width];
      if (other_value > values[lane] ||
          (other_value == values[lane] && other_index < indices[lane])) {
        values[lane] = other_value;
        indices[lane] = other_index;
      }
    }
  }
  if (lane == 0) {
    partial_values[blockIdx.x] = values[0];
    partial_indices[blockIdx.x] = indices[0];
  }
}

extern "C" __global__ void dflash_repetition_argmax_stage2(
    const float* partial_values,
    const uint32_t* partial_indices,
    uint32_t* output,
    uint32_t partitions_per_row,
    uint32_t rows,
    uint32_t candle_ties) {
  const uint32_t row = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  if (row >= rows) {
    return;
  }
  float best_value = -CUDART_INF_F;
  uint32_t best_index = UINT32_MAX;
  for (uint32_t partition = lane; partition < partitions_per_row;
       partition += blockDim.x) {
    const float value =
        partial_values[row * partitions_per_row + partition];
    const uint32_t index =
        partial_indices[row * partitions_per_row + partition];
    if (value > best_value ||
        (value == best_value && index < best_index)) {
      best_value = value;
      best_index = index;
    }
  }
  __shared__ float values[32];
  __shared__ uint32_t indices[32];
  values[lane] = best_value;
  indices[lane] = best_index;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      const float other_value = values[lane + width];
      const uint32_t other_index = indices[lane + width];
      if (other_value > values[lane] ||
          (other_value == values[lane] && other_index < indices[lane])) {
        values[lane] = other_value;
        indices[lane] = other_index;
      }
    }
  }
  if (lane == 0) {
    const uint32_t rank = indices[0] == UINT32_MAX ? 0 : indices[0];
    output[row] = candle_ties ? ((rank << 10) | (__brev(rank) & 1023u)) : rank;
  }
}

// Candle's parallel argmax does not preserve the lowest vocabulary index when
// equal maxima land in different reduction lanes. BF16 logits produce real
// ties, while the previous CPU loop deliberately kept the first index. Reduce
// (value, index) pairs so GPU repetition penalty remains token-exact.
extern "C" __global__ void argmax_first_f32(
    const float* logits,
    uint32_t* output,
    uint32_t rows,
    uint32_t vocab_size) {
  const uint32_t row = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  if (row >= rows) {
    return;
  }

  float best_value = -CUDART_INF_F;
  uint32_t best_index = UINT32_MAX;
  for (uint32_t col = lane; col < vocab_size; col += blockDim.x) {
    const float value = logits[row * vocab_size + col];
    if (value > best_value || (value == best_value && col < best_index)) {
      best_value = value;
      best_index = col;
    }
  }

  __shared__ float values[256];
  __shared__ uint32_t indices[256];
  values[lane] = best_value;
  indices[lane] = best_index;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      const float other_value = values[lane + width];
      const uint32_t other_index = indices[lane + width];
      if (other_value > values[lane] ||
          (other_value == values[lane] && other_index < indices[lane])) {
        values[lane] = other_value;
        indices[lane] = other_index;
      }
    }
  }
  if (lane == 0) {
    output[row] = indices[0] == UINT32_MAX ? 0 : indices[0];
  }
}

// Projected QKV is laid out [token, q+k+v]. Produce the contiguous
// [head, token, lane] Q or K tensor while applying XDRoPE with the exact
// upstream rounding points: BF16 -> F32, two RN multiplies, one RN add, then
// F32 -> BF16. This replaces the generic cast/mul/neg/cat/add/cast sequence.
extern "C" __global__ void xdrope_bf16(
    __nv_bfloat16* output,
    const __nv_bfloat16* qkv,
    const float* cos_sin,
    uint32_t projection_width,
    uint32_t projection_offset,
    uint32_t num_heads,
    uint32_t query_len,
    uint32_t head_dim) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t head = index / head_stride;
  const uint32_t within_head = index - head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t half_dim = head_dim / 2;
  const uint32_t partner_lane =
      lane < half_dim ? lane + half_dim : lane - half_dim;
  const uint32_t source_base =
      token * projection_width + projection_offset + head * head_dim;
  const float x = __bfloat162float(qkv[source_base + lane]);
  float rotated = __bfloat162float(qkv[source_base + partner_lane]);
  if (lane < half_dim) {
    rotated = -rotated;
  }
  const uint32_t rope_index = token * head_dim + lane;
  const uint32_t rope_elements = query_len * head_dim;
  const float direct = __fmul_rn(x, cos_sin[rope_index]);
  const float cross =
      __fmul_rn(rotated, cos_sin[rope_elements + rope_index]);
  output[index] = __float2bfloat16_rn(__fadd_rn(direct, cross));
}

static __device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    value += __shfl_xor_sync(0xffffffff, value, mask, 32);
  }
  return value;
}

// Fuse the target model's XDRoPE, per-head RMSNorm, and BF16-to-F16
// conversion. Candle uses one 32-thread warp for a 128-wide RMSNorm, with
// each lane accumulating four columns; duplicate that reduction order so the
// verification logits remain bit-for-bit unchanged. For K, optionally emit V
// beside it to also remove the generic slice/transpose/copy/cast chain.
extern "C" __global__ void xdrope_rmsnorm_f16(
    const __nv_bfloat16* qkv,
    const float* cos_sin,
    const __nv_bfloat16* weight,
    half* output,
    uint32_t projection_width,
    uint32_t projection_offset,
    uint32_t num_heads,
    uint32_t query_len,
    uint32_t head_dim,
    float eps,
    uint32_t include_v) {
  const uint32_t row = blockIdx.x;
  const uint32_t lane_id = threadIdx.x;
  const uint32_t head = row / query_len;
  const uint32_t token = row - head * query_len;
  const uint32_t half_dim = head_dim / 2;
  const uint32_t source_base =
      token * projection_width + projection_offset + head * head_dim;
  const uint32_t rope_elements = query_len * head_dim;
  __nv_bfloat16 values[4];
  float sum = 0.0f;

#pragma unroll
  for (uint32_t item = 0; item < 4; ++item) {
    const uint32_t col = lane_id + item * 32;
    const uint32_t partner_col =
        col < half_dim ? col + half_dim : col - half_dim;
    const float x = __bfloat162float(qkv[source_base + col]);
    float partner = __bfloat162float(qkv[source_base + partner_col]);
    if (col < half_dim) {
      partner = -partner;
    }
    const uint32_t rope_index = token * head_dim + col;
    const float direct = __fmul_rn(x, cos_sin[rope_index]);
    const float cross =
        __fmul_rn(partner, cos_sin[rope_elements + rope_index]);
    values[item] = __float2bfloat16_rn(__fadd_rn(direct, cross));
    const float value = __bfloat162float(values[item]);
    sum += value * value;
  }
  sum = warp_sum(sum);
  const float scale = rsqrtf(sum / static_cast<float>(head_dim) + eps);
  const uint32_t output_base = row * head_dim;

#pragma unroll
  for (uint32_t item = 0; item < 4; ++item) {
    const uint32_t col = lane_id + item * 32;
    const float normalized = scale * __bfloat162float(values[item]) *
        __bfloat162float(weight[col]);
    const __nv_bfloat16 rounded = __float2bfloat16_rn(normalized);
    output[output_base + col] = __float2half_rn(__bfloat162float(rounded));
    if (include_v) {
      const uint32_t count = num_heads * query_len * head_dim;
      const uint32_t v_offset = projection_offset + num_heads * head_dim;
      output[count + output_base + col] = __float2half_rn(__bfloat162float(
          qkv[token * projection_width + v_offset + head * head_dim + col]));
    }
  }
}

// Draft attention normalizes Q/K before RoPE. Fuse that ordering while
// matching Candle's 32-thread/128-column RMSNorm and the three BF16 rounding
// points in the existing RoPE path. K can emit V in the same transposed
// [head, token, lane] layout.
extern "C" __global__ void rmsnorm_rope_bf16(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* cos_sin,
    const __nv_bfloat16* weight,
    __nv_bfloat16* output,
    uint32_t projection_width,
    uint32_t projection_offset,
    uint32_t num_heads,
    uint32_t query_len,
    uint32_t head_dim,
    float eps,
    uint32_t include_v) {
  const uint32_t row = blockIdx.x;
  const uint32_t lane_id = threadIdx.x;
  const uint32_t head = row / query_len;
  const uint32_t token = row - head * query_len;
  const uint32_t source_base =
      token * projection_width + projection_offset + head * head_dim;
  __nv_bfloat16 normalized[4];
  float sum = 0.0f;

#pragma unroll
  for (uint32_t item = 0; item < 4; ++item) {
    const uint32_t col = lane_id + item * 32;
    const float value = __bfloat162float(qkv[source_base + col]);
    sum += value * value;
  }
  sum = warp_sum(sum);
  const float scale = rsqrtf(sum / static_cast<float>(head_dim) + eps);

#pragma unroll
  for (uint32_t item = 0; item < 4; ++item) {
    const uint32_t col = lane_id + item * 32;
    normalized[item] = __float2bfloat16_rn(
        scale * __bfloat162float(qkv[source_base + col]) *
        __bfloat162float(weight[col]));
  }

  const uint32_t output_base = row * head_dim;
  const uint32_t rope_elements = query_len * head_dim;
#pragma unroll
  for (uint32_t item = 0; item < 4; ++item) {
    const uint32_t col = lane_id + item * 32;
    const uint32_t partner_item = col < head_dim / 2 ? item + 2 : item - 2;
    float partner = __bfloat162float(normalized[partner_item]);
    if (col < head_dim / 2) {
      partner = -partner;
    }
    const uint32_t rope_index = token * head_dim + col;
    const __nv_bfloat16 direct = __float2bfloat16_rn(
        __bfloat162float(normalized[item]) *
        __bfloat162float(cos_sin[rope_index]));
    const __nv_bfloat16 cross = __float2bfloat16_rn(
        partner * __bfloat162float(cos_sin[rope_elements + rope_index]));
    output[output_base + col] = __float2bfloat16_rn(
        __bfloat162float(direct) + __bfloat162float(cross));
    if (include_v) {
      const uint32_t count = num_heads * query_len * head_dim;
      const uint32_t v_offset = projection_offset + num_heads * head_dim;
      output[count + output_base + col] =
          qkv[token * projection_width + v_offset + head * head_dim + col];
    }
  }
}

// DFlash applies RoPE directly in BF16. Preserve all three BF16 rounding
// points (both products and their sum) while replacing the generic operation
// chain with one kernel.
extern "C" __global__ void rope_bf16(
    __nv_bfloat16* output,
    const __nv_bfloat16* input,
    const __nv_bfloat16* cos_sin,
    uint32_t num_heads,
    uint32_t query_len,
    uint32_t head_dim) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t within_head = index % head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t half_dim = head_dim / 2;
  const uint32_t partner =
      lane < half_dim ? index + half_dim : index - half_dim;
  float rotated = __bfloat162float(input[partner]);
  if (lane < half_dim) {
    rotated = -rotated;
  }
  const uint32_t rope_index = token * head_dim + lane;
  const uint32_t rope_elements = query_len * head_dim;
  const float x = __bfloat162float(input[index]);
  const __nv_bfloat16 direct = __float2bfloat16_rn(
      __fmul_rn(x, __bfloat162float(cos_sin[rope_index])));
  const __nv_bfloat16 cross = __float2bfloat16_rn(__fmul_rn(
      rotated, __bfloat162float(cos_sin[rope_elements + rope_index])));
  output[index] = __float2bfloat16_rn(__fadd_rn(
      __bfloat162float(direct), __bfloat162float(cross)));
}

// Match Candle's BF16 badd followed by its F32-accumulating RMSNorm, but write
// both the rounded residual and normalized value in one pass. Output is
// [2, rows, cols]: residual first, normalized second.
extern "C" __global__ void add_rmsnorm_bf16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* delta,
    const __nv_bfloat16* weight,
    __nv_bfloat16* output,
    uint32_t ncols,
    float eps) {
  const size_t base = size_t(blockIdx.x) * ncols;
  const size_t count = size_t(gridDim.x) * ncols;
  float sum = 0.f;
  for (unsigned col = threadIdx.x; col < ncols; col += blockDim.x) {
    const auto residual = input[base + col] + delta[base + col];
    output[base + col] = residual;
    const float x = float(residual);
    sum = fmaf(x, x, sum);
  }
  sum = warp_sum(sum);
  if (blockDim.x > 32) {
    __shared__ float warp_sums[32];
    const unsigned warps = blockDim.x / 32;
    if ((threadIdx.x % 32) == 0) warp_sums[threadIdx.x / 32] = sum;
    __syncthreads();
    const unsigned lane = threadIdx.x % 32;
    sum = warp_sum(lane < warps ? warp_sums[lane] : 0.f);
  }
  const float scale = rsqrtf(sum / float(ncols) + eps);
  for (unsigned col = threadIdx.x; col < ncols; col += blockDim.x)
    output[count + base + col] = __float2bfloat16_rn(scale * float(output[base + col]) * float(weight[col]));
}

// Qwen3.5 adds one to the checkpoint weight in F32. Casting that sum
// to BF16 before the multiplication loses small offsets around one.
// Reproduce Candle's sqr / sum / mean / sqrt / div / mul rounding points.
template<typename T, bool Add>
__device__ void additive_rms_body(const T* input, const T* delta, const float* scale,
                                  T* output, unsigned cols, float eps) {
  const size_t base = size_t(blockIdx.x) * cols;
  const unsigned lane = threadIdx.x;
  __shared__ float partial[1024];
  float sum = 0.f;
  for (unsigned col = lane; col < cols; col += blockDim.x) {
    T x = input[base + col];
    if (Add) {
      x = x + delta[base + col];
      output[base + col] = x;
    }
    sum = __fadd_rn(sum, __fmul_rn(float(x), float(x)));
  }
  partial[lane] = sum;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
    if (lane < stride) partial[lane] += partial[lane + stride];
    __syncthreads();
  }
  const float rms = sqrtf(__fadd_rn(__fmul_rn(partial[0], 1.f / float(cols)), eps));
  const size_t norm_base = base + (Add ? size_t(gridDim.x) * cols : 0);
  for (unsigned col = lane; col < cols; col += blockDim.x) {
    const float x = float(Add ? output[base + col] : input[base + col]);
    output[norm_base + col] = T((x / rms) * scale[col]);
  }
}

#define ADDITIVE_NORM(name, T) \
extern "C" __global__ void additive_rms_##name(const T* x, const float* w, T* out, unsigned cols, float eps) { additive_rms_body<T,false>(x,nullptr,w,out,cols,eps); }
ADDITIVE_NORM(bf16, __nv_bfloat16)
ADDITIVE_NORM(f16, half)
ADDITIVE_NORM(f32, float)
#undef ADDITIVE_NORM

extern "C" __global__ void add_additive_rms_bf16(const __nv_bfloat16* x, const __nv_bfloat16* delta, const float* w, __nv_bfloat16* out, unsigned cols, float eps) {
  additive_rms_body<__nv_bfloat16,true>(x,delta,w,out,cols,eps);
}

template <typename T>
static __device__ __forceinline__ float sampling_logit(const T* logits,
                                                        uint32_t index);

template <>
__device__ __forceinline__ float sampling_logit<float>(const float* logits,
                                                        uint32_t index) {
  return logits[index];
}

template <>
__device__ __forceinline__ float sampling_logit<__nv_bfloat16>(
    const __nv_bfloat16* logits,
    uint32_t index) {
  return __bfloat162float(logits[index]);
}

// Select one token per logits row and return both the token id and its softmax
// probability. The output is F32 [rows, 2]; vocabulary ids below 2^24 are
// exactly representable, and MinerU's vocabulary is much smaller than that.
//
// Sampling uses a caller-provided U[0, 1) variate. This keeps RNG ownership on
// the host (and therefore preserves seeded/reproducible generation) while the
// O(rows*vocab) softmax/CDF work stays on the GPU. The scan is tiled so all 256
// lanes evaluate exponentials in parallel instead of making one lane walk the
// full vocabulary.
template <typename T>
static __device__ void sample_with_confidence_impl(
    const T* logits,
    const float* uniforms,
    float* output,
    uint32_t rows,
    uint32_t vocab_size,
    float inv_temperature,
    uint32_t greedy,
    float* scratch_values,
    uint32_t* scratch_indices) {
  const uint32_t row = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  if (row >= rows) {
    return;
  }

  const uint32_t row_offset = row * vocab_size;
  float best_value = -CUDART_INF_F;
  uint32_t best_index = UINT32_MAX;
  for (uint32_t col = lane; col < vocab_size; col += blockDim.x) {
    const float value = sampling_logit(logits, row_offset + col) *
                        inv_temperature;
    if (value > best_value || (value == best_value && col < best_index)) {
      best_value = value;
      best_index = col;
    }
  }

  scratch_values[lane] = best_value;
  scratch_indices[lane] = best_index;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      const float other_value = scratch_values[lane + width];
      const uint32_t other_index = scratch_indices[lane + width];
      if (other_value > scratch_values[lane] ||
          (other_value == scratch_values[lane] &&
           other_index < scratch_indices[lane])) {
        scratch_values[lane] = other_value;
        scratch_indices[lane] = other_index;
      }
    }
  }
  __syncthreads();
  const float max_value = scratch_values[0];
  const uint32_t argmax =
      scratch_indices[0] == UINT32_MAX ? 0 : scratch_indices[0];

  float local_sum = 0.0f;
  for (uint32_t col = lane; col < vocab_size; col += blockDim.x) {
    const float value = sampling_logit(logits, row_offset + col) *
                        inv_temperature;
    local_sum += expf(value - max_value);
  }
  scratch_values[lane] = local_sum;
  for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
    __syncthreads();
    if (lane < width) {
      scratch_values[lane] += scratch_values[lane + width];
    }
  }
  __syncthreads();
  const float sum = scratch_values[0];

  uint32_t selected = argmax;
  if (!greedy && isfinite(sum) && sum > 0.0f) {
    const float threshold = uniforms[row] * sum;
    float cumulative = 0.0f;
    for (uint32_t base = 0; base < vocab_size; base += blockDim.x) {
      const uint32_t col = base + lane;
      const float weight = col < vocab_size
          ? expf(sampling_logit(logits, row_offset + col) * inv_temperature -
                 max_value)
          : 0.0f;
      scratch_values[lane] = weight;
      __syncthreads();

      // Inclusive scan of this 256-token tile.
      for (uint32_t offset = 1; offset < blockDim.x; offset <<= 1) {
        const float add = lane >= offset ? scratch_values[lane - offset] : 0.0f;
        __syncthreads();
        if (lane >= offset) {
          scratch_values[lane] += add;
        }
        __syncthreads();
      }

      if (lane == 0) {
        scratch_indices[0] = UINT32_MAX;
      }
      __syncthreads();
      if (col < vocab_size && cumulative + scratch_values[lane] > threshold) {
        atomicMin(scratch_indices, col);
      }
      __syncthreads();
      const uint32_t crossing = scratch_indices[0];
      const float tile_sum = scratch_values[blockDim.x - 1];
      if (crossing != UINT32_MAX) {
        selected = crossing;
        break;
      }
      cumulative += tile_sum;
      __syncthreads();
    }
  }

  if (lane == 0) {
    const float selected_value =
        sampling_logit(logits, row_offset + selected) * inv_temperature;
    const float confidence = isfinite(sum) && sum > 0.0f
        ? expf(selected_value - max_value) / sum
        : 1.0f;
    output[row * 2] = static_cast<float>(selected);
    output[row * 2 + 1] = confidence;
  }
}

extern "C" __global__ void sample_with_confidence_f32(
    const float* logits,
    const float* uniforms,
    float* output,
    uint32_t rows,
    uint32_t vocab_size,
    float inv_temperature,
    uint32_t greedy) {
  __shared__ float scratch_values[256];
  __shared__ uint32_t scratch_indices[256];
  sample_with_confidence_impl(logits, uniforms, output, rows, vocab_size,
                              inv_temperature, greedy, scratch_values,
                              scratch_indices);
}

extern "C" __global__ void sample_with_confidence_bf16(
    const __nv_bfloat16* logits,
    const float* uniforms,
    float* output,
    uint32_t rows,
    uint32_t vocab_size,
    float inv_temperature,
    uint32_t greedy) {
  __shared__ float scratch_values[256];
  __shared__ uint32_t scratch_indices[256];
  sample_with_confidence_impl(logits, uniforms, output, rows, vocab_size,
                              inv_temperature, greedy, scratch_values,
                              scratch_indices);
}

// Batched variant of the decode append: every row owns a slice of the
// (batch, heads, cache_len, head_dim) storage and writes its new tokens at
// its own per-row offset, read from a device tensor so replaying the node
// inside a CUDA graph needs no host-side patching.
extern "C" __global__ void append_kv_batch_bf16(
    __nv_bfloat16* cache,
    const __nv_bfloat16* source,
    const uint32_t* row_starts,
    uint32_t query_len,
    uint32_t batch,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t cache_len) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = batch * num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t flat_head = index / head_stride;
  const uint32_t within_head = index - flat_head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t start = row_starts[flat_head / num_heads];
  if (start >= cache_len || token >= cache_len - start) return;
  cache[(size_t(flat_head) * cache_len + start + token) * head_dim + lane] =
      source[index];
}

extern "C" __global__ void append_kv_batch_f16(
    half* cache,
    const half* source,
    const uint32_t* row_starts,
    uint32_t query_len,
    uint32_t batch,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t cache_len) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = batch * num_heads * query_len * head_dim;
  if (index >= count) {
    return;
  }

  const uint32_t head_stride = query_len * head_dim;
  const uint32_t flat_head = index / head_stride;
  const uint32_t within_head = index - flat_head * head_stride;
  const uint32_t token = within_head / head_dim;
  const uint32_t lane = within_head - token * head_dim;
  const uint32_t start = row_starts[flat_head / num_heads];
  if (start >= cache_len || token >= cache_len - start) return;
  cache[(size_t(flat_head) * cache_len + start + token) * head_dim + lane] =
      source[index];
}

// Each warp streams a disjoint subsequence. Lanes own columns of the value
// accumulator, so neither the scores nor the expanded GQA heads go to memory.
template<typename T, int D>
__device__ __forceinline__ void flash_decode_split(
    const T* q, const T* keys, const T* values, const uint32_t* lengths,
    float* partials, unsigned heads, unsigned kv_heads, unsigned capacity, float scale,
    float (&local)[4][258]) {
  const unsigned row = blockIdx.x, batch = row / heads;
  const unsigned kv_head = (row % heads) / (heads / kv_heads);
  const unsigned length = min(lengths[batch], capacity);
  const unsigned span = (length + gridDim.y - 1) / gridDim.y;
  const unsigned begin = blockIdx.y * span, end = min(begin + span, length);
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t base = (size_t(batch) * kv_heads + kv_head) * capacity * D;
  float query[D / 32], acc[D / 32] = {};
#pragma unroll
  for (int i = 0; i < D / 32; ++i)
    query[i] = float(q[size_t(row) * D + i * 32 + lane]);
  float m = -CUDART_INF_F, l = 0.f;
  for (unsigned token = begin + warp; token < end; token += 4) {
    const size_t offset = base + size_t(token) * D + lane;
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < D / 32; ++i)
      dot = fmaf(query[i], float(keys[offset + i * 32]), dot);
    const float score = warp_sum(dot) * scale;
    const float next = fmaxf(m, score);
    const float old = expf(m - next), weight = expf(score - next);
    l = fmaf(old, l, weight);
#pragma unroll
    for (int i = 0; i < D / 32; ++i)
      acc[i] = fmaf(weight, float(values[offset + i * 32]), old * acc[i]);
    m = next;
  }
#pragma unroll
  for (int i = 0; i < D / 32; ++i)
    local[warp][i * 32 + lane] = acc[i];
  if (lane == 0) { local[warp][D] = m; local[warp][D + 1] = l; }
  __syncthreads();
  float max_score = -CUDART_INF_F;
#pragma unroll
  for (int w = 0; w < 4; ++w) max_score = fmaxf(max_score, local[w][D]);
  float* out = partials + (size_t(row) * gridDim.y + blockIdx.y) * (D + 2);
  for (unsigned col = threadIdx.x; col < D; col += blockDim.x) {
    float sum = 0.f, mass = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float factor = local[w][D + 1] == 0.f ? 0.f : expf(local[w][D] - max_score);
      sum = fmaf(factor, local[w][col], sum);
      mass = fmaf(factor, local[w][D + 1], mass);
    }
    out[2 + col] = sum;
    if (col == 0) { out[0] = max_score; out[1] = mass; }
  }
}

template<typename T>
__device__ __forceinline__ void flash_decode_combine(
    const float* partials, T* out, unsigned splits) {
  const unsigned d = blockDim.x;
  const float* p = partials + size_t(blockIdx.x) * splits * (d + 2);
  // At most 32 splits. Compute their common weights once, including the
  // all-empty row, before the columns combine the value accumulators.
  __shared__ float weights[32];
  __shared__ float total_mass;
  if (threadIdx.x < 32) {
    const unsigned lane = threadIdx.x;
    const float* part = p + min(lane, splits - 1) * (d + 2);
    const float mass = lane < splits ? part[1] : 0.f;
    float maximum = mass > 0.f ? part[0] : -CUDART_INF_F;
#pragma unroll
    for (unsigned stride = 16; stride; stride /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    const float factor = mass > 0.f ? expf(part[0] - maximum) : 0.f;
    weights[lane] = factor;
    const float sum = warp_sum(factor * mass);
    if (lane == 0) total_mass = sum;
  }
  __syncthreads();
  float acc = 0.f;
  for (unsigned s = 0; s < splits; ++s, p += d + 2)
    acc = fmaf(weights[s], p[2 + threadIdx.x], acc);
  out[size_t(blockIdx.x) * d + threadIdx.x] = T(total_mass == 0.f ? 0.f : acc / total_mass);
}

#define FLASH_DECODE_KERNELS(name, T)                                          \
extern "C" __global__ void flash_decode_gqa_split_##name(                     \
    const T* q, const T* k, const T* v, const uint32_t* lens, float* parts,   \
    unsigned heads, unsigned kv_heads, unsigned capacity, unsigned d, float scale) { \
  __shared__ float local[4][258];                                              \
  if (d == 64) flash_decode_split<T,64>(q,k,v,lens,parts,heads,kv_heads,capacity,scale,local); \
  else if (d == 128) flash_decode_split<T,128>(q,k,v,lens,parts,heads,kv_heads,capacity,scale,local); \
  else flash_decode_split<T,256>(q,k,v,lens,parts,heads,kv_heads,capacity,scale,local); \
}                                                                              \
extern "C" __global__ void flash_decode_gqa_combine_##name(                   \
    const float* parts, T* out, unsigned splits) {                             \
  flash_decode_combine(parts, out, splits);                                    \
}
FLASH_DECODE_KERNELS(bf16, __nv_bfloat16)
FLASH_DECODE_KERNELS(f16, half)
#undef FLASH_DECODE_KERNELS

// Fuse MLA score addition, scaling, dynamic KV length masking, and row-wise
// F32 softmax for single-sequence CUDA-graph decode.
extern "C" __global__ void mla_masked_softmax_f32(
    const float* scores_latent,
    const float* scores_rot,
    const uint32_t* cumulative_lengths,
    float* probs,
    uint32_t rows,
    uint32_t cache_len,
    float scale) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const uint32_t live = min(cumulative_lengths[1], cache_len);
  const size_t base = static_cast<size_t>(row) * cache_len;

  float thread_max = -CUDART_INF_F;
  for (uint32_t col = tid; col < live; col += blockDim.x) {
    const float s = (scores_latent[base + col] + scores_rot[base + col]) * scale;
    thread_max = fmaxf(thread_max, s);
  }
  __shared__ float smem[256];
  smem[tid] = thread_max;
  for (uint32_t stride = 128; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
      smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
    }
  }
  __syncthreads();
  const float row_max = smem[0];
  __syncthreads();
  const bool valid_max = isfinite(row_max);

  float thread_sum = 0.0f;
  for (uint32_t col = tid; col < live; col += blockDim.x) {
    const float s = (scores_latent[base + col] + scores_rot[base + col]) * scale;
    const float e = valid_max ? expf(s - row_max) : 0.0f;
    probs[base + col] = e;
    thread_sum += e;
  }
  for (uint32_t col = live + tid; col < cache_len; col += blockDim.x) {
    probs[base + col] = 0.0f;
  }
  smem[tid] = thread_sum;
  for (uint32_t stride = 128; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
      smem[tid] += smem[tid + stride];
    }
  }
  __syncthreads();
  const float inv_sum = smem[0] > 0.0f ? (1.0f / smem[0]) : 0.0f;
  for (uint32_t col = tid; col < live; col += blockDim.x) {
    probs[base + col] *= inv_sum;
  }
}
