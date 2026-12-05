#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>

namespace moe {
constexpr unsigned warp = 32;
constexpr unsigned rows = 4;
constexpr unsigned cache_bytes = 32 * 1024;
constexpr unsigned mask = 0xffffffffu;

__device__ float warp_sum(float x) {
  for (int step = 16; step; step /= 2)
    x += __shfl_down_sync(mask, x, step);
  return x;
}

// Preserve aligned 128-bit weight transactions while accumulating in float.
template <typename T> struct alignas(16) Eight { T value[8]; };
template <typename T> __device__ Eight<T> load8(const T* ptr) {
  Eight<T> values;
  *reinterpret_cast<uint4*>(&values) = *reinterpret_cast<const uint4*>(ptr);
  return values;
}

template <typename T, bool pair>
__device__ void dots(const T* x, const T* weight, const T* up, unsigned n,
                     float& a, float& b) {
  const unsigned lane = threadIdx.x % warp;
  if (n % 8 == 0 && ((reinterpret_cast<uintptr_t>(x) |
                      reinterpret_cast<uintptr_t>(weight) |
                      reinterpret_cast<uintptr_t>(up)) & 15) == 0) {
    for (unsigned j = lane * 8; j < n; j += warp * 8) {
      auto input = load8(x + j);
      auto gate = load8(weight + j);
      Eight<T> other;
      if constexpr (pair) other = load8(up + j);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = float(input.value[i]);
        a = fmaf(v, float(gate.value[i]), a);
        if constexpr (pair) b = fmaf(v, float(other.value[i]), b);
      }
    }
  } else {
    for (unsigned j = lane; j < n; j += warp) {
      float v = float(x[j]);
      a = fmaf(v, float(weight[j]), a);
      if constexpr (pair) b = fmaf(v, float(up[j]), b);
    }
  }
  a = warp_sum(a);
  if constexpr (pair) b = warp_sum(b);
}

template <typename T>
__device__ void gate_up(const T* x, const T* w, const unsigned* ids, T* out,
                        unsigned hidden, unsigned intermediate, unsigned k, unsigned experts) {
  extern __shared__ __align__(16) unsigned char storage[];
  const unsigned slot = blockIdx.y;
  const T* input = x + size_t(slot / k) * hidden;
  if (hidden <= cache_bytes / sizeof(T)) {
    T* cache = reinterpret_cast<T*>(storage);
    for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) cache[i] = input[i];
    __syncthreads();
    input = cache;
  }
  const unsigned row = blockIdx.x * rows + threadIdx.x / warp;
  if (row >= intermediate) return;
  const unsigned expert = ids[slot];
  float gate = 0, up = 0;
  if (expert < experts) {
    size_t stride = size_t(intermediate) * hidden;
    const T* weight = w + expert * 2 * stride + size_t(row) * hidden;
    dots<T,true>(input, weight, weight + stride, hidden, gate, up);
  }
  if (threadIdx.x % warp == 0)
    out[size_t(slot) * intermediate + row] = T((gate / (1.0f + expf(-gate))) * up);
}

template <typename T>
__device__ void down(const T* acts, const T* w, const unsigned* ids, const float* weights,
                     T* out, unsigned hidden, unsigned intermediate, unsigned k, unsigned experts) {
  extern __shared__ __align__(16) unsigned char storage[];
  const unsigned token = blockIdx.y;
  const size_t count = size_t(k) * intermediate;
  const T* input = acts + token * count;
  ids += size_t(token) * k;
  weights += size_t(token) * k;
  if (count * sizeof(T) + ((size_t(k) * 8 + 15) & ~size_t(15)) <= cache_bytes) {
    unsigned* local_ids = reinterpret_cast<unsigned*>(storage);
    float* local_weights = reinterpret_cast<float*>(local_ids + k);
    // Keep the activation array aligned for vector loads even with an odd top-k.
    T* local_acts = reinterpret_cast<T*>(storage + ((k * 8 + 15) & ~size_t(15)));
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) local_acts[i] = input[i];
    for (unsigned i = threadIdx.x; i < k; i += blockDim.x) {
      local_ids[i] = ids[i];
      local_weights[i] = weights[i];
    }
    __syncthreads();
    input = local_acts;
    ids = local_ids;
    weights = local_weights;
  }
  const unsigned row = blockIdx.x * rows + threadIdx.x / warp;
  if (row >= hidden) return;
  float total = 0;
  for (unsigned slot = 0; slot < k; ++slot) {
    const unsigned expert = ids[slot];
    if (expert >= experts) continue;
    const T* weight = w + (size_t(expert) * hidden + row) * intermediate;
    float dot = 0, unused = 0;
    dots<T,false>(input + size_t(slot) * intermediate, weight, nullptr, intermediate, dot, unused);
    if (threadIdx.x % warp == 0) total = fmaf(weights[slot], dot, total);
  }
  if (threadIdx.x % warp == 0) out[size_t(token) * hidden + row] = T(total);
}
} // namespace moe

// One warp owns the complete distribution. Remove each winner by its index,
// leaving other experts with the same probability eligible for the next slot.
extern "C" __global__ void moe_topk_softmax_f32(const float* logits, unsigned* ids, float* weights,
                                                unsigned experts, unsigned k) {
  __shared__ float probabilities[256];
  const unsigned lane = threadIdx.x, token = blockIdx.x;
  logits += token * experts;
  float peak = -CUDART_INF_F;
  for (unsigned i = lane; i < experts; i += 32) peak = fmaxf(peak, logits[i]);
  for (int step = 16; step; step /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(moe::mask, peak, step));
  float sum = 0;
  for (unsigned i = lane; i < experts; i += 32) {
    probabilities[i] = expf(logits[i] - peak);
    sum += probabilities[i];
  }
  // Match Candle's FP32 softmax reduction tree and multiply by the reciprocal.
  for (int step = 16; step; step /= 2)
    sum += __shfl_xor_sync(moe::mask, sum, step);
  const float inv_sum = 1.0f / sum;
  for (unsigned i = lane; i < experts; i += 32) probabilities[i] *= inv_sum;
  __syncwarp();
  for (unsigned s = 0; s < k; ++s) {
    float best = -1;
    unsigned id = experts;
    for (unsigned i = lane; i < experts; i += 32) {
      if (probabilities[i] > best) { best = probabilities[i]; id = i; }
    }
    for (int step = 16; step; step /= 2) {
      float other = __shfl_down_sync(moe::mask, best, step);
      unsigned idx = __shfl_down_sync(moe::mask, id, step);
      if (other > best || (other == best && idx < id)) { best = other; id = idx; }
    }
    if (lane == 0) {
      ids[token * k + s] = id;
      weights[token * k + s] = best;
      if (id < experts) probabilities[id] = -1;
    }
    __syncwarp();
  }
}

#define MOE_KERNELS(T, suffix) \
extern "C" __global__ void moe_gate_up_silu_##suffix(const T* x, const T* w, const unsigned* ids, \
    T* out, unsigned h, unsigned i, unsigned k, unsigned e) { moe::gate_up(x,w,ids,out,h,i,k,e); } \
extern "C" __global__ void moe_down_weighted_sum_##suffix(const T* x, const T* w, const unsigned* ids, \
    const float* weights, T* out, unsigned h, unsigned i, unsigned k, unsigned e) { \
    moe::down(x,w,ids,weights,out,h,i,k,e); }
MOE_KERNELS(__nv_bfloat16, bf16)
MOE_KERNELS(half, f16)
#undef MOE_KERNELS
