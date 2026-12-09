#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float qwen35_gd_to_float(float value) { return value; }

__device__ __forceinline__ float qwen35_gd_to_float(half value) {
  return __half2float(value);
}

__device__ __forceinline__ float qwen35_gd_to_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

// One block owns one (batch, head) recurrent state. The state is kept in the
// F32 tail of the packed output buffer so it is both the working buffer and the
// returned final state. Q/K/V may be BF16, F16, or F32; all recurrence math is
// deliberately F32, matching the Qwen3.5 reference fallback.
template <typename T>
__device__ __forceinline__ void qwen35_gated_delta_rule_body(
    const T* qkv,
    const float* gate_beta,
    const float* initial_state,
    float* packed_output,
    uint32_t batch_size,
    uint32_t sequence_length,
    uint32_t num_heads,
    uint32_t head_dim,
    float* q_reduction,
    float* k_reduction,
    float* delta) {
  const uint32_t batch_head = blockIdx.x;
  const uint32_t batch = batch_head / num_heads;
  const uint32_t head = batch_head - batch * num_heads;
  if (batch >= batch_size) {
    return;
  }

  const uint32_t lane = threadIdx.x;
  const uint64_t state_size = static_cast<uint64_t>(head_dim) * head_dim;
  const uint64_t core_count =
      static_cast<uint64_t>(batch_size) * sequence_length * num_heads * head_dim;
  const uint64_t state_offset = static_cast<uint64_t>(batch_head) * state_size;
  float* state = packed_output + core_count + state_offset;
  for (uint64_t index = lane; index < state_size; index += blockDim.x) {
    state[index] = initial_state[state_offset + index];
  }
  __syncthreads();

  const float q_scale = rsqrtf(static_cast<float>(head_dim));
  for (uint32_t token = 0; token < sequence_length; ++token) {
    const uint64_t token_head =
        (static_cast<uint64_t>(batch) * sequence_length + token) * num_heads + head;
    const uint64_t qkv_offset = token_head * (3u * head_dim);
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint32_t dim = lane; dim < head_dim; dim += blockDim.x) {
      const float q_value = qwen35_gd_to_float(qkv[qkv_offset + dim]);
      const float k_value = qwen35_gd_to_float(qkv[qkv_offset + head_dim + dim]);
      q_sum += q_value * q_value;
      k_sum += k_value * k_value;
    }
    q_reduction[lane] = q_sum;
    k_reduction[lane] = k_sum;
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      if (lane < stride) {
        q_reduction[lane] += q_reduction[lane + stride];
        k_reduction[lane] += k_reduction[lane + stride];
      }
    }
    __syncthreads();
    const float q_inv_norm = rsqrtf(q_reduction[0] + 1.0e-6f) * q_scale;
    const float k_inv_norm = rsqrtf(k_reduction[0] + 1.0e-6f);
    const uint64_t gate_offset = token_head * 2u;
    const float decay = expf(gate_beta[gate_offset]);
    const float beta = gate_beta[gate_offset + 1u];

    for (uint64_t index = lane; index < state_size; index += blockDim.x) {
      state[index] *= decay;
    }
    __syncthreads();

    for (uint32_t value_dim = lane; value_dim < head_dim;
         value_dim += blockDim.x) {
      float memory = 0.0f;
      for (uint32_t key_dim = 0; key_dim < head_dim; ++key_dim) {
        const float key =
            qwen35_gd_to_float(qkv[qkv_offset + head_dim + key_dim]) * k_inv_norm;
        memory += state[static_cast<uint64_t>(key_dim) * head_dim + value_dim] * key;
      }
      const float value =
          qwen35_gd_to_float(qkv[qkv_offset + 2u * head_dim + value_dim]);
      delta[value_dim] = (value - memory) * beta;
    }
    __syncthreads();

    // Traverse the state matrix directly instead of recovering its row and
    // column with integer division for every element.
    for (uint32_t key_dim = 0; key_dim < head_dim; ++key_dim) {
      const float key =
          qwen35_gd_to_float(qkv[qkv_offset + head_dim + key_dim]) * k_inv_norm;
      for (uint32_t value_dim = lane; value_dim < head_dim;
           value_dim += blockDim.x) {
        const uint64_t index = static_cast<uint64_t>(key_dim) * head_dim + value_dim;
        state[index] += key * delta[value_dim];
      }
    }
    __syncthreads();

    const uint64_t output_offset = token_head * head_dim;
    for (uint32_t value_dim = lane; value_dim < head_dim;
         value_dim += blockDim.x) {
      float output = 0.0f;
      for (uint32_t key_dim = 0; key_dim < head_dim; ++key_dim) {
        const float query = qwen35_gd_to_float(qkv[qkv_offset + key_dim]) * q_inv_norm;
        output += state[static_cast<uint64_t>(key_dim) * head_dim + value_dim] * query;
      }
      packed_output[output_offset + value_dim] = output;
    }
    __syncthreads();
  }
}

}  // namespace

#define QWEN35_DEFINE_GATED_DELTA_KERNEL(name, input_type)                         \
  extern "C" __global__ void name(                                               \
      const input_type* qkv, const float* gate_beta,                             \
      const float* initial_state, float* packed_output, uint32_t batch_size,      \
      uint32_t sequence_length, uint32_t num_heads, uint32_t head_dim) {          \
    __shared__ float q_reduction[256];                                             \
    __shared__ float k_reduction[256];                                             \
    __shared__ float delta[256];                                                   \
    qwen35_gated_delta_rule_body(qkv, gate_beta, initial_state, packed_output,       \
                               batch_size, sequence_length, num_heads, head_dim,   \
                               q_reduction, k_reduction, delta);                   \
  }

QWEN35_DEFINE_GATED_DELTA_KERNEL(gated_delta_rule_bf16, __nv_bfloat16)
QWEN35_DEFINE_GATED_DELTA_KERNEL(gated_delta_rule_f16, half)
QWEN35_DEFINE_GATED_DELTA_KERNEL(gated_delta_rule_f32, float)

#undef QWEN35_DEFINE_GATED_DELTA_KERNEL

namespace {
// Candle 0.11.1 uses half arithmetic for F16 sigmoid and SiLU. Its BF16
// kernels evaluate the activations in F32 and round once to BF16.
template<typename T>
__device__ T gd_sigmoid(T x) {
  return T(1.f) / (T(1.f) + hexp(-x));
}

template<>
__device__ float gd_sigmoid(float x) {
  return 1.f / (1.f + expf(-x));
}

template<>
__device__ __nv_bfloat16 gd_sigmoid(__nv_bfloat16 x) {
  const float xf = __bfloat162float(x);
  return __float2bfloat16(1.0f / (1.0f + expf(-xf)));
}

template<typename T>
__device__ T gd_silu(T x) {
  return x / (T(1.f) + hexp(-x));
}

template<>
__device__ float gd_silu(float x) {
  return x / (1.f + expf(-x));
}

template<>
__device__ __nv_bfloat16 gd_silu(__nv_bfloat16 x) {
  const float xf = __bfloat162float(x);
  return __float2bfloat16(xf / (1.0f + expf(-xf)));
}

// Each thread owns eight state values for the whole sequence. Each block
// owns sixteen disjoint V columns, so no other block touches its state.
template<typename T>
__device__ void gd_tiled(float* state, const T* mixed, const T* proj,
                         const float* params, float* prefill, unsigned seq,
                         unsigned heads, unsigned key_heads, size_t channel_stride) {
  constexpr int D = 128;
  const unsigned head = blockIdx.x % heads, batch = blockIdx.x / heads;
  const unsigned key_head = head / (heads / key_heads);
  const unsigned tid = threadIdx.x, lane = tid % 16, group = tid / 16;
  const unsigned col = blockIdx.y * 16 + lane;
  const size_t channels = (2 * key_heads + heads) * D;
  const size_t width = channels + heads * (D + 2);
  float* matrix = state + size_t(blockIdx.x) * (D + 1) * D;
  float s[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) s[i] = matrix[(group + 16 * i) * D + col];

  __shared__ float q[D], k[D], qnorm[D], knorm[D], decay, beta;
  __shared__ float tile[D][17], delta[16];
  for (unsigned token = 0; token < seq; ++token) {
    const size_t row = size_t(batch) * seq + token;
    const T* x = mixed + row * channels * channel_stride;
    if (tid < D) {
      q[tid] = float(x[(key_head * D + tid) * channel_stride]);
      k[tid] = float(x[((key_heads + key_head) * D + tid) * channel_stride]);
      qnorm[tid] = q[tid] * q[tid];
      knorm[tid] = k[tid] * k[tid];
    }
    if (tid == 0) {
      const T* ba = proj + row * width + channels + heads * D;
      const float a = float(ba[heads + head]) + params[head];
      const float softplus = fmaxf(a, 0.f) + logf(1.f + expf(-fabsf(a)));
      decay = expf(params[heads + head] * softplus);
      beta = float(gd_sigmoid(ba[head]));
    }
    __syncthreads();
    for (int stride = D / 2; stride >= 32; stride /= 2) {
      if (tid < stride) {
        qnorm[tid] += qnorm[tid + stride];
        knorm[tid] += knorm[tid + stride];
      }
      __syncthreads();
    }
    if (tid < 32) {
      float nq = qnorm[tid], nk = knorm[tid];
      for (int step = 16; step; step /= 2) {
        nq += __shfl_down_sync(0xffffffff, nq, step);
        nk += __shfl_down_sync(0xffffffff, nk, step);
      }
      if (!tid) {
        qnorm[0] = rsqrtf(nq + 1.e-6f) * rsqrtf(float(D));
        knorm[0] = rsqrtf(nk + 1.e-6f);
      }
    }
    __syncthreads();
    if (tid < D) { q[tid] *= qnorm[0]; k[tid] *= knorm[0]; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] *= decay;
      tile[group + 16 * i][lane] = s[i];
    }
    __syncthreads();
    // Preserve the original kernel's FMA order in both dot products. A
    // reduction of sixteen independently rounded partial sums changes the
    // recurrent state, and that error carries into every subsequent token.
    if (!group) {
      float mem = 0.f;
      for (int r = 0; r < D; ++r) mem = fmaf(tile[r][lane], k[r], mem);
      const float v = float(x[((2 * key_heads + head) * D + col) * channel_stride]);
      delta[lane] = (v - mem) * beta;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = group + 16 * i;
      s[i] = fmaf(k[r], delta[lane], s[i]);
      tile[r][lane] = s[i];
    }
    __syncthreads();
    if (!group) {
      float out = 0.f;
      for (int r = 0; r < D; ++r) out = fmaf(tile[r][lane], q[r], out);
      if (seq == 1) matrix[D * D + col] = out;
      else prefill[(row * heads + head) * D + col] = out;
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) matrix[(group + 16 * i) * D + col] = s[i];
}

template<typename T>
__device__ void gd_conv_step(T* state, const T* proj, const float* weight,
                             unsigned channels, unsigned taps, size_t width, size_t count) {
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= count) return;
  const unsigned channel = id % channels;
  T* window = state + id * (taps + 1);
  float products[8] = {};
  #pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    if (i < taps) {
      const T sample = i + 1 < taps ? window[i + 1] : proj[(id / channels) * width + channel];
      window[i] = sample;
      products[i] = float(sample) * weight[channel * taps + i];
    }
  }
  // Same power-of-two sum tree as Candle's cached depthwise step.
  #pragma unroll
  for (int stride = 4; stride; stride /= 2) {
    #pragma unroll
    for (int i = 0; i < stride; ++i) products[i] += products[i + stride];
  }
  const T x = T(products[0]);
  window[taps] = gd_silu(x);
}

template<typename T>
__device__ void gd_norm_gate(T* out, const float* core, const T* proj, const T* weight,
                             unsigned heads, unsigned channels, unsigned seq, float eps) {
  constexpr unsigned D = 128;
  const size_t row = blockIdx.x, lane = threadIdx.x;
  // Decode core is a view of the extra row of each persistent state matrix.
  const float* x = core + row * (seq == 1 ? (D + 1) * D : D);
  const size_t width = channels + heads * (D + 2);
  const T* z = proj + row / heads * width + channels + (row % heads) * D;
  float sum = 0.f;
  for (unsigned col = lane; col < D; col += 32) {
    const float v = float(T(x[col]));
    sum = fmaf(v, v, sum);
  }
  for (int mask = 16; mask; mask /= 2) sum += __shfl_xor_sync(0xffffffff, sum, mask);
  const float scale = rsqrtf(sum / float(D) + eps);
  for (unsigned col = lane; col < D; col += 32) {
    const T norm = T(scale * float(T(x[col])) * float(weight[col]));
    const float gate = float(z[col]);
    out[row * D + col] = T(float(norm) * (gate / (1.f + expf(-gate))));
  }
}
template<typename T>
__device__ void gd_chunk_prep(
    const T* mixed,
    const T* proj,
    const float* params,
    float* q_out,
    float* q_exp_g_out,
    float* k_out,
    float* k_decay_out,
    float* u_rhs_out,
    float* w_rhs_out,
    float* g_cum_out,
    float* beta_out,
    float* chunk_decay_out,
    unsigned batch,
    unsigned seq,
    unsigned heads,
    unsigned key_heads,
    size_t channel_stride) {
  constexpr unsigned C = 64;
  constexpr unsigned D = 128;
  const unsigned tid = threadIdx.x;
  const unsigned bh_total = batch * heads;
  const size_t blk = blockIdx.x;
  const unsigned chunk = static_cast<unsigned>(blk / bh_total);
  const unsigned bh = static_cast<unsigned>(blk - static_cast<size_t>(chunk) * bh_total);
  const unsigned batch_idx = bh / heads;
  const unsigned head = bh - batch_idx * heads;
  const unsigned key_head = head / (heads / key_heads);
  const size_t channels = static_cast<size_t>(2 * key_heads + heads) * D;
  const size_t width = channels + static_cast<size_t>(heads) * (D + 2);

  __shared__ float s_g[C];
  __shared__ float s_beta[C];
  __shared__ float s_qsum[4];
  __shared__ float s_ksum[4];

  if (tid < C) {
    const unsigned token = chunk * C + tid;
    if (token < seq) {
      const size_t row = static_cast<size_t>(batch_idx) * seq + token;
      const T* ba = proj + row * width + channels + static_cast<size_t>(heads) * D;
      const float a = float(ba[heads + head]) + params[head];
      const float softplus = fmaxf(a, 0.f) + logf(1.f + expf(-fabsf(a)));
      s_g[tid] = params[heads + head] * softplus;
      s_beta[tid] = float(gd_sigmoid(ba[head]));
    } else {
      s_g[tid] = 0.f;
      s_beta[tid] = 0.f;
    }
  }
  __syncthreads();

  // Inclusive prefix sum of log-decays inside the chunk.
  for (unsigned offset = 1; offset < C; offset <<= 1) {
    float val = 0.f;
    if (tid < C) {
      val = s_g[tid];
      if (tid >= offset) val += s_g[tid - offset];
    }
    __syncthreads();
    if (tid < C) s_g[tid] = val;
    __syncthreads();
  }

  if (tid < C) {
    g_cum_out[blk * C + tid] = s_g[tid];
    beta_out[blk * C + tid] = s_beta[tid];
  }
  if (tid == 0) {
    chunk_decay_out[blk] = expf(s_g[C - 1]);
  }

  const unsigned warp = tid >> 5;
  const unsigned lane = tid & 31;
  const float q_scale = rsqrtf(float(D));
  const float g_last = s_g[C - 1];

  for (unsigned t = 0; t < C; ++t) {
    const unsigned token = chunk * C + t;
    const size_t dst = (blk * C + t) * D + tid;
    if (token >= seq) {
      q_out[dst] = 0.f;
      q_exp_g_out[dst] = 0.f;
      k_out[dst] = 0.f;
      k_decay_out[dst] = 0.f;
      u_rhs_out[dst] = 0.f;
      w_rhs_out[dst] = 0.f;
      continue;
    }
    const size_t row = static_cast<size_t>(batch_idx) * seq + token;
    const T* x = mixed + row * channels * channel_stride;
    const float qf = float(x[(key_head * D + tid) * channel_stride]);
    const float kf = float(x[((key_heads + key_head) * D + tid) * channel_stride]);
    const float vf = float(x[((2 * key_heads + head) * D + tid) * channel_stride]);

    float qs = qf * qf;
    float ks = kf * kf;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      qs += __shfl_xor_sync(0xffffffff, qs, mask);
      ks += __shfl_xor_sync(0xffffffff, ks, mask);
    }
    if (lane == 0) {
      s_qsum[warp] = qs;
      s_ksum[warp] = ks;
    }
    __syncthreads();
    const float q_inv =
        rsqrtf((s_qsum[0] + s_qsum[1]) + (s_qsum[2] + s_qsum[3]) + 1.0e-6f) * q_scale;
    const float k_inv =
        rsqrtf((s_ksum[0] + s_ksum[1]) + (s_ksum[2] + s_ksum[3]) + 1.0e-6f);

    const float qn = qf * q_inv;
    const float kn = kf * k_inv;
    const float gt = s_g[t];
    const float bt = s_beta[t];
    const float eg = expf(gt);
    const float kd = expf(g_last - gt);

    q_out[dst] = qn;
    q_exp_g_out[dst] = qn * eg;
    k_out[dst] = kn;
    k_decay_out[dst] = kn * kd;
    u_rhs_out[dst] = vf * bt;
    w_rhs_out[dst] = kn * (bt * eg);
    __syncthreads();
  }
}
} // namespace

extern "C" __global__ void gd_chunk_wy_solve(
    const float* kk,
    const float* qk,
    const float* g_cum,
    const float* beta,
    float* m_out,
    float* qk_out) {
  constexpr int C = 64;
  const size_t blk = blockIdx.x;
  const int col = threadIdx.x;
  const size_t base64 = blk * C;
  const size_t base4096 = blk * (C * C);

  __shared__ float s_G[C];
  __shared__ float s_beta[C];
  __shared__ float s_A[C][C + 1];
  __shared__ float s_M[C][C + 1];

  s_G[col] = g_cum[base64 + col];
  s_beta[col] = beta[base64 + col];
  __syncthreads();

  const float g_col = s_G[col];
  for (int row = 0; row < C; ++row) {
    const size_t idx = base4096 + static_cast<size_t>(row) * C + col;
    if (row > col) {
      const float decay = expf(s_G[row] - g_col);
      s_A[row][col] = s_beta[row] * decay * kk[idx];
      qk_out[idx] = decay * qk[idx];
      s_M[row][col] = 0.f;
    } else if (row == col) {
      s_A[row][col] = 0.f;
      qk_out[idx] = qk[idx];
      s_M[row][col] = 1.f;
    } else {
      s_A[row][col] = 0.f;
      qk_out[idx] = 0.f;
      s_M[row][col] = 0.f;
    }
  }
  __syncthreads();

  // Forward substitution for M = (I + A)^-1; each thread owns one independent column.
  for (int row = col + 1; row < C; ++row) {
    float sum = 0.f;
    for (int m = col; m < row; ++m) {
      sum = fmaf(s_A[row][m], s_M[m][col], sum);
    }
    s_M[row][col] = -sum;
  }
  __syncthreads();

  for (int row = 0; row < C; ++row) {
    m_out[base4096 + static_cast<size_t>(row) * C + col] = s_M[row][col];
  }
}

#define GD_KERNELS(suffix, T) \
extern "C" __global__ void gd_tiled_##suffix(float* state, const T* x, const T* proj, const float* params, float* out, unsigned seq, unsigned heads, unsigned keys, size_t stride) { gd_tiled(state, x, proj, params, out, seq, heads, keys, stride); } \
extern "C" __global__ void gd_conv_##suffix(T* state, const T* proj, const float* w, unsigned channels, unsigned taps, size_t width, size_t count) { gd_conv_step(state, proj, w, channels, taps, width, count); } \
extern "C" __global__ void gd_norm_##suffix(T* out, const float* core, const T* proj, const T* w, unsigned heads, unsigned channels, unsigned seq, float eps) { gd_norm_gate(out, core, proj, w, heads, channels, seq, eps); } \
extern "C" __global__ void gd_chunk_prep_##suffix(const T* mixed, const T* proj, const float* params, float* q_out, float* q_exp_g_out, float* k_out, float* k_decay_out, float* u_rhs_out, float* w_rhs_out, float* g_cum_out, float* beta_out, float* chunk_decay_out, unsigned batch, unsigned seq, unsigned heads, unsigned keys, size_t stride) { gd_chunk_prep(mixed, proj, params, q_out, q_exp_g_out, k_out, k_decay_out, u_rhs_out, w_rhs_out, g_cum_out, beta_out, chunk_decay_out, batch, seq, heads, keys, stride); }

GD_KERNELS(bf16, __nv_bfloat16)
GD_KERNELS(f16, half)
GD_KERNELS(f32, float)
#undef GD_KERNELS
