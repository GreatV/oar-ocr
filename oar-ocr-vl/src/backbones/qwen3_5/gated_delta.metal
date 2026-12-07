#include <metal_stdlib>
using namespace metal;

struct Params {
    uint batch, sequence, heads, dim;
};

inline float to_f32(float x) { return x; }
inline float to_f32(half x) { return float(x); }
// BF16 occupies the high 16 bits of an IEEE float, including on pre-BF16 GPUs.
inline float to_f32(ushort x) { return as_type<float>(uint(x) << 16); }

// A 128-thread group on Apple Silicon produces four pairs of partial sums.
inline float2 inverse_norms(float2 squares, threadgroup float2* partials,
                            uint simd_lane, uint simd_group, uint groups, float dim) {
    float2 sum = float2(simd_sum(squares.x), simd_sum(squares.y));
    float2 total = 0.0f;
    if (groups == 4) {
        if (simd_lane == 0) partials[simd_group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = partials[0] + partials[1] + partials[2] + partials[3];
    } else {
        // Other SIMD widths can reduce in batches of four partial sums.
        for (uint base = 0; base < groups; base += 4) {
            uint slot = simd_group - base;
            if (simd_lane == 0 && slot < 4) partials[slot] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < min(4u, groups - base); ++i) total += partials[i];
            if (groups - base > 4) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return rsqrt(total + 1e-6f) * float2(rsqrt(dim), 1.0f);
}

// A threadgroup owns 16 columns of a 128x128 state for the entire sequence.
template<typename T>
kernel void gd_tiled(
    device const T* qkv [[buffer(0)]],
    device const float* gate_beta [[buffer(1)]],
    device const float* initial [[buffer(2)]],
    device float* packed [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint2 block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]
) {
    constexpr uint D = 128;
    uint batch = block.x / p.heads, head = block.x % p.heads;
    uint lane = tid % 16, group = tid / 16, col = block.y * 16 + lane;
    size_t state_start = size_t(block.x) * D * D + col;
    size_t core_len = size_t(p.batch) * p.sequence * p.heads * D;
    // Each of the eight 16-row bands needs two rows per thread (8 groups).
    float2 state[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        size_t at = state_start + (group + 16 * i) * D;
        state[i] = float2(initial[at], initial[at + 8 * D]);
    }
    threadgroup float q[D], k[D], tile[D][17], delta[16];
    threadgroup float2 partials[4];
    for (uint token = 0; token < p.sequence; ++token) {
        size_t token_head = (size_t(batch) * p.sequence + token) * p.heads + head;
        device const T* x = qkv + token_head * (3 * D);
        float2 qk = float2(to_f32(x[tid]), to_f32(x[D + tid]));
        float2 inv = inverse_norms(qk * qk, partials, simd_lane, simd_group, groups, float(D));
        q[tid] = qk.x * inv.x;
        k[tid] = qk.y * inv.y;
        float decay = exp(gate_beta[2 * token_head]);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint row = group + 16 * i;
            state[i] *= decay;
            tile[row][lane] = state[i].x;
            tile[row + 8][lane] = state[i].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            float memory = 0.0f;
            for (uint r = 0; r < D; ++r) memory = fma(tile[r][lane], k[r], memory);
            delta[lane] = (to_f32(x[2 * D + col]) - memory) * gate_beta[2 * token_head + 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint row = group + 16 * i;
            state[i] = fma(float2(k[row], k[row + 8]), float2(delta[lane]), state[i]);
            tile[row][lane] = state[i].x;
            tile[row + 8][lane] = state[i].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            float output = 0.0f;
            for (uint r = 0; r < D; ++r) output = fma(tile[r][lane], q[r], output);
            packed[token_head * D + col] = output;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        size_t at = core_len + state_start + (group + 16 * i) * D;
        packed[at] = state[i].x;
        packed[at + 8 * D] = state[i].y;
    }
}

// One group per (batch, head). Each thread owns disjoint columns of the
// packed state tail, including when the head dimension exceeds the group size.
template<typename T>
kernel void gd_general(
    device const T* qkv [[buffer(0)]],
    device const float* gate_beta [[buffer(1)]],
    device const float* initial [[buffer(2)]],
    device float* packed [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]], uint threads [[threads_per_threadgroup]]
) {
    uint dim = p.dim, batch = block / p.heads, head = block % p.heads;
    size_t state_start = size_t(block) * dim * dim;
    size_t core_len = size_t(p.batch) * p.sequence * p.heads * dim;
    device float* state = packed + core_len + state_start;
    for (uint col = tid; col < dim; col += threads) {
        for (uint r = 0; r < dim; ++r) {
            size_t at = size_t(r) * dim + col;
            state[at] = initial[state_start + at];
        }
    }
    threadgroup float2 partials[4];
    for (uint token = 0; token < p.sequence; ++token) {
        size_t token_head = (size_t(batch) * p.sequence + token) * p.heads + head;
        device const T* x = qkv + token_head * 3 * dim;
        float2 squares = 0.0f;
        for (uint r = tid; r < dim; r += threads) {
            float2 qk = float2(to_f32(x[r]), to_f32(x[dim + r]));
            squares = fma(qk, qk, squares);
        }
        float2 inv = inverse_norms(squares, partials, simd_lane, simd_group, groups, float(dim));
        float decay = exp(gate_beta[2 * token_head]);
        float beta = gate_beta[2 * token_head + 1];
        for (uint col = tid; col < dim; col += threads) {
            float memory = 0.0f;
            for (uint r = 0; r < dim; ++r) {
                size_t at = size_t(r) * dim + col;
                state[at] *= decay;
                memory = fma(state[at], to_f32(x[dim + r]) * inv.y, memory);
            }
            float delta = (to_f32(x[2 * dim + col]) - memory) * beta;
            float output = 0.0f;
            for (uint r = 0; r < dim; ++r) {
                size_t at = size_t(r) * dim + col;
                state[at] = fma(to_f32(x[dim + r]) * inv.y, delta, state[at]);
                output = fma(state[at], to_f32(x[r]) * inv.x, output);
            }
            packed[token_head * dim + col] = output;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define INSTANTIATE(func, type, suffix) \
    template [[host_name(#func "_" #suffix)]] [[kernel]] decltype(func<type>) func<type>;
INSTANTIATE(gd_tiled, float, f32)
INSTANTIATE(gd_tiled, half, f16)
INSTANTIATE(gd_tiled, ushort, bf16)
INSTANTIATE(gd_general, float, f32)
INSTANTIATE(gd_general, half, f16)
INSTANTIATE(gd_general, ushort, bf16)
