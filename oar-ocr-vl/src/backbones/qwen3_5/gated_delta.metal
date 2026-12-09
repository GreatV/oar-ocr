#include <metal_stdlib>
using namespace metal;

struct Params {
    uint batch, sequence, heads, dim;
};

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
struct TileScratch {
    float q[128], k[128], tile[128][17], delta[16];
    float2 partials[4];
};

template<typename T, bool Packed>
inline void tiled_recurrence(device const T* qkv, device const float* gate_beta,
    device const float* initial, device float* packed, device float* final_state, device const T* proj,
    constant Params& p, uint key_heads, threadgroup TileScratch& scratch, uint2 block, uint tid,
    uint simd_lane, uint simd_group, uint groups) {
    constexpr uint D = 128;
    uint batch = block.x / p.heads, head = block.x % p.heads;
    uint lane = tid % 16, group = tid / 16, col = block.y * 16 + lane;
    size_t state_start = size_t(block.x) * D * D + col;
    uint channels = (2 * key_heads + p.heads) * D;
    // Each of the eight 16-row bands needs two rows per thread (8 groups).
    float2 state[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        size_t at = state_start + (group + 16 * i) * D;
        state[i] = float2(initial[at], initial[at + 8 * D]);
    }

    for (uint token = 0; token < p.sequence; ++token) {
        size_t token_head = (size_t(batch) * p.sequence + token) * p.heads + head;
        size_t row = size_t(batch) * p.sequence + token;
        device const T* x = qkv + (Packed ? row * channels : token_head * (3 * D));
        uint key_offset = Packed ? (head / (p.heads/key_heads)) * D : 0;
        uint key_stride = Packed ? key_heads * D : D;
        float2 qk = float2(to_f32(x[key_offset+tid]), to_f32(x[key_offset+key_stride+tid]));
        float2 inv = inverse_norms(qk * qk, scratch.partials, simd_lane, simd_group, groups, float(D));
        scratch.q[tid] = qk.x * inv.x;
        scratch.k[tid] = qk.y * inv.y;
        float decay, beta;
        if (Packed) {
            device const T* ba = proj + row * (channels + p.heads * (D+2)) + channels + p.heads*D;
            float a = to_f32(ba[p.heads+head]) + gate_beta[head];
            float softplus = max(a, 0.f) + log(1.f + exp(-abs(a)));
            decay = exp(softplus * gate_beta[p.heads+head]);
            beta = to_f32(gate_sigmoid(ba[head]));
        } else {
            decay = exp(gate_beta[2 * token_head]);
            beta = gate_beta[2 * token_head + 1];
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint row = group + 16 * i;
            state[i] *= decay;
            scratch.tile[row][lane] = state[i].x;
            scratch.tile[row + 8][lane] = state[i].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            float memory = 0.0f;
            for (uint r = 0; r < D; ++r) memory = fma(scratch.tile[r][lane], scratch.k[r], memory);
            scratch.delta[lane] = (to_f32(x[(Packed ? (2*key_heads+head) : 2) * D + col]) - memory) * beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint row = group + 16 * i;
            state[i] = fma(float2(scratch.k[row], scratch.k[row + 8]), float2(scratch.delta[lane]), state[i]);
            scratch.tile[row][lane] = state[i].x;
            scratch.tile[row + 8][lane] = state[i].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            float output = 0.0f;
            for (uint r = 0; r < D; ++r) output = fma(scratch.tile[r][lane], scratch.q[r], output);
            packed[token_head * D + col] = output;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        size_t at = state_start + (group + 16 * i) * D;
        final_state[at] = state[i].x;
        final_state[at + 8 * D] = state[i].y;
    }
}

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
    threadgroup TileScratch scratch;
    size_t core_len = size_t(p.batch) * p.sequence * p.heads * 128;
    tiled_recurrence<T,false>(qkv, gate_beta, initial, packed, packed + core_len, qkv,
        p, p.heads, scratch, block, tid, simd_lane, simd_group, groups);
}

template<typename T>
kernel void gd_tiled_packed(device const T* mixed, device const T* proj, device const float* gates,
    device float* state, device float* core, constant Params& p,
    uint2 block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup TileScratch scratch;
    // The packed variant uses the fourth parameter for the number of key heads.
    tiled_recurrence<T,true>(mixed, gates, state, core, state, proj, p, p.dim, scratch,
        block, tid, lane, sg, groups);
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

INSTANTIATE(gd_tiled_packed, half, f16)
INSTANTIATE(gd_tiled_packed, ushort, bf16)

template<typename T>
kernel void gd_conv(device const T* proj, device const float* weight, device T* state,
                    device T* mixed, constant uint* p, uint id [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off) contract(off)
    uint channels=p[0], taps=p[1], width=p[2];
    if (id >= p[3]) return;
    uint channel=id%channels;
    device T* window=state+size_t(id)*taps;
    float products[8]={};
    for (uint i=0;i<taps;++i) {
        T value = i+1<taps ? window[i+1] : proj[size_t(id/channels)*width+channel];
        window[i]=value;
        products[i]=to_f32(value)*weight[channel*taps+i];
    }
    for (uint stride=4;stride;stride/=2)
        for (uint i=0;i<stride;++i) products[i]+=products[i+stride];
    mixed[id]=silu(from_f32<T>(products[0]));
}

template<typename T>
kernel void gd_norm_gate(device const float* core, device const T* proj, device const T* weight,
    device T* out, constant uint* p, uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    // Candle casts the recurrence output before the head norm, and rounds the
    // inverse, normalized element and weighted element at the model dtype.
    uint heads=p[0], channels=p[1];
    size_t base=size_t(row)*128;
    float x0=to_f32(from_f32<T>(core[base+tid]));
    float x1=to_f32(from_f32<T>(core[base+64+tid]));
    threadgroup float shared[64];
    shared[tid]=fma(x1,x1,x0*x0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        float v=shared[tid]+shared[tid+32];
        for (uint step=16;step;step/=2) v+=simd_shuffle_down(v,step);
        if (tid==0) shared[0]=rsqrt(v*(1.f/128.f)+as_type<float>(p[2]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=to_f32(from_f32<T>(shared[0]));
    size_t zbase=size_t(row/heads)*(channels+heads*130)+channels+(row%heads)*128;
    for (uint i=tid;i<128;i+=64) {
        T norm=from_f32<T>(to_f32(from_f32<T>((i==tid?x0:x1)*inv))*to_f32(weight[i]));
        float z=to_f32(proj[zbase+i]);
        out[base+i]=from_f32<T>(to_f32(norm)*(z/(1.f+exp(-z))));
    }
}
INSTANTIATE(gd_conv, half, f16)
INSTANTIATE(gd_conv, ushort, bf16)
INSTANTIATE(gd_norm_gate, half, f16)
INSTANTIATE(gd_norm_gate, ushort, bf16)
