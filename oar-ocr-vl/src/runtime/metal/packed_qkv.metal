#include <metal_stdlib>
using namespace metal;

struct PackedRows { uint ids[8], starts[8]; };
struct PackedParams {
    PackedRows rows;
    uint seq, heads, kv_heads, dim, capacity, rotary, interleaved, norm;
    uint cos_stride[4], sin_stride[4];
    float q_eps, k_eps;
};

template<typename T> inline T rotate_pair(T x, T other, T cosine, T sine) {
    #pragma clang fp reassociate(off) contract(off)
    return T(float(T(float(x) * float(cosine))) + float(T(float(other) * float(sine))));
}

// A group owns one Q or K head of one token. Each K group also appends
// its corresponding V head into the same independently addressed cache row.
template<typename T>
kernel void packed_append(device const T* packed, device const T* cos, device const T* sin,
                          device const T* q_weight, device const T* k_weight, device T* q,
                          device T* keys, device T* values, constant PackedParams& p,
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint2 group_size [[threads_per_threadgroup]]) {
    uint threads = group_size.x;
    uint head = group.x, row = group.y / p.seq, token = group.y % p.seq;
    bool query = head < p.heads;
    size_t base = (size_t(group.y) * (p.heads + 2 * p.kv_heads) + head) * p.dim;
    device const T* x = packed + base;
    size_t cache = 0;
    if (!query) cache = ((size_t(p.rows.ids[row]) * p.kv_heads + head - p.heads) * p.capacity
                         + p.rows.starts[row] + token) * p.dim;
    device T* dst = query ? q + ((size_t(row) * p.heads + head) * p.seq + token) * p.dim : keys + cache;
    size_t cb = size_t(row) * p.cos_stride[0] + size_t(token) * p.cos_stride[2];
    size_t sb = size_t(row) * p.sin_stride[0] + size_t(token) * p.sin_stride[2];
    threadgroup T normalized[128];
    threadgroup float shared[64];
    if (p.norm) {
        // Match Candle RMSNorm's two-elements-per-lane reduction and dtype stores.
        float squares = 0;
        for (uint i = tid; i < p.dim; i += threads) {
            float v = float(x[i]);
            squares = fma(v, v, squares);
        }
        shared[tid] = squares;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = threads / 2; step >= 32; step >>= 1) {
            if (tid < step) shared[tid] += shared[tid + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 32) {
            float v = shared[tid];
            for (uint step = 16; step; step >>= 1) v += simd_shuffle_down(v, step);
            if (tid == 0) shared[0] = rsqrt(v / float(p.dim) + (query ? p.q_eps : p.k_eps));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        T inverse = T(shared[0]);
        for (uint i = tid; i < p.dim; i += threads) {
            T v = x[i] * inverse;
            normalized[i] = v * (query ? q_weight[i] : k_weight[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < p.dim; i += threads) {
        T value = p.norm ? normalized[i] : x[i];
        if (i < p.rotary) {
            uint half_width = p.rotary / 2;
            bool first = p.interleaved ? i % 2 == 0 : i < half_width;
            uint j = p.interleaved ? (i ^ 1u) : (first ? i + half_width : i - half_width);
            T other = p.norm ? normalized[j] : x[j];
            value = rotate_pair(value, first ? T(-other) : other,
                                cos[cb + size_t(i) * p.cos_stride[3]], sin[sb + size_t(i) * p.sin_stride[3]]);
        }
        dst[i] = value;
        if (!query) values[cache+i] = x[size_t(p.kv_heads) * p.dim + i];
    }
}
template [[host_name("packed_append_f16")]] kernel decltype(packed_append<half>) packed_append<half>;
#if defined(__HAVE_BFLOAT__)
template [[host_name("packed_append_bf16")]] kernel decltype(packed_append<bfloat>) packed_append<bfloat>;
#endif
