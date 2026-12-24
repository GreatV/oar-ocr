#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace oar_q8 {
constexpr unsigned full = 0xffffffffu;
constexpr unsigned warps = 8;
constexpr unsigned tile = 256;

__device__ inline float read(__half v) { return __half2float(v); }
__device__ inline float read(__nv_bfloat16 v) { return __bfloat162float(v); }
template<typename T> __device__ inline T cast(float v);
template<> __device__ inline __half cast(float v) { return __float2half(v); }
template<> __device__ inline __nv_bfloat16 cast(float v) { return __float2bfloat16(v); }

template<typename T>
__device__ inline void quantize(const T *src, signed char *dst, __half *scales,
                                unsigned input, unsigned output, unsigned dim) {
    const unsigned lane = threadIdx.x;
    float peak = 0.f;
    for (unsigned d = lane; d < dim; d += 32)
        peak = fmaxf(peak, fabsf(read(src[input * dim + d])));
    for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(full, peak, i));
    const __half hs = __float2half(fminf(fmaxf(peak, 1e-8f) / 127.f, 65504.f));
    if (!lane) scales[output] = hs;
    const float scale = __half2float(hs);
    for (unsigned d = lane; d < dim; d += 32) {
        const float value = read(src[input * dim + d]);
        const float code = scale == 0.f ? 0.f : rintf(value / scale);
        dst[output * dim + d] = static_cast<signed char>(fminf(fmaxf(code, -127.f), 127.f));
    }
}

#define Q8_APPEND(T, NAME) \
extern "C" __global__ void kv_quantize_append_##NAME( \
    const T *k, const T *v, signed char *keys, signed char *values, __half *ks, __half *vs, \
    unsigned seq, unsigned dim, unsigned capacity, unsigned start) { \
    const unsigned input = blockIdx.y * seq + blockIdx.x; \
    const unsigned output = blockIdx.y * capacity + start + blockIdx.x; \
    quantize(k, keys, ks, input, output, dim); \
    quantize(v, values, vs, input, output, dim); \
}
Q8_APPEND(__half, f16)
Q8_APPEND(__nv_bfloat16, bf16)
#undef Q8_APPEND

// A verification block can cross the split threshold. Each query uses exactly
// the stripes and tile boundaries it would have seen in single-token decode.
template<unsigned dim, typename T, typename O, bool split>
__device__ __forceinline__ void attend(const T *q, const signed char *k, const signed char *v,
                              const __half *ks, const __half *vs, O *out,
                              unsigned rows, unsigned groups, unsigned capacity,
                              unsigned len, unsigned parts, float scale, float *shared) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned head = blockIdx.y / rows, row = blockIdx.y % rows;
    const unsigned base = (head / groups) * capacity;
    const unsigned live = len - rows + row + 1;
    const bool tiled = split && live > 1024;
    const unsigned begin = tiled ? blockIdx.x * tile : (blockIdx.x == 0 ? 0 : live);
    const unsigned end = tiled ? min(live, begin + tile) : live;
    float query[4], acc[4] = {};
    for (unsigned j = 0; j < dim / 32; ++j)
        query[j] = read(q[blockIdx.y * dim + j * 32 + lane]);
    float m = -INFINITY, z = 0.f;
    for (unsigned t = begin + warp; t < end; t += warps) {
        const unsigned idx = base + t;
        float dot = 0.f;
        for (unsigned j = 0; j < dim / 32; ++j)
            dot += query[j] * float(k[idx * dim + j * 32 + lane]);
        for (int i = 16; i; i >>= 1) dot += __shfl_xor_sync(full, dot, i);
        const float score = dot * (__half2float(ks[idx]) * scale);
        const float next = fmaxf(m, score);
        const float old = __expf(m - next), w = __expf(score - next);
        z = z * old + w;
        const float weight = w * __half2float(vs[idx]);
        for (unsigned j = 0; j < dim / 32; ++j)
            acc[j] = acc[j] * old + weight * float(v[idx * dim + j * 32 + lane]);
        m = next;
    }
    const unsigned stride = dim + 2;
    for (unsigned j = 0; j < dim / 32; ++j)
        shared[warp * stride + j * 32 + lane] = acc[j];
    if (!lane) {
        shared[warp * stride + dim] = m;
        shared[warp * stride + dim + 1] = z;
    }
    __syncthreads();
    if (warp) return;
    float peak = -INFINITY, sum = 0.f, merged[4] = {};
    for (unsigned s = 0; s < warps; ++s) peak = fmaxf(peak, shared[s * stride + dim]);
    for (unsigned s = 0; s < warps; ++s) {
        const float mass = shared[s * stride + dim + 1];
        if (mass == 0.f) continue;
        const float w = __expf(shared[s * stride + dim] - peak);
        sum += w * mass;
        for (unsigned j = 0; j < dim / 32; ++j)
            merged[j] += w * shared[s * stride + j * 32 + lane];
    }
    if constexpr (split) {
        const unsigned dst = (blockIdx.y * parts + blockIdx.x) * stride;
        for (unsigned j = 0; j < dim / 32; ++j) out[dst + j * 32 + lane] = merged[j];
        if (!lane) {
            out[dst + dim] = peak;
            out[dst + dim + 1] = sum;
        }
    } else {
        for (unsigned j = 0; j < dim / 32; ++j)
            out[blockIdx.y * dim + j * 32 + lane] = cast<T>(merged[j] / sum);
    }
}

#define Q8_ATTEND(T, O, SPLIT, NAME) \
extern "C" __global__ void sdpa_q8_kv_##NAME( \
    const T *q, const signed char *k, const signed char *v, const __half *ks, const __half *vs, \
    O *out, unsigned rows, unsigned groups, unsigned dim, unsigned capacity, unsigned len, \
    unsigned parts, float scale) { \
    __shared__ float shared[8 * (128 + 2)]; \
    if (dim == 64) attend<64,T,O,SPLIT>(q, k, v, ks, vs, out, rows, groups, capacity, len, parts, scale, shared); \
    else attend<128,T,O,SPLIT>(q, k, v, ks, vs, out, rows, groups, capacity, len, parts, scale, shared); \
}
Q8_ATTEND(__half, __half, false, vec_f16)
Q8_ATTEND(__nv_bfloat16, __nv_bfloat16, false, vec_bf16)
Q8_ATTEND(__half, float, true, split_f16)
Q8_ATTEND(__nv_bfloat16, float, true, split_bf16)
#undef Q8_ATTEND

template<typename T>
__device__ inline void reduce(const float *parts, T *out, unsigned count, unsigned dim) {
    const unsigned stride = dim + 2, d = threadIdx.x;
    parts += blockIdx.x * count * stride;
    float peak = -INFINITY, sum = 0.f, acc = 0.f;
    for (unsigned s = 0; s < count; ++s) peak = fmaxf(peak, parts[s * stride + dim]);
    for (unsigned s = 0; s < count; ++s) {
        const float mass = parts[s * stride + dim + 1];
        if (mass == 0.f) continue;
        const float w = __expf(parts[s * stride + dim] - peak);
        sum += w * mass;
        acc += w * parts[s * stride + d];
    }
    out[blockIdx.x * dim + d] = cast<T>(acc / sum);
}

extern "C" __global__ void sdpa_q8_kv_reduce_f16(const float *p, __half *out, unsigned n, unsigned dim) {
    reduce(p, out, n, dim);
}
extern "C" __global__ void sdpa_q8_kv_reduce_bf16(const float *p, __nv_bfloat16 *out, unsigned n, unsigned dim) {
    reduce(p, out, n, dim);
}
} // namespace oar_q8
