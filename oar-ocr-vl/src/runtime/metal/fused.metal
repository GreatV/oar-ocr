template<typename T>
kernel void gelu_tanh(device const T* src [[buffer(0)]], device T* dst [[buffer(1)]],
                      constant uint& count [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    float x = to_f32(src[index]);
    float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    dst[index] = from_f32<T>(0.5f * x * (1.0f + precise::tanh(t)));
}

inline ushort silu(ushort gate) {
    float g = to_f32(gate);
    return f32_to_bf16(g / (1.0f + exp(-g)));
}

inline half silu(half gate) {
    #pragma clang fp reassociate(off) contract(off)
    // Keep the half rounding points of Candle's Metal SiLU.
    half exponential = half(exp(-float(gate)));
    half denominator = half(1.0f + float(exponential));
    return half(precise::divide(float(gate), float(denominator)));
}

struct SiluParams {
    uint count, width, gate_stride, up_stride;
};

template<typename T>
kernel void silu_mul(device const T* gate [[buffer(0)]], device const T* up [[buffer(1)]],
                     device T* dst [[buffer(2)]], constant SiluParams& p [[buffer(3)]],
                     uint index [[thread_position_in_grid]]) {
    // Preserve the rounded activation before multiplying by the up projection.
    #pragma clang fp reassociate(off) contract(off)
    if (index >= p.count) return;
    uint row = index / p.width, col = index % p.width;
    T activated = silu(gate[size_t(row) * p.gate_stride + col]);
    dst[index] = from_f32<T>(to_f32(activated) * to_f32(up[size_t(row) * p.up_stride + col]));
}

struct NormParams {
    uint count, width;
    float eps;
};

template<typename T>
kernel void add_rms_norm(device const T* x [[buffer(0)]], device const T* delta [[buffer(1)]],
                         device const T* weight [[buffer(2)]], device T* dst [[buffer(3)]],
                         constant NormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                         uint groups [[simdgroups_per_threadgroup]]) {
    size_t base = size_t(row) * p.width;
    if (base >= p.count) return;  // Uniform across the entire threadgroup.
    float squares = 0.0f;
    for (size_t col = tid; col < p.width; col += threads) {
        T residual = from_f32<T>(to_f32(x[base + col]) + to_f32(delta[base + col]));
        dst[base + col] = residual;
        float v = to_f32(residual);
        squares = fma(v, v, squares);
    }
    // At most 256 threads are dispatched. Each SIMD group publishes one sum.
    threadgroup float partials[256];
    threadgroup float inv_rms;
    float partial = simd_sum(squares);
    if (lane == 0) partials[simd] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < groups; ++i) total += partials[i];
        inv_rms = rsqrt(total / float(p.width) + p.eps);
        if (is_same<T, ushort>::value) inv_rms = to_f32(f32_to_bf16(inv_rms));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (size_t col = tid; col < p.width; col += threads) {
        // Candle Metal rounds the inverse in BF16 and the scaled residual in F16.
        float normalized = to_f32(dst[base + col]) * inv_rms;
        if (is_same<T, half>::value) normalized = float(half(normalized));
        dst[p.count + base + col] = from_f32<T>(normalized * to_f32(weight[col]));
    }
}

// The final dimension is contiguous. Broadcast leading dimensions have zero stride.
struct RotaryParams {
    uint count, half_dim, leading;
    uint dims[4], cos_stride[4], sin_stride[4];
};

template<typename T>
kernel void rotary_f32(device const T* x [[buffer(0)]], device const float* cos [[buffer(1)]],
                       device const float* sin [[buffer(2)]], device T* dst [[buffer(3)]],
                       constant RotaryParams& p [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (index >= p.count) return;
    uint row = index / p.half_dim, col = index % p.half_dim;
    size_t pos = size_t(row) * 2 * p.half_dim + col;
    size_t c = col, s = col;
    for (uint d = 0; d < p.leading; ++d) {
        uint coord = row % p.dims[d];
        row /= p.dims[d];
        c += size_t(coord) * p.cos_stride[d];
        s += size_t(coord) * p.sin_stride[d];
    }
    float x0 = to_f32(x[pos]), x1 = to_f32(x[pos + p.half_dim]);
    dst[pos] = from_f32<T>(x0 * cos[c] - x1 * sin[s]);
    dst[pos + p.half_dim] = from_f32<T>(x1 * cos[c + p.half_dim] + x0 * sin[s + p.half_dim]);
}

#define INSTANTIATE(func, type, suffix) \
    template [[host_name(#func "_" #suffix)]] [[kernel]] decltype(func<type>) func<type>;
// Keep the rounding of the separate affine, sigmoid and multiply. Candle's
// sigmoid evaluates the exponential and denominator in half for F16.
inline half quick_gelu_value(half x) {
    #pragma clang fp reassociate(off) contract(off)
    half scaled = half(float(x) * 1.702f);
    half exponential = half(fast::exp(-float(scaled)));
    half denominator = half(1.0f + float(exponential));
    half sigmoid = half(precise::divide(1.0f, float(denominator)));
    return x * sigmoid;
}

inline ushort quick_gelu_value(ushort raw) {
    float x = to_f32(raw);
    float scaled = to_f32(f32_to_bf16(x * 1.702f));
    float sigmoid = fast::divide(1.0f, 1.0f + fast::exp(-scaled));
    return f32_to_bf16(x * to_f32(f32_to_bf16(sigmoid)));
}

template<typename T>
kernel void quick_gelu(device const T* src, device T* dst, constant uint& count,
                       uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = quick_gelu_value(src[i]);
}
INSTANTIATE(quick_gelu, half, f16)
INSTANTIATE(quick_gelu, ushort, bf16)
INSTANTIATE(gelu_tanh, half, f16)
INSTANTIATE(gelu_tanh, ushort, bf16)
INSTANTIATE(silu_mul, half, f16)
INSTANTIATE(silu_mul, ushort, bf16)
INSTANTIATE(add_rms_norm, half, f16)
INSTANTIATE(add_rms_norm, ushort, bf16)
INSTANTIATE(rotary_f32, half, f16)
INSTANTIATE(rotary_f32, ushort, bf16)
INSTANTIATE(rotary_f32, float, f32)

// One thread per contiguous output. GEMMs have a trailing channel axis,
// while NCHW convolutions repeat each channel bias over one spatial plane.
template<typename T>
kernel void vision_add_bias(device const T* x, device const T* bias, device T* out,
                            constant uint* shape, uint i [[thread_position_in_grid]]) {
    if (i >= shape[0]) return;
    uint channel = (shape[2] == 1 ? i : i / shape[2]) % shape[1];
    out[i] = from_f32<T>(to_f32(x[i]) + to_f32(bias[channel]));
}
#define CHANNEL_BIAS(T, S) \
template [[host_name("vision_add_bias_" #S)]] kernel void vision_add_bias<T>(device const T*, device const T*, device T*, constant uint*, uint);
CHANNEL_BIAS(ushort, bf16)
CHANNEL_BIAS(half, f16)
CHANNEL_BIAS(float, f32)
