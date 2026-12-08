template<typename T> inline T gelu_tanh_value(T value) {
    float x = to_f32(value);
    float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return from_f32<T>(0.5f * x * (1.0f + precise::tanh(t)));
}

template<typename T>
kernel void gelu_tanh(device const T* src [[buffer(0)]], device T* dst [[buffer(1)]],
                      constant uint& count [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    dst[index] = gelu_tanh_value(src[index]);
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

// Broadcast axes have zero stride. All input and table strides are in elements.
struct RotaryParams {
    uint count, head_dim, half_dim, leading;
    uint channel_stride[3];
    uint dims[4], x_stride[4], cos_stride[4], sin_stride[4];
};

// Native rotary rounds each product before the addition. Vision F32 rotary
// rounds only when storing the result in the projection dtype.
template<typename T, typename Table, bool Native>
inline T rotate_value(float x, float partner, Table cosine, Table sine) {
    #pragma clang fp reassociate(off) contract(off)
    float a = x * to_f32(cosine), b = partner * to_f32(sine);
    if (Native) {
        a = to_f32(from_f32<T>(a));
        b = to_f32(from_f32<T>(b));
    }
    return from_f32<T>(a + b);
}

template<typename T, typename Table, bool Native, bool Interleaved = false>
kernel void rotary(device const T* x, device const Table* cos, device const Table* sin,
                   device T* dst, constant RotaryParams& p, uint index [[thread_position_in_grid]]) {
    if (index >= p.count) return;
    uint pairs_and_tail = p.head_dim - p.half_dim;
    uint row = index / pairs_and_tail, col = index % pairs_and_tail;
    size_t out = size_t(row) * p.head_dim, src = 0, c = 0, s = 0;
    for (uint d = 0; d < p.leading; ++d) {
        uint coord = row % p.dims[d];
        row /= p.dims[d];
        src += size_t(coord) * p.x_stride[d];
        c += size_t(coord) * p.cos_stride[d];
        s += size_t(coord) * p.sin_stride[d];
    }
    if (col >= p.half_dim) {
        col += p.half_dim;
        dst[out + col] = x[src + size_t(col) * p.channel_stride[0]];
        return;
    }
    if (Interleaved) col *= 2;
    uint hi = col + (Interleaved ? 1 : p.half_dim);
    size_t xs = p.channel_stride[0], cs = p.channel_stride[1], ss = p.channel_stride[2];
    float lo_val = to_f32(x[src + col*xs]), hi_val = to_f32(x[src + hi*xs]);
    dst[out + col] = rotate_value<T, Table, Native>(lo_val, -hi_val, cos[c + col*cs], sin[s + col*ss]);
    dst[out + hi] = rotate_value<T, Table, Native>(hi_val, lo_val, cos[c + hi*cs], sin[s + hi*ss]);
}

#define ROTARY(name, T, Table, native) \
    template [[host_name(name)]] [[kernel]] decltype(rotary<T, Table, native>) rotary<T, Table, native>;
ROTARY("rotary_f32_f16", half, float, false)
ROTARY("rotary_f32_bf16", ushort, float, false)
ROTARY("rotary_f32_f32", float, float, false)
ROTARY("rotary_native_f16", half, half, true)
ROTARY("rotary_native_bf16", ushort, ushort, true)
ROTARY("rotary_native_f32", float, float, true)

#define INTERLEAVED(name, T) \
    template [[host_name(name)]] [[kernel]] decltype(rotary<T, T, true, true>) rotary<T, T, true, true>;
INTERLEAVED("rotary_interleaved_bf16", ushort)
INTERLEAVED("rotary_interleaved_f16", half)
INTERLEAVED("rotary_interleaved_f32", float)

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

// Bias is stored in model precision before activation, as in a separate add.
template<typename T>
kernel void bias_gelu(device const T* product, device const T* bias, device T* out,
                      constant uint4& p, uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;
    volatile T sum = from_f32<T>(to_f32(product[i]) + to_f32(bias[i % p.y]));
    out[i] = p.w ? quick_gelu_value(T(sum)) : gelu_tanh_value(T(sum));
}
INSTANTIATE(bias_gelu, half, f16)
INSTANTIATE(bias_gelu, ushort, bf16)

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

// Q/K/V rows are indexed in [part, batch, head, token] order. A logical
// 32-lane group owns the contiguous channels of one token-head.
struct HeadParams {
    uint seq, heads, batch, dim, rows;
    uint stride[4];
    float eps;
};

inline size_t projection_base(uint row, constant HeadParams& p, thread uint& part, thread uint& token) {
    token = row % p.seq;
    uint head = row / p.seq % p.heads;
    uint b = row / p.seq / p.heads % p.batch;
    part = row / p.seq / p.heads / p.batch;
    return (((size_t(b) * p.seq + token) * 3 + part) * p.heads + head) * p.dim;
}

template<typename T>
kernel void merge_heads(device const T* x, device T* out, constant HeadParams& p,
                        uint id [[thread_position_in_grid]]) {
    uint row = id / 32, lane = id % 32;
    if (row >= p.rows) return;
    size_t src = size_t(row / p.heads / p.seq) * p.stride[0]
               + size_t(row % p.heads) * p.stride[1] + size_t(row / p.heads % p.seq) * p.stride[2];
    for (uint c = lane; c < p.dim; c += 32)
        out[size_t(row) * p.dim + c] = x[src + size_t(c) * p.stride[3]];
}

template<typename T>
kernel void pack_qkv(device const T* x, device T* out, constant HeadParams& p,
                     uint id [[thread_position_in_grid]]) {
    uint row = id / 32, lane = id % 32, part, token;
    if (row >= p.rows) return;
    size_t src = projection_base(row, p, part, token), dst = size_t(row) * p.dim;
    for (uint c = lane; c < p.dim; c += 32) out[dst + c] = x[src + c];
}

template<typename T>
kernel void pack_rotary(device const T* x, device const float* cos, device const float* sin,
                        device T* out, constant HeadParams& p, uint id [[thread_position_in_grid]]) {
    uint row = id / 32, lane = id % 32, part, token;
    if (row >= p.rows) return;
    size_t src = projection_base(row, p, part, token), dst = size_t(row) * p.dim;
    if (part == 2) {
        for (uint c = lane; c < p.dim; c += 32) out[dst + c] = x[src + c];
        return;
    }
    size_t t = size_t(token) * p.dim;
    for (uint c = lane; c < p.dim / 2; c += 32) {
        uint hi = c + p.dim / 2;
        float lo_val = to_f32(x[src + c]), hi_val = to_f32(x[src + hi]);
        out[dst + c] = rotate_value<T, float, false>(lo_val, -hi_val, cos[t+c], sin[t+c]);
        out[dst + hi] = rotate_value<T, float, false>(hi_val, lo_val, cos[t+hi], sin[t+hi]);
    }
}

// GLM's strided Q/K slices enter Candle's eager RMSNorm. Its 64-channel
// reduction sums two squared F32 values per lane, then uses simd_sum.
// Casting the division result precedes the model-dtype weight multiply.
template<typename T>
kernel void pack_norm_rotary(device const T* x, device const T* cos, device const T* sin,
                             device const T* q_weight, device const T* k_weight, device T* out,
                             constant HeadParams& p, uint id [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off) contract(off)
    uint row = id / 32, lane = id % 32, part, token;
    if (row >= p.rows) return;
    size_t src = projection_base(row, p, part, token) + lane, dst = size_t(row) * 64 + lane;
    T lo = x[src], hi = x[src + 32];
    if (part == 2) { out[dst] = lo; out[dst + 32] = hi; return; }
    float a = to_f32(lo), b = to_f32(hi);
    // Candle stores sqrt before launching its separate division.
    volatile float rms = sqrt(simd_sum(a * a + b * b) / 64.f + p.eps);
    device const T* w = part == 0 ? q_weight : k_weight;
    a = to_f32(from_f32<T>(to_f32(from_f32<T>(a / rms)) * to_f32(w[lane])));
    b = to_f32(from_f32<T>(to_f32(from_f32<T>(b / rms)) * to_f32(w[lane + 32])));
    size_t t = size_t(token) * 64 + lane;
    out[dst] = rotate_value<T, T, true>(a, -b, cos[t], sin[t]);
    out[dst + 32] = rotate_value<T, T, true>(b, a, cos[t+32], sin[t+32]);
}

INSTANTIATE(merge_heads, ushort, u16)
INSTANTIATE(merge_heads, uint, u32)
INSTANTIATE(pack_qkv, ushort, u16)
INSTANTIATE(pack_qkv, uint, u32)
INSTANTIATE(pack_rotary, ushort, bf16)
INSTANTIATE(pack_rotary, half, f16)
INSTANTIATE(pack_rotary, float, f32)
INSTANTIATE(pack_norm_rotary, ushort, bf16)
INSTANTIATE(pack_norm_rotary, half, f16)
INSTANTIATE(pack_norm_rotary, float, f32)

template<typename T>
kernel void nchw_bias_activation(device const T* x, device const T* bias,
                                 device T* out, constant uint* p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    float v = float(x[i]) + float(bias[(i / p[2]) % p[1]]);
    out[i] = p[3] == 1 ? max(v, 0.f) : v / (1.f + exp(-v));
}

INSTANTIATE(nchw_bias_activation, float, f32)
INSTANTIATE(nchw_bias_activation, half, f16)

// One SIMD group reduces Rows output channels for the entire compact batch.
// Both inputs use aligned 16-byte loads, including software BF16 on Apple M1.
template<typename T> inline void unpack_eight(uint4 bits, thread float4& lo, thread float4& hi) {
    lo = to_float4(as_type<vec<T,4>>(bits.xy));
    hi = to_float4(as_type<vec<T,4>>(bits.zw));
}
template<typename T, uint Batch, uint Rows>
kernel void dense_batch_gemv(device const uint4* x, device const uint4* weights,
                             device const T* bias, device T* out, constant uint4& params,
                             uint3 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint3 threads [[threads_per_threadgroup]]) {
    uint k8 = params.x / 8, n = params.y;
    uint row = (group.x * (threads.x / 32) + sg) * Rows;
    if (row >= n) return;
    float acc[Rows][Batch] = {};
    for (uint col = lane; col < k8; col += 32) {
        float4 lo[Batch], hi[Batch];
#pragma clang loop unroll(full)
        for (uint b = 0; b < Batch; ++b) {
            unpack_eight<T>(x[size_t(b) * k8 + col], lo[b], hi[b]);
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
            float4 wlo, whi;
            unpack_eight<T>(weights[size_t(min(row + r, n - 1)) * k8 + col], wlo, whi);
#pragma clang loop unroll(full)
            for (uint b = 0; b < Batch; ++b) {
                acc[r][b] += dot(wlo, lo[b]) + dot(whi, hi[b]);
            }
        }
    }
    for (uint r = 0; r < Rows && row + r < n; ++r) {
        for (uint b = 0; b < Batch; ++b) {
            T v = from_f32<T>(simd_sum(acc[r][b]));
            if (lane == 0) out[size_t(b) * n + row + r] = params.w ? from_f32<T>(to_f32(v) + to_f32(bias[row + r])) : v;
        }
    }
}
#define DENSE_BATCH(T,S,B,R) \
template [[host_name("dense_batch" #B "_gemv_" #S)]] kernel decltype(dense_batch_gemv<T,B,R>) dense_batch_gemv<T,B,R>;
#define DENSE_WIDTHS(T,S) \
DENSE_BATCH(T,S,2,1) DENSE_BATCH(T,S,3,2) DENSE_BATCH(T,S,4,2) DENSE_BATCH(T,S,5,2) \
DENSE_BATCH(T,S,6,2) DENSE_BATCH(T,S,7,2) DENSE_BATCH(T,S,8,2)
DENSE_WIDTHS(half,f16)
DENSE_WIDTHS(ushort,bf16)

// Share a weight tile across speculative positions while using the same four
// consecutive products per lane and shuffle tree as the one-token MLX GEMV.
template<typename T, uint Batch>
kernel void dense_sequence_gemv(device const vec<T, 4>* x, device const vec<T, 4>* weights,
                                device const T* bias, device T* out, constant uint4& params,
                                uint group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint Rows = 2;
    const uint k4 = params.x / 4, n = params.y;
    const uint first = (group * 4 + sg) * Rows;
    if (first >= n) return;
    float acc[Rows][Batch] = {};
    for (uint col = lane; col < k4; col += 32) {
        float4 inputs[Batch];
        for (uint b = 0; b < Batch; ++b)
            inputs[b] = to_float4(x[size_t(b) * k4 + col]);
        for (uint r = 0; r < Rows; ++r) {
            float4 w = to_float4(weights[size_t(min(first + r, n - 1)) * k4 + col]);
            for (uint b = 0; b < Batch; ++b) {
                for (uint c = 0; c < 4; ++c) {
                    acc[r][b] += w[c] * inputs[b][c];
                }
            }
        }
    }
    for (uint r = 0; r < Rows && first + r < n; ++r) {
        for (uint b = 0; b < Batch; ++b) {
            float v = acc[r][b];
            for (uint offset = 16; offset != 0; offset >>= 1)
                v += simd_shuffle_down(v, offset);
            T rounded = from_f32<T>(v);
            if (lane == 0) {
                const uint output_row = first + r;
                out[size_t(b) * n + output_row] = params.w
                    ? from_f32<T>(to_f32(rounded) + to_f32(bias[output_row]))
                    : rounded;
            }
        }
    }
}
#define SEQUENCE(B,T,S) \
template [[host_name("dense_sequence" #B "_gemv_" #S)]] kernel decltype(dense_sequence_gemv<T,B>) dense_sequence_gemv<T,B>;
#define SEQUENCE_WIDTHS(T,S) SEQUENCE(2,T,S) SEQUENCE(3,T,S) SEQUENCE(4,T,S) SEQUENCE(5,T,S) SEQUENCE(6,T,S) SEQUENCE(7,T,S) SEQUENCE(8,T,S)
SEQUENCE_WIDTHS(half,f16)
SEQUENCE_WIDTHS(ushort,bf16)
