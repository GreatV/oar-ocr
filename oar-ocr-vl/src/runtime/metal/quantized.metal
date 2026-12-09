// Each SIMD group quantizes the 32 consecutive weights that share a scale.
template <typename T, bool Q4>
kernel void quantize(device const T* w, device uchar* bytes, device half* meta, constant uint& groups,
                     uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32;
    if (g >= groups) return;
    float v = to_f32(w[id]);
    if (Q4) {
        float lo = simd_min(v), hi = simd_max(v), scale = (hi - lo) / 15.f;
        uint nibble = scale == 0.f ? 0 : uint(clamp(rint((v - lo) / scale), 0.f, 15.f));
        uint word = nibble << ((lane % 8) * 4);
        word |= simd_shuffle_down(word, 4);
        word |= simd_shuffle_down(word, 2);
        word |= simd_shuffle_down(word, 1);
        if (lane % 8 == 0) ((device uint*)bytes)[id / 8] = word;
        if (lane == 0) ((device half2*)meta)[g] = half2(scale, lo);
    } else {
        float scale = simd_max(abs(v)) / 127.f;
        ((device char*)bytes)[id] = scale == 0.f ? 0 : char(clamp(rint(v / scale), -127.f, 127.f));
        if (lane == 0) meta[g] = half(scale);
    }
}

struct MatParams {
    uint k, n, bias, m;
#ifdef OAR_HEAD_WINNERS
    uint tiles;
    float multiplier;
#endif
};

// Use the same dot products, scale application and activation-dtype cast for
// materialized logits and fused selection. Only the output epilogue differs.
#ifdef OAR_HEAD_WINNERS
constant constexpr bool head_winners = true;
#else
constant constexpr bool head_winners = false;
#endif

template<typename T>
inline void store_gemv(device T* out, constant MatParams& p, uint b, uint channel,
                       T logit, thread uint2& best) {
#ifdef OAR_HEAD_WINNERS
    if (p.multiplier != 1.f) logit = from_f32<T>(fma(to_f32(logit),p.multiplier,0.f));
    best = better(best,uint2(score_key(to_f32(logit)),channel));
#else
    out[size_t(b)*p.n+channel] = logit;
#endif
}

template<typename T, uint Batch>
inline void finish_gemv(device T* out, constant MatParams& p, uint group, uint sg, uint lane,
                        uint groups, thread uint2 (&best)[Batch], threadgroup uint2* tile) {
#ifdef OAR_HEAD_WINNERS
    if (!lane) {
        for (uint b=0;b<Batch;++b) tile[b*groups+sg] = best[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b=sg;b<Batch;b+=groups) {
        uint2 winner=simd_winner(lane<groups ? tile[b*groups+lane] : uint2(0,UINT_MAX));
        if (!lane) ((device uint2*)out)[size_t(b)*p.tiles+group] = winner;
    }
#endif
}

template <typename T> inline float4 load_four(device const T* x) {
    return float4(to_f32(x[0]), to_f32(x[1]), to_f32(x[2]), to_f32(x[3]));
}

// Accumulate a whole portion of a quantization group before applying its scale.
template <typename T, bool Q4, uint Rows, uint Span>
kernel void gemv(device const T* x, device const uchar* bytes, device const half* meta,
                 device const T* bias, device T* out, constant MatParams& p,
                 uint3 group [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                 uint3 threads [[threads_per_threadgroup]]) {
    uint first = (group.x * (threads.x / 32) + sg) * Rows;
    if (!head_winners && first >= p.n) return;
    uint2 best[1] = {uint2(0, UINT_MAX)};
    float accum[Rows] = {};
    for (uint col = lane * Span; col < p.k; col += 32 * Span) {
        float4 a[Span / 4];
        float4 asum = 0;
        for (uint t = 0; t < Span / 4; ++t) {
            a[t] = load_four(x + col + 4 * t);
            if (Q4) asum += a[t];
        }
        float sum = dot(asum, float4(1.f));
        for (uint r = 0; r < Rows && first + r < p.n; ++r) {
            size_t i = size_t(first + r) * p.k + col;
            float v = 0;
            if (Q4) {
                uint4 packed;
                if (head_winners && Span == 32) packed = ((device const uint4*)bytes)[i / 32];
                for (uint j = 0; j < Span / 8; ++j) {
                    uint word = head_winners && Span == 32 ? packed[j] : ((device const uint*)bytes)[i / 8 + j];
                    uchar4 q = as_type<uchar4>(word);
                    float4 even = float4(a[2 * j].xz, a[2 * j + 1].xz);
                    float4 odd = float4(a[2 * j].yw, a[2 * j + 1].yw);
                    if (head_winners && Span == 32) {
                        // A half with exponent 10 has unit spacing. Place each nibble
                        // in its mantissa to decode four exact integers per vector.
                        ushort4 bits = ushort4(q);
                        float4 lo = float4(as_type<half4>((bits & 15u) | ushort4(0x6400))) - 1024.f;
                        float4 hi = float4(as_type<half4>((bits >> 4) | ushort4(0x6400))) - 1024.f;
                        v += dot(even, lo) + dot(odd, hi);
                    } else {
                        v += dot(even, float4(q & uchar4(15))) + dot(odd, float4(q >> 4));
                    }
                }
                float2 sm = float2(((device const half2*)meta)[i / 32]);
                accum[r] += v * sm.x + sum * sm.y;
            } else {
                for (uint j = 0; j < Span / 4; ++j)
                    v += dot(a[j], float4(((device const char4*)bytes)[i / 4 + j]));
                accum[r] += v * float(meta[i / 32]);
            }
        }
    }
    for (uint r = 0; r < Rows && first + r < p.n; ++r) {
        float val = simd_sum(accum[r]);
        if (lane == 0) store_gemv(out,p,0,first+r,from_f32<T>(val + (p.bias ? to_f32(bias[first + r]) : 0.f)),best[0]);
    }
    threadgroup uint2 tile[1 * 8];
    finish_gemv(out,p,group.x,sg,lane,threads.x/32,best,tile);
}

// One SIMD group computes each output channel for all positions. Load weights
// and metadata outside the token loop, retaining the single-token lane mapping.
template <typename T, bool Q4, uint Rows, uint Batch, uint Span>
kernel void sequence_batched_gemv(device const T* x, device const uchar* bytes, device const half* meta,
                                  device const T* bias, device T* out, constant MatParams& p,
                                  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint3 threads [[threads_per_threadgroup]]) {
    const uint first = (group.x * (threads.x / 32) + sg) * Rows;
    if (!head_winners && first >= p.n) return;
    uint2 best[Batch];
    for (uint b = 0; b < Batch; ++b) best[b] = uint2(0, UINT_MAX);
    float accum[Rows][Batch] = {};
    for (uint col = lane * Span; col < p.k; col += 32 * Span) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
            if (first + r >= p.n) continue;
            const size_t i = size_t(first + r) * p.k + col;
            float4 weights[Span / 4];
            float2 sm;
            if (Q4) {
                sm = float2(((device const half2*)meta)[i / 32]);
                for (uint j = 0; j < Span / 8; ++j) {
                    uchar4 q = as_type<uchar4>(((device const uint*)bytes)[i / 8 + j]);
                    weights[2*j] = float4(q & uchar4(15));
                    weights[2*j+1] = float4(q >> 4);
                }
            } else {
                sm.x = float(meta[i / 32]);
                for (uint j = 0; j < Span / 4; ++j)
                    weights[j] = float4(((device const char4*)bytes)[i / 4 + j]);
            }
#pragma clang loop unroll(full)
            for (uint b = 0; b < Batch; ++b) {
                device const T* input = x + size_t(b) * p.k + col;
                float v = 0;
                if (Q4) {
                    float4 asum = 0;
                    for (uint j = 0; j < Span / 8; ++j) {
                        float4 a = load_four(input + 8*j);
                        float4 next = load_four(input + 8*j + 4);
                        asum += a;
                        asum += next;
                        float4 even = float4(a.xz, next.xz);
                        float4 odd = float4(a.yw, next.yw);
                        v += dot(even, weights[2*j]) + dot(odd, weights[2*j+1]);
                    }
                    float sum = dot(asum, float4(1.f));
                    accum[r][b] += v * sm.x + sum * sm.y;
                } else {
                    for (uint j = 0; j < Span / 4; ++j)
                        v += dot(load_four(input + 4*j), weights[j]);
                    accum[r][b] += v * sm.x;
                }
            }
        }
    }
    for (uint r = 0; r < Rows && first + r < p.n; ++r) {
        float rbias = p.bias ? to_f32(bias[first + r]) : 0.f;
        for (uint b = 0; b < Batch; ++b) {
            float val = simd_sum(accum[r][b]);
            if (lane == 0) store_gemv(out,p,b,first+r,from_f32<T>(val + rbias),best[b]);
        }
    }
    threadgroup uint2 tile[Batch * 8];
    finish_gemv(out,p,group.x,sg,lane,threads.x/32,best,tile);
}

// A SIMD group owns its output rows for all Batch tokens, sharing each
// quantized weight vector and its group-32 scale across live inputs.
template <typename T, bool Q4, uint Rows, uint Batch, uint Span>
kernel void batched_gemv(device const T* x, device const uchar* bytes, device const half* meta,
                         device const T* bias, device T* out, constant MatParams& p,
                         uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint3 threads [[threads_per_threadgroup]]) {
    const uint row = (group.x * (threads.x / 32) + sg) * Rows;
    if (!head_winners && row >= p.n) return;
    uint2 best[Batch];
    for (uint b = 0; b < Batch; ++b) best[b] = uint2(0, UINT_MAX);
    float accum[Rows][Batch] = {};
    for (uint col = lane * Span; col < p.k; col += 32 * Span) {
        float4 activations[Batch][Span / 4];
        float sums[Batch];
#pragma clang loop unroll(full)
        for (uint b = 0; b < Batch; ++b) {
            device const T* input = x + size_t(b) * p.k + col;
            float4 sum = 0;
            for (uint j = 0; j < Span / 4; ++j) {
                float4 a = load_four(input + j * 4);
                activations[b][j] = a;
                if (Q4 && Batch <= 4) sum += a;
            }
            if (Q4 && Batch <= 4) sums[b] = dot(sum, float4(1.f));
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
            size_t i = size_t(min(row + r, p.n - 1)) * p.k + col;
            float4 w[Span / 4];
            float scale, offset;
            if (Q4) {
                for (uint j = 0; j < Span / 8; ++j) {
                    uint4 word = uint4(((device const uint*)bytes)[i / 8 + j]);
                    w[2 * j] = float4((word >> uint4(0, 4, 8, 12)) & 15);
                    w[2 * j + 1] = float4((word >> uint4(16, 20, 24, 28)) & 15);
                }
                float2 sm = float2(((device const half2*)meta)[i / 32]);
                scale = sm.x;
                offset = sm.y;
            } else {
                for (uint j = 0; j < Span / 4; ++j)
                    w[j] = float4(((device const char4*)bytes)[i / 4 + j]);
                scale = float(meta[i / 32]);
            }
            // For wide Q4 batches, dequantize each four-weight vector once.
            if (Q4 && Batch > 4) {
                for (uint j = 0; j < Span / 4; ++j) w[j] = fma(w[j], float4(scale), float4(offset));
            }
#pragma clang loop unroll(full)
            for (uint b = 0; b < Batch; ++b) {
                float v = 0;
                for (uint j = 0; j < Span / 4; ++j) v += dot(activations[b][j], w[j]);
                if (Q4 && Batch > 4) accum[r][b] += v;
                else if (Q4) accum[r][b] += scale * v + offset * sums[b];
                else accum[r][b] += scale * v;
            }
        }
    }
    for (uint r = 0; r < Rows && row + r < p.n; ++r) {
        for (uint b = 0; b < Batch; ++b) {
            float v = simd_sum(accum[r][b]);
            if (lane == 0) store_gemv(out,p,b,row+r,from_f32<T>(v + (p.bias ? to_f32(bias[row+r]) : 0.f)),best[b]);
        }
    }
    threadgroup uint2 tile[Batch * 8];
    finish_gemv(out,p,group.x,sg,lane,threads.x/32,best,tile);
}

template <typename T> inline vec<T, 4> round_four(float4 x) { return vec<T, 4>(x); }
template <> inline ushort4 round_four<ushort>(float4 x) {
    uint4 bits = as_type<uint4>(x);
    uint4 result = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
    return ushort4(select(result, (bits >> 16) | 0x40U, (bits & 0x7fffffffU) > 0x7f800000U));
}

// Each thread reads one packed Q4 word or two Q8 vectors and writes two
// aligned vectors into the scratch matrix consumed by Candle's native GEMM.
template <typename T, bool Q4>
kernel void dequantize(device const uchar* bytes, device const half* meta, device T* dst,
                       constant uint& words, uint i [[thread_position_in_grid]]) {
    if (i >= words) return;
    float4 lo, hi;
    if (Q4) {
        uint4 q = uint4(((device const uint*)bytes)[i]);
        float2 sm = float2(((device const half2*)meta)[i / 4]);
        lo = float4((q >> uint4(0, 4, 8, 12)) & 15) * sm.x + sm.y;
        hi = float4((q >> uint4(16, 20, 24, 28)) & 15) * sm.x + sm.y;
    } else {
        float scale = float(meta[i / 4]);
        lo = float4(((device const char4*)bytes)[2 * i]) * scale;
        hi = float4(((device const char4*)bytes)[2 * i + 1]) * scale;
    }
    device vec<T, 4>* output = (device vec<T, 4>*)dst + size_t(i) * 2;
    output[0] = round_four<T>(lo);
    output[1] = round_four<T>(hi);
}

#define BATCH_GEMV(T,S,Q,B,M,W) \
template [[host_name(#Q "_batch_gemv_m" #M "_" #S)]] kernel decltype(batched_gemv<T,B,4,M,W>) batched_gemv<T,B,4,M,W>;
#define SEQUENCE_GEMV(T,S,Q,B,M,W) \
template [[host_name(#Q "_seq_gemv_m" #M "_" #S)]] kernel decltype(sequence_batched_gemv<T,B,4,M,8>) sequence_batched_gemv<T,B,4,M,8>; \
template [[host_name(#Q "_seq_wide_gemv_m" #M "_" #S)]] kernel decltype(sequence_batched_gemv<T,B,2,M,W>) sequence_batched_gemv<T,B,2,M,W>;
#define WEIGHT_KERNELS(T,S,Q,B,W) \
template [[host_name("quantize_" #Q "_" #S)]] [[kernel]] decltype(quantize<T,B>) quantize<T,B>; \
template [[host_name(#Q "_gemv_" #S)]] [[kernel]] decltype(gemv<T,B,4,8>) gemv<T,B,4,8>; \
template [[host_name(#Q "_wide_gemv_" #S)]] [[kernel]] decltype(gemv<T,B,4,W>) gemv<T,B,4,W>; \
BATCH_GEMV(T,S,Q,B,2,(B ? 16 : 8)) BATCH_GEMV(T,S,Q,B,3,(B ? 16 : 8)) BATCH_GEMV(T,S,Q,B,4,(B ? 16 : 8)) \
BATCH_GEMV(T,S,Q,B,5,8) BATCH_GEMV(T,S,Q,B,6,8) BATCH_GEMV(T,S,Q,B,7,8) BATCH_GEMV(T,S,Q,B,8,8) \
SEQUENCE_GEMV(T,S,Q,B,2,W) SEQUENCE_GEMV(T,S,Q,B,3,W) SEQUENCE_GEMV(T,S,Q,B,4,W) SEQUENCE_GEMV(T,S,Q,B,5,W) \
SEQUENCE_GEMV(T,S,Q,B,6,W) SEQUENCE_GEMV(T,S,Q,B,7,W) SEQUENCE_GEMV(T,S,Q,B,8,W) \
template [[host_name("dequantize_" #Q "_" #S)]] [[kernel]] decltype(dequantize<T,B>) dequantize<T,B>;
WEIGHT_KERNELS(ushort,bf16,q8,false,16)
WEIGHT_KERNELS(half,f16,q8,false,16)
WEIGHT_KERNELS(float,f32,q8,false,16)
WEIGHT_KERNELS(ushort,bf16,q4,true,32)
WEIGHT_KERNELS(half,f16,q4,true,32)
WEIGHT_KERNELS(float,f32,q4,true,32)

struct CopyParams {
    uint count, rank, dims[4], strides[4];
};
template <typename T>
kernel void copy_input(device const T* src, device T* dst, constant CopyParams& p,
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    uint ix = i;
    size_t offset = 0;
    for (uint a = p.rank; a > 0; --a) {
        offset += size_t(ix % p.dims[a - 1]) * p.strides[a - 1];
        ix /= p.dims[a - 1];
    }
    dst[i] = src[offset];
}
template [[host_name("copy_input_u16")]] [[kernel]] decltype(copy_input<ushort>) copy_input<ushort>;
