// Keep the same activation-precision stores as the separate projection, scale,
// SiLU and multiply. Metal otherwise contracts away some of the F16 casts.
template<typename T>
inline T scaled_silu_product(T gate, T up, float scale) {
    #pragma clang fp reassociate(off) contract(off)
    T scaled = from_f32<T>(to_f32(up) * scale);
    return from_f32<T>(to_f32(silu(gate)) * to_f32(scaled));
}

struct SwiGluParams {
    uint k, width, bias;
    float scale;
};

// A SIMD group owns both projections of an intermediate channel. All compact
// rows reuse its packed weights. Each row follows the one-token lane reduction.
template<typename T, uint Bits, uint Span, uint Rows>
kernel void gate_up_silu(device const T* x, device const uchar* weight,
                         device const half* meta, device const T* bias,
                         device T* out, constant SwiGluParams& p,
                         uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint channel = 4 * group + sg;
    if (channel >= p.width) return;
    float accum[2][Rows] = {};
    for (uint col = lane * Span; col < p.k; col += 32 * Span) {
        float4 inputs[Rows][Span / 4];
        float sums[Rows];
        for (uint row = 0; row < Rows; ++row) {
            float4 sum = 0;
            device const vec<T,4>* src = (device const vec<T,4>*)(x + size_t(row) * p.k + col);
            for (uint j = 0; j < Span / 4; ++j) {
                inputs[row][j] = to_float4(src[j]);
                if (Bits == 4) sum += inputs[row][j];
            }
            if (Bits == 4) sums[row] = dot(sum, float4(1.f));
        }
        for (uint part = 0; part < 2; ++part) {
            size_t i = size_t(channel + part * p.width) * p.k + col;
            float4 weights[Span / 4];
            float2 scale_offset;
            if (Bits == 4) {
                scale_offset = float2(((device const half2*)meta)[i / 32]);
                for (uint j = 0; j < Span / 8; ++j) {
                    uchar4 packed = as_type<uchar4>(((device const uint*)weight)[i / 8 + j]);
                    weights[2 * j] = float4(packed & uchar4(15));
                    weights[2 * j + 1] = float4(packed >> 4);
                }
            } else if (Bits == 8) {
                scale_offset.x = float(meta[i / 32]);
                for (uint j = 0; j < Span / 4; ++j)
                    weights[j] = float4(((device const char4*)weight)[i / 4 + j]);
            } else {
                weights[0] = to_float4(((device const vec<T,4>*)weight)[i / 4]);
            }
            for (uint row = 0; row < Rows; ++row) {
                float partial = 0;
                if (Bits == 4) {
                    for (uint j = 0; j < Span / 8; ++j) {
                        float4 a = inputs[row][2 * j], b = inputs[row][2 * j + 1];
                        partial += dot(float4(a.xz, b.xz), weights[2 * j])
                                 + dot(float4(a.yw, b.yw), weights[2 * j + 1]);
                    }
                    accum[part][row] += partial * scale_offset.x + sums[row] * scale_offset.y;
                } else if (Bits == 8) {
                    for (uint j = 0; j < Span / 4; ++j) partial += dot(inputs[row][j], weights[j]);
                    accum[part][row] += partial * scale_offset.x;
                } else {
                    for (uint j = 0; j < 4; ++j) accum[part][row] += weights[0][j] * inputs[row][0][j];
                }
            }
        }
    }
    for (uint row = 0; row < Rows; ++row) {
        T pair[2];
        for (uint part = 0; part < 2; ++part) {
            float v = accum[part][row];
            if (Bits == 0) {
                for (uint step = 16; step > 0; step >>= 1) v += simd_shuffle_down(v, step);
                v = to_f32(from_f32<T>(v));
            } else {
                v = simd_sum(v);
            }
            float b = p.bias ? to_f32(bias[channel + part * p.width]) : 0.f;
            pair[part] = from_f32<T>(v + b);
        }
        if (lane == 0)
            out[size_t(row) * p.width + channel] = scaled_silu_product(pair[0], pair[1], p.scale);
    }
}

#define GATE(T, S, B, W, M) \
template [[host_name("gate_" #S "_" #B "_" #W "_" #M)]] kernel decltype(gate_up_silu<T,B,W,M>) gate_up_silu<T,B,W,M>;
#define WIDTHS(T, S, B, W) \
    GATE(T, S, B, W, 1) GATE(T, S, B, W, 2) GATE(T, S, B, W, 3) GATE(T, S, B, W, 4) \
    GATE(T, S, B, W, 5) GATE(T, S, B, W, 6) GATE(T, S, B, W, 7) GATE(T, S, B, W, 8)
#define TYPES(T, S) \
    WIDTHS(T, S, 0, 4) WIDTHS(T, S, 8, 8) WIDTHS(T, S, 8, 16) WIDTHS(T, S, 4, 8) WIDTHS(T, S, 4, 32)
TYPES(half, f16)
TYPES(ushort, bf16)
