#include <metal_simdgroup_matrix>

struct Batch8Params {
    uint k, n, bias, rows, tiles;
    float multiplier;
};

// The two elements of each lane's 8x8 SIMD-group matrix fragment share a row.
inline uint2 fragment_coord(uint lane) {
    uint quad = lane / 4;
    return uint2((quad & 4) + (lane / 2) % 4, (quad & 2) * 2 + (lane % 2) * 2);
}

// Each lane owns two activation rows in a matrix fragment. Transpose the
// per-lane winners in shared memory so one SIMD group can reduce a whole row.
inline void matrix_winners(threadgroup uint2 (&tile)[8][32], uint2 best[2], uint2 coord,
                           uint group, uint sg, uint lane, device uint2* out, uint tiles) {
    for (uint b = 0; b < 2; ++b) tile[coord.y+b][sg*8+coord.x] = best[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = sg; b < 8; b += 4) {
        uint2 winner = simd_winner(tile[b][lane]);
        if (!lane) out[size_t(b)*tiles+group] = winner;
    }
}

// Keep the activation fragment in registers across several output-channel
// tiles. Each group of 32 weights shares its half-precision metadata.
template<bool Q4, uint Tiles, bool Winners = false>
kernel void batch8_register(device const half* x, device const uchar* weight, device const half* meta,
                            device const half* bias, device half* out, constant Batch8Params& p,
                            uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint k = p.k, n = p.n, first = (group * 4 + sg) * 8 * Tiles;
    if (!Winners && first >= n) return;
    uint2 coord = fragment_coord(lane);
    simdgroup_float8x8 accum[Tiles];
    for (uint t = 0; t < Tiles; ++t) accum[t] = simdgroup_float8x8(0.f);
    for (uint start = 0; start < k; start += 32) {
        float scale[Tiles], offset[Tiles];
        for (uint t = 0; t < Tiles; ++t) {
            size_t i = (size_t(min(first + 8 * t + coord.x, n - 1)) * k + start) / 32;
            if (Q4) {
                float2 m = float2(reinterpret_cast<device const half2*>(meta)[i]);
                scale[t] = m.x;
                offset[t] = m.y;
            } else {
                scale[t] = float(meta[i]);
            }
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 activation, weights;
            size_t xi = size_t(coord.y) * k + start + j * 8 + coord.x;
            activation.thread_elements()[0] = float(x[xi]);
            activation.thread_elements()[1] = float(x[xi + k]);
#pragma clang loop unroll(full)
            for (uint t = 0; t < Tiles; ++t) {
                size_t wi = size_t(min(first + 8 * t + coord.x, n - 1)) * k + start + j * 8 + coord.y;
                float2 pair;
                if (Q4) {
                    uint packed = weight[wi / 2];
                    pair = fma(float2(packed & 15, packed >> 4), float2(scale[t]), float2(offset[t]));
                } else {
                    pair = float2(reinterpret_cast<device const char2*>(weight)[wi / 2]) * scale[t];
                }
                weights.thread_elements()[0] = pair.x;
                weights.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(accum[t], weights, activation, accum[t]);
            }
        }
    }
    uint2 best[2] = {uint2(0, UINT_MAX), uint2(0, UINT_MAX)};
    for (uint t = 0; t < Tiles; ++t) {
        uint channel = first + t * 8 + coord.x;
        if (channel < n) {
            float b = p.bias ? float(bias[channel]) : 0.f;
            for (uint j = 0; j < 2; ++j) {
                half v = half(accum[t].thread_elements()[j] + b);
                if (Winners) {
                    float scale = p.multiplier;
                    best[j] = better(best[j], uint2(score_key(float(half(float(v)*scale))),channel));
                } else out[size_t(coord.y+j)*n+channel] = v;
            }
        }
    }
    if (Winners) {
        threadgroup uint2 tile[8][32];
        matrix_winners(tile,best,coord,group,sg,lane,(device uint2*)out,p.tiles);
    }
}

// For large output matrices, coalesce 32x32 weight tiles. Four SIMD groups
// share one transposed activation tile and accumulate eight outputs per token.
template<bool Q4, bool Winners = false>
kernel void batch8_tiled(device const uint4* x, device const uchar* weight, device const half* meta,
                         device const half* bias, device half* out, constant Batch8Params& p,
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint stride = 36; // Pad the shared row to avoid bank conflicts.
    threadgroup float wtile[32][stride], xtile[8][stride];
    const uint k = p.k, n = p.n, first = group * 32;
    const uint channel = first + tid / 4, col = (tid % 4) * 8;
    simdgroup_float8x8 accum = simdgroup_float8x8(0.f);
    for (uint start = 0; start < k; start += 32) {
        float4 lo = 0, hi = 0;
        if (channel < n) {
            size_t i = size_t(channel) * k + start + col;
            if (Q4) {
                uint4 q = uint4(reinterpret_cast<device const uint*>(weight)[i / 8]);
                float2 m = float2(reinterpret_cast<device const half2*>(meta)[i / 32]);
                lo = fma(float4((q >> uint4(0, 4, 8, 12)) & 15), float4(m.x), float4(m.y));
                hi = fma(float4((q >> uint4(16, 20, 24, 28)) & 15), float4(m.x), float4(m.y));
            } else {
                float scale = float(meta[i / 32]);
                const device char4* q = reinterpret_cast<device const char4*>(weight) + i / 4;
                lo = float4(q[0]) * scale;
                hi = float4(q[1]) * scale;
            }
        }
        *reinterpret_cast<threadgroup float4*>(&wtile[tid / 4][col]) = lo;
        *reinterpret_cast<threadgroup float4*>(&wtile[tid / 4][col + 4]) = hi;
        if (tid < 32) {
            uint4 a = x[(size_t(tid / 4) * k + start + col) / 8];
            *reinterpret_cast<threadgroup float4*>(&xtile[tid / 4][col]) = float4(as_type<half4>(a.xy));
            *reinterpret_cast<threadgroup float4*>(&xtile[tid / 4][col + 4]) = float4(as_type<half4>(a.zw));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, &wtile[sg * 8][j], stride);
            simdgroup_load(b, &xtile[0][j], stride, ulong2(0), true);
            simdgroup_multiply_accumulate(accum, a, b, accum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint2 coord = fragment_coord(lane);
    uint c = first + sg * 8 + coord.x;
    uint2 best[2] = {uint2(0, UINT_MAX),uint2(0, UINT_MAX)};
    if (c < n) {
        float b = p.bias ? float(bias[c]) : 0.f;
        for (uint j = 0; j < 2; ++j) {
            half v = half(accum.thread_elements()[j] + b);
            if (Winners) {
                float scale = p.multiplier;
                best[j] = uint2(score_key(float(half(float(v)*scale))),c);
            } else out[size_t(coord.y+j)*n+c] = v;
        }
    }
    if (Winners) {
        threadgroup uint2 tile[8][32];
        matrix_winners(tile,best,coord,group,sg,lane,(device uint2*)out,p.tiles);
    }
}

#define REGISTER_KERNEL(Q,B,T) \
template [[host_name(#Q "_batch_gemv_m8_reg" #T "_f16")]] kernel decltype(batch8_register<B,T>) batch8_register<B,T>; \
template [[host_name(#Q "_batch_head_m8_reg" #T "_f16")]] kernel decltype(batch8_register<B,T,true>) batch8_register<B,T,true>;
#define TILED_KERNEL(Q,B) \
template [[host_name(#Q "_batch_gemv_m8_tiled_f16")]] kernel decltype(batch8_tiled<B>) batch8_tiled<B>; \
template [[host_name(#Q "_batch_head_m8_tiled_f16")]] kernel decltype(batch8_tiled<B,true>) batch8_tiled<B,true>;
REGISTER_KERNEL(q8,false,1)
REGISTER_KERNEL(q8,false,4)
REGISTER_KERNEL(q4,true,1)
TILED_KERNEL(q8,false)
TILED_KERNEL(q4,true)
