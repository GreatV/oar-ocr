// One SIMD group owns a distribution. Each lane keeps up to eight candidates.
kernel void moe_topk_softmax_f32(device const float* logits [[buffer(0)]],
                                 device uint* ids [[buffer(1)]], device float* weights [[buffer(2)]],
                                 constant uint2& shape [[buffer(3)]],
                                 uint token [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint experts = shape.x, k = shape.y;
    logits += size_t(token) * experts;
    float values[8];
    float peak = -INFINITY;
    for (uint i = lane; i < experts; i += 32) {
        values[i / 32] = logits[i];
        peak = max(peak, values[i / 32]);
    }
    peak = simd_max(peak);
    float sum = 0;
    for (uint i = lane; i < experts; i += 32) {
        values[i / 32] = exp(values[i / 32] - peak);
        sum += values[i / 32];
    }
    float inv_sum = 1.0f / simd_sum(sum);
    for (uint i = lane; i < experts; i += 32) values[i / 32] *= inv_sum;
    for (uint slot = 0; slot < k; ++slot) {
        float best = -1;
        uint id = experts;
        for (uint i = lane; i < experts; i += 32) {
            if (values[i / 32] > best) {
                best = values[i / 32];
                id = i;
            }
        }
        float winner = simd_max(best);
        uint first = simd_min(best == winner ? id : experts);
        if (lane == 0) {
            ids[size_t(token) * k + slot] = first;
            weights[size_t(token) * k + slot] = winner;
        }
        if (id == first && first < experts) values[first / 32] = -1;
    }
}

struct Projection {
    uint hidden, intermediate, k, experts;
    uint cached, vectorized;
    ulong base;
};

template<typename T> inline uint4 load8(device const T* p) {
    return *reinterpret_cast<device const uint4*>(p);
}
template<typename T> inline uint4 load8(threadgroup const T* p) {
    return *reinterpret_cast<threadgroup const uint4*>(p);
}

// The vector path reads eight adjacent half values in a 16-byte transaction.
// X may point to device memory or to the staged threadgroup row.
template<bool Pair, typename X, typename T>
inline float2 dots(X x, device const T* gate, device const T* up,
                   uint n, uint lane, bool vectorized) {
    float2 accum = 0;
    if (vectorized) {
        for (uint j = 8 * lane; j < n; j += 8 * 32) {
            uint4 v = load8(x + j), g = load8(gate + j);
            uint4 u = 0;
            if (Pair) u = load8(up + j);
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                auto x2 = as_type<vec<T, 2>>(v[q]);
                auto g2 = as_type<vec<T, 2>>(g[q]);
                auto u2 = as_type<vec<T, 2>>(u[q]);
                #pragma unroll
                for (uint e = 0; e < 2; ++e) {
                    float value = to_f32(x2[e]);
                    accum.x = fma(value, to_f32(g2[e]), accum.x);
                    if (Pair) accum.y = fma(value, to_f32(u2[e]), accum.y);
                }
            }
        }
    } else {
        for (uint j = lane; j < n; j += 32) {
            float value = to_f32(x[j]);
            accum.x = fma(value, to_f32(gate[j]), accum.x);
            if (Pair) accum.y = fma(value, to_f32(up[j]), accum.y);
        }
    }
    return simd_sum(accum);
}

// Eight adjacent activations per lane, four lanes per quantization group.
// Reuse both activation vectors across neighboring output rows and gate/up.
template<uint Bits>
inline float quant_dot8(float4 a, float4 b, float sum_x, device const uchar* bytes,
                        device const half* meta, size_t i) {
    if (Bits == 8) {
        char4 lo = ((device const char4*)bytes)[i / 4];
        char4 hi = ((device const char4*)bytes)[i / 4 + 1];
        return (dot(a, float4(lo)) + dot(b, float4(hi))) * float(meta[i / 32]);
    }
    uchar4 q = as_type<uchar4>(((device const uint*)bytes)[i / 8]);
    float v = dot(float4(a.xz, b.xz), float4(q & uchar4(15)))
            + dot(float4(a.yw, b.yw), float4(q >> 4));
    float2 sm = float2(((device const half2*)meta)[i / 32]);
    return v * sm.x + sum_x * sm.y;
}

template<uint Bits, bool Pair, uint Rows, typename X, typename T>
inline void project_rows(X x, device const T* w, device const half* meta,
                         size_t first, uint plane, uint cols, uint count, uint lane, bool aligned,
                         thread float2 (&result)[Rows]) {
    if (Bits == 0) {
        device const T* row = w + first * cols;
        result[0] = dots<Pair>(x, row, row + size_t(Pair ? plane : 0) * cols, cols, lane, aligned);
        return;
    }
    device const uchar* bytes = reinterpret_cast<device const uchar*>(w);
    for (uint col = lane * 8; col < cols; col += 32 * 8) {
        float4 a, b;
        if (aligned) {
            uint4 v = load8(x + col);
            a = to_float4(as_type<vec<T, 4>>(v.xy));
            b = to_float4(as_type<vec<T, 4>>(v.zw));
        } else {
            for (uint j = 0; j < 4; ++j) {
                a[j] = to_f32(x[col + j]);
                b[j] = to_f32(x[col + 4 + j]);
            }
        }
        float sum_x = Bits == 4 ? dot(a + b, float4(1.f)) : 0.f;
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            if (r >= count) break;
            size_t i = (first + r) * cols + col;
            result[r].x += quant_dot8<Bits>(a, b, sum_x, bytes, meta, i);
            if (Pair) result[r].y += quant_dot8<Bits>(a, b, sum_x, bytes, meta, i + size_t(plane) * cols);
        }
    }
    for (uint r = 0; r < Rows; ++r) result[r] = simd_sum(result[r]);
}

template<typename T, uint Bits, uint Rows>
kernel void moe_gate_up_silu(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]],
                             device const half* meta [[buffer(2)]], device const uint* ids [[buffer(3)]], device T* out [[buffer(4)]],
                             constant Projection& p [[buffer(5)]], threadgroup T* cache [[threadgroup(0)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint groups [[simdgroups_per_threadgroup]]) {
    size_t pair = p.base + group.y;
    x += (pair / p.k) * p.hidden;
    if (p.cached) {
        for (uint j = tid; j < p.hidden; j += 32 * groups) cache[j] = x[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = (group.x * groups + sg) * Rows;
    if (row >= p.intermediate) return;
    uint expert = ids[pair];
    float2 gu[Rows] = {};
    if (expert < p.experts) {
        size_t first = size_t(expert) * 2 * p.intermediate + row;
        if (p.cached) project_rows<Bits,true,Rows>(cache, w, meta, first, p.intermediate, p.hidden, p.intermediate - row, lane, Bits || p.vectorized, gu);
        else project_rows<Bits,true,Rows>(x, w, meta, first, p.intermediate, p.hidden, p.intermediate - row, lane, p.vectorized, gu);
    }
    if (lane == 0) {
        for (uint r = 0; r < Rows && row + r < p.intermediate; ++r)
            out[pair * p.intermediate + row + r] = from_f32<T>((gu[r].x / (1.0f + exp(-gu[r].x))) * gu[r].y);
    }
}

template<typename T, uint Bits, uint Rows>
kernel void moe_down_weighted_sum(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]],
                                  device const half* meta [[buffer(2)]], device const uint* ids [[buffer(3)]], device const float* weights [[buffer(4)]],
                                  device T* out [[buffer(5)]], constant Projection& p [[buffer(6)]],
                                  threadgroup uint4* scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    size_t token = p.base + group.y, count = size_t(p.k) * p.intermediate;
    x += token * count;
    ids += token * p.k;
    weights += token * p.k;
    threadgroup uint* local_ids = reinterpret_cast<threadgroup uint*>(scratch);
    threadgroup float* local_weights = reinterpret_cast<threadgroup float*>(scratch);
    threadgroup T* acts = reinterpret_cast<threadgroup T*>(scratch);
    if (p.cached) {
        local_weights = reinterpret_cast<threadgroup float*>(local_ids + p.k);
        acts = reinterpret_cast<threadgroup T*>(scratch + (size_t(p.k) + 1) / 2);
        for (uint j = tid; j < count; j += groups * 32) acts[j] = x[j];
        for (uint j = tid; j < p.k; j += groups * 32) {
            local_ids[j] = ids[j];
            local_weights[j] = weights[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = (group.x * groups + sg) * Rows;
    if (row >= p.hidden) return;
    float total[Rows] = {};
    for (uint slot = 0; slot < p.k; ++slot) {
        uint expert = p.cached ? local_ids[slot] : ids[slot];
        if (expert >= p.experts) continue;
        size_t offset = size_t(slot) * p.intermediate;
        size_t first = size_t(expert) * p.hidden + row;
        float2 dots[Rows] = {};
        if (p.cached) project_rows<Bits,false,Rows>(acts + offset, w, meta, first, p.hidden, p.intermediate, p.hidden - row, lane, Bits || p.vectorized, dots);
        else project_rows<Bits,false,Rows>(x + offset, w, meta, first, p.hidden, p.intermediate, p.hidden - row, lane, p.vectorized, dots);
        float weight = p.cached ? local_weights[slot] : weights[slot];
        for (uint r = 0; r < Rows; ++r) total[r] = fma(weight, dots[r].x, total[r]);
    }
    if (lane == 0) {
        for (uint r = 0; r < Rows && row + r < p.hidden; ++r) out[token * p.hidden + row + r] = from_f32<T>(total[r]);
    }
}

#define PROJECTIONS(T, S, B, R) \
template [[host_name("moe_gate_up_silu_" #S)]] kernel decltype(moe_gate_up_silu<T,B,R>) moe_gate_up_silu<T,B,R>; \
template [[host_name("moe_down_weighted_sum_" #S)]] kernel decltype(moe_down_weighted_sum<T,B,R>) moe_down_weighted_sum<T,B,R>;
PROJECTIONS(half, f16, 0, 1)
PROJECTIONS(ushort, bf16, 0, 1)
PROJECTIONS(half, q8_f16, 8, 4)
PROJECTIONS(ushort, q8_bf16, 8, 4)
PROJECTIONS(half, q4_f16, 4, 4)
PROJECTIONS(ushort, q4_bf16, 4, 4)

// Compact the flat (token, slot) indices for each expert in input order.
// The prefix sum needs no atomics or host-visible expert counts.
kernel void moe_expert_slots(device const uint* ids [[buffer(0)]], device uint* lists [[buffer(1)]],
                             constant uint2& shape [[buffer(2)]], uint expert [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint pairs = shape.x;
    lists += size_t(expert) * (pairs + 1);
    uint count = 0;
    for (uint start = 0; start < pairs; start += 32) {
        uint pair = start + lane;
        // Assign invalid IDs to list zero so both intermediates are initialized.
        // The final combine drops their contribution.
        uint id = pair < pairs ? ids[pair] : 0;
        uint match = pair < pairs && (id < shape.y ? id : 0) == expert;
        uint offset = simd_prefix_exclusive_sum(match);
        if (match) lists[1 + count + offset] = pair;
        count += simd_sum(match);
    }
    if (lane == 0) lists[0] = count;
}

// Prefixes locate each expert's packed rows and its matrix tiles. Tail
// tiles carry their true height; padding is unnecessary, even for hot experts.
kernel void moe_pack_slots(device const uint* lists [[buffer(0)]],
                           device uint* gather [[buffer(1)]], device uint* inverse [[buffer(2)]],
                           device uint* tiles [[buffer(3)]], constant uint4& shape [[buffer(4)]],
                           uint expert [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint pairs = shape.x, experts = shape.y, k = shape.z, height = shape.w;
    uint row_base = 0, tile_base = 0;
    for (uint i = lane; i < expert; i += 32) {
        uint count = lists[size_t(i) * (pairs + 1)];
        row_base += count;
        tile_base += (count + height - 1) / height;
    }
    row_base = simd_sum(row_base);
    tile_base = simd_sum(tile_base);
    lists += size_t(expert) * (pairs + 1);
    uint count = lists[0], ntiles = (count + height - 1) / height;
    for (uint j = lane; j < count; j += 32) {
        uint pair = lists[1 + j];
        gather[row_base + j] = pair / k;
        inverse[pair] = row_base + j;
    }
    for (uint j = lane; j < ntiles; j += 32) {
        device uint* tile = tiles + 1 + 3 * (tile_base + j);
        tile[0] = expert;
        tile[1] = row_base + j * height;
        tile[2] = min(height, count - j * height);
    }
    if (expert + 1 == experts && lane == 0) tiles[0] = tile_base + ntiles;
}

template<typename T>
kernel void moe_combine(device const T* rows [[buffer(0)]], device const float* weights [[buffer(1)]],
                        device const uint* ids [[buffer(2)]], device const uint* inverse [[buffer(3)]],
                        device T* out [[buffer(4)]], constant uint* shape [[buffer(5)]],
                        uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]]) {
    uint k = shape[0], hidden = shape[1];
    for (uint row = tid; row < hidden; row += threads) {
        float sum = 0;
        for (uint slot = 0; slot < k; ++slot) {
            size_t pair = size_t(group) * k + slot;
            if (ids[pair] < shape[2]) sum = fma(weights[pair], to_f32(rows[size_t(inverse[pair]) * hidden + row]), sum);
        }
        out[size_t(group) * hidden + row] = from_f32<T>(sum);
    }
}

#define COMBINE(T, SUFFIX) \
template [[host_name("moe_combine_" #SUFFIX)]] kernel void moe_combine<T>( \
    device const T*, device const float*, device const uint*, device const uint*, device T*, constant uint*, uint, uint, uint);
COMBINE(half, f16)
COMBINE(ushort, bf16)
