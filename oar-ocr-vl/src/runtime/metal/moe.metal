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

template<typename T>
kernel void moe_gate_up_silu(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]],
                             device const uint* ids [[buffer(2)]], device T* out [[buffer(3)]],
                             constant Projection& p [[buffer(4)]], threadgroup T* cache [[threadgroup(0)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint groups [[simdgroups_per_threadgroup]]) {
    size_t pair = p.base + group.y;
    x += (pair / p.k) * p.hidden;
    if (p.cached) {
        for (uint j = tid; j < p.hidden; j += 32 * groups) cache[j] = x[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = group.x * groups + sg;
    if (row >= p.intermediate) return;
    uint expert = ids[pair];
    float2 gu = 0;
    if (expert < p.experts) {
        size_t stride = size_t(p.hidden) * p.intermediate;
        device const T* gate = w + size_t(expert) * 2 * stride + size_t(row) * p.hidden;
        gu = p.cached ? dots<true>(cache, gate, gate + stride, p.hidden, lane, p.vectorized)
                      : dots<true>(x, gate, gate + stride, p.hidden, lane, p.vectorized);
    }
    if (lane == 0) out[pair * p.intermediate + row] =
        from_f32<T>((gu.x / (1.0f + exp(-gu.x))) * gu.y);
}

template<typename T>
kernel void moe_down_weighted_sum(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]],
                                  device const uint* ids [[buffer(2)]], device const float* weights [[buffer(3)]],
                                  device T* out [[buffer(4)]], constant Projection& p [[buffer(5)]],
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
    uint row = group.x * groups + sg;
    if (row >= p.hidden) return;
    float total = 0;
    for (uint slot = 0; slot < p.k; ++slot) {
        uint expert = p.cached ? local_ids[slot] : ids[slot];
        if (expert >= p.experts) continue;
        size_t offset = size_t(slot) * p.intermediate;
        device const T* weight = w + (size_t(expert) * p.hidden + row) * p.intermediate;
        float dot = p.cached ? dots<false>(acts + offset, weight, weight, p.intermediate, lane, p.vectorized).x
                             : dots<false>(x + offset, weight, weight, p.intermediate, lane, p.vectorized).x;
        total = fma(p.cached ? local_weights[slot] : weights[slot], dot, total);
    }
    if (lane == 0) out[token * p.hidden + row] = from_f32<T>(total);
}

#define PROJECTIONS(T, SUFFIX) \
template [[host_name("moe_gate_up_silu_" #SUFFIX)]] kernel void moe_gate_up_silu<T>( \
    device const T*, device const T*, device const uint*, device T*, constant Projection&, \
    threadgroup T*, uint2, uint, uint, uint, uint); \
template [[host_name("moe_down_weighted_sum_" #SUFFIX)]] kernel void moe_down_weighted_sum<T>( \
    device const T*, device const T*, device const uint*, device const float*, device T*, \
    constant Projection&, threadgroup uint4*, uint2, uint, uint, uint, uint);
PROJECTIONS(half, f16)
PROJECTIONS(ushort, bf16)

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
