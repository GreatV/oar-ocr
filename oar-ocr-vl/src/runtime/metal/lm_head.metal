struct HeadParams {
    uint k, n, tiles, bias;
    float multiplier;
};

// Single-row projection and the native AR fallback for sequence edge shapes.
template <typename T, bool Tail = false>
kernel void dense_head(device const T* x, device const T* weights, device const T* bias,
                       device uint2* partial, constant HeadParams& p,
                       uint3 group [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint3 threads [[threads_per_threadgroup]]) {
    constexpr uint Rows = 4, Span = 4;
    const uint groups = threads.x / 32, first = (group.y * groups + sg) * Rows;
    x += size_t(group.x) * p.k;
    float acc[Rows] = {};
    for (uint col = lane * Span; col < (Tail ? p.k / 128 * 128 : p.k); col += 32 * Span) {
        device const vec<T, 4>* a = (device const vec<T, 4>*)(x + col);
        for (uint r = 0; r < Rows; ++r) {
            size_t i = size_t(min(first + r, p.n - 1)) * p.k + col;
            device const vec<T, 4>* w = (device const vec<T, 4>*)(weights + i);
            float4 v = to_float4(w[0]), activation = to_float4(a[0]);
            for (uint c = 0; c < 4; ++c)
                acc[r] += v[c] * activation[c];
        }
    }
    // MLX emits the final, bounds-checked group in reverse FMA order.
    // A forward dot can differ by one half ULP at a rounding midpoint.
    if (Tail) {
        uint col = p.k / 128 * 128 + lane * 4;
        if (col < p.k) {
            float4 a = to_float4(*(device const vec<T, 4>*)(x + col));
            for (uint r = 0; r < Rows; ++r) {
                size_t at = size_t(min(first + r, p.n - 1)) * p.k + col;
                float4 w = to_float4(*(device const vec<T, 4>*)(weights + at));
                for (int c = 3; c >= 0; --c)
                    acc[r] = fma(w[c], a[c], acc[r]);
            }
        }
    }
    uint2 best(0, UINT_MAX);
    for (uint r = 0; r < Rows; ++r) {
        float v = acc[r];
        for (ushort s = 16; s; s >>= 1)
            v += simd_shuffle_down(v, s);
        if (first + r < p.n) {
            T logit = from_f32<T>(v);
            if (p.bias) logit = from_f32<T>(to_f32(logit) + to_f32(bias[first + r]));
            if (p.multiplier != 1.f) logit = from_f32<T>(fma(to_f32(logit), p.multiplier, 0.f));
            best = better(best, uint2(score_key(to_f32(logit)), first + r));
        }
    }
    threadgroup uint2 shared[32];
    uint2 winner = group_winner(best, shared, sg, lane, groups);
    if (!sg && !lane) partial[size_t(group.x) * p.tiles + group.y] = winner;
}
#define DENSE_HEAD(T, S, Tail) \
    template [[host_name("head_" #S)]] kernel decltype(dense_head<T, Tail>) dense_head<T, Tail>;
DENSE_HEAD(half, dense_f16, false)
DENSE_HEAD(ushort, dense_bf16, false)
DENSE_HEAD(half, tail_f16, true)
DENSE_HEAD(ushort, tail_bf16, true)

// A group owns a vocabulary tile for every active row. No group may exit
// before the barrier, including SIMD groups beyond the last valid channel.
template<typename T, uint Batch, bool Region>
kernel void dense_multi_head(device const T* x, device const T* weights, device const T* bias,
                             device uint2* partial, constant HeadParams& p,
                             uint group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint threads [[threads_per_threadgroup]]) {
    // Limit accumulator pressure when five or more activations share the tile.
    constexpr uint Rows = Batch <= 4 ? 4 : 2;
    const uint groups = threads / 32, first = (group * groups + sg) * Rows;
    uint2 best[Batch];
    for (uint b = 0; b < Batch; ++b) best[b] = uint2(0, UINT_MAX);
    if (first < p.n) {
        float acc[Rows][Batch] = {};
        if (Region)
            dense_batch_dots<T>((device const uint4*)x, (device const uint4*)weights,
                                p.k / 8, p.n, first, lane, acc);
        else
            dense_sequence_dots((device const vec<T, 4>*)x, (device const vec<T, 4>*)weights,
                                p.k / 4, p.n, first, lane, acc);
        for (uint r = 0; r < Rows && first + r < p.n; ++r) {
            for (uint b = 0; b < Batch; ++b) {
                float v = acc[r][b];
                if (Region)
                    v = simd_sum(v);
                else
                    for (ushort offset = 16; offset; offset >>= 1)
                        v += simd_shuffle_down(v, offset);
                if (!lane) {
                    T logit = from_f32<T>(v);
                    if (p.bias) logit = from_f32<T>(to_f32(logit) + to_f32(bias[first + r]));
                    if (p.multiplier != 1.f) logit = from_f32<T>(fma(to_f32(logit), p.multiplier, 0.f));
                    best[b] = better(best[b], uint2(score_key(to_f32(logit)), first + r));
                }
            }
        }
    }
    threadgroup uint2 shared[Batch][8];
    if (!lane)
        for (uint b = 0; b < Batch; ++b) shared[b][sg] = best[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = sg; b < Batch; b += groups) {
        uint2 winner = simd_winner(lane < groups ? shared[b][lane] : uint2(0, UINT_MAX));
        if (!lane) partial[size_t(b) * p.tiles + group] = winner;
    }
}
#define MULTI_HEAD(T, S, B, Region) \
    template [[host_name("head_" #S #B)]] kernel decltype(dense_multi_head<T, B, Region>) dense_multi_head<T, B, Region>;
#define MULTI_WIDTHS(T, S, R) \
    MULTI_HEAD(T, S, 2, R) MULTI_HEAD(T, S, 3, R) MULTI_HEAD(T, S, 4, R) MULTI_HEAD(T, S, 5, R) \
    MULTI_HEAD(T, S, 6, R) MULTI_HEAD(T, S, 7, R) MULTI_HEAD(T, S, 8, R)
MULTI_WIDTHS(half, batch_f16_, true)
MULTI_WIDTHS(ushort, batch_bf16_, true)
MULTI_WIDTHS(half, seq_f16_, false)
MULTI_WIDTHS(ushort, seq_bf16_, false)

// Candle splits a long reduction across eight SIMD groups when K >= 16*N.
// These small-vocabulary heads need the eight rounded partial sums in order.
template <typename T>
kernel void head_split(device const vec<T, 4>* x, device const vec<T, 4>* weights, device const T* bias,
                       device uint2* partial, constant HeadParams& p,
                       uint3 group [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[8][4];
    uint first = group.y * 4;
    for (uint r = 0; r < 4; ++r) {
        float value = 0.f;
        for (uint col = sg * 32 + lane; col < p.k / 4; col += 256) {
            float4 a = to_float4(x[size_t(group.x) * (p.k / 4) + col]);
            float4 w = to_float4(weights[size_t(min(first + r, p.n - 1)) * (p.k / 4) + col]);
            if (col < p.k / 1024 * 256) {
                for (uint c = 0; c < 4; ++c)
                    value += a[c] * w[c];
            } else {
                for (int c = 3; c >= 0; --c)
                    value = fma(a[c], w[c], value);
            }
        }
        for (ushort offset = 16; offset; offset >>= 1)
            value += simd_shuffle_down(value, offset);
        if (!lane) sums[sg][r] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        uint2 best(0, UINT_MAX);
        if (lane < 4 && first + lane < p.n) {
            float value = sums[0][lane];
            for (uint g = 1; g < 8; ++g)
                value += sums[g][lane];
            T rounded = from_f32<T>(value);
            if (p.bias) rounded = from_f32<T>(to_f32(rounded) + to_f32(bias[first + lane]));
            if (p.multiplier != 1.f) rounded = from_f32<T>(fma(to_f32(rounded), p.multiplier, 0.f));
            best = uint2(score_key(to_f32(rounded)), first + lane);
        }
        best = simd_winner(best);
        if (!lane) partial[size_t(group.x) * p.tiles + group.y] = best;
    }
}
template [[host_name("head_split_f16")]] kernel decltype(head_split<half>) head_split<half>;
template [[host_name("head_split_bf16")]] kernel decltype(head_split<ushort>) head_split<ushort>;

kernel void head_reduce(device const uint2* partial, device uint* ids, constant uint& tiles,
                        uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint3 threads [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint2 best(0, UINT_MAX);
    for (uint i = tid; i < tiles; i += threads.x)
        best = better(best, partial[size_t(row) * tiles + i]);
    threadgroup uint2 shared[32];
    uint2 winner = group_winner(simd_winner(best), shared, sg, lane, threads.x / 32);
    if (!tid) ids[row] = winner.x ? winner.y : 0;
}
