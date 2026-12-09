// Shared by materialized logits and fused winners. Keep the activation layout
// and per-lane accumulation order of the corresponding decode path.
template<typename T> inline void unpack_eight(uint4 bits, thread float4& lo, thread float4& hi) {
    lo = to_float4(as_type<vec<T,4>>(bits.xy));
    hi = to_float4(as_type<vec<T,4>>(bits.zw));
}

template<typename T, uint Rows, uint Batch>
__attribute__((always_inline)) inline void dense_batch_dots(device const uint4* x, device const uint4* weights, uint k8, uint n,
                             uint row, uint lane, thread float (&acc)[Rows][Batch]) {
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
}

template<typename T, uint Rows, uint Batch>
__attribute__((always_inline)) inline void dense_sequence_dots(device const vec<T, 4>* x, device const vec<T, 4>* weights,
                                uint k4, uint n, uint first, uint lane, thread float (&acc)[Rows][Batch]) {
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
}
