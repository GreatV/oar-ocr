// Compiled with Candle's MLX GEMM source. Its block loaders, SIMD-group
// multiply-accumulate and rounding match the dense expert projections.
template<typename T>
[[kernel, max_total_threads_per_threadgroup(64)]]
void moe_grouped_mm(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]],
                    device const uint* tiles [[buffer(2)]], device T* out [[buffer(3)]],
                    constant uint2& shape [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 16, BN = 32, BK = 32;
    if (group.y >= tiles[0]) return;
    device const uint* tile = tiles + 1 + 3 * group.y;
    uint rows = shape.x, cols = shape.y, col = BN * group.x;
    short m = tile[2];
    using Gemm = GEMMKernel<T, T, BM, BN, BK, 1, 2, false, true, true, true, float>;
    threadgroup T a[Gemm::tgp_mem_size_a], b[Gemm::tgp_mem_size_b];
    typename Gemm::loader_a_t lhs(x + size_t(tile[1]) * cols, cols, a, sg, lane);
    typename Gemm::loader_b_t rhs(w + (size_t(tile[0]) * rows + col) * cols, cols, b, sg, lane);
    typename Gemm::mma_t mma(sg, lane);
    out += size_t(tile[1]) * rows + col;
    if (m == BM) {
        Gemm::gemm_loop(a, b, cols / BK, lhs, rhs, mma, m, BN, 0, LoopAlignment<true,true,true>{});
        mma.store_result(out, rows);
    } else {
        Gemm::gemm_loop(a, b, cols / BK, lhs, rhs, mma, m, BN, 0, LoopAlignment<false,true,true>{});
        mma.store_result_safe(out, rows, short2(BN, m));
    }
}

#define GROUPED(T, SUFFIX) \
template [[host_name("moe_grouped_mm_" #SUFFIX)]] kernel void moe_grouped_mm<T>( \
    device const T*, device const T*, device const uint*, device T*, constant uint2&, uint2, uint, uint);
GROUPED(half, f16)
#if defined(__HAVE_BFLOAT__)
GROUPED(bfloat, bf16)
#endif
