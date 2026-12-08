// The matmul result is stored in model precision before Candle applies channel bias.
template <typename T>
struct RoundedBias {
    static float apply(float acc, T bias) {
        #pragma clang fp reassociate(off) contract(off)
        volatile T rounded = T(acc);
        return float(rounded) + float(bias);
    }
};

// Unpack only this threadgroup's 32-column reduction tile.
template<typename T, uint Bits, short BM, short BN, short WM, short WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void quantized_mm(device const T* x [[buffer(0)]], device const uchar* bytes [[buffer(1)]],
                  device const half* meta [[buffer(2)]], device const T* bias [[buffer(3)]],
                  device T* out [[buffer(4)]], constant uint4& shape [[buffer(5)]],
                  uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr short BK = 32;
    using Gemm = GEMMKernel<T, T, BM, BN, BK, WM, WN, false, true, true, true, float>;
    const uint k = shape.x, n = shape.y;
    const uint row = group.y * BM, col = group.x * BN;
    const short m = min(uint(BM), shape.w - row), width = min(uint(BN), n - col);
    threadgroup T a[Gemm::tgp_mem_size_a], b[Gemm::tgp_mem_size_b];
    typename Gemm::loader_a_t lhs(x + size_t(row) * k, k, a, sg, lane);
    typename Gemm::mma_t mma(sg, lane);
    const uint tid = 32 * sg + lane;
    for (uint base = 0; base < k; base += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m == BM) lhs.load_unsafe();
        else lhs.load_safe(short2(BK, m));
        for (uint piece = tid; piece < BN * 2; piece += WM * WN * 32) {
            uint r = piece / 2, c = (piece % 2) * 16;
            threadgroup T* dst = b + r * (BK + Gemm::tgp_padding_b) + c;
            if (r < uint(width)) {
                unpack16<T,Bits>(bytes, meta, size_t(col + r) * k + base + c, dst);
            } else {
                for (uint j = 0; j < 16; ++j) dst[j] = T(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.mma(a, b);
        lhs.next();
    }
    out += size_t(row) * n + col;
    bool full = m == BM && width == BN;
    if (shape.z) {
        RoundedBias<T> epilogue;
        if (full) mma.apply_epilogue(bias + col, 0, 1, epilogue);
        else mma.apply_epilogue_safe(bias + col, 0, 1, short2(width, m), epilogue);
    }
    if (full) mma.store_result(out, n);
    else mma.store_result_safe(out, n, short2(width, m));
}

#define QUANT_MM(T, S, B, BM, BN, WM, WN) \
template [[host_name("q" #B "_mm_" #S "_" #BM)]] kernel decltype(quantized_mm<T,B,BM,BN,WM,WN>) quantized_mm<T,B,BM,BN,WM,WN>;
#define TILES(T, S, B) QUANT_MM(T, S, B, 16, 32, 1, 2) QUANT_MM(T, S, B, 64, 64, 2, 2)
TILES(half, f16, 8)
TILES(half, f16, 4)
TILES(float, f32, 8)
TILES(float, f32, 4)
#if defined(__HAVE_BFLOAT__)
TILES(bfloat, bf16, 8)
TILES(bfloat, bf16, 4)
#endif
