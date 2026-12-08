// Compiled with Candle's MLX GEMM source. The quantized specialization
// expands just the current 32x32 active weight tile into threadgroup memory.
template<typename T, uint Bits>
inline void unpack16(device const uchar* bytes, device const half* meta, size_t i,
                     threadgroup T* dst) {
    float scale, offset = 0;
    if (Bits == 4) {
        float2 sm = float2(((device const half2*)meta)[i / 32]);
        scale = sm.x;
        offset = sm.y;
    } else {
        scale = float(meta[i / 32]);
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        float4 q;
        if (Bits == 4) {
            uint4 packed = uint4(((device const ushort*)bytes)[i / 4 + j]);
            q = float4((packed >> uint4(0, 4, 8, 12)) & 15u);
        } else {
            q = float4(((device const char4*)bytes)[i / 4 + j]);
        }
        ((threadgroup vec<T,4>*)dst)[j] = vec<T,4>(q * scale + offset);
    }
}

template<typename T, uint Bits>
[[kernel, max_total_threads_per_threadgroup(64)]]
void moe_grouped_mm(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]],
                    device const half* meta [[buffer(2)]], device const uint* tiles [[buffer(3)]],
                    device T* out [[buffer(4)]], constant uint2& shape [[buffer(5)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 16, BN = 32, BK = 32;
    if (group.y >= tiles[0]) return;
    device const uint* tile = tiles + 1 + 3 * group.y;
    uint rows = shape.x, cols = shape.y, col = BN * group.x;
    short m = tile[2];
    using Gemm = GEMMKernel<T, T, BM, BN, BK, 1, 2, false, true, true, true, float>;
    threadgroup T a[Gemm::tgp_mem_size_a], b[Gemm::tgp_mem_size_b];
    typename Gemm::loader_a_t lhs(x + size_t(tile[1]) * cols, cols, a, sg, lane);
    typename Gemm::mma_t mma(sg, lane);
    size_t first = size_t(tile[0]) * rows + col;
    if (Bits == 0) {
        typename Gemm::loader_b_t rhs(w + first * cols, cols, b, sg, lane);
        if (m == BM)
            Gemm::gemm_loop(a, b, cols / BK, lhs, rhs, mma, m, BN, 0, LoopAlignment<true,true,true>{});
        else
            Gemm::gemm_loop(a, b, cols / BK, lhs, rhs, mma, m, BN, 0, LoopAlignment<false,true,true>{});
    } else {
        uint tid = 32 * sg + lane, r = tid / 2, c = (tid % 2) * 16;
        size_t base = (first + r) * cols + c;
        threadgroup T* dst = b + r * (BK + Gemm::tgp_padding_b) + c;
        for (uint k = 0; k < cols; k += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (m == BM) lhs.load_unsafe();
            else lhs.load_safe(short2(BK, m));
            unpack16<T,Bits>((device const uchar*)w, meta, base + k, dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mma.mma(a, b);
            lhs.next();
        }
    }
    out += size_t(tile[1]) * rows + col;
    if (m == BM) mma.store_result(out, rows);
    else mma.store_result_safe(out, rows, short2(BN, m));
}

#define GROUPED(T, S, B) \
template [[host_name("moe_grouped_mm_" #S)]] kernel decltype(moe_grouped_mm<T,B>) moe_grouped_mm<T,B>;
GROUPED(half, f16, 0)
GROUPED(half, q8_f16, 8)
GROUPED(half, q4_f16, 4)
#if defined(__HAVE_BFLOAT__)
GROUPED(bfloat, bf16, 0)
GROUPED(bfloat, q8_bf16, 8)
GROUPED(bfloat, q4_bf16, 4)
#endif
