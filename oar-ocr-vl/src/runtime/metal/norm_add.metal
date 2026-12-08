// Candle's standalone RMSNorm and the existing residual/RMS fusion have
// different reduction orders. Use the order of each original GLM boundary.
struct NormAddParams {
    uint width, count;
    float delta_eps, next_eps;
    uint standalone_next, normalize_delta;
};

template<typename T, ushort Block>
kernel void norm_add_rms(device const T* residual, device const T* delta,
                         device const T* delta_weight, device const T* next_weight,
                         device T* out, constant NormAddParams& p,
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup RMS<float> shared[Block];
    threadgroup float inverse;
    threadgroup float partials[8];
    size_t base = size_t(row) * p.width;
    if (p.normalize_delta) {
        rms_norm<T,Block>(p.count, p.width, delta, out, delta_weight, p.delta_eps,
                          shared, inverse, tid, row);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    device const T* addend = p.normalize_delta ? out : delta;
    if (p.standalone_next) {
        for (uint i = tid; i < p.width; i += Block) out[base+i] = residual[base+i] + addend[base+i];
        threadgroup_barrier(mem_flags::mem_device);
        rms_norm<T,Block>(p.count, p.width, out, out + p.count, next_weight, p.next_eps,
                          shared, inverse, tid, row);
        return;
    }
    // The residual/RMS kernel accumulates with exactly 256 threads for these widths.
    if (tid < 256) {
        float squares = 0;
        for (uint i = tid; i < p.width; i += 256) {
            T sum = residual[base+i] + addend[base+i];
            out[base+i] = sum;
            float v = float(sum);
            squares = fma(v, v, squares);
        }
        float v = simd_sum(squares);
        if (lane == 0) partials[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0;
        for (uint i = 0; i < 8; ++i) total += partials[i];
        inverse = rsqrt(total / float(p.width) + p.next_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = inverse;
    if (!is_same<T,half>::value) scale = float(T(scale));
    for (uint i = tid; i < p.width; i += Block) {
        float v = float(out[base+i]) * scale;
        if (is_same<T,half>::value) v = float(half(v));
        out[p.count+base+i] = T(v * float(next_weight[i]));
    }
}

#define NORM_ADD(T, S, W) \
template [[host_name("norm_add_rms_" #S "_" #W)]] kernel decltype(norm_add_rms<T,W>) norm_add_rms<T,W>;
NORM_ADD(half, f16, 256)
NORM_ADD(half, f16, 512)
NORM_ADD(half, f16, 1024)
#if defined(__HAVE_BFLOAT__)
NORM_ADD(bfloat, bf16, 256)
NORM_ADD(bfloat, bf16, 512)
NORM_ADD(bfloat, bf16, 1024)
#endif
