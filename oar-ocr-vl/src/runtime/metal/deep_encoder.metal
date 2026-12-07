// Each group copies one channel-contiguous token. Address arithmetic is per
// token; the inner copies preserve the raw bits of either 16-bit dtype.
struct CopyParams { uint h, w, size, channels; };

kernel void sam_window_partition(device const ushort* x, device ushort* out,
                                 constant CopyParams& p, uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    uint nx = (p.w + p.size - 1) / p.size, ny = (p.h + p.size - 1) / p.size;
    uint win = row / (p.size * p.size);
    uint y = win / nx % ny * p.size + row / p.size % p.size;
    uint col = win % nx * p.size + row % p.size;
    size_t src = ((size_t(win / nx / ny) * p.h + y) * p.w + col) * p.channels;
    for (uint c = lane; c < p.channels; c += 32)
        out[size_t(row) * p.channels + c] = y < p.h && col < p.w ? x[src + c] : 0;
}

kernel void sam_window_unpartition(device const ushort* x, device ushort* out,
                                   constant CopyParams& p, uint row [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    uint y = row / p.w % p.h, col = row % p.w;
    uint nx = (p.w + p.size - 1) / p.size, ny = (p.h + p.size - 1) / p.size;
    size_t win = (size_t(row / p.w / p.h) * ny + y / p.size) * nx + col / p.size;
    size_t src = ((win * p.size + y % p.size) * p.size + col % p.size) * p.channels;
    for (uint c = lane; c < p.channels; c += 32)
        out[size_t(row) * p.channels + c] = x[src + c];
}

kernel void sam_patchify(device const ushort* x, device ushort* out, constant CopyParams& p,
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint side = p.size, nx = p.w / side, ny = p.h / side;
    size_t stride = size_t(p.channels) * side * side;
    uint top = row / nx % ny * side, left = row % nx * side;
    for (size_t i = lane; i < stride; i += 32) {
        size_t plane = size_t(row / nx / ny) * p.channels + i / side / side;
        out[size_t(row) * stride + i] = x[(plane * p.h + top + i / side % side) * p.w + left + i % side];
    }
}

// [batch, seq, parts, heads, dim] -> [parts, batch, heads, seq, dim]
kernel void sam_pack_qkv(device const ushort* x, device ushort* out, constant uint4& p,
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint seq = p.x, heads = p.y, batch = p.z, dim = p.w;
    uint head = row / seq % heads, b = row / seq / heads % batch, part = row / seq / heads / batch;
    size_t src = (((size_t(b) * seq + row % seq) * 3 + part) * heads + head) * dim;
    for (uint c = lane; c < dim; c += 32) out[size_t(row) * dim + c] = x[src + c];
}

// [batch, heads, seq, dim] -> [batch, seq, heads, dim]
kernel void sam_merge_heads(device const ushort* x, device ushort* out, constant uint4& p,
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint seq = p.x, heads = p.y, dim = p.w;
    size_t src = ((size_t(row / heads / seq) * heads + row % heads) * seq + row / heads % seq) * dim;
    for (uint c = lane; c < dim; c += 32) out[size_t(row) * dim + c] = x[src + c];
}

// Each SIMD group multiplies eight queries sharing an axis coordinate by
// eight relative-position vectors. Accumulate the 64 channels in the same
// 8-wide matrix fragments as Candle's F32 GEMM.
#include <metal_simdgroup_matrix>
template<typename T>
kernel void sam_relative_bias(device const T* q, device const float* rh, device const float* rw,
                              device float* out, constant uint2& grid,
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = grid.x, w = grid.y, seq = h * w;
    uint ht = (h + 7) / 8, wt = (w + 7) / 8, tiles = ht * wt;
    bool vertical = group.x < h * tiles;
    uint tile = vertical ? group.x : group.x - h * tiles;
    uint axis = tile / tiles, key_tiles = vertical ? ht : wt;
    uint first_key = (tile % key_tiles) * 8;
    uint first_query = (tile % tiles / key_tiles) * 8;
    // Coordinates of the two adjacent elements owned by this lane.
    uint r = ((lane / 4) & 4) + (lane / 2) % 4;
    uint c = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    uint query = first_query + r;
    uint token = vertical ? axis * w + query : query * w + axis;
    uint query_len = vertical ? w : h, key_len = vertical ? h : w;
    size_t row = size_t(group.y) * seq + token;
    device const float* table = (vertical ? rh : rw) + size_t(axis) * key_len * 64;
    simdgroup_float8x8 sum(0.0f);
    for (uint d = 0; d < 64; d += 8) {
        simdgroup_float8x8 a, b;
        for (uint j = 0; j < 2; ++j) {
            uint key = first_key + c + j;
            a.thread_elements()[j] = query < query_len ? to_f32(q[row * 64 + d + c + j]) : 0;
            b.thread_elements()[j] = key < key_len ? table[key * 64 + d + r] : 0;
        }
        simdgroup_multiply_accumulate(sum, a, b, sum);
    }
    if (query < query_len) {
        for (uint j = 0; j < 2; ++j) {
            uint key = first_key + c + j;
            if (key < key_len) out[row * (h + w) + (vertical ? 0 : h) + key] = sum.thread_elements()[j];
        }
    }
}

// (maximum, sum of exp(x - maximum)), with Candle's per-row reduction order.
// Rounding a probability one ULP differently can change a later MTP decision.
inline float2 merge_normalizers(float2 a, float2 b) {
    float2 large = a.x > b.x ? a : b, small = a.x > b.x ? b : a;
    return float2(large.x, large.y + small.y * fast::exp(small.x - large.x));
}

template<typename T>
inline float sam_logit(T score, float by, float bx) {
    #pragma clang fp reassociate(off) contract(off)
    return to_f32(from_f32<T>(to_f32(score) * 0.125f)) + (by + bx);
}

template<typename T>
kernel void sam_softmax(device const T* scores, device const float* bias, device T* weights,
                        constant uint2& grid, uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    uint h = grid.x, w = grid.y, seq = h * w;
    threadgroup float logits[4096];
    threadgroup float2 partial[1024];
    size_t offset = size_t(row) * seq;
    bias += size_t(row) * (h + w);
    float2 stat = float2(-FLT_MAX, 0.0f);
    for (uint i = tid; i < seq; i += threads) {
        float z = sam_logit(scores[offset + i], bias[i / w], bias[h + i % w]);
        logits[i] = z;
        stat = merge_normalizers(stat, float2(z, 1));
    }
    partial[tid] = stat;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride >= 32; stride /= 2) {
        if (tid < stride) partial[tid] = merge_normalizers(partial[tid], partial[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        stat = partial[tid];
        for (uint stride = min(threads, 32u) / 2; stride > 0; stride /= 2)
            stat = merge_normalizers(stat, simd_shuffle_down(stat, ushort(stride)));
        if (tid == 0) partial[0] = stat;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stat = partial[0];
    float inv = fast::divide(1.0f, stat.y);
    for (uint i = tid; i < seq; i += threads)
        weights[offset + i] = from_f32<T>(fast::exp(logits[i] - stat.x) * inv);
}

#define SAM(T, S) \
template [[host_name("sam_relative_bias_" #S)]] kernel void sam_relative_bias<T>(device const T*, device const float*, device const float*, device float*, constant uint2&, uint2, uint); \
template [[host_name("sam_softmax_" #S)]] kernel void sam_softmax<T>(device const T*, device const float*, device T*, constant uint2&, uint, uint, uint);
SAM(ushort, bf16)
SAM(half, f16)

// Last-axis bias on a contiguous GEMM result. Each thread handles one element;
// the generic strided broadcast would divide through every tensor dimension.
template<typename T>
kernel void vision_add_bias(device const T* x, device const T* bias, device T* out,
                            constant uint2& shape, uint i [[thread_position_in_grid]]) {
    if (i < shape.x) out[i] = from_f32<T>(to_f32(x[i]) + to_f32(bias[i % shape.y]));
}
#define VISION_BIAS(T, S) \
template [[host_name("vision_add_bias_" #S)]] kernel void vision_add_bias<T>(device const T*, device const T*, device T*, constant uint2&, uint);
VISION_BIAS(ushort, bf16)
VISION_BIAS(half, f16)
