#include <metal_stdlib>
using namespace metal;

struct Params {
    uint count, queries, heads, head_dim, levels, points, total_len;
    uint heights[4], widths[4], offsets[4];
};

template<typename T>
kernel void ms_deformable_attn(
    device const T* value [[buffer(0)]],
    device const float* locations [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= p.count) return;
    uint channel = index % p.head_dim;
    uint head = (index / p.head_dim) % p.heads;
    uint row = (index / p.head_dim) / p.heads;
    uint batch = row / p.queries;
    float acc = 0.0f;
    for (uint level = 0; level < p.levels; ++level) {
        int2 size = int2(p.widths[level], p.heights[level]);
        for (uint point = 0; point < p.points; ++point) {
            size_t sample = (((size_t(row) * p.heads + head) * p.levels + level) * p.points + point);
            float2 xy = float2(locations[2 * sample], locations[2 * sample + 1]) * float2(size) - 0.5f;
            float2 origin = floor(xy);
            float2 frac = xy - origin;
            for (uint corner = 0; corner < 4; ++corner) {
                int2 offset = int2(corner & 1, corner >> 1);
                int2 pixel = int2(origin) + offset;
                if (any(pixel < 0) || any(pixel >= size)) continue;
                float2 factor = select(1.0f - frac, frac, offset != 0);
                float scale = weights[sample] * (factor.x * factor.y);
                size_t pos = p.offsets[level] + size_t(pixel.y) * size.x + pixel.x;
                size_t at = ((size_t(batch) * p.total_len + pos) * p.heads + head) * p.head_dim + channel;
                acc = fma(scale, float(value[at]), acc);
            }
        }
    }
    output[index] = acc;
}

template [[host_name("ms_deformable_attn_f32")]] kernel decltype(ms_deformable_attn<float>) ms_deformable_attn<float>;
template [[host_name("ms_deformable_attn_f16")]] kernel decltype(ms_deformable_attn<half>) ms_deformable_attn<half>;
