#include <metal_stdlib>
using namespace metal;

struct PatchGrid {
    uint rows, channels, height, width, out_h, out_w, stride, padding;
};

// A thread writes the complete 2x2 or 3x3 patch of one input channel.
// The output order is the same (channel, ky, kx) that Candle's GEMM consumes.
template<uint K>
kernel void pack_patches(device const float* x, device float* columns,
                         constant PatchGrid& p, uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    uint channel = row % p.channels, pixel = row / p.channels;
    uint x0 = (pixel % p.out_w) * p.stride - p.padding;
    uint y0 = ((pixel / p.out_w) % p.out_h) * p.stride - p.padding;
    uint batch = pixel / (p.out_h * p.out_w);
    device const float* plane = x + (size_t(batch) * p.channels + channel) * p.height * p.width;
    device float* patch = columns + size_t(row) * K * K;
    for (uint ky = 0; ky < K; ++ky) {
        for (uint kx = 0; kx < K; ++kx) {
            uint y = y0 + ky, col = x0 + kx;
            patch[ky * K + kx] = y < p.height && col < p.width ? plane[size_t(y) * p.width + col] : 0.f;
        }
    }
}

template [[host_name("im2col_2x2")]] kernel void pack_patches<2>(device const float*, device float*, constant PatchGrid&, uint);
template [[host_name("im2col_3x3")]] kernel void pack_patches<3>(device const float*, device float*, constant PatchGrid&, uint);
