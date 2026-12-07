#include <metal_stdlib>
using namespace metal;

struct PatchGrid {
    uint rows, channels, height, width, out_h, out_w, stride, padding;
};

// Adjacent lanes gather adjacent output pixels of the same input plane.
// Each tap occupies one contiguous GEMM row [batch, C*KH*KW, OH*OW].
template<uint K>
kernel void pack_patches(device const float* x, device float* columns,
                         constant PatchGrid& p, uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    uint pixels=p.out_h*p.out_w, pixel=row%pixels, plane_idx=row/pixels;
    uint x0=(pixel%p.out_w)*p.stride-p.padding, y0=(pixel/p.out_w)*p.stride-p.padding;
    device const float* plane=x+size_t(plane_idx)*p.height*p.width;
    device float* patch=columns+size_t(plane_idx)*K*K*pixels+pixel;
    for (uint ky = 0; ky < K; ++ky) {
        for (uint kx = 0; kx < K; ++kx) {
            uint y = y0 + ky, col = x0 + kx;
            patch[size_t(ky * K + kx) * pixels] = y < p.height && col < p.width ? plane[size_t(y) * p.width + col] : 0.f;
        }
    }
}

template [[host_name("im2col_2x2")]] kernel void pack_patches<2>(device const float*, device float*, constant PatchGrid&, uint);
template [[host_name("im2col_3x3")]] kernel void pack_patches<3>(device const float*, device float*, constant PatchGrid&, uint);
