#include <metal_stdlib>
using namespace metal;

struct PatchGrid {
    uint rows, channels, height, width, out_h, out_w, stride, padding;
};

// Adjacent lanes gather adjacent output pixels of the same input plane.
// Each tap occupies one contiguous GEMM row [batch, C*KH*KW, OH*OW].
template<typename T, uint K>
kernel void pack_patches(device const T* x, device T* columns,
                         constant PatchGrid& p, uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    uint pixels=p.out_h*p.out_w, pixel=row%pixels, plane_idx=row/pixels;
    uint x0=(pixel%p.out_w)*p.stride-p.padding, y0=(pixel/p.out_w)*p.stride-p.padding;
    device const T* plane=x+size_t(plane_idx)*p.height*p.width;
    device T* patch=columns+size_t(plane_idx)*K*K*pixels+pixel;
    for (uint ky = 0; ky < K; ++ky) {
        for (uint kx = 0; kx < K; ++kx) {
            uint y = y0 + ky, col = x0 + kx;
            patch[size_t(ky * K + kx) * pixels] = y < p.height && col < p.width ? plane[size_t(y) * p.width + col] : 0.f;
        }
    }
}

#define PATCH_KERNEL(T, K, NAME) \
template [[host_name(NAME)]] kernel decltype(pack_patches<T, K>) pack_patches<T, K>;
PATCH_KERNEL(float, 2, "im2col_2x2")
PATCH_KERNEL(float, 3, "im2col_3x3")
PATCH_KERNEL(half, 2, "im2col_2x2_f16")
PATCH_KERNEL(half, 3, "im2col_3x3_f16")
