#include <metal_stdlib>
using namespace metal;

struct Params {
    uint count, channels, height, width, out_h, out_w, kernel_size, stride, padding, activation;
};

// One thread per output pixel in contiguous NCHW order.
template<typename T>
kernel void depthwise_conv2d(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= p.count) return;
    uint ox = index % p.out_w;
    uint oy = (index / p.out_w) % p.out_h;
    uint plane = (index / p.out_w) / p.out_h;
    uint channel = plane % p.channels;
    device const T* src = input + size_t(plane) * p.height * p.width;
    device const T* taps = weight + size_t(channel) * p.kernel_size * p.kernel_size;
    float sum = 0.0f;
    for (uint ky = 0; ky < p.kernel_size; ++ky) {
        uint y = oy * p.stride + ky - p.padding;
        if (y >= p.height) continue; // unsigned underflow also skips the top padding
        for (uint kx = 0; kx < p.kernel_size; ++kx) {
            uint x = ox * p.stride + kx - p.padding;
            if (x < p.width) {
                sum = fma(float(src[size_t(y) * p.width + x]), float(taps[size_t(ky) * p.kernel_size + kx]), sum);
            }
        }
    }
    float v = sum + float(bias[channel]);
    if (p.activation == 1) v = max(v, 0.f);
    if (p.activation == 2) v = v / (1.f + exp(-v));
    output[index] = v;
}

template [[host_name("depthwise_conv2d_f32")]] kernel decltype(depthwise_conv2d<float>) depthwise_conv2d<float>;
template [[host_name("depthwise_conv2d_f16")]] kernel decltype(depthwise_conv2d<half>) depthwise_conv2d<half>;
