#include <stdint.h>

// Direct depthwise convolution for the PP-DocLayout backbone: one thread per
// output element (batch, channel, oy, ox), a k x k loop over the channel's own
// input plane with zero padding, plus the folded bias. Layouts are contiguous
// F32: input [B, C, H, W], weight [C, k * k], bias [C], output [B, C, OH, OW].
extern "C" __global__ void pp_doclayout_dw_conv2d_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    uint32_t elements,
    uint32_t channels,
    uint32_t height,
    uint32_t width,
    uint32_t out_h,
    uint32_t out_w,
    uint32_t kernel,
    uint32_t stride,
    uint32_t padding) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const uint32_t ox = index % out_w;
  const uint32_t oy = (index / out_w) % out_h;
  const uint32_t plane = index / (out_w * out_h);  // batch * channels + channel
  const uint32_t channel = plane % channels;
  const float* source = input + (size_t)plane * height * width;
  const float* taps = weight + (size_t)channel * kernel * kernel;
  float acc = 0.0f;
  for (uint32_t ky = 0; ky < kernel; ++ky) {
    const int iy = (int)(oy * stride + ky) - (int)padding;
    if (iy < 0 || iy >= (int)height) {
      continue;
    }
    for (uint32_t kx = 0; kx < kernel; ++kx) {
      const int ix = (int)(ox * stride + kx) - (int)padding;
      if (ix >= 0 && ix < (int)width) {
        acc += source[(size_t)iy * width + ix] * taps[ky * kernel + kx];
      }
    }
  }
  output[index] = acc + bias[channel];
}
