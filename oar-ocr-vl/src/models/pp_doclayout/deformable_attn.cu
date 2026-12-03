#include <math.h>
#include <stdint.h>

// Fused multi-scale deformable attention for the PP-DocLayout decoder.
//
// One thread per output element (batch, query, head, channel). For every level
// and sampling point it reads the normalized location, applies
// grid_sample(align_corners=False, padding_mode="zeros") bilinear weights to the
// four neighbouring value rows, scales by the attention weight and accumulates
// in F32. Level shapes and start offsets arrive as scalar arguments (at most
// four levels), so nothing is uploaded per call.
//
// Layouts (all contiguous F32):
//   value     [batch, total_len, heads, head_dim]
//   locations [batch, queries, heads, levels, points, 2]
//   weights   [batch, queries, heads, levels, points]
//   output    [batch, queries, heads * head_dim]
extern "C" __global__ void pp_doclayout_ms_deform_attn_f32(
    const float* value,
    const float* locations,
    const float* weights,
    float* output,
    uint32_t elements,
    uint32_t num_queries,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t num_levels,
    uint32_t num_points,
    uint32_t total_len,
    uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t o0, uint32_t o1, uint32_t o2, uint32_t o3) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const uint32_t channel = index % head_dim;
  const uint32_t head = (index / head_dim) % num_heads;
  const uint32_t row = index / (head_dim * num_heads);  // batch * queries + query
  const uint32_t batch = row / num_queries;
  const uint32_t heights[4] = {h0, h1, h2, h3};
  const uint32_t widths[4] = {w0, w1, w2, w3};
  const uint32_t offsets[4] = {o0, o1, o2, o3};

  float acc = 0.0f;
  for (uint32_t level = 0; level < num_levels; ++level) {
    const int height = (int)heights[level];
    const int width = (int)widths[level];
    const uint32_t offset = offsets[level];
    for (uint32_t point = 0; point < num_points; ++point) {
      const size_t sample =
          (((size_t)row * num_heads + head) * num_levels + level) * num_points + point;
      const float attention = weights[sample];
      const float x = locations[sample * 2] * (float)width - 0.5f;
      const float y = locations[sample * 2 + 1] * (float)height - 0.5f;
      const float xf = floorf(x);
      const float yf = floorf(y);
      const float fx = x - xf;
      const float fy = y - yf;
      const int x0 = (int)xf;
      const int y0 = (int)yf;
      const float corners[4] = {
          (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
      for (int k = 0; k < 4; ++k) {
        const int xi = x0 + (k & 1);
        const int yi = y0 + (k >> 1);
        if (xi < 0 || yi < 0 || xi >= width || yi >= height) {
          continue;
        }
        const size_t position = offset + (size_t)yi * width + xi;
        const size_t at =
            (((size_t)batch * total_len + position) * num_heads + head) * head_dim + channel;
        acc += attention * corners[k] * value[at];
      }
    }
  }
  output[index] = acc;
}
