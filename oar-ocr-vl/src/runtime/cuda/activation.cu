#include <cuda_bf16.h>
#include <stdint.h>

// GELU with the tanh approximation (`gelu_pytorch_tanh`) on BF16 input,
// computed in F32 and rounded to BF16 once, like PyTorch's `opmath_t`
// kernels. Candle's BF16 GELU rounds every intermediate step to BF16.
extern "C" __global__ void gelu_tanh_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    uint32_t count) {
  const float k_beta = 0.7978845608028654f;  // sqrt(2 / pi)
  const float k_kappa = 0.044715f;
  const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
  for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const float x = __bfloat162float(input[index]);
    const float inner = k_beta * (x + k_kappa * x * x * x);
    output[index] = __float2bfloat16(0.5f * x * (1.0f + tanhf(inner)));
  }
}
