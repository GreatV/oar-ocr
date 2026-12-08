#include <metal_stdlib>
using namespace metal;

inline float to_f32(float x) { return x; }
inline float to_f32(half x) { return float(x); }
inline float to_f32(ushort raw) { return as_type<float>(uint(raw) << 16); }

inline ushort f32_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    // Keep NaNs quiet even if their only payload bits are in the low half.
    if ((bits & 0x7fffffffU) > 0x7f800000U) return ushort((bits >> 16) | 0x40U);
    return ushort((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template<typename T> inline T from_f32(float x) { return T(x); }
template<> inline ushort from_f32<ushort>(float x) { return f32_to_bf16(x); }


// Four contiguous channels, including the software BF16 representation on M1.
template<typename T> inline float4 to_float4(vec<T,4> v) { return float4(v); }
template<> inline float4 to_float4<ushort>(ushort4 v) { return as_type<float4>(uint4(v) << 16); }
