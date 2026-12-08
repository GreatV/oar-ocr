inline ushort silu(ushort gate) {
    float g = to_f32(gate);
    return f32_to_bf16(g / (1.0f + exp(-g)));
}

inline half silu(half gate) {
    #pragma clang fp reassociate(off) contract(off)
    // Keep the half rounding points of Candle's Metal SiLU.
    half exponential = half(exp(-float(gate)));
    half denominator = half(1.0f + float(exponential));
    return half(precise::divide(float(gate), float(denominator)));
}
