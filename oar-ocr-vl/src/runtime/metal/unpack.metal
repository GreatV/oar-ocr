// Each group of 32 weights has a half scale. Q4 also stores a half offset.
template<typename T, uint Bits>
inline void unpack16(device const uchar* bytes, device const half* meta, size_t i,
                     threadgroup T* dst) {
    float scale, offset = 0;
    if (Bits == 4) {
        float2 sm = float2(((device const half2*)meta)[i / 32]);
        scale = sm.x;
        offset = sm.y;
    } else {
        scale = float(meta[i / 32]);
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        float4 q;
        if (Bits == 4) {
            uint4 packed = uint4(((device const ushort*)bytes)[i / 4 + j]);
            q = float4((packed >> uint4(0, 4, 8, 12)) & 15u);
        } else {
            q = float4(((device const char4*)bytes)[i / 4 + j]);
        }
        ((threadgroup vec<T,4>*)dst)[j] = vec<T,4>(q * scale + offset);
    }
}
