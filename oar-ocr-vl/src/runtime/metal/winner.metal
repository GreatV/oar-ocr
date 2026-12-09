// Compare the rounded model scores by an order-preserving integer key. This
// also handles NaNs under Metal fast math and makes the two signed zeros tie.
inline uint score_key(float score) {
    uint bits = as_type<uint>(score);
    uint mag = bits & 0x7fffffff;
    if (mag > 0x7f800000 || bits == 0xff800000) return 0;
    if (!mag) return 0x80000000;
    return bits >> 31 ? ~bits : bits ^ 0x80000000;
}
inline uint2 better(uint2 a, uint2 b) { return b.x > a.x || (b.x == a.x && b.y < a.y) ? b : a; }
inline uint2 simd_winner(uint2 a) {
    uint key = simd_max(a.x);
    return uint2(key, simd_min(a.x == key ? a.y : UINT_MAX));
}
inline uint2 group_winner(uint2 a, threadgroup uint2* shared, uint sg, uint lane, uint groups) {
    if (!lane) shared[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_winner(lane < groups ? shared[lane] : uint2(0, UINT_MAX));
}
