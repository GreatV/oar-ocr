// One SIMD group owns both vectors at a single (KV head, token).
struct AppendParams { uint seq, dim, capacity, start; };
template<typename T>
inline void quantize(device const T *src, device char *dst, device half *scales,
                     uint input, uint output, uint dim, uint lane) {
    float peak = 0;
    for (uint d = lane; d < dim; d += 32)
        peak = max(peak, abs(to_f32(src[input * dim + d])));
    float raw_scale = min(max(simd_max(peak), 1e-8f) / 127.f, 65504.f);
    half hs = half(raw_scale);
    if (lane == 0) scales[output] = hs;
    float scale = float(hs);
    for (uint d = lane; d < dim; d += 32) {
        float value = to_f32(src[input * dim + d]);
        dst[output * dim + d] = scale == 0.f ? char(0) : char(clamp(rint(value / scale), -127.f, 127.f));
    }
}
#define APPEND(T, NAME) kernel void kv_quantize_append_##NAME( \
    device const T *k [[buffer(0)]], device const T *v [[buffer(1)]], \
    device char *keys [[buffer(2)]], device char *values [[buffer(3)]], \
    device half *ks [[buffer(4)]], device half *vs [[buffer(5)]], \
    constant AppendParams &p [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    uint input = g.y * p.seq + g.x, output = g.y * p.capacity + p.start + g.x; \
    quantize(k, keys, ks, input, output, p.dim, lane); \
    quantize(v, values, vs, input, output, p.dim, lane); }
APPEND(half, f16)
APPEND(ushort, bf16)

struct AttentionParams { uint rows, groups, dim, capacity, len, parts; float scale; };
constant uint tile = 256;
constant uint warps = 8;

// Each SIMD group streams a disjoint stripe. Its lanes own two or four
// channels each. Merge the eight online-softmax states in shared memory.
template<typename T, typename O, bool split>
inline void attend(device const T *q, device const char *k, device const char *v,
                   device const half *ks, device const half *vs, device O *out,
                   constant AttentionParams &p, uint2 grid, uint warp, uint lane,
                   threadgroup float *shared) {
    uint row = grid.y % p.rows, head = grid.y / p.rows;
    uint base = (head / p.groups) * p.capacity;
    uint live = p.len - p.rows + row + 1;
    // A verification block can straddle the single-pass threshold. Preserve
    // the same reduction order that each row would use in standalone decode.
    bool tiled = split && live > 1024;
    uint begin = tiled ? grid.x * tile : (grid.x == 0 ? 0 : live);
    uint end = tiled ? min(live, begin + tile) : live;
    float query[4], acc[4] = {};
    for (uint j = 0; j < p.dim/32; ++j) query[j] = to_f32(q[grid.y*p.dim + j*32 + lane]);
    float m = -INFINITY, z = 0;
    for (uint t = begin + warp; t < end; t += warps) {
        uint idx = base + t;
        float dot = 0;
        for (uint j = 0; j < p.dim/32; ++j)
            dot += query[j] * float(k[idx*p.dim + j*32 + lane]);
        float score = simd_sum(dot) * (float(ks[idx]) * p.scale);
        float next = max(m, score), old = fast::exp(m-next), w = fast::exp(score-next);
        z = z*old + w;
        for (uint j = 0; j < p.dim/32; ++j)
            acc[j] = acc[j]*old + w*float(vs[idx])*float(v[idx*p.dim + j*32 + lane]);
        m = next;
    }
    uint stride = p.dim + 2;
    for (uint j = 0; j < p.dim/32; ++j) shared[warp*stride + j*32 + lane] = acc[j];
    if (!lane) { shared[warp*stride + p.dim] = m; shared[warp*stride + p.dim + 1] = z; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp) return;
    float peak = -INFINITY;
    for (uint s = 0; s < warps; ++s) peak = max(peak, shared[s*stride + p.dim]);
    float sum = 0, merged[4] = {};
    for (uint s = 0; s < warps; ++s) {
        float mass = shared[s*stride + p.dim + 1];
        if (mass == 0) continue;
        float w = fast::exp(shared[s*stride + p.dim] - peak);
        sum += w*mass;
        for (uint j = 0; j < p.dim/32; ++j) merged[j] += w*shared[s*stride+j*32+lane];
    }
    uint dst = split ? (grid.y*p.parts + grid.x)*stride : grid.y*p.dim;
    for (uint j = 0; j < p.dim/32; ++j)
        out[dst+j*32+lane] = from_f32<O>(split ? merged[j] : merged[j]/sum);
    if (split && !lane) { out[dst+p.dim] = from_f32<O>(peak); out[dst+p.dim+1] = from_f32<O>(sum); }
}

#define ATTEND(T,O,SPLIT,NAME) kernel void sdpa_q8_kv_##NAME( \
    device const T *q [[buffer(0)]], device const char *k [[buffer(1)]], \
    device const char *v [[buffer(2)]], device const half *ks [[buffer(3)]], \
    device const half *vs [[buffer(4)]], device O *out [[buffer(5)]], \
    constant AttentionParams &p [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], \
    uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float shared[8*(128+2)]; attend<T,O,SPLIT>(q,k,v,ks,vs,out,p,g,warp,lane,shared); }
ATTEND(half,half,false,vec_f16)
ATTEND(ushort,ushort,false,vec_bf16)
ATTEND(half,float,true,split_f16)
ATTEND(ushort,float,true,split_bf16)

#define REDUCE(T,NAME) kernel void sdpa_q8_kv_reduce_##NAME( \
    device const float *parts [[buffer(0)]], device T *out [[buffer(1)]], \
    constant AttentionParams &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]], \
    uint d [[thread_index_in_threadgroup]]) { \
    uint stride = p.dim + 2; parts += row * p.parts * stride; \
    float peak = -INFINITY, sum = 0, acc = 0; \
    for (uint s = 0; s < p.parts; ++s) peak = max(peak, parts[s*stride+p.dim]); \
    for (uint s = 0; s < p.parts; ++s) { float mass = parts[s*stride+p.dim+1]; if (mass == 0) continue; \
        float w = fast::exp(parts[s*stride+p.dim]-peak); \
        sum += w * mass; acc += w * parts[s*stride+d]; } \
    out[row*p.dim+d] = from_f32<T>(acc/sum); }
REDUCE(half,f16)
REDUCE(ushort,bf16)
