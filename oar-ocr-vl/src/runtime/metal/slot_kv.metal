// Cache layout [slot, kv_head, position, channel]. Only the live prefix belongs
// to the current owner. Coordinates are passed with setBytes on each encoder.
struct SlotRows {
    uint ids[8];
    uint positions[8];
};
struct WriteParams {
    SlotRows rows;
    uint slots, heads, capacity, dim, seq, count;
    uint k_stride[4], v_stride[4];
};

template<typename T>
kernel void slot_kv_write(device const T* k, device const T* v, device T* keys, device T* values,
                          constant WriteParams& p, uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    uint d = i % p.dim, t = i / p.dim % p.seq;
    uint head = i / (p.dim * p.seq) % p.heads, row = i / (p.dim * p.seq * p.heads);
    uint slot = p.rows.ids[row], start = p.rows.positions[row];
    if (slot >= p.slots || start >= p.capacity || t >= p.capacity - start) return;
    size_t dst = (((size_t(slot) * p.heads + head) * p.capacity + start + t) * p.dim) + d;
    keys[dst] = k[row*p.k_stride[0] + head*p.k_stride[1] + t*p.k_stride[2] + d*p.k_stride[3]];
    values[dst] = v[row*p.v_stride[0] + head*p.v_stride[1] + t*p.v_stride[2] + d*p.v_stride[3]];
}

struct AttentionParams {
    SlotRows rows;
    uint slots, heads, kv_heads, capacity, dim, aligned;
    float scale;
};

template<typename T> inline float4 load_channels(device const T* p, bool aligned) {
    if (aligned) return to_float4(*reinterpret_cast<device const vec<T,4>*>(p));
    return float4(to_f32(p[0]), to_f32(p[1]), to_f32(p[2]), to_f32(p[3]));
}

template<typename T>
kernel void slot_sdpa_decode(device const T* q, device const T* keys, device const T* values,
                             device T* out, constant AttentionParams& p,
                             uint2 group [[threadgroup_position_in_grid]],
                             ushort simd [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    uint head = group.x, row = group.y, slot = p.rows.ids[row];
    uint length = slot < p.slots ? min(p.rows.positions[row], p.capacity) : 0;
    size_t out_base = (row * p.heads + head) * p.dim;
    uint kv_head = head / (p.heads / p.kv_heads);
    size_t base = ((size_t(slot) * p.kv_heads + kv_head) * p.capacity) * p.dim;
    float4 query[2], acc[2] = {};
    for (uint j = 0; j*128 + lane*4 < p.dim; ++j)
        query[j] = load_channels(q + out_base + j*128 + lane*4, p.aligned);
    float maximum = -INFINITY, mass = 0;
    for (uint t = simd; t < length; t += 4) {
        size_t offset = base + t * p.dim;
        float sum = 0;
        for (uint j = 0; j*128 + lane*4 < p.dim; ++j)
            sum += dot(query[j], load_channels(keys + offset + j*128 + lane*4, p.aligned));
        float score = simd_sum(sum) * p.scale;
        float next = max(maximum, score);
        float a = fast::exp(maximum - next), b = fast::exp(score - next);
        for (uint j = 0; j*128 + lane*4 < p.dim; ++j)
            acc[j] = fma(float4(b), load_channels(values + offset + j*128 + lane*4, p.aligned), acc[j] * a);
        mass = fma(mass, a, b);
        maximum = next;
    }

    threadgroup float maxima[4], masses[4], partial[4][256];
    if (lane == 0) { maxima[simd] = maximum; masses[simd] = mass; }
    for (uint j = 0; j*128 + lane*4 < p.dim; ++j)
        reinterpret_cast<threadgroup float4*>(partial[simd])[j*32 + lane] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One quarter of the channels per SIMD group in the merge.
    float top = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    for (uint d = simd*32 + lane; d < p.dim; d += 128) {
        float total = 0, sum = 0;
        for (uint g = 0; g < 4; ++g) {
            if (masses[g] == 0) continue;
            float weight = fast::exp(maxima[g] - top);
            total = fma(weight, masses[g], total);
            sum = fma(weight, partial[g][d], sum);
        }
        out[out_base + d] = from_f32<T>(total > 0 ? sum / total : 0.f);
    }
}

#define SLOT_KERNELS(T, S) \
template [[host_name("slot_write_" #S)]] kernel decltype(slot_kv_write<T>) slot_kv_write<T>; \
template [[host_name("slot_sdpa_" #S)]] kernel decltype(slot_sdpa_decode<T>) slot_sdpa_decode<T>;
SLOT_KERNELS(ushort, bf16)
SLOT_KERNELS(half, f16)
SLOT_KERNELS(float, f32)
