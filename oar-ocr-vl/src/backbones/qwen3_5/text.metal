// Candle reduces the materialized F32 squares using a binary tree followed by simd_sum.
inline float additive_denominator(float squares, threadgroup float* shared, uint tid,
                                  uint threads, uint dim, float eps) {
    #pragma clang fp reassociate(off) contract(off)
    shared[tid] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = threads / 2; step >= 32; step >>= 1) {
        if (tid < step) shared[tid] += shared[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float total = simd_sum(shared[tid]);
        if (tid == 0) shared[0] = sqrt(total * (1.f / float(dim)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return shared[0];
}

template<typename T>
kernel void additive_norm(device const T* x, device const T* delta, device const float* scale,
                          device T* normed, device T* sum, constant uint* p,
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    uint dim = p[0];
    size_t base = size_t(row) * dim;
    threadgroup float shared[1024];
    float squares = 0.f;
    for (uint i = tid; i < dim; i += threads) {
        T value = x[base+i];
        if (p[2]) {
            value = from_f32<T>(to_f32(value) + to_f32(delta[base+i]));
            sum[base+i] = value;
        }
        float v = to_f32(value);
        squares += v*v;
    }
    float denom = additive_denominator(squares, shared, tid, threads, dim, as_type<float>(p[1]));
    for (uint i = tid; i < dim; i += threads) {
        float v = to_f32(p[2] ? sum[base+i] : x[base+i]);
        normed[base+i] = from_f32<T>((v / denom) * scale[i]);
    }
}

#define QWEN_HALF_KERNEL(fn) \
template [[host_name(#fn "_f16")]] kernel decltype(fn<half>) fn<half>; \
template [[host_name(#fn "_bf16")]] kernel decltype(fn<ushort>) fn<ushort>;
QWEN_HALF_KERNEL(additive_norm)

// The projection stores [query, gate] per query head, then all keys and all values.
template<typename T>
kernel void qwen_append(device const T* packed, device const float* qw, device const float* kw,
                        device const T* cos, device const T* sin,
                        device T* q, device T* keys, device T* values, constant uint* p,
                        uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    uint heads=p[0], kv_heads=p[1], dim=p[2], rotary=p[3], capacity=p[4], pos=p[5];
    bool query=head<heads;
    uint h=query?head:head-heads;
    device const T* x=packed+(query?2*h:2*heads+h)*dim;
    device const float* weight=query?qw:kw;
    size_t cache=(size_t(h)*capacity+pos)*dim;
    threadgroup float shared[64];
    threadgroup T normed[128];
    uint threads=dim/2;
    float a=to_f32(x[tid]), b=to_f32(x[tid+threads]);
    float denom=additive_denominator(a*a+b*b, shared, tid, threads, dim, as_type<float>(p[6]));
    for (uint i=tid;i<dim;i+=threads)
        normed[i]=from_f32<T>((to_f32(x[i])/denom)*weight[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<dim;i+=threads) {
        T v=normed[i];
        if (i<rotary) {
            uint half_dim=rotary/2;
            float other=i<half_dim?-to_f32(normed[i+half_dim]):to_f32(normed[i-half_dim]);
            T lo=from_f32<T>(to_f32(v)*to_f32(cos[i]));
            T hi=from_f32<T>(other*to_f32(sin[i]));
            v=from_f32<T>(to_f32(lo)+to_f32(hi));
        }
        if (query) q[h*dim+i]=v;
        else {
            keys[cache+i]=v;
            values[cache+i]=x[kv_heads*dim+i];
        }
    }
}

template<typename T>
kernel void qwen_output_gate(device const T* x, device const T* packed, device T* out,
                             constant uint* p, uint i [[thread_position_in_grid]]) {
    if (i>=p[0]) return;
    uint dim=p[1], gate_idx=(2*(i/dim)+1)*dim+i%dim;
    volatile T gate=gate_sigmoid(packed[gate_idx]);
    out[i]=from_f32<T>(to_f32(x[i])*to_f32(T(gate)));
}
QWEN_HALF_KERNEL(qwen_append)
QWEN_HALF_KERNEL(qwen_output_gate)
