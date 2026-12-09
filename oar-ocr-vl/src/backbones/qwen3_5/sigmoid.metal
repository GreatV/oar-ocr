// Match the type promotion of Candle's Metal sigmoid, including the type
// deduced for the reciprocal of the exponential plus an integer literal.
template<typename T> inline T gate_recip(T x) { return static_cast<T>(1.0 / x); }
template<typename T> inline T gate_sigmoid(T x) {
    return static_cast<T>(gate_recip(1 + exp(-x)));
}
template<> inline ushort gate_sigmoid(ushort x) {
#if defined(__HAVE_BFLOAT__)
    return as_type<ushort>(gate_sigmoid(as_type<bfloat>(x)));
#else
    return from_f32<ushort>(gate_sigmoid(to_f32(x)));
#endif
}
