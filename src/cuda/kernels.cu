// Normandy CUDA kernels (compiled at runtime with NVRTC). Weights stay in their GGUF quant format; activations are
// quantized to Q8_1-like blocks (32 int8 + scale + scaled sum) and multiplied with dp4a, like llama.cpp's MMVQ.
// Every sub-block dot product mirrors the exact CPU reference decoders in src/quant/mod.rs.

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#include "tables.cuh"
#define IQ1S_DELTA 0.125f

#ifndef KDIM
#define KDIM 128
#endif

struct __align__(8) Q8 {   // 32 activations (8-byte aligned: 64-bit loads of qs)
    float d;          // scale
    float s;          // d * sum(qs)
    int qs[8];        // 32 x int8
};

__device__ __forceinline__ float h2f(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return *(const uint16_t*)p; }
// weight blocks are repacked on upload (pad bytes, see Pad<T>) so that every 32-bit field is 4-byte aligned
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *(const uint32_t*)p; }
__device__ const uint32_t KMASK4[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu, 0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};
// bytes of w negated where the 4 sign bits say so (mask built arithmetically: bit k -> byte k = 0xFF)
__device__ __forceinline__ int sgn4(uint32_t w, uint32_t s4) {
    uint32_t spread = ((s4 & 1u) << 7) | ((s4 & 2u) << 14) | ((s4 & 4u) << 21) | ((s4 & 8u) << 28);
    uint32_t m = __vcmpne4(spread, 0u);
    return (int)__vsub4(w ^ m, m);
}

// ------------------------------------------------------------------------------------- sub-block dot products
// bq: weight block, ib: sub-block (32 values), x: activation block of the same 32 values

template <int T> __device__ float vdot(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg);

#define T_IQ2_XXS 16
#define T_IQ2_XS 17
#define T_IQ3_XXS 18
#define T_IQ1_S 19
#define T_IQ3_S 21
#define T_IQ2_S 22
#define T_IQ4_XS 23
#define T_IQ1_M 29
#define T_Q2_K 10
#define T_Q3_K 11
#define T_Q4_K 12
#define T_Q5_K 13
#define T_Q6_K 14

// device layout of a block: PRE pad bytes + GGUF block + POST pad bytes (multiple of 4 bytes, fields 4-aligned)
template <int T> struct Pad { static const int pre = 0, post = 0; };
template <> struct Pad<T_IQ2_XXS> { static const int pre = 2, post = 0; };
template <> struct Pad<T_IQ2_XS> { static const int pre = 2, post = 0; };
template <> struct Pad<T_IQ2_S> { static const int pre = 2, post = 0; };
template <> struct Pad<T_IQ3_XXS> { static const int pre = 2, post = 0; };
template <> struct Pad<T_IQ3_S> { static const int pre = 2, post = 0; };
template <> struct Pad<T_IQ1_S> { static const int pre = 2, post = 0; };
template <> struct Pad<T_Q6_K> { static const int pre = 0, post = 2; };
template <> struct Pad<T_Q3_K> { static const int pre = 0, post = 2; };
#define BBP(T, BB) ((BB) + Pad<T>::pre + Pad<T>::post)

template <> __device__ __forceinline__ float vdot<T_IQ2_XXS>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    uint32_t a0 = ld32(bq + 2 + 8 * ib), a1 = ld32(bq + 2 + 8 * ib + 4);
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[(a0 >> (8 * l)) & 255];
        uint32_t sg = ksg[(a1 >> (7 * l)) & 127];
        s = __dp4a(sgn4((uint32_t)g, sg), x.qs[2 * l], s);
        s = __dp4a(sgn4((uint32_t)(g >> 32), sg >> 4), x.qs[2 * l + 1], s);
    }
    return h2f(ld16(bq)) * (0.5f + (float)(a1 >> 28)) * 0.25f * x.d * (float)s;
}

template <> __device__ __forceinline__ float vdot<T_IQ2_XS>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint16_t q = ld16(bq + 2 + 2 * (4 * ib + l));
        uint64_t g = ((const uint64_t*)grid)[q & 511];
        uint32_t sg = ksg[q >> 9];
        int t = __dp4a(sgn4((uint32_t)g, sg), x.qs[2 * l], 0);
        t = __dp4a(sgn4((uint32_t)(g >> 32), sg >> 4), x.qs[2 * l + 1], t);
        if (l < 2) s0 += t; else s1 += t;
    }
    uint8_t sc = bq[66 + ib];
    return h2f(ld16(bq)) * 0.25f * x.d * ((0.5f + (sc & 15)) * s0 + (0.5f + (sc >> 4)) * s1);
}

template <> __device__ __forceinline__ float vdot<T_IQ2_S>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    uint32_t qs4 = ld32(bq + 2 + 4 * ib), sg4 = ld32(bq + 34 + 4 * ib);
    uint32_t qh = bq[66 + ib];
    const uint64_t* gr = (const uint64_t*)grid;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = gr[((qs4 >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
        uint32_t sg = (sg4 >> (8 * l)) & 255;
        int t = __dp4a(sgn4((uint32_t)g, sg), x.qs[2 * l], 0);
        t = __dp4a(sgn4((uint32_t)(g >> 32), sg >> 4), x.qs[2 * l + 1], t);
        if (l < 2) s0 += t; else s1 += t;
    }
    uint8_t sc = bq[74 + ib];
    return h2f(ld16(bq)) * 0.25f * x.d * ((0.5f + (sc & 15)) * s0 + (0.5f + (sc >> 4)) * s1);
}

template <> __device__ __forceinline__ float vdot<T_IQ3_XXS>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    uint32_t q0 = ld32(bq + 2 + 8 * ib), q1 = ld32(bq + 2 + 8 * ib + 4);
    uint32_t aux = ld32(bq + 66 + 4 * ib);
    const uint32_t* gr = (const uint32_t*)grid;
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qq = l < 2 ? q0 : q1;
        uint32_t sg = ksg[(aux >> (7 * l)) & 127];
        s = __dp4a(sgn4(gr[(qq >> (16 * (l & 1))) & 255], sg), x.qs[2 * l], s);
        s = __dp4a(sgn4(gr[(qq >> (16 * (l & 1) + 8)) & 255], sg >> 4), x.qs[2 * l + 1], s);
    }
    return h2f(ld16(bq)) * (0.5f + (float)(aux >> 28)) * 0.5f * x.d * (float)s;
}

template <> __device__ __forceinline__ float vdot<T_IQ3_S>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    uint32_t q0 = ld32(bq + 2 + 8 * ib), q1 = ld32(bq + 2 + 8 * ib + 4);
    uint32_t h = bq[66 + ib];
    uint32_t sg4 = ld32(bq + 74 + 4 * ib);
    const uint32_t* gr = (const uint32_t*)grid;
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qq = l < 2 ? q0 : q1;
        uint32_t i0 = (qq >> (16 * (l & 1))) & 255, i1 = (qq >> (16 * (l & 1) + 8)) & 255;
        uint32_t sg = (sg4 >> (8 * l)) & 255;
        s = __dp4a(sgn4(gr[i0 | ((h << (8 - 2 * l)) & 256)], sg), x.qs[2 * l], s);
        s = __dp4a(sgn4(gr[i1 | ((h << (7 - 2 * l)) & 256)], sg >> 4), x.qs[2 * l + 1], s);
    }
    int sc = (bq[106 + ib / 2] >> (4 * (ib & 1))) & 15;
    return h2f(ld16(bq)) * (float)(1 + 2 * sc) * x.d * (float)s;
}

template <> __device__ __forceinline__ float vdot<T_IQ4_XS>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    int sh = ld16(bq + 2);
    int ls = ((bq[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const uint8_t* qs = bq + 8 + 16 * ib;
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t v = ld32(qs + 4 * k);
        uint32_t lo = (uint8_t)((const int8_t*)grid)[v & 15] | ((uint8_t)((const int8_t*)grid)[(v >> 8) & 15] << 8) |
                      ((uint8_t)((const int8_t*)grid)[(v >> 16) & 15] << 16) | ((uint32_t)(uint8_t)((const int8_t*)grid)[(v >> 24) & 15] << 24);
        uint32_t hi = (uint8_t)((const int8_t*)grid)[(v >> 4) & 15] | ((uint8_t)((const int8_t*)grid)[(v >> 12) & 15] << 8) |
                      ((uint8_t)((const int8_t*)grid)[(v >> 20) & 15] << 16) | ((uint32_t)(uint8_t)((const int8_t*)grid)[(v >> 28) & 15] << 24);
        s = __dp4a((int)lo, x.qs[k], s);
        s = __dp4a((int)hi, x.qs[4 + k], s);
    }
    return h2f(ld16(bq)) * (float)(ls - 32) * x.d * (float)s;
}

template <> __device__ __forceinline__ float vdot<T_Q2_K>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 16 + 32 * (ib >> 2);
    int k = ib & 3;
    int s0 = 0, s1 = 0, x0 = 0, x1 = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int w = (int)((ld32(qs + 4 * m) >> (2 * k)) & 0x03030303u);
        if (m < 4) { s0 = __dp4a(w, x.qs[m], s0); x0 = __dp4a(0x01010101, x.qs[m], x0); }
        else       { s1 = __dp4a(w, x.qs[m], s1); x1 = __dp4a(0x01010101, x.qs[m], x1); }
    }
    uint8_t c0 = bq[2 * ib], c1 = bq[2 * ib + 1];
    float d = h2f(ld16(bq + 80)), dmin = h2f(ld16(bq + 82));
    return x.d * (d * ((c0 & 15) * s0 + (c1 & 15) * s1) - dmin * ((c0 >> 4) * x0 + (c1 >> 4) * x1));
}


// Q3_K (110 bytes, padded to 112): hmask[32], qs[64], scales[12] (16 x 6 bit, offset 32), d (f16).
// value l of sub-block ib (32 values, ib = 4 n + j): 2 bits of qs[32 n + l] at shift 2 j, high bit = bit (4 n + j)
// of hmask[l]; q = low2 | high << 2 is 0..7, the weight is q - 4. The two 16-value halves have their own scales.
__device__ __forceinline__ int q3k_dec4(const uint8_t* b, int ib, int m) {
    int n = ib >> 2, j = ib & 3;
    uint32_t lo = (ld32(b + 32 + 32 * n + 4 * m) >> (2 * j)) & 0x03030303u;
    uint32_t hi = ((ld32(b + 4 * m) >> (4 * n + j)) & 0x01010101u) << 2;
    return (int)(lo | hi);
}
__device__ __forceinline__ int q3k_scale(const uint8_t* b, int k) {
    const uint8_t* sc = b + 96;
    int lo = k < 8 ? (sc[k] & 15) : (sc[k - 8] >> 4);
    int hi = (sc[8 + (k & 3)] >> (2 * (k >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
template <> __device__ __forceinline__ float vdot<T_Q3_K>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    int s0 = 0, s1 = 0, x0 = 0, x1 = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int w = q3k_dec4(bq, ib, m);
        if (m < 4) { s0 = __dp4a(w, x.qs[m], s0); x0 = __dp4a(0x01010101, x.qs[m], x0); }
        else       { s1 = __dp4a(w, x.qs[m], s1); x1 = __dp4a(0x01010101, x.qs[m], x1); }
    }
    float d = h2f(ld16(bq + 108));
    return x.d * d * ((float)q3k_scale(bq, 2 * ib) * (float)(s0 - 4 * x0) + (float)q3k_scale(bq, 2 * ib + 1) * (float)(s1 - 4 * x1));
}

__device__ __forceinline__ void k4(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <> __device__ __forceinline__ float vdot<T_Q4_K>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 16 + 32 * (ib >> 1);
    int sh = 4 * (ib & 1);
    int s = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) s = __dp4a((int)((ld32(qs + 4 * m) >> sh) & 0x0F0F0F0Fu), x.qs[m], s);
    int sc, mn;
    k4(bq + 4, ib, sc, mn);
    return h2f(ld16(bq)) * sc * x.d * (float)s - h2f(ld16(bq + 2)) * mn * x.s;
}

// Q5_K: d, dmin, scales[12] (as Q4_K), qh[32] (bit ib of byte l = high bit of value l of sub-block ib), qs[128]
__device__ __forceinline__ int q5k_dec4(const uint8_t* b, int ib, int q) {
    uint32_t lo = (ld32(b + 48 + 32 * (ib >> 1) + 4 * q) >> (4 * (ib & 1))) & 0x0F0F0F0Fu;
    uint32_t hi = ((ld32(b + 16 + 4 * q) >> ib) & 0x01010101u) << 4;
    return (int)(lo | hi);
}
template <> __device__ __forceinline__ float vdot<T_Q5_K>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    int s = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) s = __dp4a(q5k_dec4(bq, ib, m), x.qs[m], s);
    int sc, mn;
    k4(bq + 4, ib, sc, mn);
    return h2f(ld16(bq)) * sc * x.d * (float)s - h2f(ld16(bq + 2)) * mn * x.s;
}

template <> __device__ __forceinline__ float vdot<T_Q6_K>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    int n = ib >> 2, part = ib & 3;
    const uint8_t* ql = bq + 64 * n + 32 * (part & 1);
    const uint8_t* qh = bq + 128 + 32 * n;
    int lsh = 4 * (part >> 1), hsh = 2 * part;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        uint32_t vl = (ld32(ql + 4 * m) >> lsh) & 0x0F0F0F0Fu;
        uint32_t vh = (ld32(qh + 4 * m) >> hsh) & 0x03030303u;
        int w = (int)__vsubss4(vl | (vh << 4), 0x20202020u);
        if (m < 4) s0 = __dp4a(w, x.qs[m], s0); else s1 = __dp4a(w, x.qs[m], s1);
    }
    const int8_t* sc = (const int8_t*)(bq + 192);
    return h2f(ld16(bq + 208)) * x.d * (sc[8 * n + 2 * part] * s0 + sc[8 * n + 2 * part + 1] * s1);
}

template <> __device__ __forceinline__ float vdot<T_IQ1_S>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 2;
    uint32_t qh = ld16(bq + 34 + 2 * ib);
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
        s = __dp4a((int)(uint32_t)g, x.qs[2 * l], s);
        s = __dp4a((int)(uint32_t)(g >> 32), x.qs[2 * l + 1], s);
    }
    float dl = h2f(ld16(bq)) * (float)(2 * ((qh >> 12) & 7) + 1);
    float delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
    return dl * (x.d * (float)s + delta * x.s);
}

template <> __device__ __forceinline__ float vdot<T_IQ1_M>(const uint8_t* bq, int ib, const Q8& x, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 4 * ib;
    const uint8_t* qh = bq + 32 + 2 * ib;
    uint16_t sc0 = ld16(bq + 48), sc1 = ld16(bq + 50), sc2 = ld16(bq + 52), sc3 = ld16(bq + 54);
    uint16_t sch = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    float d = h2f(sch);
    uint16_t sv = ld16(bq + 48 + 2 * (ib / 2));
    float dl1 = d * (float)(2 * ((sv >> (6 * (ib & 1))) & 7) + 1);
    float dl2 = d * (float)(2 * ((sv >> (6 * (ib & 1) + 3)) & 7) + 1);
    int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    float dl[4] = {(qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
                   (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA};
    float r = 0.f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[idx[l]];
        int s = __dp4a((int)(uint32_t)g, x.qs[2 * l], 0);
        s = __dp4a((int)(uint32_t)(g >> 32), x.qs[2 * l + 1], s);
        int xs = __dp4a(0x01010101, x.qs[2 * l], __dp4a(0x01010101, x.qs[2 * l + 1], 0));
        r += (l < 2 ? dl1 : dl2) * ((float)s + dl[l] * (float)xs);
    }
    return r * x.d;
}


// ------------------------------------------------------------------------------------- multi-token dot products
// r[t] += <sub-block ib, x[t * xs]> for t < NT: the weights are decoded once, dp4a'd against every token
#define XQ(t, m) x[(t) * xs].qs[m]
#define XD(t) x[(t) * xs].d
#define XS(t) x[(t) * xs].s
template <int T, int NT> __device__ __forceinline__ void vdotn(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg);

template <int NT> __device__ __forceinline__ void vdotn_iq2_xxs(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    uint32_t a0 = ld32(bq + 2 + 8 * ib), a1 = ld32(bq + 2 + 8 * ib + 4);
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[(a0 >> (8 * l)) & 255];
        uint32_t sg = ksg[(a1 >> (7 * l)) & 127];
        int w0 = sgn4((uint32_t)g, sg), w1 = sgn4((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a(w1, XQ(t, 2 * l + 1), __dp4a(w0, XQ(t, 2 * l), s[t]));
    }
    float d = h2f(ld16(bq)) * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += d * XD(t) * (float)s[t];
}
template <int NT> __device__ __forceinline__ void vdotn_iq2_xs(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    int s0[NT], s1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s0[t] = s1[t] = 0;
    uint32_t q01 = ld32(bq + 2 + 8 * ib), q23 = ld32(bq + 2 + 8 * ib + 4);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t q = ((l < 2 ? q01 : q23) >> (16 * (l & 1))) & 0xffff;
        uint64_t g = ((const uint64_t*)grid)[q & 511];
        uint32_t sg = ksg[q >> 9];
        int w0 = sgn4((uint32_t)g, sg), w1 = sgn4((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int v = __dp4a(w1, XQ(t, 2 * l + 1), __dp4a(w0, XQ(t, 2 * l), 0));
            if (l < 2) s0[t] += v; else s1[t] += v;
        }
    }
    uint8_t sc = bq[66 + ib];
    float d = h2f(ld16(bq)) * 0.25f, d0 = d * (0.5f + (sc & 15)), d1 = d * (0.5f + (sc >> 4));
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += XD(t) * (d0 * s0[t] + d1 * s1[t]);
}
template <int NT> __device__ __forceinline__ void vdotn_iq2_s(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    uint32_t qs4 = ld32(bq + 2 + 4 * ib), sg4 = ld32(bq + 34 + 4 * ib);
    uint32_t qh = bq[66 + ib];
    const uint64_t* gr = (const uint64_t*)grid;
    int s0[NT], s1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s0[t] = s1[t] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = gr[((qs4 >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
        uint32_t sg = (sg4 >> (8 * l)) & 255;
        int w0 = sgn4((uint32_t)g, sg), w1 = sgn4((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int v = __dp4a(w1, XQ(t, 2 * l + 1), __dp4a(w0, XQ(t, 2 * l), 0));
            if (l < 2) s0[t] += v; else s1[t] += v;
        }
    }
    uint8_t sc = bq[74 + ib];
    float d = h2f(ld16(bq)) * 0.25f, d0 = d * (0.5f + (sc & 15)), d1 = d * (0.5f + (sc >> 4));
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += XD(t) * (d0 * s0[t] + d1 * s1[t]);
}
template <int NT> __device__ __forceinline__ void vdotn_iq3_xxs(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    uint32_t q0 = ld32(bq + 2 + 8 * ib), q1 = ld32(bq + 2 + 8 * ib + 4);
    uint32_t aux = ld32(bq + 66 + 4 * ib);
    const uint32_t* gr = (const uint32_t*)grid;
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qq = l < 2 ? q0 : q1;
        uint32_t sg = ksg[(aux >> (7 * l)) & 127];
        int w0 = sgn4(gr[(qq >> (16 * (l & 1))) & 255], sg), w1 = sgn4(gr[(qq >> (16 * (l & 1) + 8)) & 255], sg >> 4);
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a(w1, XQ(t, 2 * l + 1), __dp4a(w0, XQ(t, 2 * l), s[t]));
    }
    float d = h2f(ld16(bq)) * (0.5f + (float)(aux >> 28)) * 0.5f;
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += d * XD(t) * (float)s[t];
}
template <int NT> __device__ __forceinline__ void vdotn_iq3_s(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    uint32_t q0 = ld32(bq + 2 + 8 * ib), q1 = ld32(bq + 2 + 8 * ib + 4);
    uint32_t h = bq[66 + ib];
    uint32_t sg4 = ld32(bq + 74 + 4 * ib);
    const uint32_t* gr = (const uint32_t*)grid;
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qq = l < 2 ? q0 : q1;
        uint32_t i0 = (qq >> (16 * (l & 1))) & 255, i1 = (qq >> (16 * (l & 1) + 8)) & 255;
        uint32_t sg = (sg4 >> (8 * l)) & 255;
        int w0 = sgn4(gr[i0 | ((h << (8 - 2 * l)) & 256)], sg), w1 = sgn4(gr[i1 | ((h << (7 - 2 * l)) & 256)], sg >> 4);
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a(w1, XQ(t, 2 * l + 1), __dp4a(w0, XQ(t, 2 * l), s[t]));
    }
    int sc = (bq[106 + ib / 2] >> (4 * (ib & 1))) & 15;
    float d = h2f(ld16(bq)) * (float)(1 + 2 * sc);
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += d * XD(t) * (float)s[t];
}
template <int NT> __device__ __forceinline__ void vdotn_iq4_xs(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    const int8_t* kv = (const int8_t*)grid;
    int sh = ld16(bq + 2);
    int ls = ((bq[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const uint8_t* qs = bq + 8 + 16 * ib;
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t v = ld32(qs + 4 * k);
        int lo = (int)((uint8_t)kv[v & 15] | ((uint8_t)kv[(v >> 8) & 15] << 8) | ((uint8_t)kv[(v >> 16) & 15] << 16) | ((uint32_t)(uint8_t)kv[(v >> 24) & 15] << 24));
        int hi = (int)((uint8_t)kv[(v >> 4) & 15] | ((uint8_t)kv[(v >> 12) & 15] << 8) | ((uint8_t)kv[(v >> 20) & 15] << 16) | ((uint32_t)(uint8_t)kv[(v >> 28) & 15] << 24));
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a(hi, XQ(t, 4 + k), __dp4a(lo, XQ(t, k), s[t]));
    }
    float d = h2f(ld16(bq)) * (float)(ls - 32);
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += d * XD(t) * (float)s[t];
}
template <int NT> __device__ __forceinline__ void vdotn_q2_k(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 16 + 32 * (ib >> 2);
    int k = ib & 3;
    int s0[NT], s1[NT], x0[NT], x1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s0[t] = s1[t] = x0[t] = x1[t] = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int w = (int)((ld32(qs + 4 * m) >> (2 * k)) & 0x03030303u);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (m < 4) { s0[t] = __dp4a(w, XQ(t, m), s0[t]); x0[t] = __dp4a(0x01010101, XQ(t, m), x0[t]); }
            else       { s1[t] = __dp4a(w, XQ(t, m), s1[t]); x1[t] = __dp4a(0x01010101, XQ(t, m), x1[t]); }
        }
    }
    uint8_t c0 = bq[2 * ib], c1 = bq[2 * ib + 1];
    float d = h2f(ld16(bq + 80)), dmin = h2f(ld16(bq + 82));
#pragma unroll
    for (int t = 0; t < NT; ++t)
        r[t] += XD(t) * (d * ((c0 & 15) * s0[t] + (c1 & 15) * s1[t]) - dmin * ((c0 >> 4) * x0[t] + (c1 >> 4) * x1[t]));
}
template <int NT> __device__ __forceinline__ void vdotn_q4_k(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 16 + 32 * (ib >> 1);
    int sh = 4 * (ib & 1);
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int w = (int)((ld32(qs + 4 * m) >> sh) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a(w, XQ(t, m), s[t]);
    }
    int sc, mn;
    k4(bq + 4, ib, sc, mn);
    float d = h2f(ld16(bq)) * sc, dm = h2f(ld16(bq + 2)) * mn;
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += d * XD(t) * (float)s[t] - dm * XS(t);
}
template <int NT> __device__ __forceinline__ void vdotn_q5_k(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int w = q5k_dec4(bq, ib, m);
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a(w, XQ(t, m), s[t]);
    }
    int sc, mn;
    k4(bq + 4, ib, sc, mn);
    float d = h2f(ld16(bq)) * sc, dm = h2f(ld16(bq + 2)) * mn;
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += d * XD(t) * (float)s[t] - dm * XS(t);
}
template <int NT> __device__ __forceinline__ void vdotn_q6_k(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    int n = ib >> 2, part = ib & 3;
    const uint8_t* ql = bq + 64 * n + 32 * (part & 1);
    const uint8_t* qh = bq + 128 + 32 * n;
    int lsh = 4 * (part >> 1), hsh = 2 * part;
    int s0[NT], s1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s0[t] = s1[t] = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        uint32_t vl = (ld32(ql + 4 * m) >> lsh) & 0x0F0F0F0Fu;
        uint32_t vh = (ld32(qh + 4 * m) >> hsh) & 0x03030303u;
        int w = (int)__vsubss4(vl | (vh << 4), 0x20202020u);
#pragma unroll
        for (int t = 0; t < NT; ++t) { if (m < 4) s0[t] = __dp4a(w, XQ(t, m), s0[t]); else s1[t] = __dp4a(w, XQ(t, m), s1[t]); }
    }
    const int8_t* sc = (const int8_t*)(bq + 192);
    float d = h2f(ld16(bq + 208)), d0 = d * sc[8 * n + 2 * part], d1 = d * sc[8 * n + 2 * part + 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += XD(t) * (d0 * s0[t] + d1 * s1[t]);
}
template <int NT> __device__ __forceinline__ void vdotn_q3_k(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    int s0[NT], s1[NT], x0[NT], x1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s0[t] = s1[t] = x0[t] = x1[t] = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int w = q3k_dec4(bq, ib, m);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (m < 4) { s0[t] = __dp4a(w, XQ(t, m), s0[t]); x0[t] = __dp4a(0x01010101, XQ(t, m), x0[t]); }
            else       { s1[t] = __dp4a(w, XQ(t, m), s1[t]); x1[t] = __dp4a(0x01010101, XQ(t, m), x1[t]); }
        }
    }
    float d = h2f(ld16(bq + 108)), d0 = d * (float)q3k_scale(bq, 2 * ib), d1 = d * (float)q3k_scale(bq, 2 * ib + 1);
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += XD(t) * (d0 * (float)(s0[t] - 4 * x0[t]) + d1 * (float)(s1[t] - 4 * x1[t]));
}
template <int NT> __device__ __forceinline__ void vdotn_iq1_s(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 2;
    uint32_t qh = ld16(bq + 34 + 2 * ib);
    int s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = __dp4a((int)(uint32_t)(g >> 32), XQ(t, 2 * l + 1), __dp4a((int)(uint32_t)g, XQ(t, 2 * l), s[t]));
    }
    float dl = h2f(ld16(bq)) * (float)(2 * ((qh >> 12) & 7) + 1);
    float delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += dl * (XD(t) * (float)s[t] + delta * XS(t));
}
template <int NT> __device__ __forceinline__ void vdotn_iq1_m(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 4 * ib;
    const uint8_t* qh = bq + 32 + 2 * ib;
    uint16_t sc0 = ld16(bq + 48), sc1 = ld16(bq + 50), sc2 = ld16(bq + 52), sc3 = ld16(bq + 54);
    float d = h2f((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
    uint16_t sv = ld16(bq + 48 + 2 * (ib / 2));
    float dl1 = d * (float)(2 * ((sv >> (6 * (ib & 1))) & 7) + 1);
    float dl2 = d * (float)(2 * ((sv >> (6 * (ib & 1) + 3)) & 7) + 1);
    int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    float dl[4] = {(qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
                   (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA};
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[idx[l]];
        float sc = l < 2 ? dl1 : dl2;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int sm = __dp4a((int)(uint32_t)(g >> 32), XQ(t, 2 * l + 1), __dp4a((int)(uint32_t)g, XQ(t, 2 * l), 0));
            int xsum = __dp4a(0x01010101, XQ(t, 2 * l), __dp4a(0x01010101, XQ(t, 2 * l + 1), 0));
            acc[t] += sc * ((float)sm + dl[l] * (float)xsum);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) r[t] += acc[t] * XD(t);
}
#define VDN(T, f) template <> __device__ __forceinline__ void vdotn<T, 1>(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* g, const uint8_t* k) { f<1>(bq, ib, x, xs, r, g, k); } \
                  template <> __device__ __forceinline__ void vdotn<T, 2>(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* g, const uint8_t* k) { f<2>(bq, ib, x, xs, r, g, k); } \
                  template <> __device__ __forceinline__ void vdotn<T, 3>(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* g, const uint8_t* k) { f<3>(bq, ib, x, xs, r, g, k); } \
                  template <> __device__ __forceinline__ void vdotn<T, 4>(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* g, const uint8_t* k) { f<4>(bq, ib, x, xs, r, g, k); }
VDN(T_IQ2_XXS, vdotn_iq2_xxs)
VDN(T_IQ2_XS, vdotn_iq2_xs)
VDN(T_IQ2_S, vdotn_iq2_s)
VDN(T_IQ3_XXS, vdotn_iq3_xxs)
VDN(T_IQ3_S, vdotn_iq3_s)
VDN(T_IQ4_XS, vdotn_iq4_xs)
VDN(T_Q2_K, vdotn_q2_k)
VDN(T_Q3_K, vdotn_q3_k)
VDN(T_Q4_K, vdotn_q4_k)
VDN(T_Q5_K, vdotn_q5_k)
VDN(T_Q6_K, vdotn_q6_k)
VDN(T_IQ1_S, vdotn_iq1_s)
VDN(T_IQ1_M, vdotn_iq1_m)

// ------------------------------------------------------------------------------------- quantized matvec
// One warp per weight row; lanes walk the 32-value sub-blocks. y[t * rows + row] for t < n (n <= 8).

template <int T> struct Tab { static __device__ const void* src() { return 0; } static const int bytes = 0; };
template <> struct Tab<T_IQ2_XXS> { static __device__ const void* src() { return IQ2XXS_GRID; } static const int bytes = 256 * 8; };
template <> struct Tab<T_IQ2_XS> { static __device__ const void* src() { return IQ2XS_GRID; } static const int bytes = 512 * 8; };
template <> struct Tab<T_IQ2_S> { static __device__ const void* src() { return IQ2S_GRID; } static const int bytes = 1024 * 8; };
template <> struct Tab<T_IQ3_XXS> { static __device__ const void* src() { return IQ3XXS_GRID; } static const int bytes = 256 * 4; };
template <> struct Tab<T_IQ3_S> { static __device__ const void* src() { return IQ3S_GRID; } static const int bytes = 512 * 4; };
template <> struct Tab<T_IQ1_S> { static __device__ const void* src() { return IQ1S_GRID; } static const int bytes = 2048 * 8; };
template <> struct Tab<T_IQ1_M> { static __device__ const void* src() { return IQ1S_GRID; } static const int bytes = 2048 * 8; };
template <> struct Tab<T_IQ4_XS> { static __device__ const void* src() { return KVALUES_IQ4NL; } static const int bytes = 16; };

// Persistent blocks: the lookup tables are copied into shared memory once per block, then every warp walks over
// rows (grid-stride). One warp per row; lanes walk the 32-value sub-blocks. y[t * rows + row] for t < n.
template <int T, int BB, int NT>
__device__ __forceinline__ void mmvq(const uint8_t* __restrict__ W, int rows, int nb, const Q8* __restrict__ x, float* __restrict__ y, int n) {
    __shared__ uint64_t tab[(Tab<T>::bytes + 7) / 8 + 1];
    __shared__ uint8_t ksg[128];
    if (Tab<T>::bytes > 0) {
        const uint32_t* src = (const uint32_t*)Tab<T>::src();
        for (int i = threadIdx.x; i < Tab<T>::bytes / 4; i += blockDim.x) ((uint32_t*)tab)[i] = src[i];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksg[i] = KSIGNS_IQ2XS[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int nsub = nb * 8;
    for (int row = blockIdx.x * nw + warp; row < rows; row += gridDim.x * nw) {
        const uint8_t* wr = W + (size_t)row * nb * BBP(T, BB) + Pad<T>::pre;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        for (int s = lane; s < nsub; s += 32) {
            const uint8_t* bq = wr + (s >> 3) * BBP(T, BB);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (NT == 1 || t < n) acc[t] += vdot<T>(bq, s & 7, x[t * nsub + s], tab, ksg);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (NT > 1 && t >= n) break;
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(size_t)t * rows + row] = v;
        }
    }
}

struct Dec32;
template <int T> __device__ __forceinline__ void dec32(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg);
__device__ __forceinline__ float apply32(const Dec32& o, const Q8& x);

// 1-2 tokens: the activation vectors are staged once per (persistent) block in shared memory, every warp of the
// block reads them from there for all its rows (instead of re-reading them from L1/L2 for every row)
template <int T, int BB, int NT>
__device__ __forceinline__ void mmvq_s(const uint8_t* __restrict__ W, int rows, int nb, const Q8* __restrict__ x, float* __restrict__ y) {
    extern __shared__ Q8 xs[];
    __shared__ uint64_t tab[(Tab<T>::bytes + 7) / 8 + 1];
    __shared__ uint8_t ksg[128];
    if (Tab<T>::bytes > 0) {
        const uint32_t* src = (const uint32_t*)Tab<T>::src();
        for (int i = threadIdx.x; i < Tab<T>::bytes / 4; i += blockDim.x) ((uint32_t*)tab)[i] = src[i];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksg[i] = KSIGNS_IQ2XS[i];
    int nsub = nb * 8;
    for (int i = threadIdx.x; i < NT * nsub * 10; i += blockDim.x) ((int*)xs)[i] = ((const int*)x)[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int row = blockIdx.x * nw + warp; row < rows; row += gridDim.x * nw) {
        const uint8_t* wr = W + (size_t)row * nb * BBP(T, BB) + Pad<T>::pre;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
#pragma unroll 4
        for (int s = lane; s < nsub; s += 32) {
            const uint8_t* bq = wr + (s >> 3) * BBP(T, BB);
            vdotn<T, NT>(bq, s & 7, xs + s, nsub, acc, tab, ksg);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(size_t)t * rows + row] = v;
        }
    }
}



// 2-4 tokens with long rows: like mmvq_s, but the activations are read through L1 instead of being staged in
// shared memory (keeps the occupancy up); weights are still decoded once for all tokens
template <int T, int BB, int NT>
__device__ __forceinline__ void mmvq_g(const uint8_t* __restrict__ W, int rows, int nb, const Q8* __restrict__ x, float* __restrict__ y) {
    __shared__ uint64_t tab[(Tab<T>::bytes + 7) / 8 + 1];
    __shared__ uint8_t ksg[128];
    if (Tab<T>::bytes > 0) {
        const uint32_t* src = (const uint32_t*)Tab<T>::src();
        for (int i = threadIdx.x; i < Tab<T>::bytes / 4; i += blockDim.x) ((uint32_t*)tab)[i] = src[i];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksg[i] = KSIGNS_IQ2XS[i];
    int nsub = nb * 8;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int row = blockIdx.x * nw + warp; row < rows; row += gridDim.x * nw) {
        const uint8_t* wr = W + (size_t)row * nb * BBP(T, BB) + Pad<T>::pre;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
#ifdef EXP_XS0
        const int xstride = 0;
#else
        const int xstride = nsub;
#endif
#pragma unroll 2
        for (int s = lane; s < nsub; s += 32) {
            const uint8_t* bq = wr + (s >> 3) * BBP(T, BB);
            vdotn<T, NT>(bq, s & 7, x + s, xstride, acc, tab, ksg);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(size_t)t * rows + row] = v;
        }
    }
}

// several rows per warp: the activations of a sub-block are loaded once into registers and used for R rows
// (cuts the activation traffic through L1/L2 by R; with several tokens that traffic dominates otherwise)
template <int T, int BB, int NT, int R>
__device__ __forceinline__ void mmvq_r(const uint8_t* __restrict__ W, int rows, int nb, const Q8* __restrict__ x, float* __restrict__ y) {
    __shared__ uint64_t tab[(Tab<T>::bytes + 7) / 8 + 1];
    __shared__ uint8_t ksg[128];
    if (Tab<T>::bytes > 0) {
        const uint32_t* src = (const uint32_t*)Tab<T>::src();
        for (int i = threadIdx.x; i < Tab<T>::bytes / 4; i += blockDim.x) ((uint32_t*)tab)[i] = src[i];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksg[i] = KSIGNS_IQ2XS[i];
    int nsub = nb * 8;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const size_t rb = (size_t)nb * BBP(T, BB);
    for (int row0 = (blockIdx.x * nw + warp) * R; row0 < rows; row0 += gridDim.x * nw * R) {
        float acc[R][NT];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[r][t] = 0.f;
        const uint8_t* wr = W + (size_t)row0 * rb + Pad<T>::pre;
        for (int s = lane; s < nsub; s += 32) {
            Q8 xl[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) xl[t] = x[(size_t)t * nsub + s];
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (row0 + r < rows) vdotn<T, NT>(wr + r * rb + (s >> 3) * BBP(T, BB), s & 7, xl, 1, acc[r], tab, ksg);
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (lane == 0 && row0 + r < rows) y[(size_t)t * rows + row0 + r] = v;
            }
    }
}

#ifndef MMVR_R
#define MMVR_R 2
#endif
// small float weights (BF16 / F32 rows), warp per row
extern "C" __global__ void mv_bf16(const uint16_t* W, int rows, int cols, const float* x, float* y, int n) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    for (int t = 0; t < n; ++t) {
        float a = 0.f;
        for (int c = lane; c < cols; c += 32) a += __uint_as_float((uint32_t)W[(size_t)row * cols + c] << 16) * x[(size_t)t * cols + c];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) y[(size_t)t * rows + row] = a;
    }
}
extern "C" __global__ void mv_f32(const float* W, int rows, int cols, const float* x, float* y, int n) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    for (int t = 0; t < n; ++t) {
        float a = 0.f;
        for (int c = lane; c < cols; c += 32) a += W[(size_t)row * cols + c] * x[(size_t)t * cols + c];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) y[(size_t)t * rows + row] = a;
    }
}

// x (count values) -> Q8 blocks; one warp per block of 32
extern "C" __global__ void quantize_q8(const float* x, Q8* q, int nblocks) {
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    float v = x[(size_t)b * 32 + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    float d = a / 127.f;
    int qi = d > 0.f ? __float2int_rn(v / d) : 0;
    int sum = qi;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    // pack 4 int8 per int
    int b0 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 0), b1 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 1);
    int b2 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 2), b3 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 3);
    if ((lane & 3) == 0) q[b].qs[lane >> 2] = (b0 & 255) | ((b1 & 255) << 8) | ((b2 & 255) << 16) | ((b3 & 255) << 24);
    if (lane == 0) { q[b].d = d; q[b].s = d * (float)sum; }
}

// ------------------------------------------------------------------------------------- element-wise
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// y[r] = x[r] / rms(x[r]) * w   for rows of length d (w has length d); in place allowed
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* y, int d, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * d;
    float* yr = y + (size_t)blockIdx.x * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, sh);
    float s = rsqrtf(ss / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = xr[i] * s * w[i];
}

extern "C" __global__ void add_inplace(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void silu_mul(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = g[i]; g[i] = v / (1.f + __expf(-v)) * u[i]; }
}

// ------------------------------------------------------------------------------------- gated attention
// qg: [n][nh][2*hd] -> q [n][nh][hd] (RMSNorm + RoPE), gate [n][nh][hd]; k: [n][nkv][hd] RMSNorm + RoPE in place
// RoPE angle pos * base^(-2i/n) in double precision, reduced to [-pi, pi] before the (fast) sincos: with a base of 1e7
// and positions up to 1e5+ the float / fast-math versions are off by several hundredths of a radian
__device__ __forceinline__ void rope_sc(int pos, int i, int n, float base, float& s, float& c) {
    double th = (double)pos * exp2(-2.0 * (double)i / (double)n * log2((double)base));
    th -= 6.283185307179586 * rint(th * 0.15915494309189535);
    sincosf((float)th, &s, &c);
}

__device__ __forceinline__ void rope_row(float* v, int pos, int n_rot, float base, int tid, int nt) {
    int half = n_rot / 2;
    for (int i = tid; i < half; i += nt) {
        float s, c;
        rope_sc(pos, i, n_rot, base, s, c);
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

// interleaved M-RoPE (Qwen3-VL / Qwen3.5): pair i takes its position from t, h or w by i % 3 (sections s0, s1, s2)
__device__ __forceinline__ void rope_row_m(float* v, int pt, int ph, int pw, int n_rot, float base, int s0, int s1, int s2, int tid, int nt) {
    int half = n_rot / 2;
    for (int i = tid; i < half; i += nt) {
        int p = (i % 3 == 1 && i < 3 * s1) ? ph : (i % 3 == 2 && i < 3 * s2) ? pw : pt;
        float s, c;
        rope_sc(p, i, n_rot, base, s, c);
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}
__device__ __forceinline__ void rope_any(float* v, int t, int pos0, const int* pos3, int n_rot, float base, int s0, int s1, int s2) {
    if (pos3) rope_row_m(v, pos3[3 * t], pos3[3 * t + 1], pos3[3 * t + 2], n_rot, base, s0, s1, s2, threadIdx.x, blockDim.x);
    else rope_row(v, pos0 + t, n_rot, base, threadIdx.x, blockDim.x);
}

extern "C" __global__ void attn_prep_q(const float* qg, float* q, float* gate, const float* qn, int nh, int hd, int pos0, int n_rot, float base, float eps,
                                       const int* pos3, int s0, int s1, int s2) {
    __shared__ float sh[32];
    __shared__ float row[512];
    int t = blockIdx.x / nh, h = blockIdx.x % nh;
    const float* src = qg + ((size_t)t * nh + h) * 2 * hd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float v = src[i]; row[i] = v; ss += v * v; gate[((size_t)t * nh + h) * hd + i] = src[hd + i]; }
    ss = block_sum(ss, sh);
    float s = rsqrtf(ss / hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) row[i] = row[i] * s * qn[i];
    __syncthreads();
    rope_any(row, t, pos0, pos3, n_rot, base, s0, s1, s2);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) q[((size_t)t * nh + h) * hd + i] = row[i];
}

extern "C" __global__ void attn_prep_k(float* k, const float* kn, int nkv, int hd, int pos0, int n_rot, float base, float eps,
                                       const int* pos3, int s0, int s1, int s2) {
    __shared__ float sh[32];
    __shared__ float row[512];
    int t = blockIdx.x / nkv;
    float* r = k + (size_t)blockIdx.x * hd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float v = r[i]; row[i] = v; ss += v * v; }
    ss = block_sum(ss, sh);
    float s = rsqrtf(ss / hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) row[i] = row[i] * s * kn[i];
    __syncthreads();
    rope_any(row, t, pos0, pos3, n_rot, base, s0, s1, s2);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) r[i] = row[i];
}

// ------------------------------------------------------------------------------------- f16 KV cache
__device__ __forceinline__ unsigned short f2h(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ void h2f2(unsigned int w, float& a, float& b) { a = h2f((unsigned short)(w & 0xffff)); b = h2f((unsigned short)(w >> 16)); }

// KV cache row formats (one row = one position x kv head, HD = 256 values):
//   KV<0>: f16 (512 bytes)   KV<1>: 256 x int8 + 8 x f16 scale per 32 (272 bytes, like q8_0)
template <int Q> struct KV;
template <> struct KV<0> {
    static constexpr int RB = 512;
    __device__ __forceinline__ static void load4(const uint8_t* row, int d, float* o) {
        uint2 w = *(const uint2*)(row + 2 * d);
        h2f2(w.x, o[0], o[1]);
        h2f2(w.y, o[2], o[3]);
    }
    __device__ __forceinline__ static void load8(const uint8_t* row, int lane, float* o) {
        uint4 w = *(const uint4*)(row + 16 * lane);
        h2f2(w.x, o[0], o[1]); h2f2(w.y, o[2], o[3]); h2f2(w.z, o[4], o[5]); h2f2(w.w, o[6], o[7]);
    }
    // one warp stores one row: lane holds values 8*lane .. 8*lane+7
    __device__ __forceinline__ static void store(uint8_t* row, const float* v, int lane) {
        uint4 w;
        w.x = f2h(v[0]) | ((unsigned)f2h(v[1]) << 16); w.y = f2h(v[2]) | ((unsigned)f2h(v[3]) << 16);
        w.z = f2h(v[4]) | ((unsigned)f2h(v[5]) << 16); w.w = f2h(v[6]) | ((unsigned)f2h(v[7]) << 16);
        *(uint4*)(row + 16 * lane) = w;
    }
};
template <> struct KV<1> {
    static constexpr int RB = 272;
    __device__ __forceinline__ static void load4(const uint8_t* row, int d, float* o) {
        int w = *(const int*)(row + d);
        float sc = h2f(((const unsigned short*)(row + 256))[d >> 5]);
        o[0] = sc * (float)(signed char)(w & 255); o[1] = sc * (float)(signed char)((w >> 8) & 255);
        o[2] = sc * (float)(signed char)((w >> 16) & 255); o[3] = sc * (float)(signed char)(w >> 24);
    }
    __device__ __forceinline__ static void load8(const uint8_t* row, int lane, float* o) {
        uint2 w = *(const uint2*)(row + 8 * lane);
        float sc = h2f(((const unsigned short*)(row + 256))[lane >> 2]);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = sc * (float)(signed char)((w.x >> (8 * i)) & 255);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[4 + i] = sc * (float)(signed char)((w.y >> (8 * i)) & 255);
    }
    __device__ __forceinline__ static void store(uint8_t* row, const float* v, int lane) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
        float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        unsigned q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (unsigned)(__float2int_rn(v[i] * id) & 255);
        uint2 w;
        w.x = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
        w.y = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
        *(uint2*)(row + 8 * lane) = w;
        if ((lane & 3) == 0) ((unsigned short*)(row + 256))[lane >> 2] = f2h(d);
    }
};

// f32 K/V rows ([rows][256]) -> cache rows; one warp per row, 8 rows per block
template <int Q> __device__ void kv_store_t(const float* k, const float* v, uint8_t* kc, uint8_t* vc, int rows) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float a[8], b[8];
    const float4* kr = (const float4*)(k + (size_t)r * 256 + 8 * lane);
    const float4* vr = (const float4*)(v + (size_t)r * 256 + 8 * lane);
    float4 x0 = kr[0], x1 = kr[1], y0 = vr[0], y1 = vr[1];
    a[0] = x0.x; a[1] = x0.y; a[2] = x0.z; a[3] = x0.w; a[4] = x1.x; a[5] = x1.y; a[6] = x1.z; a[7] = x1.w;
    b[0] = y0.x; b[1] = y0.y; b[2] = y0.z; b[3] = y0.w; b[4] = y1.x; b[5] = y1.y; b[6] = y1.z; b[7] = y1.w;
    KV<Q>::store(kc + (size_t)r * KV<Q>::RB, a, lane);
    KV<Q>::store(vc + (size_t)r * KV<Q>::RB, b, lane);
}
extern "C" __global__ void kv_store_f16(const float* k, const float* v, uint8_t* kc, uint8_t* vc, int rows) { kv_store_t<0>(k, v, kc, vc, rows); }
extern "C" __global__ void kv_store_q8(const float* k, const float* v, uint8_t* kc, uint8_t* vc, int rows) { kv_store_t<1>(k, v, kc, vc, rows); }

// Split-K decode attention (flash-decoding) for few query tokens: block = (kv head, key split, query token),
// all G query heads of the kv head share each K/V tile; partials go to `part`, attn_comb merges the splits. HD = 256, G <= 8, 256 threads.
#define AD_BK 32
#define AD_HD 256
template <int Q> __device__ __forceinline__ void attn_dec_t(const float* q, const uint8_t* kc, const uint8_t* vc, float* part, float* ml,
                                                         int nh, int nkv, int pos0, int chunk, int nsplit, float scale) {
    __shared__ float Qs[8 * AD_HD];
    __shared__ float Ks[AD_BK * (AD_HD + 1)];
    __shared__ float Ps[8 * AD_BK];
    __shared__ float al[8];
    int G = nh / nkv;
    int kvh = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int npos = pos0 + t + 1;
    int p0 = sp * chunk, p1 = min(p0 + chunk, npos);
    for (int i = tid; i < G * AD_HD; i += 256) Qs[i] = q[((size_t)t * nh + kvh * G) * AD_HD + i] * scale;
    float m = -1e30f, l = 0.f;      // per row, valid in lane 0.. of warp g (all lanes hold the same value)
    float o[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) o[g] = 0.f;
    __syncthreads();
    const size_t rs = (size_t)nkv * KV<Q>::RB;   // cache bytes per position
    for (int k0 = p0; k0 < p1; k0 += AD_BK) {
        int nk = min(AD_BK, p1 - k0);
        for (int i = tid; i < AD_BK * AD_HD / 4; i += 256) {
            int j = i / (AD_HD / 4), d = 4 * (i % (AD_HD / 4));
            float o4[4] = {0.f, 0.f, 0.f, 0.f};
            if (j < nk) KV<Q>::load4(kc + (size_t)(k0 + j) * rs + kvh * KV<Q>::RB, d, o4);
            float* dst = Ks + j * (AD_HD + 1) + d;
            dst[0] = o4[0]; dst[1] = o4[1]; dst[2] = o4[2]; dst[3] = o4[3];
        }
        __syncthreads();
        if (warp < G) {
            const float* kr = Ks + lane * (AD_HD + 1);
            const float* qr = Qs + warp * AD_HD;
            float sc = 0.f;
#pragma unroll 8
            for (int d = 0; d < AD_HD; ++d) sc += qr[d] * kr[d];
            bool ok = lane < nk;
            float mx = ok ? sc : -1e30f;
            for (int x = 16; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, x));
            float mn = fmaxf(m, mx);
            float e = ok ? __expf(sc - mn) : 0.f;
            float sum = e;
            for (int x = 16; x > 0; x >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, x);
            float a = __expf(m - mn);
            l = l * a + sum;
            m = mn;
            Ps[warp * AD_BK + lane] = e;
            if (lane == 0) al[warp] = a;
        }
        __syncthreads();
        for (int i = tid; i < AD_BK * AD_HD / 4; i += 256) {
            int j = i / (AD_HD / 4), d = 4 * (i % (AD_HD / 4));
            float o4[4] = {0.f, 0.f, 0.f, 0.f};
            if (j < nk) KV<Q>::load4(vc + (size_t)(k0 + j) * rs + kvh * KV<Q>::RB, d, o4);
            float* dst = Ks + j * (AD_HD + 1) + d;
            dst[0] = o4[0]; dst[1] = o4[1]; dst[2] = o4[2]; dst[3] = o4[3];
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < G) {
                float acc = o[g] * al[g];
                for (int j = 0; j < nk; ++j) acc += Ps[g * AD_BK + j] * Ks[j * (AD_HD + 1) + tid];
                o[g] = acc;
            }
        }
        __syncthreads();
    }
    // partials: row r = (t, head) ; [r][split][HD] and ml[r][split][2]
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g < G) {
            size_t r = (size_t)t * nh + kvh * G + g;
            part[(r * nsplit + sp) * AD_HD + tid] = o[g];
        }
    }
    if (warp < G && lane == 0) {
        size_t r = (size_t)t * nh + kvh * G + warp;
        ml[(r * nsplit + sp) * 2] = p0 < p1 ? m : -1e30f;
        ml[(r * nsplit + sp) * 2 + 1] = p0 < p1 ? l : 0.f;
    }
}

extern "C" __global__ void __launch_bounds__(256) attn_dec_f16(const float* q, const uint8_t* kc, const uint8_t* vc, float* part, float* ml,
        int nh, int nkv, int pos0, int chunk, int nsplit, float scale) { attn_dec_t<0>(q, kc, vc, part, ml, nh, nkv, pos0, chunk, nsplit, scale); }
extern "C" __global__ void __launch_bounds__(256) attn_dec_q8(const float* q, const uint8_t* kc, const uint8_t* vc, float* part, float* ml,
        int nh, int nkv, int pos0, int chunk, int nsplit, float scale) { attn_dec_t<1>(q, kc, vc, part, ml, nh, nkv, pos0, chunk, nsplit, scale); }

// Decode attention v2: warp = stream of key positions (2 per step), lane = 8 of the 256 dims; q, the output
// accumulators and K/V values live in registers, scores via warp reductions (no shared memory in the loop).
// The 8 warps of a block are merged through shared memory at the end; blocks = (kv head, split, query token).
// cache row of cell c: the first nvram cells in device memory (base), the rest in host-mapped segments of segsz cells
__device__ __forceinline__ const uint8_t* cell_ptr(const uint8_t* base, size_t c, size_t rs, const unsigned long long* seg, int nvram, int segsz, int off) {
    if (!seg || c < (size_t)nvram) return base + c * rs;
    size_t h = c - (size_t)nvram;
    return (const uint8_t*)seg[h / segsz] + (h % segsz) * rs + off;
}
template <int Q, int G, int S = 0> __device__ __forceinline__ void attn_dec2_t(const float* q, const uint8_t* kc, const uint8_t* vc, float* part, float* ml,
                                                                   int nh, int nkv, int pos0, int chunk, int nsplit, float scale,
                                                                   const int* cells = 0, const int* ncell = 0, int cstride = 0,
                                                                   const unsigned long long* segk = 0, const unsigned long long* segv = 0,
                                                                   int nvram = 0, int segsz = 1, const uint8_t* stk = 0, const uint8_t* stv = 0) {
    extern __shared__ float dsm[];
    int kvh = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int npos = S ? ncell[t] : pos0 + t + 1;
    int p0 = sp * chunk, p1 = min(p0 + chunk, npos);
    const int* cl = S ? cells + (size_t)t * cstride : 0;
    float qr[G][8], o[G][8], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = (const float4*)(q + ((size_t)t * nh + kvh * G + g) * 256 + 8 * lane);
        float4 a = qp[0], b = qp[1];
        qr[g][0] = a.x * scale; qr[g][1] = a.y * scale; qr[g][2] = a.z * scale; qr[g][3] = a.w * scale;
        qr[g][4] = b.x * scale; qr[g][5] = b.y * scale; qr[g][6] = b.z * scale; qr[g][7] = b.w * scale;
        m[g] = -1e30f; l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.f;
    }
    const size_t rs = (size_t)nkv * KV<Q>::RB;
    const uint8_t* kb = kc + kvh * KV<Q>::RB;
    const uint8_t* vb = vc + kvh * KV<Q>::RB;
    for (int p = p0 + 2 * warp; p < p1; p += 16) {
        bool two = p + 1 < p1;
        float k0[8], k1[8], v0[8], v1[8];
        int off = kvh * KV<Q>::RB;
        if (S) {
            // negative cell ids: rows staged in device memory (union of a token group's host cells, see q4_union_*)
            int i0 = cl[p], i1 = two ? cl[p + 1] : 0;
            const uint8_t* k0p = i0 < 0 ? stk + (size_t)(-i0 - 1) * rs + off : cell_ptr(kb, i0, rs, segk, nvram, segsz, off);
            const uint8_t* v0p = i0 < 0 ? stv + (size_t)(-i0 - 1) * rs + off : cell_ptr(vb, i0, rs, segv, nvram, segsz, off);
            KV<Q>::load8(k0p, lane, k0);
            KV<Q>::load8(v0p, lane, v0);
            if (two) {
                const uint8_t* k1p = i1 < 0 ? stk + (size_t)(-i1 - 1) * rs + off : cell_ptr(kb, i1, rs, segk, nvram, segsz, off);
                const uint8_t* v1p = i1 < 0 ? stv + (size_t)(-i1 - 1) * rs + off : cell_ptr(vb, i1, rs, segv, nvram, segsz, off);
                KV<Q>::load8(k1p, lane, k1);
                KV<Q>::load8(v1p, lane, v1);
            }
        } else {
            size_t c0 = p, c1 = p + 1;
            KV<Q>::load8(kb + c0 * rs, lane, k0);
            KV<Q>::load8(vb + c0 * rs, lane, v0);
            if (two) { KV<Q>::load8(kb + c1 * rs, lane, k1); KV<Q>::load8(vb + c1 * rs, lane, v1); }
        }
        if (!two) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { k1[i] = 0.f; v1[i] = 0.f; }
        }
        float s0[G], s1[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { a += qr[g][i] * k0[i]; b += qr[g][i] * k1[i]; }
            s0[g] = a; s1[g] = b;
        }
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
#pragma unroll
            for (int g = 0; g < G; ++g) { s0[g] += __shfl_xor_sync(0xffffffff, s0[g], x); s1[g] += __shfl_xor_sync(0xffffffff, s1[g], x); }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float sb = two ? s1[g] : -1e30f;
            float mn = fmaxf(m[g], fmaxf(s0[g], sb));
            float a = __expf(m[g] - mn), e0 = __expf(s0[g] - mn), e1 = two ? __expf(sb - mn) : 0.f;
            l[g] = l[g] * a + e0 + e1;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[g][i] = o[g][i] * a + e0 * v0[i] + e1 * v1[i];
            m[g] = mn;
        }
    }
    float* O = dsm;                    // [8 warps][G][256]
    float* Ms = dsm + 8 * G * 256;     // [8][G]
    float* Ls = Ms + 8 * G;            // [8][G]
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float4* op = (float4*)(O + (warp * G + g) * 256 + 8 * lane);
        op[0] = make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
        op[1] = make_float4(o[g][4], o[g][5], o[g][6], o[g][7]);
        if (lane == 0) { Ms[warp * G + g] = m[g]; Ls[warp * G + g] = l[g]; }
    }
    __syncthreads();
    int d = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) M = fmaxf(M, Ms[w * G + g]);
        float L = 0.f, acc = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float e = __expf(Ms[w * G + g] - M);
            L += e * Ls[w * G + g];
            acc += e * O[(w * G + g) * 256 + d];
        }
        size_t r = (size_t)t * nh + kvh * G + g;
        part[(r * nsplit + sp) * 256 + d] = acc;
        if (d == 0) { ml[(r * nsplit + sp) * 2] = p0 < p1 ? M : -1e30f; ml[(r * nsplit + sp) * 2 + 1] = p0 < p1 ? L : 0.f; }
    }
}
#define ATTN_DEC2(QN, Q, G) extern "C" __global__ void __launch_bounds__(256) attn_dec2_##QN##_g##G(const float* q, const uint8_t* kc, const uint8_t* vc, \
    float* part, float* ml, int nh, int nkv, int pos0, int chunk, int nsplit, float scale) { attn_dec2_t<Q, G>(q, kc, vc, part, ml, nh, nkv, pos0, chunk, nsplit, scale); }
ATTN_DEC2(f16, 0, 2) ATTN_DEC2(f16, 0, 4) ATTN_DEC2(f16, 0, 6) ATTN_DEC2(f16, 0, 8)
ATTN_DEC2(q8, 1, 2) ATTN_DEC2(q8, 1, 4) ATTN_DEC2(q8, 1, 6) ATTN_DEC2(q8, 1, 8)
// the same over a per-token list of cells (QSA: selected blocks + tail); token t reads ncell[t] cells of cells[t * cstride ..]
#define ATTN_SEL(QN, Q, G) extern "C" __global__ void __launch_bounds__(256) attn_sel_##QN##_g##G(const float* q, const uint8_t* kc, const uint8_t* vc, \
    float* part, float* ml, int nh, int nkv, int chunk, int nsplit, float scale, const int* cells, const int* ncell, int cstride, \
    const unsigned long long* segk, const unsigned long long* segv, int nvram, int segsz, const uint8_t* stk, const uint8_t* stv) { \
    attn_dec2_t<Q, G, 1>(q, kc, vc, part, ml, nh, nkv, 0, chunk, nsplit, scale, cells, ncell, cstride, segk, segv, nvram, segsz, stk, stv); }
ATTN_SEL(f16, 0, 2) ATTN_SEL(f16, 0, 4) ATTN_SEL(f16, 0, 8) ATTN_SEL(q8, 1, 2) ATTN_SEL(q8, 1, 4) ATTN_SEL(q8, 1, 8)

// merge the key splits of attn_dec; out = attention * sigmoid(gate). block = one (token, head) row, thread = column
extern "C" __global__ void attn_comb(const float* part, const float* ml, const float* gate, float* out, int nsplit) {
    size_t r = blockIdx.x;
    int d = threadIdx.x;
    float M = -1e30f;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, ml[(r * nsplit + s) * 2]);
    float L = 0.f, acc = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        float w = __expf(ml[(r * nsplit + s) * 2] - M);
        L += w * ml[(r * nsplit + s) * 2 + 1];
        acc += w * part[(r * nsplit + s) * AD_HD + d];
    }
    size_t idx = r * AD_HD + d;
    float g = gate[idx];
    out[idx] = acc / L / (1.f + __expf(-g));
}

// one block per (token, head); K/V cache [pos][nkv][hd]; scores in dynamic shared memory; out *= sigmoid(gate)
extern "C" __global__ void attention(const float* q, const unsigned short* kc, const unsigned short* vc, const float* gate, float* out,
                                     int nh, int nkv, int hd, int pos0, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[32];
    __shared__ float qs[512];
    int t = blockIdx.x / nh, h = blockIdx.x % nh;
    int kvh = h / (nh / nkv);
    int npos = pos0 + t + 1;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[((size_t)t * nh + h) * hd + i];
    __syncthreads();
    float mx = -1e30f;
    for (int p = threadIdx.x; p < npos; p += blockDim.x) {
        const unsigned short* kr = kc + ((size_t)p * nkv + kvh) * hd;
        float a = 0.f;
        for (int i = 0; i < hd; ++i) a += qs[i] * h2f(kr[i]);
        a *= scale;
        sc[p] = a;
        mx = fmaxf(mx, a);
    }
    // block max
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = (threadIdx.x & 31) < (blockDim.x >> 5) ? sh[threadIdx.x & 31] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float sum = 0.f;
    for (int p = threadIdx.x; p < npos; p += blockDim.x) { float e = __expf(sc[p] - mx); sc[p] = e; sum += e; }
    sum = block_sum(sum, sh);
    float inv = 1.f / sum;
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float a = 0.f;
        for (int p = 0; p < npos; ++p) a += sc[p] * h2f(vc[((size_t)p * nkv + kvh) * hd + i]);
        size_t o = ((size_t)t * nh + h) * hd + i;
        float g = gate[o];
        out[o] = a * inv / (1.f + __expf(-g));
    }
}

// ------------------------------------------------------------------------------------- gated delta net
// causal conv over time (kernel kc) with state [kc-1][ch], SiLU; state updated to the last kc-1 inputs
extern "C" __global__ void conv_silu(const float* x, float* out, float* state, const float* w, int n, int ch, int kc, float* snap, int t_snap) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float hist[8];
    for (int j = 0; j < kc - 1; ++j) hist[j] = state[(size_t)j * ch + c];
    for (int t = 0; t < n; ++t) {
        float xin = x[(size_t)t * ch + c];
        float s = 0.f;
        for (int j = 0; j < kc - 1; ++j) s += w[c * kc + j] * hist[j];
        s += w[c * kc + kc - 1] * xin;
        out[(size_t)t * ch + c] = s / (1.f + __expf(-s));
        for (int j = 0; j < kc - 2; ++j) hist[j] = hist[j + 1];
        hist[kc - 2] = xin;
        if (snap && t < t_snap)    // state after token t -> slot t (speculative decoding rollback), t_snap = slots
            for (int j = 0; j < kc - 1; ++j) snap[(size_t)t * (kc - 1) * ch + (size_t)j * ch + c] = hist[j];
    }
    for (int j = 0; j < kc - 1; ++j) state[(size_t)j * ch + c] = hist[j];
}

// one block of KDIM threads per value head; thread j owns column j of the state (KDIM x KDIM) in registers
extern "C" __global__ void delta_net(const float* conv, float* o, float* S, const float* alpha, const float* beta,
                                     const float* dt_bias, const float* a_log, int n, int ch, int kh, int vh, float eps) {
    __shared__ float qsh[KDIM], ksh[KDIM], sh[32];
    int hv = blockIdx.x, j = threadIdx.x;
    int khi = hv % kh;
    float* Sh = S + (size_t)hv * KDIM * KDIM;
    float s[KDIM];
#pragma unroll
    for (int i = 0; i < KDIM; ++i) s[i] = Sh[i * KDIM + j];
    float scale = rsqrtf((float)KDIM);
    for (int t = 0; t < n; ++t) {
        const float* row = conv + (size_t)t * ch;
        float qv = row[khi * KDIM + j], kv = row[(kh + khi) * KDIM + j];
        float v = row[2 * kh * KDIM + hv * KDIM + j];
        float qn = block_sum(qv * qv, sh);
        __syncthreads();
        float kn = block_sum(kv * kv, sh);
        qsh[j] = qv / fmaxf(sqrtf(qn), eps) * scale;
        ksh[j] = kv / fmaxf(sqrtf(kn), eps);
        __syncthreads();
        float g = alpha[t * vh + hv] + dt_bias[hv];
        g = (g > 20.f ? g : log1pf(__expf(g))) * a_log[hv];
        float decay = __expf(g);
        float b = 1.f / (1.f + __expf(-beta[t * vh + hv]));
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < KDIM; ++i) acc += s[i] * ksh[i];
        float d = (v - acc * decay) * b;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < KDIM; ++i) { s[i] = s[i] * decay + ksh[i] * d; out += s[i] * qsh[i]; }
        o[((size_t)t * vh + hv) * KDIM + j] = out;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < KDIM; ++i) Sh[i * KDIM + j] = s[i];
}

// per (token, head): RMSNorm(o) * w * silu(z)
extern "C" __global__ void gated_norm(float* o, const float* z, const float* w, int d, float eps) {
    __shared__ float sh[32];
    float* r = o + (size_t)blockIdx.x * d;
    const float* zr = z + (size_t)blockIdx.x * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += r[i] * r[i];
    ss = block_sum(ss, sh);
    float s = rsqrtf(ss / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float zz = zr[i]; r[i] = r[i] * s * w[i] * (zz / (1.f + __expf(-zz))); }
}

struct Dec32 {
    int w[8];
    float d0, d1;
    float off[4];   // coefficient of the integer sum of x over each 8 values (IQ1 deltas)
    float oall;     // coefficient of x.s (= d * sum of the 32 x values): Q4_K / Q2_K mins
    bool has_off;
};

template <int T> __device__ __forceinline__ void dec32(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg);

template <> __device__ __forceinline__ void dec32<T_IQ2_XXS>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    uint32_t a0 = ld32(bq + 2 + 8 * ib), a1 = ld32(bq + 2 + 8 * ib + 4);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[(a0 >> (8 * l)) & 255];
        uint32_t sg = ksg[(a1 >> (7 * l)) & 127];
        o.w[2 * l] = sgn4((uint32_t)g, sg);
        o.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }
    o.d0 = o.d1 = h2f(ld16(bq)) * (0.5f + (float)(a1 >> 28)) * 0.25f;
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_IQ2_XS>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint16_t q = ld16(bq + 2 + 2 * (4 * ib + l));
        uint64_t g = ((const uint64_t*)grid)[q & 511];
        uint32_t sg = ksg[q >> 9];
        o.w[2 * l] = sgn4((uint32_t)g, sg);
        o.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }
    uint8_t sc = bq[66 + ib];
    float d = h2f(ld16(bq)) * 0.25f;
    o.d0 = d * (0.5f + (sc & 15)); o.d1 = d * (0.5f + (sc >> 4));
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_IQ2_S>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 2;
    uint8_t qh = bq[66 + ib];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[qs[4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300)];
        uint32_t sg = qs[32 + 4 * ib + l];
        o.w[2 * l] = sgn4((uint32_t)g, sg);
        o.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }
    uint8_t sc = bq[74 + ib];
    float d = h2f(ld16(bq)) * 0.25f;
    o.d0 = d * (0.5f + (sc & 15)); o.d1 = d * (0.5f + (sc >> 4));
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_IQ3_XXS>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 2;
    uint32_t aux = ld32(bq + 66 + 4 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t sg = ksg[(aux >> (7 * l)) & 127];
        o.w[2 * l] = sgn4(((const uint32_t*)grid)[qs[8 * ib + 2 * l]], sg);
        o.w[2 * l + 1] = sgn4(((const uint32_t*)grid)[qs[8 * ib + 2 * l + 1]], sg >> 4);
    }
    o.d0 = o.d1 = h2f(ld16(bq)) * (0.5f + (float)(aux >> 28)) * 0.5f;
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_IQ3_S>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 2;
    uint32_t h = bq[66 + ib];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t sg = bq[74 + 4 * ib + l];
        o.w[2 * l] = sgn4(((const uint32_t*)grid)[qs[8 * ib + 2 * l] | ((h << (8 - 2 * l)) & 256)], sg);
        o.w[2 * l + 1] = sgn4(((const uint32_t*)grid)[qs[8 * ib + 2 * l + 1] | ((h << (7 - 2 * l)) & 256)], sg >> 4);
    }
    int sc = (bq[106 + ib / 2] >> (4 * (ib & 1))) & 15;
    o.d0 = o.d1 = h2f(ld16(bq)) * (float)(1 + 2 * sc);
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_IQ4_XS>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const int8_t* kv = (const int8_t*)grid;
    int sh = ld16(bq + 2);
    int ls = ((bq[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const uint8_t* qs = bq + 8 + 16 * ib;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t v = ld32(qs + 4 * k);
        o.w[k] = (int)((uint8_t)kv[v & 15] | ((uint8_t)kv[(v >> 8) & 15] << 8) | ((uint8_t)kv[(v >> 16) & 15] << 16) | ((uint32_t)(uint8_t)kv[(v >> 24) & 15] << 24));
        o.w[4 + k] = (int)((uint8_t)kv[(v >> 4) & 15] | ((uint8_t)kv[(v >> 12) & 15] << 8) | ((uint8_t)kv[(v >> 20) & 15] << 16) | ((uint32_t)(uint8_t)kv[(v >> 28) & 15] << 24));
    }
    o.d0 = o.d1 = h2f(ld16(bq)) * (float)(ls - 32);
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_Q2_K>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 16 + 32 * (ib >> 2);
    int k = ib & 3;
#pragma unroll
    for (int m = 0; m < 8; ++m) o.w[m] = (int)((ld32(qs + 4 * m) >> (2 * k)) & 0x03030303u);
    uint8_t c0 = bq[2 * ib], c1 = bq[2 * ib + 1];
    float d = h2f(ld16(bq + 80)), dmin = h2f(ld16(bq + 82));
    o.d0 = d * (c0 & 15); o.d1 = d * (c1 & 15);
    // mins per 16 values: -dmin * m * sum(x over 16) -> two 8-groups each
    o.off[0] = o.off[1] = -dmin * (c0 >> 4);
    o.off[2] = o.off[3] = -dmin * (c1 >> 4);
    o.oall = 0.f; o.has_off = true;
}
template <> __device__ __forceinline__ void dec32<T_Q4_K>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 16 + 32 * (ib >> 1);
    int sh = 4 * (ib & 1);
#pragma unroll
    for (int m = 0; m < 8; ++m) o.w[m] = (int)((ld32(qs + 4 * m) >> sh) & 0x0F0F0F0Fu);
    int sc, mn;
    k4(bq + 4, ib, sc, mn);
    o.d0 = o.d1 = h2f(ld16(bq)) * sc;
    o.oall = -h2f(ld16(bq + 2)) * mn;
    o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_Q6_K>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    int n = ib >> 2, part = ib & 3;
    const uint8_t* ql = bq + 64 * n + 32 * (part & 1);
    const uint8_t* qh = bq + 128 + 32 * n;
    int lsh = 4 * (part >> 1), hsh = 2 * part;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        uint32_t vl = (ld32(ql + 4 * m) >> lsh) & 0x0F0F0F0Fu;
        uint32_t vh = (ld32(qh + 4 * m) >> hsh) & 0x03030303u;
        o.w[m] = (int)__vsubss4(vl | (vh << 4), 0x20202020u);
    }
    const int8_t* sc = (const int8_t*)(bq + 192);
    float d = h2f(ld16(bq + 208));
    o.d0 = d * sc[8 * n + 2 * part]; o.d1 = d * sc[8 * n + 2 * part + 1];
    o.oall = 0.f; o.has_off = false;
}
template <> __device__ __forceinline__ void dec32<T_IQ1_S>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 2;
    uint32_t qh = ld16(bq + 34 + 2 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
        o.w[2 * l] = (int)(uint32_t)g;
        o.w[2 * l + 1] = (int)(uint32_t)(g >> 32);
    }
    float dl = h2f(ld16(bq)) * (float)(2 * ((qh >> 12) & 7) + 1);
    o.d0 = o.d1 = dl;
    float delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
    o.oall = dl * delta; o.has_off = false;   // dl * delta * sum(x) = dl * delta * x.s
}
template <> __device__ __forceinline__ void dec32<T_IQ1_M>(const uint8_t* bq, int ib, Dec32& o, const void* grid, const uint8_t* ksg) {
    const uint8_t* qs = bq + 4 * ib;
    const uint8_t* qh = bq + 32 + 2 * ib;
    uint16_t sc0 = ld16(bq + 48), sc1 = ld16(bq + 50), sc2 = ld16(bq + 52), sc3 = ld16(bq + 54);
    float d = h2f((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
    uint16_t sv = ld16(bq + 48 + 2 * (ib / 2));
    float dl1 = d * (float)(2 * ((sv >> (6 * (ib & 1))) & 7) + 1);
    float dl2 = d * (float)(2 * ((sv >> (6 * (ib & 1) + 3)) & 7) + 1);
    int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t g = ((const uint64_t*)grid)[idx[l]];
        o.w[2 * l] = (int)(uint32_t)g;
        o.w[2 * l + 1] = (int)(uint32_t)(g >> 32);
    }
    o.d0 = dl1; o.d1 = dl2;
    o.off[0] = dl1 * ((qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA);
    o.off[1] = dl1 * ((qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA);
    o.off[2] = dl2 * ((qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA);
    o.off[3] = dl2 * ((qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA);
    o.oall = 0.f; o.has_off = true;
}

__device__ __forceinline__ float apply32(const Dec32& o, const Q8& x) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) s0 = __dp4a(o.w[m], x.qs[m], s0);
#pragma unroll
    for (int m = 4; m < 8; ++m) s1 = __dp4a(o.w[m], x.qs[m], s1);
    float r = o.d0 * (float)s0 + o.d1 * (float)s1;
    if (o.has_off) {
#pragma unroll
        for (int k = 0; k < 4; ++k) r += o.off[k] * (float)__dp4a(0x01010101, x.qs[2 * k], __dp4a(0x01010101, x.qs[2 * k + 1], 0));
    }
    return r * x.d + o.oall * x.s;
}

__device__ __forceinline__ void mma16816(int* c, int a0, int a1, int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ void mma16832(int* c, int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ===================================================================================== tensor-core GEMM v3
// cp.async double buffering of raw weight blocks + activations; each thread decodes exactly the int8 values of its
// mma fragments straight from the raw bytes (no decoded tile). Tile 128 rows x 64 tokens, 8 warps (16 rows each),
// one whole 256-value block per k-step.

// 4 int8 values [4q, 4q+4) of sub-block ib of a raw block
template <int T> __device__ __forceinline__ int dec4(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg);
// scales of sub-block ib
template <int T> __device__ __forceinline__ void scl(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall);

template <> __device__ __forceinline__ int dec4<T_IQ2_XXS>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    int l = q >> 1;
    uint32_t a0 = ld32(b + 2 + 8 * ib), a1 = ld32(b + 2 + 8 * ib + 4);
    uint64_t g = ((const uint64_t*)grid)[(a0 >> (8 * l)) & 255];
    uint32_t sg = ksg[(a1 >> (7 * l)) & 127];
    return (q & 1) ? sgn4((uint32_t)(g >> 32), sg >> 4) : sgn4((uint32_t)g, sg);
}
template <> __device__ __forceinline__ void scl<T_IQ2_XXS>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    d0 = d1 = h2f(ld16(b)) * (0.5f + (float)(ld32(b + 2 + 8 * ib + 4) >> 28)) * 0.25f;
}
template <> __device__ __forceinline__ int dec4<T_IQ2_XS>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    uint16_t v = ld16(b + 2 + 2 * (4 * ib + (q >> 1)));
    uint64_t g = ((const uint64_t*)grid)[v & 511];
    uint32_t sg = ksg[v >> 9];
    return (q & 1) ? sgn4((uint32_t)(g >> 32), sg >> 4) : sgn4((uint32_t)g, sg);
}
template <> __device__ __forceinline__ void scl<T_IQ2_XS>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    uint8_t sc = b[66 + ib];
    float d = h2f(ld16(b)) * 0.25f;
    d0 = d * (0.5f + (sc & 15)); d1 = d * (0.5f + (sc >> 4));
}
template <> __device__ __forceinline__ int dec4<T_IQ2_S>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    int l = q >> 1;
    uint64_t g = ((const uint64_t*)grid)[b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300)];
    uint32_t sg = b[2 + 32 + 4 * ib + l];
    return (q & 1) ? sgn4((uint32_t)(g >> 32), sg >> 4) : sgn4((uint32_t)g, sg);
}
template <> __device__ __forceinline__ void scl<T_IQ2_S>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    uint8_t sc = b[74 + ib];
    float d = h2f(ld16(b)) * 0.25f;
    d0 = d * (0.5f + (sc & 15)); d1 = d * (0.5f + (sc >> 4));
}
template <> __device__ __forceinline__ int dec4<T_IQ3_XXS>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    uint32_t aux = ld32(b + 66 + 4 * ib);
    uint32_t sg = ksg[(aux >> (7 * (q >> 1))) & 127];
    return sgn4(((const uint32_t*)grid)[b[2 + 8 * ib + q]], (q & 1) ? sg >> 4 : sg);
}
template <> __device__ __forceinline__ void scl<T_IQ3_XXS>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    d0 = d1 = h2f(ld16(b)) * (0.5f + (float)(ld32(b + 66 + 4 * ib) >> 28)) * 0.5f;
}
template <> __device__ __forceinline__ int dec4<T_IQ3_S>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    uint32_t h = b[66 + ib];
    uint32_t sg = b[74 + 4 * ib + (q >> 1)];
    return sgn4(((const uint32_t*)grid)[b[2 + 8 * ib + q] | ((h << (8 - q)) & 256)], (q & 1) ? sg >> 4 : sg);
}
template <> __device__ __forceinline__ void scl<T_IQ3_S>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    int sc = (b[106 + ib / 2] >> (4 * (ib & 1))) & 15;
    d0 = d1 = h2f(ld16(b)) * (float)(1 + 2 * sc);
}
template <> __device__ __forceinline__ int dec4<T_IQ4_XS>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    const int8_t* kv = (const int8_t*)grid;
    uint32_t v = ld32(b + 8 + 16 * ib + 4 * (q & 3)) >> (4 * (q >> 2));
    return (int)((uint8_t)kv[v & 15] | ((uint8_t)kv[(v >> 8) & 15] << 8) | ((uint8_t)kv[(v >> 16) & 15] << 16) | ((uint32_t)(uint8_t)kv[(v >> 24) & 15] << 24));
}
template <> __device__ __forceinline__ void scl<T_IQ4_XS>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    int sh = ld16(b + 2);
    int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    d0 = d1 = h2f(ld16(b)) * (float)(ls - 32);
}
template <> __device__ __forceinline__ int dec4<T_Q2_K>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    return (int)((ld32(b + 16 + 32 * (ib >> 2) + 4 * q) >> (2 * (ib & 3))) & 0x03030303u);
}
template <> __device__ __forceinline__ void scl<T_Q2_K>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    uint8_t c0 = b[2 * ib], c1 = b[2 * ib + 1];
    float d = h2f(ld16(b + 80)), dmin = h2f(ld16(b + 82));
    d0 = d * (c0 & 15); d1 = d * (c1 & 15);
    off[0] = off[1] = -dmin * (c0 >> 4);
    off[2] = off[3] = -dmin * (c1 >> 4);
}
template <> __device__ __forceinline__ int dec4<T_Q4_K>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    return (int)((ld32(b + 16 + 32 * (ib >> 1) + 4 * q) >> (4 * (ib & 1))) & 0x0F0F0F0Fu);
}
template <> __device__ __forceinline__ void scl<T_Q4_K>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    int sc, mn;
    k4(b + 4, ib, sc, mn);
    d0 = d1 = h2f(ld16(b)) * sc;
    oall = -h2f(ld16(b + 2)) * mn;
}
template <> __device__ __forceinline__ int dec4<T_Q5_K>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    return q5k_dec4(b, ib, q);
}
template <> __device__ __forceinline__ int dec4<T_Q6_K>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    int n = ib >> 2, part = ib & 3;
    uint32_t vl = (ld32(b + 64 * n + 32 * (part & 1) + 4 * q) >> (4 * (part >> 1))) & 0x0F0F0F0Fu;
    uint32_t vh = (ld32(b + 128 + 32 * n + 4 * q) >> (2 * part)) & 0x03030303u;
    return (int)__vsubss4(vl | (vh << 4), 0x20202020u);
}
template <> __device__ __forceinline__ void scl<T_Q6_K>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    int n = ib >> 2, part = ib & 3;
    const int8_t* sc = (const int8_t*)(b + 192);
    float d = h2f(ld16(b + 208));
    d0 = d * sc[8 * n + 2 * part]; d1 = d * sc[8 * n + 2 * part + 1];
}
template <> __device__ __forceinline__ int dec4<T_IQ1_S>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    int l = q >> 1;
    uint32_t qh = ld16(b + 34 + 2 * ib);
    uint64_t g = ((const uint64_t*)grid)[b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
    return (q & 1) ? (int)(uint32_t)(g >> 32) : (int)(uint32_t)g;
}
template <> __device__ __forceinline__ void scl<T_IQ1_S>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    uint32_t qh = ld16(b + 34 + 2 * ib);
    float dl = h2f(ld16(b)) * (float)(2 * ((qh >> 12) & 7) + 1);
    d0 = d1 = dl;
    oall = dl * ((qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA);
}
template <> __device__ __forceinline__ int dec4<T_IQ1_M>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    int l = q >> 1;
    uint32_t hb = b[32 + 2 * ib + (l >> 1)];
    int idx = b[4 * ib + l] | ((hb << ((l & 1) ? 4 : 8)) & 0x700);
    uint64_t g = ((const uint64_t*)grid)[idx];
    return (q & 1) ? (int)(uint32_t)(g >> 32) : (int)(uint32_t)g;
}
template <> __device__ __forceinline__ void scl<T_IQ1_M>(const uint8_t* b, int ib, float& d0, float& d1, float* off, float& oall) {
    uint16_t sc0 = ld16(b + 48), sc1 = ld16(b + 50), sc2 = ld16(b + 52), sc3 = ld16(b + 54);
    float d = h2f((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
    uint16_t sv = ld16(b + 48 + 2 * (ib / 2));
    d0 = d * (float)(2 * ((sv >> (6 * (ib & 1))) & 7) + 1);
    d1 = d * (float)(2 * ((sv >> (6 * (ib & 1) + 3)) & 7) + 1);
    const uint8_t* qh = b + 32 + 2 * ib;
    off[0] = d0 * ((qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA);
    off[1] = d0 * ((qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA);
    off[2] = d1 * ((qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA);
    off[3] = d1 * ((qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA);
}

__device__ __forceinline__ void cp4(void* dst, const void* src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

template <int BB> struct RW16 { static const int v = ((BB + 31) / 32) * 32 + 16; };

// ===================================================================================== tensor-core GEMM v4
// Activations with ONE scale per 256 values (Q8K) -> per weight block everything is integer: tensor-core int32
// products times the integer sub-block scales (IMAD), integer mins; one float multiply-add per 256 values.

struct Q8K {          // 256 activations
    float d;
    int qs[64];       // 256 x int8
    short bs[16];     // sums of 16 values
    int pad[3];
};                    // 304 bytes = 76 words (16-byte multiple: cp.async 16)

// x (count values, multiple of 256 per row) -> Q8K blocks; one warp per block (8 values per lane)
extern "C" __global__ void quantize_q8k(const float* x, Q8K* q, int nblocks) {
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float* xs = x + (size_t)b * 256 + lane * 8;
    float v[8], a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = xs[i]; a = fmaxf(a, fabsf(v[i])); }
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    int qi[8], s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * id); s += qi[i]; }
    q[b].qs[2 * lane] = (qi[0] & 255) | ((qi[1] & 255) << 8) | ((qi[2] & 255) << 16) | ((qi[3] & 255) << 24);
    q[b].qs[2 * lane + 1] = (qi[4] & 255) | ((qi[5] & 255) << 8) | ((qi[6] & 255) << 16) | ((qi[7] & 255) << 24);
    int s16 = s + __shfl_xor_sync(0xffffffff, s, 1);
    if ((lane & 1) == 0) q[b].bs[lane >> 1] = (short)s16;
    if (lane == 0) q[b].d = d;
}

template <int T> struct F4 { static const bool per16 = false, mins = false, iq1 = false; };
template <> struct F4<T_IQ2_XS> { static const bool per16 = true, mins = false, iq1 = false; };
template <> struct F4<T_IQ2_S> { static const bool per16 = true, mins = false, iq1 = false; };
template <> struct F4<T_Q6_K> { static const bool per16 = true, mins = false, iq1 = false; };
template <> struct F4<T_Q2_K> { static const bool per16 = true, mins = true, iq1 = false; };
template <> struct F4<T_Q4_K> { static const bool per16 = false, mins = true, iq1 = false; };
template <> struct F4<T_Q5_K> { static const bool per16 = false, mins = true, iq1 = false; };
template <> struct F4<T_IQ1_S> { static const bool per16 = false, mins = false, iq1 = true; };
template <> struct F4<T_IQ1_M> { static const bool per16 = true, mins = false, iq1 = true; };

// IQ1: values 8 g + delta (int8 in [-9, 9]); block scale d / 8
template <int T> __device__ __forceinline__ int dec4v4(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    return dec4<T>(b, ib, q, grid, ksg);
}
template <> __device__ __forceinline__ int dec4v4<T_IQ1_S>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    uint32_t w = (uint32_t)dec4<T_IQ1_S>(b, ib, q, grid, ksg);
    uint32_t qh = ld16(b + 34 + 2 * ib);
    return (int)__vadd4((w << 3) & 0xF8F8F8F8u, (qh & 0x8000) ? 0xFFFFFFFFu : 0x01010101u);
}
template <> __device__ __forceinline__ int dec4v4<T_IQ1_M>(const uint8_t* b, int ib, int q, const void* grid, const uint8_t* ksg) {
    uint32_t w = (uint32_t)dec4<T_IQ1_M>(b, ib, q, grid, ksg);
    int l = q >> 1;
    uint32_t hb = b[32 + 2 * ib + (l >> 1)];
    bool neg = hb & ((l & 1) ? 0x80 : 0x08);
    return (int)__vadd4((w << 3) & 0xF8F8F8F8u, neg ? 0xFFFFFFFFu : 0x01010101u);
}

// block scale(s)
template <int T> __device__ __forceinline__ void blk4(const uint8_t* b, float& d, float& dmin) {
    d = h2f(ld16(b)); dmin = 0.f;
    if (T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ1_S) d *= 0.125f;
    if (T == T_IQ3_XXS) d *= 0.25f;
}
template <> __device__ __forceinline__ void blk4<T_Q2_K>(const uint8_t* b, float& d, float& dmin) { d = h2f(ld16(b + 80)); dmin = h2f(ld16(b + 82)); }
template <> __device__ __forceinline__ void blk4<T_Q4_K>(const uint8_t* b, float& d, float& dmin) { d = h2f(ld16(b)); dmin = h2f(ld16(b + 2)); }
template <> __device__ __forceinline__ void blk4<T_Q5_K>(const uint8_t* b, float& d, float& dmin) { d = h2f(ld16(b)); dmin = h2f(ld16(b + 2)); }
template <> __device__ __forceinline__ void blk4<T_Q6_K>(const uint8_t* b, float& d, float& dmin) { d = h2f(ld16(b + 208)); dmin = 0.f; }
template <> __device__ __forceinline__ void blk4<T_IQ1_M>(const uint8_t* b, float& d, float& dmin) {
    uint16_t sc0 = ld16(b + 48), sc1 = ld16(b + 50), sc2 = ld16(b + 52), sc3 = ld16(b + 54);
    d = h2f((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000)) * 0.125f; dmin = 0.f;
}

// integer sub-block scales (s0: values 0..15, s1: 16..31) and mins (m0, m1)
template <int T> __device__ __forceinline__ void isc(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1);
template <> __device__ __forceinline__ void isc<T_IQ2_XXS>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) { s0 = s1 = 2 * (int)(ld32(b + 2 + 8 * ib + 4) >> 28) + 1; }
template <> __device__ __forceinline__ void isc<T_IQ2_XS>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) { int sc = b[66 + ib]; s0 = 2 * (sc & 15) + 1; s1 = 2 * (sc >> 4) + 1; }
template <> __device__ __forceinline__ void isc<T_IQ2_S>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) { int sc = b[74 + ib]; s0 = 2 * (sc & 15) + 1; s1 = 2 * (sc >> 4) + 1; }
template <> __device__ __forceinline__ void isc<T_IQ3_XXS>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) { s0 = s1 = 2 * (int)(ld32(b + 66 + 4 * ib) >> 28) + 1; }
template <> __device__ __forceinline__ void isc<T_IQ3_S>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) { s0 = s1 = 1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 15); }
template <> __device__ __forceinline__ void isc<T_IQ4_XS>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) {
    int sh = ld16(b + 2);
    s0 = s1 = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}
template <> __device__ __forceinline__ void isc<T_Q2_K>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) {
    int c0 = b[2 * ib], c1 = b[2 * ib + 1];
    s0 = c0 & 15; s1 = c1 & 15; m0 = c0 >> 4; m1 = c1 >> 4;
}
template <> __device__ __forceinline__ void isc<T_Q4_K>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) {
    int sc, mn;
    k4(b + 4, ib, sc, mn);
    s0 = s1 = sc; m0 = m1 = mn;
}
template <> __device__ __forceinline__ void isc<T_Q5_K>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) {
    int sc, mn;
    k4(b + 4, ib, sc, mn);
    s0 = s1 = sc; m0 = m1 = mn;
}
template <> __device__ __forceinline__ void isc<T_Q6_K>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) {
    int n = ib >> 2, part = ib & 3;
    const int8_t* sc = (const int8_t*)(b + 192);
    s0 = sc[8 * n + 2 * part]; s1 = sc[8 * n + 2 * part + 1];
}
template <> __device__ __forceinline__ void isc<T_IQ1_S>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) { s0 = s1 = 2 * ((ld16(b + 34 + 2 * ib) >> 12) & 7) + 1; }
template <> __device__ __forceinline__ void isc<T_IQ1_M>(const uint8_t* b, int ib, int& s0, int& s1, int& m0, int& m1) {
    int sv = ld16(b + 48 + 2 * (ib / 2));
    s0 = 2 * ((sv >> (6 * (ib & 1))) & 7) + 1; s1 = 2 * ((sv >> (6 * (ib & 1) + 3)) & 7) + 1;
}

#define V4_BM 128
#define V4_BN 64
#define V4_XW 76      // words per token: 73 (Q8K) + 3 pad (bank-conflict-free b-fragment loads)

template <int T, int BB>
__device__ __forceinline__ void mmq_v4(const uint8_t* __restrict__ W, int rows, int nb, const Q8K* __restrict__ x, float* __restrict__ y, int n) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int TB = (Tab<T>::bytes + 15) / 16 * 16;
    uint8_t* tab = sm;
    uint8_t* ksg = sm + TB;
    uint8_t* rw = ksg + 128;                                   // [2][BM][RW]
    int* rx = (int*)(rw + 2 * V4_BM * RW16<BBP(T, BB)>::v);              // [2][BN][XW]
    if (Tab<T>::bytes > 0) {
        const uint32_t* src = (const uint32_t*)Tab<T>::src();
        for (int i = threadIdx.x; i < Tab<T>::bytes / 4; i += blockDim.x) ((uint32_t*)tab)[i] = src[i];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksg[i] = KSIGNS_IQ2XS[i];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    int r0 = blockIdx.x * V4_BM, n0 = blockIdx.y * V4_BN;
    const int CPR = (BBP(T, BB) + 12 + 15) / 16;   // 16-byte chunks per row (blocks are 4-aligned: misalignment <= 12)

    auto prefetch = [&](int kb, int buf) {
        uint8_t* dstw = rw + buf * V4_BM * RW16<BBP(T, BB)>::v;
        for (int i = threadIdx.x; i < V4_BM * CPR; i += blockDim.x) {
            int r = i / CPR, c = i - r * CPR;
            int row = min(r0 + r, rows - 1);
            size_t addr = ((size_t)row * nb + kb) * BBP(T, BB);
            cp16(dstw + r * RW16<BBP(T, BB)>::v + 16 * c, W + (addr & ~(size_t)15) + 16 * c);
        }
        int* dstx = rx + buf * V4_BN * V4_XW;
        for (int i = threadIdx.x; i < V4_BN * 19; i += blockDim.x) {
            int t = i / 19, c = i - t * 19;
            int tt = min(n0 + t, n - 1);
            cp16(dstx + t * V4_XW + 4 * c, (const int*)&x[(size_t)tt * nb + kb] + 4 * c);
        }
        cp_commit();
    };

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    int ra = warp * 16 + g, rb = ra + 8;
    int rowa = min(r0 + ra, rows - 1), rowb = min(r0 + rb, rows - 1);

    prefetch(0, 0);
    for (int kb = 0; kb < nb; ++kb) {
        int buf = kb & 1;
#ifdef EXP_NOLOAD
        if (kb == 0) { cp_wait<0>(); }
#else
        if (kb + 1 < nb) { prefetch(kb + 1, buf ^ 1); cp_wait<1>(); } else { cp_wait<0>(); }
#endif
        __syncthreads();
        const uint8_t* wbuf = rw + buf * V4_BM * RW16<BBP(T, BB)>::v;
        const uint8_t* ba = wbuf + ra * RW16<BBP(T, BB)>::v + ((((size_t)rowa * nb + kb) * BBP(T, BB)) & 15) + Pad<T>::pre;
        const uint8_t* bb2 = wbuf + rb * RW16<BBP(T, BB)>::v + ((((size_t)rowb * nb + kb) * BBP(T, BB)) & 15) + Pad<T>::pre;
        const int* xb = rx + buf * V4_BN * V4_XW;
        int isum[8][4], imin[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) { isum[j][0] = isum[j][1] = isum[j][2] = isum[j][3] = 0; if (F4<T>::mins) imin[j][0] = imin[j][1] = imin[j][2] = imin[j][3] = 0; }
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
#ifdef EXP_NODEC
            int a0 = ib + tq, a1 = a0 * 3, a2 = a0 ^ 5, a3 = a0 + 7;
#else
            int a0 = dec4v4<T>(ba, ib, tq, tab, ksg), a2 = dec4v4<T>(ba, ib, 4 + tq, tab, ksg);
            int a1 = dec4v4<T>(bb2, ib, tq, tab, ksg), a3 = dec4v4<T>(bb2, ib, 4 + tq, tab, ksg);
#endif
            int sa0, sa1, sb0, sb1, ma0 = 0, ma1 = 0, mb0 = 0, mb1 = 0;
            isc<T>(ba, ib, sa0, sa1, ma0, ma1);
            isc<T>(bb2, ib, sb0, sb1, mb0, mb1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int* xt = xb + (j * 8 + g) * V4_XW + 1 + ib * 8;      // token j*8+g, values 32 ib ..
                int b0 = xt[tq], b1 = xt[4 + tq];
                if (!F4<T>::per16) {
                    int c[4] = {0, 0, 0, 0};
                    mma16832(c, a0, a1, a2, a3, b0, b1);
                    isum[j][0] += c[0] * sa0; isum[j][1] += c[1] * sa0; isum[j][2] += c[2] * sb0; isum[j][3] += c[3] * sb0;
                } else {
                    int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                    mma16816(c0, a0, a1, b0);
                    mma16816(c1, a2, a3, b1);
                    isum[j][0] += c0[0] * sa0 + c1[0] * sa1; isum[j][1] += c0[1] * sa0 + c1[1] * sa1;
                    isum[j][2] += c0[2] * sb0 + c1[2] * sb1; isum[j][3] += c0[3] * sb0 + c1[3] * sb1;
                }
                if (F4<T>::mins) {
                    const short* bs0 = (const short*)(xb + (j * 8 + tq * 2) * V4_XW + 65);
                    const short* bs1 = (const short*)(xb + (j * 8 + tq * 2 + 1) * V4_XW + 65);
                    int p0 = bs0[2 * ib], q0 = bs0[2 * ib + 1], p1 = bs1[2 * ib], q1 = bs1[2 * ib + 1];
                    imin[j][0] += ma0 * p0 + ma1 * q0; imin[j][1] += ma0 * p1 + ma1 * q1;
                    imin[j][2] += mb0 * p0 + mb1 * q0; imin[j][3] += mb0 * p1 + mb1 * q1;
                }
            }
        }
        float da, dma, db, dmb;
        blk4<T>(ba, da, dma);
        blk4<T>(bb2, db, dmb);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x0 = __int_as_float(xb[(j * 8 + tq * 2) * V4_XW]), x1 = __int_as_float(xb[(j * 8 + tq * 2 + 1) * V4_XW]);
            if (F4<T>::mins) {
                acc[j][0] += x0 * (da * (float)isum[j][0] - dma * (float)imin[j][0]);
                acc[j][1] += x1 * (da * (float)isum[j][1] - dma * (float)imin[j][1]);
                acc[j][2] += x0 * (db * (float)isum[j][2] - dmb * (float)imin[j][2]);
                acc[j][3] += x1 * (db * (float)isum[j][3] - dmb * (float)imin[j][3]);
            } else {
                acc[j][0] += x0 * da * (float)isum[j][0];
                acc[j][1] += x1 * da * (float)isum[j][1];
                acc[j][2] += x0 * db * (float)isum[j][2];
                acc[j][3] += x1 * db * (float)isum[j][3];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int row = r0 + warp * 16 + g + (e < 2 ? 0 : 8);
            int t = n0 + j * 8 + tq * 2 + (e & 1);
            if (row < rows && t < n) y[(size_t)t * rows + row] = acc[j][e];
        }
}

#define MMQV4(name, T, BB) \
    extern "C" __global__ void __launch_bounds__(256) mmv4_##name(const uint8_t* W, int rows, int nb, const Q8K* x, float* y, int n) { mmq_v4<T, BB>(W, rows, nb, x, y, n); }
MMQV4(iq2_xxs, T_IQ2_XXS, 66)
MMQV4(iq2_xs, T_IQ2_XS, 74)
MMQV4(iq2_s, T_IQ2_S, 82)
MMQV4(iq3_xxs, T_IQ3_XXS, 98)
MMQV4(iq3_s, T_IQ3_S, 110)
MMQV4(iq4_xs, T_IQ4_XS, 136)
MMQV4(iq1_s, T_IQ1_S, 50)
MMQV4(iq1_m, T_IQ1_M, 56)
MMQV4(q2_k, T_Q2_K, 84)
MMQV4(q4_k, T_Q4_K, 144)
MMQV4(q5_k, T_Q5_K, 176)
MMQV4(q6_k, T_Q6_K, 210)

// keep-alive: sleeps while *flag (host-mapped) == id, at most max_ms; keeps the driver from lowering the clocks in the
// short idle gaps of decoding
extern "C" __global__ void keepalive(volatile unsigned int* flag, unsigned int id, unsigned int max_ms) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (*flag == id) {
        __nanosleep(20000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > (unsigned long long)max_ms * 1000000ull) break;
    }
}

// FP32 GEMM for small f32 weights and many rows (MoE router): Y[n][out] = X[n][in] * W[out][in]^T.
// Block = 64 rows x 64 outputs, 256 threads with 4 x 4 results each, k-tiles of 16 in shared memory.
extern "C" __global__ void __launch_bounds__(256) gemm_f32(const float* W, int out, int in, const float* X, float* Y, int n) {
    __shared__ float xs[16][65];
    __shared__ float ws[16][65];
    int r0 = blockIdx.y * 64, o0 = blockIdx.x * 64;
    int tid = threadIdx.x, tr = (tid >> 4) * 4, tc = (tid & 15) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < in; k0 += 16) {
        for (int i = tid; i < 64 * 16; i += 256) {
            int r = i >> 4, k = i & 15;
            xs[k][r] = (r0 + r < n && k0 + k < in) ? X[(size_t)(r0 + r) * in + k0 + k] : 0.f;
            ws[k][r] = (o0 + r < out && k0 + k < in) ? W[(size_t)(o0 + r) * in + k0 + k] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = xs[k][tr + i]; b[i] = ws[k][tc + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (r0 + tr + i < n && o0 + tc + j < out) Y[(size_t)(r0 + tr + i) * out + o0 + tc + j] = acc[i][j];
}

// ===================================================================================== mixture of experts
// router: softmax over E logits, top-k, selected weights renormalized (Qwen3 MoE). One block (E <= 1024 threads) per token.
extern "C" __global__ void moe_route(const float* logits, int E, int k, int* ids, float* wts) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float tw[16];
    __shared__ int ti[16];
    int t = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = (blockDim.x + 31) >> 5;
    float v = e < E ? logits[(size_t)t * E + e] : -1e30f;
    // softmax
    float m = v;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) sv[warp] = m;
    __syncthreads();
    m = -1e30f;
    for (int i = 0; i < nw; ++i) m = fmaxf(m, sv[i]);
    __syncthreads();
    float p = e < E ? expf(v - m) : 0.f;
    float sum = p;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if (lane == 0) sv[warp] = sum;
    __syncthreads();
    sum = 0.f;
    for (int i = 0; i < nw; ++i) sum += sv[i];
    __syncthreads();
    p /= sum;
    // top-k by k rounds of a block argmax (ties -> lower index)
    float cand = e < E ? p : -1.f;
    for (int r = 0; r < k; ++r) {
        float bv = cand;
        int bi = e;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (e == 0) {
            float b = -2.f;
            int bix = 0;
            for (int i = 0; i < nw; ++i)
                if (sv[i] > b || (sv[i] == b && si[i] < bix)) { b = sv[i]; bix = si[i]; }
            tw[r] = b;
            ti[r] = bix;
        }
        __syncthreads();
        if (e == ti[r]) cand = -1.f;
        __syncthreads();
    }
    if (e == 0) {
        float s2 = 0.f;
        for (int r = 0; r < k; ++r) s2 += tw[r];
        for (int r = 0; r < k; ++r) {
            ids[t * k + r] = ti[r];
            wts[t * k + r] = tw[r] / s2;
        }
    }
}

// counting sort of the n * k (token, slot) pairs by expert; one block. seg[e] .. seg[e+1] = sorted range of expert e,
// tok_of[s] = token of sorted pair s, e_of[s] = its expert, pos_of[t * k + j] = sorted position of (t, j)
extern "C" __global__ void moe_sort(const int* ids, int nk, int k, int E, int* seg, int* tok_of, int* e_of, int* pos_of) {
    __shared__ int cnt[1025];
    __shared__ int fill[1024];
    for (int e = threadIdx.x; e <= E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < nk; i += blockDim.x) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < E; ++e) { int c = cnt[e]; seg[e] = acc; fill[e] = acc; acc += c; }
        seg[E] = acc;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
        int e = ids[i];
        int s = atomicAdd(&fill[e], 1);
        tok_of[s] = i / k;
        e_of[s] = e;
        pos_of[i] = s;
    }
}

// expert matvec: block = (16 rows, sorted pair s); pairs of one expert are processed NT at a time (the block at the
// start of each group of NT does the work, the others exit), so every expert's weights are read once per NT tokens.
// x row of pair s = xmap ? xmap[s] : s (Q8, cols / 32 sub-blocks per row); y row = s (rows_e floats).
template <int T, int BB, int NT>
__device__ __forceinline__ void moe_mv_t(const uint8_t* __restrict__ W, int rows_e, int nb, long long estride, const int* seg, const int* e_of,
                                         const int* xmap, const Q8* __restrict__ x, float* __restrict__ y) {
    int s = blockIdx.y;
    int e = e_of[s];
    int st = seg[e], en = seg[e + 1];
    if ((s - st) % NT != 0) return;
    int c = min(NT, en - s);
    __shared__ uint64_t tab[(Tab<T>::bytes + 7) / 8 + 1];
    __shared__ uint8_t ksg[128];
    if (Tab<T>::bytes > 0) {
        const uint32_t* src = (const uint32_t*)Tab<T>::src();
        for (int i = threadIdx.x; i < Tab<T>::bytes / 4; i += blockDim.x) ((uint32_t*)tab)[i] = src[i];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksg[i] = KSIGNS_IQ2XS[i];
    __syncthreads();
    int nsub = nb * 8;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 16 + warp * 2;
    if (row0 >= rows_e) return;
    const size_t rb = (size_t)nb * BBP(T, BB);
    const uint8_t* wr = W + (size_t)e * estride + (size_t)row0 * rb + Pad<T>::pre;
    const Q8* xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        int ss = s + (t < c ? t : 0);
        xr[t] = x + (size_t)(xmap ? xmap[ss] : ss) * nsub;
    }
    float acc[2][NT];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.f;
    for (int sb = lane; sb < nsub; sb += 32) {
        Q8 xl[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) xl[t] = xr[t][sb];
#pragma unroll
        for (int r = 0; r < 2; ++r)
            if (row0 + r < rows_e) vdotn<T, NT>(wr + r * rb + (sb >> 3) * BBP(T, BB), sb & 7, xl, 1, acc[r], tab, ksg);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && t < c && row0 + r < rows_e) y[(size_t)(s + t) * rows_e + row0 + r] = v;
        }
}

// out[t] = sum_j w[t,j] * D[pos_of[t,j]] (or D[t] when pos_of is null: already combined, e.g. on the CPU)
//          + sigmoid(sg[t]) * sh[t]  (shared expert, optional); out may alias sh
extern "C" __global__ void moe_combine(const float* D, const float* w, const int* pos_of, const float* sh, const float* sg, float* out, int k, int d) {
    int t = blockIdx.x;
    float gs = sg ? 1.f / (1.f + expf(-sg[t])) : 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float a = 0.f;
        if (pos_of) {
            for (int j = 0; j < k; ++j) a += w[t * k + j] * D[(size_t)pos_of[t * k + j] * d + i];
        } else {
            a = D[(size_t)t * d + i];
        }
        if (sh) a += gs * sh[(size_t)t * d + i];
        out[(size_t)t * d + i] = a;
    }
}

// ===================================================================================== vision encoder (ViT)
__device__ __forceinline__ uint32_t pack_h2(float a, float b);
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1);
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    return (__float_as_uint(a) + 0x7FFFu + ((__float_as_uint(a) >> 16) & 1)) >> 16 | ((__float_as_uint(b) + 0x7FFFu + ((__float_as_uint(b) >> 16) & 1)) & 0xFFFF0000u);
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Y[n][out] = X[n][in] (f32) * W[out][in]^T (bf16) + bias; in % 16 == 0. Block = 64 rows x 64 outputs, 4 warps
// (32 x 32 each), k-steps of 32 staged in shared memory as bf16. `act` 1 = GELU (tanh form), `accum` adds into Y.
#define GB_S 40   // bf16 row stride of the tiles (80 bytes: conflict-free fragment loads)
extern "C" __global__ void __launch_bounds__(128) gemm_bf16(const float* X, const uint16_t* W, const float* bias, float* Y, int n, int in, int out, int act, int accum) {
    __shared__ __align__(16) uint16_t xs[64 * GB_S];
    __shared__ __align__(16) uint16_t ws[64 * GB_S];
    int r0 = blockIdx.y * 64, o0 = blockIdx.x * 64;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c4 = lane & 3;
    int wr = (warp >> 1) * 32, wo = (warp & 1) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    const uint32_t* X32 = (const uint32_t*)xs;
    const uint32_t* W32 = (const uint32_t*)ws;
    for (int k0 = 0; k0 < in; k0 += 32) {
        for (int i = tid; i < 64 * 8; i += 128) {          // X: 64 rows x 32 values (float4 loads)
            int r = i >> 3, c = (i & 7) * 4;
            float4 v = (r0 + r < n && k0 + c < in) ? *(const float4*)(X + (size_t)(r0 + r) * in + k0 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            *(uint2*)(xs + r * GB_S + c) = make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
        }
        for (int i = tid; i < 64 * 4; i += 128) {          // W: 64 rows x 32 bf16 (16-byte loads)
            int r = i >> 2, c = (i & 3) * 8;
            uint4 v = (o0 + r < out && k0 + c < in) ? *(const uint4*)(W + (size_t)(o0 + r) * in + k0 + c) : make_uint4(0, 0, 0, 0);
            *(uint4*)(ws + r * GB_S + c) = v;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int ra = wr + 16 * i + g;
                a[i][0] = X32[ra * (GB_S / 2) + ks * 8 + c4];
                a[i][1] = X32[(ra + 8) * (GB_S / 2) + ks * 8 + c4];
                a[i][2] = X32[ra * (GB_S / 2) + ks * 8 + c4 + 4];
                a[i][3] = X32[(ra + 8) * (GB_S / 2) + ks * 8 + c4 + 4];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t* wp = W32 + (wo + 8 * j + g) * (GB_S / 2) + ks * 8 + c4;
                uint32_t b0 = wp[0], b1 = wp[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) mma_bf16(acc[i][j], a[i], b0, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int r = r0 + wr + 16 * i + g + (e >= 2 ? 8 : 0);
                int o = o0 + wo + 8 * j + 2 * c4 + (e & 1);
                if (r < n && o < out) {
                    float v = acc[i][j][e] + (bias ? bias[o] : 0.f);
                    if (act == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
                    size_t idx = (size_t)r * out + o;
                    Y[idx] = accum ? Y[idx] + v : v;
                }
            }
}

// LayerNorm with bias, one block per row
extern "C" __global__ void layernorm(const float* x, const float* w, const float* b, float* y, int d, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * d;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i];
    float mean = block_sum(s, sh) / d;
    float v = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float t = xr[i] - mean; v += t * t; }
    float rs = rsqrtf(block_sum(v, sh) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[(size_t)blockIdx.x * d + i] = (xr[i] - mean) * rs * w[i] + b[i];
}

// vision 2D RoPE on q and k of the fused qkv rows [n][3][nh][hd]: pair (j, j + hd/2) with theta = y * s^j (j < hd/4)
// or x * s^(j - hd/4) (s = base^(-4/hd)); pos2 = [n][2] (y, x)
extern "C" __global__ void vit_rope(float* qkv, const int* pos2, int nh, int hd, float base) {
    int t = blockIdx.x;
    int half = hd / 2, q4 = hd / 4;
    float py = (float)pos2[2 * t], px = (float)pos2[2 * t + 1];
    for (int i = threadIdx.x; i < 2 * nh * half; i += blockDim.x) {
        int which = i / (nh * half), rem = i % (nh * half), h = rem / half, j = rem % half;
        float p = j < q4 ? py : px;
        int jj = j < q4 ? j : j - q4;
        float theta = p * powf(base, -2.f * (float)jj / (float)half);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        float* v = qkv + ((size_t)t * 3 + which) * nh * hd + h * hd;
        float a = v[j], b = v[j + half];
        v[j] = a * cs - b * sn;
        v[j + half] = a * sn + b * cs;
    }
}

// non-causal attention over the fused qkv rows, head dim <= 80: block = (head, 32 queries), 256 threads;
// thread = (query r = tid / 8, lane-in-group c = tid % 8): scores for keys c, c+8, .. of a 32-key tile, output dims c, c+8, ..
#define VA_QT 32
#define VA_KT 32
#define VA_HD 80
extern "C" __global__ void __launch_bounds__(256) vit_attn(const float* qkv, float* out, int n, int nh, int hd, float scale) {
    __shared__ float Qs[VA_QT][VA_HD + 1];
    __shared__ float Ks[VA_KT][VA_HD + 1];
    __shared__ float Vs[VA_KT][VA_HD + 1];
    int h = blockIdx.x, q0 = blockIdx.y * VA_QT;
    int tid = threadIdx.x, r = tid >> 3, c = tid & 7;
    const size_t rs = (size_t)3 * nh * hd;
    for (int i = tid; i < VA_QT * hd; i += 256) {
        int rr = i / hd, d = i % hd;
        Qs[rr][d] = q0 + rr < n ? qkv[(size_t)(q0 + rr) * rs + h * hd + d] * scale : 0.f;
    }
    float o[VA_HD / 8];
#pragma unroll
    for (int j = 0; j < VA_HD / 8; ++j) o[j] = 0.f;
    float m = -1e30f, l = 0.f;
    for (int k0 = 0; k0 < n; k0 += VA_KT) {
        __syncthreads();
        for (int i = tid; i < VA_KT * hd; i += 256) {
            int kk = i / hd, d = i % hd;
            bool ok = k0 + kk < n;
            Ks[kk][d] = ok ? qkv[(size_t)(k0 + kk) * rs + nh * hd + h * hd + d] : 0.f;
            Vs[kk][d] = ok ? qkv[(size_t)(k0 + kk) * rs + 2 * nh * hd + h * hd + d] : 0.f;
        }
        __syncthreads();
        float sc[VA_KT / 8];
        float mx = -1e30f;
#pragma unroll
        for (int j = 0; j < VA_KT / 8; ++j) {
            int kk = c + 8 * j;
            float a = 0.f;
            for (int d = 0; d < hd; ++d) a += Qs[r][d] * Ks[kk][d];
            sc[j] = k0 + kk < n ? a : -1e30f;
            mx = fmaxf(mx, sc[j]);
        }
        for (int x = 4; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, x));
        float mn = fmaxf(m, mx);
        float al = __expf(m - mn), sum = 0.f;
#pragma unroll
        for (int j = 0; j < VA_KT / 8; ++j) { sc[j] = sc[j] > -1e29f ? __expf(sc[j] - mn) : 0.f; sum += sc[j]; }
        for (int x = 4; x > 0; x >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, x);
        l = l * al + sum;
        m = mn;
#pragma unroll
        for (int j = 0; j < VA_HD / 8; ++j) o[j] *= al;
        // o[d] += sum_k p_k v[k][d]: p of key kk lives in lane (kk % 8) of the group, slot kk / 8
#pragma unroll
        for (int j = 0; j < VA_KT / 8; ++j) {
#pragma unroll
            for (int src = 0; src < 8; ++src) {
                float p = __shfl_sync(0xffffffff, sc[j], ((tid & 31) & ~7) + src);
                int kk = src + 8 * j;
#pragma unroll
                for (int jj = 0; jj < VA_HD / 8; ++jj) {
                    int d = c + 8 * jj;
                    if (d < hd) o[jj] += p * Vs[kk][d];
                }
            }
        }
    }
    if (q0 + r < n) {
#pragma unroll
        for (int jj = 0; jj < VA_HD / 8; ++jj) {
            int d = c + 8 * jj;
            if (d < hd) out[(size_t)(q0 + r) * nh * hd + h * hd + d] = o[jj] / l;
        }
    }
}

// ViT attention on tensor cores (f16 in, f32 accumulate), non-causal. Block = (head, 64 queries), 4 warps x 16 queries;
// head dim <= 80 (zero padded to 80 for QK^T), key tiles of 32 (K row-major, V transposed in shared memory)
#define VM_D 80
#define VM_S 88     // f16 stride of Q / K rows (176 bytes: 16-byte aligned, conflict-free fragment loads)
#define VM_VS 40    // f16 stride of the transposed V tile
extern "C" __global__ void __launch_bounds__(128) vit_attn_mma(const float* qkv, float* out, int n, int nh, int hd, float scale) {
    __shared__ __align__(16) unsigned short Qs[64 * VM_S];
    __shared__ __align__(16) unsigned short Ks[32 * VM_S];
    __shared__ __align__(16) unsigned short Vt[VM_D * VM_VS];
    const uint32_t* Q32 = (const uint32_t*)Qs;
    const uint32_t* K32 = (const uint32_t*)Ks;
    const uint32_t* V32 = (const uint32_t*)Vt;
    int h = blockIdx.x, q0 = blockIdx.y * 64;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c4 = lane & 3;
    const size_t rs = (size_t)3 * nh * hd;
    for (int i = tid; i < 64 * VM_D / 2; i += 128) {
        int r = i / (VM_D / 2), d = 2 * (i % (VM_D / 2));
        float a = 0.f, b = 0.f;
        if (q0 + r < n && d < hd) {
            const float* src = qkv + (size_t)(q0 + r) * rs + h * hd + d;
            a = src[0] * scale;
            b = d + 1 < hd ? src[1] * scale : 0.f;
        }
        *(uint32_t*)(Qs + r * VM_S + d) = pack_h2(a, b);
    }
    float o[VM_D / 8][4];
#pragma unroll
    for (int i = 0; i < VM_D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float mr[2] = {-1e30f, -1e30f}, lr[2] = {0.f, 0.f};
    int ra = warp * 16 + (lane >> 2), rb = ra + 8;
    for (int k0 = 0; k0 < n; k0 += 32) {
        __syncthreads();
        for (int i = tid; i < 32 * VM_D / 2; i += 128) {          // K: lanes along the dims
            int j = i / (VM_D / 2), d = 2 * (i % (VM_D / 2));
            float a = 0.f, b = 0.f;
            if (k0 + j < n && d < hd) {
                const float* src = qkv + (size_t)(k0 + j) * rs + nh * hd + h * hd + d;
                a = src[0];
                b = d + 1 < hd ? src[1] : 0.f;
            }
            *(uint32_t*)(Ks + j * VM_S + d) = pack_h2(a, b);
        }
        for (int i = tid; i < 32 * VM_D; i += 128) {              // V transposed: lanes along the keys
            int j = i & 31, d = i >> 5;
            float v = (k0 + j < n && d < hd) ? qkv[(size_t)(k0 + j) * rs + 2 * nh * hd + h * hd + d] : 0.f;
            Vt[d * VM_VS + j] = f2h(v);
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < VM_D / 16; ++ks) {
            uint32_t a[4];
            a[0] = Q32[ra * (VM_S / 2) + ks * 8 + c4];
            a[1] = Q32[rb * (VM_S / 2) + ks * 8 + c4];
            a[2] = Q32[ra * (VM_S / 2) + ks * 8 + c4 + 4];
            a[3] = Q32[rb * (VM_S / 2) + ks * 8 + c4 + 4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* kr = K32 + (8 * nt + (lane >> 2)) * (VM_S / 2) + ks * 8 + c4;
                mma_f16(sc[nt], a, kr[0], kr[4]);
            }
        }
        float mx[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int p = k0 + 8 * nt + 2 * c4 + (c & 1);
                sc[nt][c] = p < n ? sc[nt][c] : -1e30f;
                mx[c >> 1] = fmaxf(mx[c >> 1], sc[nt][c]);
            }
        float al[2], sum[2] = {0.f, 0.f};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffff, mx[hh], 1));
            mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffff, mx[hh], 2));
            float mn = fmaxf(mr[hh], mx[hh]);
            al[hh] = __expf(mr[hh] - mn);
            mr[hh] = mn;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float e = sc[nt][c] > -1e29f ? __expf(sc[nt][c] - mr[c >> 1]) : 0.f;
                sc[nt][c] = e;
                sum[c >> 1] += e;
            }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            sum[hh] += __shfl_xor_sync(0xffffffff, sum[hh], 1);
            sum[hh] += __shfl_xor_sync(0xffffffff, sum[hh], 2);
            lr[hh] = lr[hh] * al[hh] + sum[hh];
        }
#pragma unroll
        for (int i = 0; i < VM_D / 8; ++i) { o[i][0] *= al[0]; o[i][1] *= al[0]; o[i][2] *= al[1]; o[i][3] *= al[1]; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t a[4];
            a[0] = pack_h2(sc[2 * j][0], sc[2 * j][1]);
            a[1] = pack_h2(sc[2 * j][2], sc[2 * j][3]);
            a[2] = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            a[3] = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
            for (int nt = 0; nt < VM_D / 8; ++nt) {
                const uint32_t* vr = V32 + (8 * nt + (lane >> 2)) * (VM_VS / 2) + j * 8 + c4;
                mma_f16(o[nt], a, vr[0], vr[4]);
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < VM_D / 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int r = q0 + (c < 2 ? ra : rb);
            int d = 8 * nt + 2 * c4 + (c & 1);
            if (r < n && d < hd) out[(size_t)r * nh * hd + h * hd + d] = o[nt][c] / lr[c >> 1];
        }
}

// K / V of the fused qkv rows -> f16, per head: K [h][n][VM_S] (dims padded with zeros), V transposed [h][VM_D][npad]
extern "C" __global__ void vit_kv_prep(const float* qkv, unsigned short* Kh, unsigned short* Vt, int n, int npad, int nh, int hd) {
    int t = blockIdx.x, h = blockIdx.y;
    const float* row = qkv + (size_t)t * 3 * nh * hd;
    for (int d = threadIdx.x; d < VM_S; d += blockDim.x) {
        float k = (t < n && d < hd) ? row[nh * hd + h * hd + d] : 0.f;
        Kh[((size_t)h * npad + t) * VM_S + d] = f2h(k);
        if (d < VM_D) {
            float v = (t < n && d < hd) ? row[2 * nh * hd + h * hd + d] : 0.f;
            Vt[((size_t)h * VM_D + d) * npad + t] = f2h(v);
        }
    }
}

// like vit_attn_mma, but 128 queries per block (8 warps) and K / V tiles copied (16-byte loads) from the f16 layouts
extern "C" __global__ void __launch_bounds__(256) vit_attn_mma2(const float* qkv, const unsigned short* Kh, const unsigned short* Vg, float* out,
                                                                int n, int npad, int nh, int hd, float scale) {
    __shared__ __align__(16) unsigned short Qs[128 * VM_S];
    __shared__ __align__(16) unsigned short Ks[32 * VM_S];
    __shared__ __align__(16) unsigned short Vt[VM_D * VM_VS];
    const uint32_t* Q32 = (const uint32_t*)Qs;
    const uint32_t* K32 = (const uint32_t*)Ks;
    const uint32_t* V32 = (const uint32_t*)Vt;
    int h = blockIdx.x, q0 = blockIdx.y * 128;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c4 = lane & 3;
    const size_t rs = (size_t)3 * nh * hd;
    for (int i = tid; i < 128 * VM_D / 2; i += 256) {
        int r = i / (VM_D / 2), d = 2 * (i % (VM_D / 2));
        float a = 0.f, b = 0.f;
        if (q0 + r < n && d < hd) {
            const float* src = qkv + (size_t)(q0 + r) * rs + h * hd + d;
            a = src[0] * scale;
            b = d + 1 < hd ? src[1] * scale : 0.f;
        }
        *(uint32_t*)(Qs + r * VM_S + d) = pack_h2(a, b);
    }
    float o[VM_D / 8][4];
#pragma unroll
    for (int i = 0; i < VM_D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float mr[2] = {-1e30f, -1e30f}, lr[2] = {0.f, 0.f};
    int ra = warp * 16 + (lane >> 2), rb = ra + 8;
    const unsigned short* Kb = Kh + (size_t)h * npad * VM_S;
    const unsigned short* Vb = Vg + (size_t)h * VM_D * npad;
    for (int k0 = 0; k0 < n; k0 += 32) {
        __syncthreads();
        for (int i = tid; i < 32 * VM_S / 8; i += 256)            // K tile: 32 rows x 176 bytes
            ((uint4*)Ks)[i] = ((const uint4*)(Kb + (size_t)k0 * VM_S))[i];
        for (int i = tid; i < VM_D * 4; i += 256) {               // V tile: 80 rows x 32 keys (64 bytes)
            int d = i >> 2, c = i & 3;
            *(uint4*)(Vt + d * VM_VS + 8 * c) = *(const uint4*)(Vb + (size_t)d * npad + k0 + 8 * c);
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < VM_D / 16; ++ks) {
            uint32_t a[4];
            a[0] = Q32[ra * (VM_S / 2) + ks * 8 + c4];
            a[1] = Q32[rb * (VM_S / 2) + ks * 8 + c4];
            a[2] = Q32[ra * (VM_S / 2) + ks * 8 + c4 + 4];
            a[3] = Q32[rb * (VM_S / 2) + ks * 8 + c4 + 4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* kr = K32 + (8 * nt + (lane >> 2)) * (VM_S / 2) + ks * 8 + c4;
                mma_f16(sc[nt], a, kr[0], kr[4]);
            }
        }
        float mx[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int p = k0 + 8 * nt + 2 * c4 + (c & 1);
                sc[nt][c] = p < n ? sc[nt][c] : -1e30f;
                mx[c >> 1] = fmaxf(mx[c >> 1], sc[nt][c]);
            }
        float al[2], sum[2] = {0.f, 0.f};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffff, mx[hh], 1));
            mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffff, mx[hh], 2));
            float mn = fmaxf(mr[hh], mx[hh]);
            al[hh] = __expf(mr[hh] - mn);
            mr[hh] = mn;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float e = sc[nt][c] > -1e29f ? __expf(sc[nt][c] - mr[c >> 1]) : 0.f;
                sc[nt][c] = e;
                sum[c >> 1] += e;
            }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            sum[hh] += __shfl_xor_sync(0xffffffff, sum[hh], 1);
            sum[hh] += __shfl_xor_sync(0xffffffff, sum[hh], 2);
            lr[hh] = lr[hh] * al[hh] + sum[hh];
        }
#pragma unroll
        for (int i = 0; i < VM_D / 8; ++i) { o[i][0] *= al[0]; o[i][1] *= al[0]; o[i][2] *= al[1]; o[i][3] *= al[1]; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t a[4];
            a[0] = pack_h2(sc[2 * j][0], sc[2 * j][1]);
            a[1] = pack_h2(sc[2 * j][2], sc[2 * j][3]);
            a[2] = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            a[3] = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
            for (int nt = 0; nt < VM_D / 8; ++nt) {
                const uint32_t* vr = V32 + (8 * nt + (lane >> 2)) * (VM_VS / 2) + j * 8 + c4;
                mma_f16(o[nt], a, vr[0], vr[4]);
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < VM_D / 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int r = q0 + (c < 2 ? ra : rb);
            int d = 8 * nt + 2 * c4 + (c & 1);
            if (r < n && d < hd) out[(size_t)r * nh * hd + h * hd + d] = o[nt][c] / lr[c >> 1];
        }
}

// ===================================================================================== batched small matvecs
// one warp per (row, token)
extern "C" __global__ void mv_bf16_b(const uint16_t* W, int rows, int cols, const float* x, float* y, int n) {
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (wid >= rows * n) return;
    int row = wid % rows, t = wid / rows;
    const uint16_t* wr = W + (size_t)row * cols;
    const float* xr = x + (size_t)t * cols;
    float a = 0.f;
    for (int c = lane * 2; c < cols; c += 64) {
        uint32_t w2 = *(const uint32_t*)(wr + c);
        a += __uint_as_float(w2 << 16) * xr[c] + __uint_as_float(w2 & 0xffff0000u) * xr[c + 1];
    }
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
    if (lane == 0) y[(size_t)t * rows + row] = a;
}

// ===================================================================================== flash attention (prompt)
// block = (kv head, FA_BQ query tokens) x all query heads of that kv head (GQA group); 256 threads = 8 warps.
// K/V tiles of FA_BK positions in shared memory (rows padded to HD+1 floats), online softmax per query row.
// Thread tid owns output column tid (HD = 256) of every query row. out = softmax(q k^T * scale) v * sigmoid(gate)
#define FA_BQ 8
#define FA_BK 32
#define FA_HD 256
#define FA_G 6          // query heads per kv head
#define FA_R (FA_BQ * FA_G)
template <int Q> __device__ __forceinline__ void attn_flash_t(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out,
                                                           int nh, int nkv, int n, int pos0, float scale) {
    extern __shared__ float fsm[];
    float* Qs = fsm;                               // [R][HD]
    float* Ks = Qs + FA_R * FA_HD;                 // [BK][HD+1]  (also V)
    float* Ps = Ks + FA_BK * (FA_HD + 1);          // [R][BK]
    float* mrow = Ps + FA_R * FA_BK;               // [R]
    float* lrow = mrow + FA_R;                     // [R]
    float* alpha = lrow + FA_R;                    // [R]
    int kvh = blockIdx.x, t0 = blockIdx.y * FA_BQ;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // load Q rows: r = qt * G + hg  (query token t0+qt, head kvh*G + hg)
    for (int i = tid; i < FA_R * FA_HD; i += 256) {
        int r = i / FA_HD, d = i % FA_HD;
        int qt = r / FA_G, hg = r % FA_G;
        int t = t0 + qt;
        Qs[i] = t < n ? q[((size_t)t * nh + kvh * FA_G + hg) * FA_HD + d] * scale : 0.f;
    }
    if (tid < FA_R) { mrow[tid] = -1e30f; lrow[tid] = 0.f; }
    float o[FA_R];
#pragma unroll
    for (int r = 0; r < FA_R; ++r) o[r] = 0.f;
    int tmax = min(n - 1, t0 + FA_BQ - 1);
    int kend = pos0 + tmax + 1;                    // keys 0..kend-1 are needed
    __syncthreads();
    for (int k0 = 0; k0 < kend; k0 += FA_BK) {
        // K tile
        for (int i = tid; i < FA_BK * FA_HD / 4; i += 256) {
            int j = i / (FA_HD / 4), d = 4 * (i % (FA_HD / 4));
            int p = k0 + j;
            float o4[4] = {0.f, 0.f, 0.f, 0.f};
            if (p < kend) KV<Q>::load4(kc + ((size_t)p * nkv + kvh) * KV<Q>::RB, d, o4);
            float* dst = Ks + j * (FA_HD + 1) + d;
            dst[0] = o4[0]; dst[1] = o4[1]; dst[2] = o4[2]; dst[3] = o4[3];
        }
        __syncthreads();
        // scores: warp w -> rows 6w..6w+5, lane -> key
        {
            float s[FA_G];
#pragma unroll
            for (int i = 0; i < FA_G; ++i) s[i] = 0.f;
            const float* kr = Ks + lane * (FA_HD + 1);
            const float* qr = Qs + warp * FA_G * FA_HD;
#pragma unroll 4
            for (int d = 0; d < FA_HD; ++d) {
                float kv = kr[d];
#pragma unroll
                for (int i = 0; i < FA_G; ++i) s[i] += qr[i * FA_HD + d] * kv;
            }
#pragma unroll
            for (int i = 0; i < FA_G; ++i) {
                int r = warp * FA_G + i;
                int qt = r / FA_G;
                int p = k0 + lane;
                bool ok = (p < kend) && (p <= pos0 + t0 + qt) && (t0 + qt < n);
                Ps[r * FA_BK + lane] = ok ? s[i] : -1e30f;
            }
        }
        __syncthreads();
        // online softmax update per row (warp w handles rows w, w+8, ...)
        for (int r = warp; r < FA_R; r += 8) {
            float v = Ps[r * FA_BK + lane];
            float mx = v;
            for (int o2 = 16; o2 > 0; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o2));
            float mold = mrow[r], mnew = fmaxf(mold, mx);
            float e = v > -1e29f ? __expf(v - mnew) : 0.f;
            float sum = e;
            for (int o2 = 16; o2 > 0; o2 >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o2);
            Ps[r * FA_BK + lane] = e;
            __syncwarp();
            if (lane == 0) {
                float a = __expf(mold - mnew);
                alpha[r] = a;
                lrow[r] = lrow[r] * a + sum;
                mrow[r] = mnew;
            }
        }
        __syncthreads();
        // V tile (reuse Ks)
        for (int i = tid; i < FA_BK * FA_HD / 4; i += 256) {
            int j = i / (FA_HD / 4), d = 4 * (i % (FA_HD / 4));
            int p = k0 + j;
            float o4[4] = {0.f, 0.f, 0.f, 0.f};
            if (p < kend) KV<Q>::load4(vc + ((size_t)p * nkv + kvh) * KV<Q>::RB, d, o4);
            float* dst = Ks + j * (FA_HD + 1) + d;
            dst[0] = o4[0]; dst[1] = o4[1]; dst[2] = o4[2]; dst[3] = o4[3];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < FA_R; ++r) o[r] *= alpha[r];
        for (int j = 0; j < FA_BK; ++j) {
            float v = Ks[j * (FA_HD + 1) + tid];
#pragma unroll
            for (int r = 0; r < FA_R; ++r) o[r] += Ps[r * FA_BK + j] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < FA_R; ++r) {
        int qt = r / FA_G, hg = r % FA_G;
        int t = t0 + qt;
        if (t < n) {
            size_t idx = ((size_t)t * nh + kvh * FA_G + hg) * FA_HD + tid;
            float gg = gate[idx];
            out[idx] = o[r] / lrow[r] / (1.f + __expf(-gg));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) attn_flash_f16(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out,
        int nh, int nkv, int n, int pos0, float scale) { attn_flash_t<0>(q, kc, vc, gate, out, nh, nkv, n, pos0, scale); }
extern "C" __global__ void __launch_bounds__(256) attn_flash_q8(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out,
        int nh, int nkv, int n, int pos0, float scale) { attn_flash_t<1>(q, kc, vc, gate, out, nh, nkv, n, pos0, scale); }

// ===================================================================================== tensor-core flash attention
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) { return (uint32_t)f2h(a) | ((uint32_t)f2h(b) << 16); }

// Prefill attention, FA2 style on tensor cores. Block = (kv head, 16 query tokens) x all G heads of that kv head
// -> 16*G rows, one warp per 16 rows. Q (f16, pre-scaled) in shared memory, K tile [32 pos][256] and V tile
// transposed [256][32] in shared memory (f16, dequantized from the cache), S and O accumulators in registers.
#define FM_BQ 16
#define FM_BK 32
#define FM_QS 264      // f16 row stride of Q / K tiles (528 bytes: 16-byte aligned, conflict-free fragment loads)
#define FM_VS 40       // f16 row stride of the transposed V tile
template <int Q, int G, int BQ> __device__ __forceinline__ void attn_mma_t(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out,
                                                                  int nh, int nkv, int n, int pos0, float scale) {
    constexpr int R = BQ * G, NT = 2 * R;
    extern __shared__ __align__(16) unsigned short fms[];
    unsigned short* Qs = fms;                      // [R][QS]
    unsigned short* Ks = Qs + R * FM_QS;           // [BK][QS]
    unsigned short* Vt = Ks + FM_BK * FM_QS;       // [256][VS]
    const uint32_t* Q32 = (const uint32_t*)Qs;
    const uint32_t* K32 = (const uint32_t*)Ks;
    const uint32_t* V32 = (const uint32_t*)Vt;
    int kvh = blockIdx.x, t0 = blockIdx.y * BQ;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < R * 64; i += NT) {
        int r = i >> 6, d4 = (i & 63) * 4;
        int tt = t0 + r / G, hg = r % G;
        float4 v = tt < n ? *(const float4*)(q + ((size_t)tt * nh + kvh * G + hg) * 256 + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 w; w.x = pack_h2(v.x * scale, v.y * scale); w.y = pack_h2(v.z * scale, v.w * scale);
        *(uint2*)(Qs + r * FM_QS + d4) = w;
    }
    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mr[2] = {-1e30f, -1e30f}, lr[2] = {0.f, 0.f};
    int ra = warp * 16 + (lane >> 2), rb = ra + 8;
    int lim[2] = {pos0 + t0 + ra / G, pos0 + t0 + rb / G};     // last key each row may see
    int tmax = min(n - 1, t0 + BQ - 1);
    int kend = pos0 + tmax + 1;
    const size_t rs = (size_t)nkv * KV<Q>::RB;
    const int c4 = lane & 3;
    __syncthreads();
    for (int k0 = 0; k0 < kend; k0 += FM_BK) {
        for (int i = tid; i < FM_BK * 32; i += NT) {
            // K: lanes along a row (coalesced reads, 16-byte smem stores)
            {
                int j = i >> 5, g8 = i & 31;
                int p = k0 + j;
                float f[8];
                if (p < kend) KV<Q>::load8(kc + (size_t)p * rs + kvh * KV<Q>::RB, g8, f);
                else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[e] = 0.f;
                }
                uint4 w; w.x = pack_h2(f[0], f[1]); w.y = pack_h2(f[2], f[3]); w.z = pack_h2(f[4], f[5]); w.w = pack_h2(f[6], f[7]);
                *(uint4*)(Ks + j * FM_QS + 8 * g8) = w;
            }
            // V (stored transposed): lanes along the positions, so the 2-byte stores of a warp hit distinct banks
            {
                int j = i & 31, g8 = i >> 5;
                int p = k0 + j;
                float v[8];
                if (p < kend) KV<Q>::load8(vc + (size_t)p * rs + kvh * KV<Q>::RB, g8, v);
                else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) v[e] = 0.f;
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) Vt[(8 * g8 + e) * FM_VS + j] = f2h(v[e]);
            }
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { sc[i][0] = 0.f; sc[i][1] = 0.f; sc[i][2] = 0.f; sc[i][3] = 0.f; }
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            uint32_t a[4];
            a[0] = Q32[ra * (FM_QS / 2) + ks * 8 + c4];
            a[1] = Q32[rb * (FM_QS / 2) + ks * 8 + c4];
            a[2] = Q32[ra * (FM_QS / 2) + ks * 8 + c4 + 4];
            a[3] = Q32[rb * (FM_QS / 2) + ks * 8 + c4 + 4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* kr = K32 + (8 * nt + (lane >> 2)) * (FM_QS / 2) + ks * 8 + c4;
                mma_f16(sc[nt], a, kr[0], kr[4]);
            }
        }
        // mask, online softmax (rows ra: c 0,1 / rb: c 2,3)
        float mx[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int p = k0 + 8 * nt + 2 * c4 + (c & 1);
                int h = c >> 1;
                bool ok = p < kend && p <= lim[h];
                sc[nt][c] = ok ? sc[nt][c] : -1e30f;
                mx[h] = fmaxf(mx[h], sc[nt][c]);
            }
        float al[2], sum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
            float mn = fmaxf(mr[h], mx[h]);
            al[h] = __expf(mr[h] - mn);
            mr[h] = mn;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int h = c >> 1;
                float e = sc[nt][c] > -1e29f ? __expf(sc[nt][c] - mr[h]) : 0.f;
                sc[nt][c] = e;
                sum[h] += e;
            }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 1);
            sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 2);
            lr[h] = lr[h] * al[h] + sum[h];
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) { o[i][0] *= al[0]; o[i][1] *= al[0]; o[i][2] *= al[1]; o[i][3] *= al[1]; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t a[4];
            a[0] = pack_h2(sc[2 * j][0], sc[2 * j][1]);
            a[1] = pack_h2(sc[2 * j][2], sc[2 * j][3]);
            a[2] = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            a[3] = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                const uint32_t* vr = V32 + (8 * nt + (lane >> 2)) * (FM_VS / 2) + j * 8 + c4;
                mma_f16(o[nt], a, vr[0], vr[4]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 32; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int r = c < 2 ? ra : rb;
            int tt = t0 + r / G;
            if (tt < n) {
                size_t idx = ((size_t)tt * nh + kvh * G + r % G) * 256 + 8 * nt + 2 * c4 + (c & 1);
                float g = gate[idx];
                out[idx] = o[nt][c] / lr[c >> 1] / (1.f + __expf(-g));
            }
        }
}
#define ATTN_MMA(QN, Q, G, BQ) extern "C" __global__ void __launch_bounds__(2 * G * BQ) attn_mma_##QN##_g##G(const float* q, const uint8_t* kc, const uint8_t* vc, \
    const float* gate, float* out, int nh, int nkv, int n, int pos0, float scale) { attn_mma_t<Q, G, BQ>(q, kc, vc, gate, out, nh, nkv, n, pos0, scale); }
ATTN_MMA(f16, 0, 4, 16) ATTN_MMA(f16, 0, 6, 16) ATTN_MMA(f16, 0, 8, 8)
ATTN_MMA(q8, 1, 4, 16) ATTN_MMA(q8, 1, 6, 16) ATTN_MMA(q8, 1, 8, 8)

// ===================================================================================== fused element-wise + quantize
// quantize a 256-value block held as 8 values per lane: Q8K (one scale) or 8 x Q8 (scale per 32 = 4 lanes)
__device__ __forceinline__ void quant_lane8(const float* v, int lane, Q8K* qk, Q8* q8, int blk) {
    if (qk) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        int qi[8], s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * id); s += qi[i]; }
        Q8K& b = qk[blk];
        b.qs[2 * lane] = (qi[0] & 255) | ((qi[1] & 255) << 8) | ((qi[2] & 255) << 16) | ((qi[3] & 255) << 24);
        b.qs[2 * lane + 1] = (qi[4] & 255) | ((qi[5] & 255) << 8) | ((qi[6] & 255) << 16) | ((qi[7] & 255) << 24);
        int s16 = s + __shfl_xor_sync(0xffffffff, s, 1);
        if ((lane & 1) == 0) b.bs[lane >> 1] = (short)s16;
        if (lane == 0) b.d = d;
    } else {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
        float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        int qi[8], s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * id); s += qi[i]; }
        s += __shfl_xor_sync(0xffffffff, s, 1);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        Q8& b = q8[blk * 8 + (lane >> 2)];
        b.qs[2 * (lane & 3)] = (qi[0] & 255) | ((qi[1] & 255) << 8) | ((qi[2] & 255) << 16) | ((qi[3] & 255) << 24);
        b.qs[2 * (lane & 3) + 1] = (qi[4] & 255) | ((qi[5] & 255) << 8) | ((qi[6] & 255) << 16) | ((qi[7] & 255) << 24);
        if ((lane & 3) == 0) { b.d = d; b.s = d * (float)s; }
    }
}

// per row (one block of 256 threads): x += mix (if mix); h = RMSNorm(x) * w; quantize h (q8k ? Q8K : Q8)
extern "C" __global__ void add_rms_q(float* x, const float* mix, const float* w, float* h, void* q, int d, float eps, int q8k) {
    extern __shared__ float hs[];
    __shared__ float sh[32];
    float* xr = x + (size_t)blockIdx.x * d;
    const float* mr = mix ? mix + (size_t)blockIdx.x * d : 0;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = xr[i];
        if (mr) { v += mr[i]; xr[i] = v; }
        hs[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    float s = rsqrtf(ss / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = hs[i] * s * w[i];
        hs[i] = v;
        if (h) h[(size_t)blockIdx.x * d + i] = v;
    }
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nblk = d / 256;
    for (int b = warp; b < nblk; b += blockDim.x >> 5) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = hs[b * 256 + lane * 8 + i];
        quant_lane8(v, lane, q8k ? (Q8K*)q : 0, q8k ? 0 : (Q8*)q, blockIdx.x * nblk + b);
    }
}

// g = silu(g) * u, quantized (warp per 256 values); count = n * F
extern "C" __global__ void silu_mul_q(const float* g, const float* u, void* q, int count, int q8k) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 256 >= count) return;
    float v[8];
    const float* gp = g + (size_t)blk * 256 + lane * 8;
    const float* up = u + (size_t)blk * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) { float a = gp[i]; v[i] = a / (1.f + __expf(-a)) * up[i]; }
    quant_lane8(v, lane, q8k ? (Q8K*)q : 0, q8k ? 0 : (Q8*)q, blk);
}

// RMSNorm(o) * w * silu(z) per head, then quantized (one warp per head of 128 values... d = 128)
extern "C" __global__ void gated_norm_q(float* o, const float* z, const float* w, void* q, int nrows, float eps, int q8k, int sig) {
    // two heads (256 values) per warp: lanes 0-15 head 2b, 16-31 head 2b+1
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 2 >= nrows) return;
    float* r = o + (size_t)blk * 256 + lane * 8;
    const float* zr = z + (size_t)blk * 256 + lane * 8;
    float v[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = r[i]; ss += v[i] * v[i]; }
    for (int o2 = 8; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);   // within 16 lanes
    float s = rsqrtf(ss / 128.f + eps);
    int base = (lane & 15) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) { float zz = zr[i]; v[i] = v[i] * s * w[base + i] * ((sig ? 1.f : zz) / (1.f + __expf(-zz))); }
    quant_lane8(v, lane, q8k ? (Q8K*)q : 0, q8k ? 0 : (Q8*)q, blk);
}

// gated delta net, one warp per (value head, 32 state columns): columns of the state are independent
extern "C" __global__ void delta_net32(const float* conv, float* o, float* S, const float* alpha, const float* beta,
                                       const float* dt_bias, const float* a_log, int n, int ch, int kh, int vh, float eps,
                                       float* snap, int t_snap) {
    __shared__ float qsh[4][KDIM], ksh[4][KDIM];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + w;
    int groups = KDIM / 32;
    int hv = gid / groups, cg = gid % groups;
    if (hv >= vh) return;
    int khi = hv % kh;
    int j = cg * 32 + lane;
    float* Sh = S + (size_t)hv * KDIM * KDIM;
    float s[KDIM];
#pragma unroll
    for (int i = 0; i < KDIM; ++i) s[i] = Sh[i * KDIM + j];
    float scale = rsqrtf((float)KDIM);
    for (int t = 0; t < n; ++t) {
        const float* row = conv + (size_t)t * ch;
        float qv[KDIM / 32], kv[KDIM / 32], qn = 0.f, kn = 0.f;
#pragma unroll
        for (int i = 0; i < KDIM / 32; ++i) {
            qv[i] = row[khi * KDIM + i * 32 + lane];
            kv[i] = row[(kh + khi) * KDIM + i * 32 + lane];
            qn += qv[i] * qv[i]; kn += kv[i] * kv[i];
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) { qn += __shfl_xor_sync(0xffffffff, qn, o2); kn += __shfl_xor_sync(0xffffffff, kn, o2); }
        float qs = scale / fmaxf(sqrtf(qn), eps), ks = 1.f / fmaxf(sqrtf(kn), eps);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < KDIM / 32; ++i) { qsh[w][i * 32 + lane] = qv[i] * qs; ksh[w][i * 32 + lane] = kv[i] * ks; }
        __syncwarp();
        float v = row[2 * kh * KDIM + hv * KDIM + j];
        float g = alpha[t * vh + hv] + dt_bias[hv];
        g = (g > 20.f ? g : log1pf(__expf(g))) * a_log[hv];
        float decay = __expf(g);
        float b = 1.f / (1.f + __expf(-beta[t * vh + hv]));
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < KDIM; ++i) acc += s[i] * ksh[w][i];
        float d = (v - acc * decay) * b;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < KDIM; ++i) { s[i] = s[i] * decay + ksh[w][i] * d; out += s[i] * qsh[w][i]; }
        o[((size_t)t * vh + hv) * KDIM + j] = out;
        if (snap && t < t_snap) {   // state after token t -> slot t (speculative decoding rollback), t_snap = slots
            float* Sn = snap + (size_t)t * vh * KDIM * KDIM + (size_t)hv * KDIM * KDIM;
#pragma unroll
            for (int i = 0; i < KDIM; ++i) Sn[i * KDIM + j] = s[i];
        }
    }
#pragma unroll
    for (int i = 0; i < KDIM; ++i) Sh[i * KDIM + j] = s[i];
}

// [e | h] -> RMSNorm each half with its own weight, concatenated (MTP input); one block per row
extern "C" __global__ void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float* out, int d, float eps) {
    __shared__ float sh[32];
    const float* er = e + (size_t)blockIdx.x * d;
    const float* hr = h + (size_t)blockIdx.x * d;
    float* o = out + (size_t)blockIdx.x * 2 * d;
    float se = 0.f, shh = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { se += er[i] * er[i]; shh += hr[i] * hr[i]; }
    se = block_sum(se, sh);
    __syncthreads();
    shh = block_sum(shh, sh);
    float ie = rsqrtf(se / d + eps), ih = rsqrtf(shh / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) { o[i] = er[i] * ie * we[i]; o[d + i] = hr[i] * ih * wh[i]; }
}

// small BF16 matrix (rows <= 64) times n tokens: block = 16 tokens x all rows, k-chunks of 128 staged in smem
extern "C" __global__ void mv_bf16_t(const uint16_t* W, int rows, int cols, const float* x, float* y, int n) {
    __shared__ float xs[16][129];
    __shared__ float ws[64][129];
    int t0 = blockIdx.x * 16;
    int tid = threadIdx.x;
    float acc[4] = {0, 0, 0, 0};
    for (int c0 = 0; c0 < cols; c0 += 128) {
        __syncthreads();
        for (int i = tid; i < 16 * 128; i += 256) {
            int t = i >> 7, c = i & 127;
            xs[t][c] = (t0 + t < n) ? x[(size_t)(t0 + t) * cols + c0 + c] : 0.f;
        }
        for (int i = tid; i < rows * 128; i += 256) {
            int r = i >> 7, c = i & 127;
            ws[r][c] = __uint_as_float((uint32_t)W[(size_t)r * cols + c0 + c] << 16);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = tid + 256 * k;
            int r = idx % 64, t = idx / 64;
            if (r < rows) {
                float a = 0.f;
#pragma unroll 8
                for (int c = 0; c < 128; ++c) a += ws[r][c] * xs[t][c];
                acc[k] += a;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + 256 * k;
        int r = idx % 64, t = idx / 64;
        if (r < rows && t0 + t < n) y[(size_t)(t0 + t) * rows + r] = acc[k];
    }
}


// small BF16 matrices (rows <= 64, e.g. the 48-row DeltaNet alpha/beta projections) for many tokens:
// block = 4 tokens, warp w = rows w, w+8, ..; lane = 8 consecutive columns per 256-column chunk (x in registers)
extern "C" __global__ void __launch_bounds__(256) mv_bf16_t2(const uint16_t* W, int rows, int cols, const float* x, float* y, int n) {
    constexpr int TB = 4, RW = 8;
    int t0 = blockIdx.x * TB;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[RW][TB];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[r][t] = 0.f;
    for (int c0 = 8 * lane; c0 < cols; c0 += 256) {
        float xv[TB][8];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (t0 + t < n) {
                const float4* xp = (const float4*)(x + (size_t)(t0 + t) * cols + c0);
                float4 a = xp[0], b = xp[1];
                xv[t][0] = a.x; xv[t][1] = a.y; xv[t][2] = a.z; xv[t][3] = a.w; xv[t][4] = b.x; xv[t][5] = b.y; xv[t][6] = b.z; xv[t][7] = b.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) xv[t][e] = 0.f;
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            int row = warp + 8 * r;
            if (row < rows) {
                uint4 w = *(const uint4*)(W + (size_t)row * cols + c0);
                float wf[8];
                wf[0] = __uint_as_float(w.x << 16); wf[1] = __uint_as_float(w.x & 0xffff0000u);
                wf[2] = __uint_as_float(w.y << 16); wf[3] = __uint_as_float(w.y & 0xffff0000u);
                wf[4] = __uint_as_float(w.z << 16); wf[5] = __uint_as_float(w.z & 0xffff0000u);
                wf[6] = __uint_as_float(w.w << 16); wf[7] = __uint_as_float(w.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < TB; ++t)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r][t] += wf[e] * xv[t][e];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        int row = warp + 8 * r;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = acc[r][t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && row < rows && t0 + t < n) y[(size_t)(t0 + t) * rows + row] = v;
        }
    }
}

#define MOE_MV(name, T, BB) \
    extern "C" __global__ void __launch_bounds__(256) moe_mv_##name(const uint8_t* W, int rows_e, int nb, long long estride, const int* seg, const int* e_of, \
        const int* xmap, const Q8* x, float* y) { moe_mv_t<T, BB, 4>(W, rows_e, nb, estride, seg, e_of, xmap, x, y); }
MOE_MV(q4_k, T_Q4_K, 144)
MOE_MV(q5_k, T_Q5_K, 176)
MOE_MV(q6_k, T_Q6_K, 210)
MOE_MV(q2_k, T_Q2_K, 84)
MOE_MV(q3_k, T_Q3_K, 110)
MOE_MV(iq4_xs, T_IQ4_XS, 136)
MOE_MV(iq3_s, T_IQ3_S, 110)
MOE_MV(iq3_xxs, T_IQ3_XXS, 98)
MOE_MV(iq2_s, T_IQ2_S, 82)
MOE_MV(iq2_xs, T_IQ2_XS, 74)
MOE_MV(iq2_xxs, T_IQ2_XXS, 66)

#define MMVQ(name, T, BB) \
    extern "C" __global__ void mmvq_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq<T, BB, 8>(W, rows, nb, x, y, n); } \
    extern "C" __global__ void mmvq1_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_s<T, BB, 1>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvq2_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_s<T, BB, 2>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvq3_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_s<T, BB, 3>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvq4_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_s<T, BB, 4>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvg2_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_g<T, BB, 2>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvg3_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_g<T, BB, 3>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvg4_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_g<T, BB, 4>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvr1_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_r<T, BB, 1, MMVR_R>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvr2_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_r<T, BB, 2, MMVR_R>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvr3_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_r<T, BB, 3, MMVR_R>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvr4_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_r<T, BB, 4, MMVR_R>(W, rows, nb, x, y); }
MMVQ(iq2_xxs, T_IQ2_XXS, 66)
MMVQ(iq2_xs, T_IQ2_XS, 74)
MMVQ(iq2_s, T_IQ2_S, 82)
MMVQ(iq3_xxs, T_IQ3_XXS, 98)
MMVQ(iq3_s, T_IQ3_S, 110)
MMVQ(iq4_xs, T_IQ4_XS, 136)
MMVQ(iq1_s, T_IQ1_S, 50)
MMVQ(iq1_m, T_IQ1_M, 56)
MMVQ(q2_k, T_Q2_K, 84)
MMVQ(q3_k, T_Q3_K, 110)
MMVQ(q4_k, T_Q4_K, 144)
MMVQ(q5_k, T_Q5_K, 176)
MMVQ(q6_k, T_Q6_K, 210)

// ===================================================================================== DeepSeek-V4.1 (deepseek41_gpu.rs)
__device__ __forceinline__ float block_max(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = l < nw ? sh[l] : -3.0e38f;
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, o));
    return t;
}

// y = x * rsqrt(mean(x^2) + eps) * w (w may be null); one block per row of d values, x and y may alias
extern "C" __global__ void ds_rmsnorm(const float* x, const float* w, float* y, int d, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * d;
    float* yr = y + (size_t)blockIdx.x * d;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i] * xr[i];
    float r = rsqrtf(block_sum(s, sh) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.f);
}

// hyper-connection mixes of one sublayer from mix = fn . h (24 values) and h: pre (hc), post (hc), comb (hc x hc,
// Sinkhorn-normalised); out = [pre | post | comb]. One block of 32 threads.
extern "C" __global__ void ds_hc_mix(const float* mix, const float* h, int dh, const float* base, const float* sc, float* out,
                                     int hc, int iters, float eps, float rms_eps) {
    __shared__ float sh[32];
    __shared__ float cm[64];
    float s = 0.f;
    for (int i = threadIdx.x; i < dh; i += blockDim.x) s += h[i] * h[i];
    s = block_sum(s, sh);
    float rs = rsqrtf(s / dh + rms_eps);
    if (threadIdx.x != 0) return;
    for (int j = 0; j < hc; ++j) out[j] = 1.f / (1.f + __expf(-(mix[j] * rs * sc[0] + base[j]))) + eps;
    for (int j = 0; j < hc; ++j) out[hc + j] = 2.f / (1.f + __expf(-(mix[hc + j] * rs * sc[1] + base[hc + j])));
    for (int j = 0; j < hc; ++j) {
        float mx = -3.0e38f;
        for (int k = 0; k < hc; ++k) { cm[j * hc + k] = mix[2 * hc + j * hc + k] * rs * sc[2] + base[2 * hc + j * hc + k]; mx = fmaxf(mx, cm[j * hc + k]); }
        float t = 0.f;
        for (int k = 0; k < hc; ++k) { cm[j * hc + k] = __expf(cm[j * hc + k] - mx); t += cm[j * hc + k]; }
        for (int k = 0; k < hc; ++k) cm[j * hc + k] = cm[j * hc + k] / t + eps;
    }
    for (int it = 0; it < iters; ++it) {
        if (it > 0)
            for (int j = 0; j < hc; ++j) {
                float t = 0.f;
                for (int k = 0; k < hc; ++k) t += cm[j * hc + k];
                for (int k = 0; k < hc; ++k) cm[j * hc + k] /= t + eps;
            }
        for (int k = 0; k < hc; ++k) {
            float t = 0.f;
            for (int j = 0; j < hc; ++j) t += cm[j * hc + k];
            for (int j = 0; j < hc; ++j) cm[j * hc + k] /= t + eps;
        }
    }
    for (int i = 0; i < hc * hc; ++i) out[2 * hc + i] = cm[i];
}

// x[i] = sum_k pre[k] h[k d + i]
extern "C" __global__ void ds_hc_pre(const float* h, const float* pre, float* x, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float s = 0.f;
    for (int k = 0; k < hc; ++k) s += pre[k] * h[(size_t)k * d + i];
    x[i] = s;
}

// y[k d + i] = post[k] x[i] + sum_j comb[j hc + k] res[j d + i]   (mix = [pre | post | comb])
extern "C" __global__ void ds_hc_post(const float* x, const float* res, const float* mix, float* y, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const float* post = mix + hc;
    const float* comb = mix + 2 * hc;
    for (int k = 0; k < hc; ++k) {
        float s = post[k] * x[i];
        for (int j = 0; j < hc; ++j) s += comb[j * hc + k] * res[(size_t)j * d + i];
        y[(size_t)k * d + i] = s;
    }
}

// rotate the last 2*npair values of each of nvec vectors (stride apart) by position pos; angle = float(pos) * freq
// as in model.py, sin/cos in double precision
extern "C" __global__ void ds_rope(float* x, const float* freq, int nvec, int stride, int dim, int npair, int pos, int inverse) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nvec * npair) return;
    int v = t / npair, i = t % npair;
    float* p = x + (size_t)v * stride + dim - 2 * npair + 2 * i;
    float ang = (float)pos * freq[i];
    double s, c;
    sincos((double)ang, &s, &c);
    if (inverse) s = -s;
    double a = p[0], b = p[1];
    p[0] = (float)(a * c - b * s);
    p[1] = (float)(a * s + b * c);
}

// compressor (ratio > 1): z[d] = sum_r kv[r][d] softmax_r(score[r][d])
extern "C" __global__ void ds_comp(const float* kv, const float* sc, float* z, int hd, int ratio) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hd) return;
    float mx = -3.0e38f;
    for (int r = 0; r < ratio; ++r) mx = fmaxf(mx, sc[r * hd + d]);
    float s = 0.f, a = 0.f;
    for (int r = 0; r < ratio; ++r) { float e = __expf(sc[r * hd + d] - mx); s += e; a += e * kv[r * hd + d]; }
    z[d] = a / s;
}

// f32 -> f16 row store
extern "C" __global__ void ds_store_h(const float* x, uint16_t* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2h(x[i]);
}

// indexer score of compressed rows: score[t] = sum_h relu(q_h . k_t) w_h. rows = list of row ids (or null: 0..n-1).
// one warp per row; q (ih x id) staged in shared memory
extern "C" __global__ void ds_idx_score(const float* q, const uint16_t* k, const float* w, const int* rows, int n, int ih, int id, float* out, float wsc) {
    extern __shared__ float qs[];
    for (int i = threadIdx.x; i < ih * id; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int t = warp; t < n; t += nw) {
        int r = rows ? rows[t] : t;
        const uint16_t* kr = k + (size_t)r * id;
        float kv[4];
        for (int j = 0; j < 4; ++j) kv[j] = h2f(kr[lane + 32 * j]);
        float tot = 0.f;
        for (int h = 0; h < ih; ++h) {
            float d = 0.f;
            for (int j = 0; j < 4; ++j) d += qs[h * id + lane + 32 * j] * kv[j];
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffff, d, o);
            tot += fmaxf(d, 0.f) * w[h];
        }
        if (lane == 0) out[t] = tot * wsc;
    }
}

// sparse attention with sink, K = V: keys = the nwin window rows (f32) + the nsel selected compressed rows (f16).
// one block (256 threads) per head; o = softmax(q.K * scale, sink) V
extern "C" __global__ void ds_attn(const float* q, const float* win, int nwin, const uint16_t* ckv, const int* sel, int nsel,
                                   const float* sinks, float* o, int hd, float scale) {
    extern __shared__ float lg[];  // nwin + nsel logits
    __shared__ float sh[32];
    int h = blockIdx.x, nk = nwin + nsel;
    const float* qh = q + (size_t)h * hd;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int t = warp; t < nk; t += nw) {
        float d = 0.f;
        if (t < nwin) { const float* kr = win + (size_t)t * hd; for (int i = lane; i < hd; i += 32) d += qh[i] * kr[i]; }
        else { const uint16_t* kr = ckv + (size_t)sel[t - nwin] * hd; for (int i = lane; i < hd; i += 32) d += qh[i] * h2f(kr[i]); }
        for (int s = 16; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffff, d, s);
        if (lane == 0) lg[t] = d * scale;
    }
    __syncthreads();
    float mx = -1.0e30f;
    for (int t = threadIdx.x; t < nk; t += blockDim.x) mx = fmaxf(mx, lg[t]);
    mx = block_max(mx, sh);
    float s = 0.f;
    for (int t = threadIdx.x; t < nk; t += blockDim.x) { float e = __expf(lg[t] - mx); lg[t] = e; s += e; }
    s = block_sum(s, sh) + __expf(sinks[h] - mx);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float a = 0.f;
        for (int t = 0; t < nwin; ++t) a += lg[t] * win[(size_t)t * hd + i];
        for (int t = 0; t < nsel; ++t) a += lg[nwin + t] * h2f(ckv[(size_t)sel[t] * hd + i]);
        o[(size_t)h * hd + i] = a / s;
    }
}

// a[i] = silu(min(g, lim)) * clamp(u, -lim, lim) * wt  (lim <= 0: no clamp)
extern "C" __global__ void ds_swiglu(const float* g, const float* u, float* a, int n, float lim, float wt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.f) { gv = fminf(gv, lim); uv = fminf(fmaxf(uv, -lim), lim); }
    a[i] = gv / (1.f + __expf(-gv)) * uv * wt;
}

// y[i] (+)= x[i] * s  (several vectors: x/y strided by n)
extern "C" __global__ void ds_axpy(const float* x, float* y, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i] * s;
}

// LoRA: y += scale * B (A x); A rank x n_in, B n_out x rank (rank <= 16); one block
extern "C" __global__ void ds_lora(const float* x, const float* A, const float* B, float* y, int n_in, int n_out, int rank, float scale) {
    __shared__ float sh[32];
    __shared__ float t[16];
    for (int r = 0; r < rank; ++r) {
        float s = 0.f;
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) s += A[(size_t)r * n_in + i] * x[i];
        s = block_sum(s, sh);
        if (threadIdx.x == 0) t[r] = s;
        __syncthreads();
    }
    for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
        float a = 0.f;
        for (int r = 0; r < rank; ++r) a += B[(size_t)o * rank + r] * t[r];
        y[o] += scale * a;
    }
}


// ===================================================================================== Qwen4 (qwen4exp)
// Hyper-connections: the residual is hc streams [n][hc][d]. A mixer: xn = RMSNorm per stream * w[s];
// [lo | inject] = W_down xn / hc; gate = W_up silu(lo); x = mean_s xn * sigmoid(gate). Combine: h_s += y * 2 sigmoid(inject_s).
extern "C" __global__ void q4_hc_init(const float* x, float* h, int n, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc * d) return;
    int c = i % d, t = i / (hc * d);
    h[i] = x[(size_t)t * d + c];
}
extern "C" __global__ void q4_hc_norm(const float* h, const float* w, float* xn, int d, int hc, float eps) {
    __shared__ float sh[32];
    size_t r = blockIdx.x;
    int s = blockIdx.x % hc;
    const float* x = h + r * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float v = x[i]; ss += v * v; }
    ss = block_sum(ss, sh);
    float sc = rsqrtf(ss / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) xn[r * d + i] = x[i] * sc * w[s * d + i];
}
extern "C" __global__ void q4_hc_act(const float* lo, float* act, float* inj, int n, int nd, int lr, int hc, int has_inj) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * lr) return;
    int t = i / lr, j = i % lr;
    float v = lo[(size_t)t * nd + j] / hc;
    act[i] = v / (1.f + __expf(-v));
    if (has_inj && j < hc) inj[t * hc + j] = lo[(size_t)t * nd + lr + j] / hc;
}
extern "C" __global__ void q4_hc_pre(const float* xn, const float* gate, float* out, int n, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int t = i / d, c = i % d;
    float a = 0.f;
    for (int s = 0; s < hc; ++s) { size_t k = ((size_t)t * hc + s) * d + c; a += xn[k] / (1.f + __expf(-gate[k])); }
    out[i] = a / hc;
}
extern "C" __global__ void q4_hc_post(float* h, const float* y, const float* inj, int n, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc * d) return;
    int c = i % d, ts = i / d, t = ts / hc;
    h[i] += y[(size_t)t * d + c] * 2.f / (1.f + __expf(-inj[ts]));
}

// PLE gate, block per (token, stream): sc = (RMSNorm(key) wk[s]) . (RMSNorm(h) wq[s]) / sqrt(d);
// gated = value[t] * sigmoid(sign(sc) sqrt(max(|sc|, 1e-6)))
extern "C" __global__ void q4_ple_gate(const float* key, const float* h, const float* value, const float* wk, const float* wq,
                                       float* gated, int d, int hc, float eps) {
    __shared__ float sh[32];
    size_t r = blockIdx.x;
    int s = blockIdx.x % hc, t = blockIdx.x / hc;
    const float* k = key + r * d;
    const float* x = h + r * d;
    float kk = 0.f, xx = 0.f, kx = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float a = k[i], b = x[i];
        kk += a * a; xx += b * b; kx += a * wk[s * d + i] * b * wq[s * d + i];
    }
    kk = block_sum(kk, sh);
    xx = block_sum(xx, sh);
    kx = block_sum(kx, sh);
    float sc = kx * rsqrtf(kk / d + eps) * rsqrtf(xx / d + eps) * rsqrtf((float)d);
    float a = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    float z = sc > 0.f ? a : (sc < 0.f ? -a : 0.f);
    float g = 1.f / (1.f + __expf(-z));
    for (int i = threadIdx.x; i < d; i += blockDim.x) gated[r * d + i] = value[(size_t)t * d + i] * g;
}
// PLE conv input: ring[(pos0 + t) % R][s d + i] = RMSNorm(gated[t][s]) * wc[s]   (block per (token, stream))
extern "C" __global__ void q4_ple_norm_ring(const float* gated, const float* wc, float* ring, int pos0, int R, int d, int hc, float eps) {
    __shared__ float sh[32];
    int s = blockIdx.x % hc, t = blockIdx.x / hc;
    const float* x = gated + (size_t)blockIdx.x * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, sh);
    float sc = rsqrtf(ss / d + eps);
    float* o = ring + (size_t)((pos0 + t) % R) * hc * d + (size_t)s * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = x[i] * sc * wc[s * d + i];
}
// depthwise causal conv over positions (kernel K, dilation dil) + residual: h += gated + silu(conv)
extern "C" __global__ void q4_ple_conv(const float* gated, const float* ring, const float* w, float* h, int pos0, int n, int R, int ch, int K, int dil) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ch) return;
    int t = i / ch, c = i % ch, p = pos0 + t;
    float s = 0.f;
    for (int k = 0; k < K; ++k) {
        int q = p - (K - 1 - k) * dil;
        if (q >= 0) s += w[c * K + k] * ring[(size_t)(q % R) * ch + c];
    }
    h[i] += gated[i] + s / (1.f + __expf(-s));
}

// QSA indexer. Raw keys of n tokens -> ring rows (pos0 + t) % R
extern "C" __global__ void q4_ring_store(const float* src, float* ring, int pos0, int n, int R, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * w) return;
    int t = i / w, c = i % w;
    ring[(size_t)((pos0 + t) % R) * w + c] = src[i];
}
// pooled keys of blocks b0 .. b0 + gridDim.x - 1: mean of the kp raw rows, RMSNorm * kn, RoPE at the first member, f16
// pooled row formats: f16 (id x 2 bytes) or, for long contexts, int8 + f32 scale (id + 16 bytes, 16-byte aligned)
extern "C" __global__ void q4_idx_pool(const float* ring, const float* kn, uint8_t* pooled, int b0, int R, int kp, int id,
                                       int n_rot, float base, float eps, int rope_delta, int i8) {
    __shared__ float sh[32];
    __shared__ float row[512];
    int b = b0 + blockIdx.x;
    float ss = 0.f;
    for (int i = threadIdx.x; i < id; i += blockDim.x) {
        float v = 0.f;
        for (int m = 0; m < kp; ++m) v += ring[(size_t)((b * kp + m) % R) * id + i];
        v /= kp;
        row[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    float sc = rsqrtf(ss / id + eps);
    for (int i = threadIdx.x; i < id; i += blockDim.x) row[i] = row[i] * sc * kn[i];
    __syncthreads();
    rope_row(row, b * kp + rope_delta, n_rot, base, threadIdx.x, blockDim.x);
    __syncthreads();
    if (!i8) {
        unsigned short* o = (unsigned short*)(pooled + (size_t)b * id * 2);
        for (int i = threadIdx.x; i < id; i += blockDim.x) o[i] = f2h(row[i]);
        return;
    }
    float a = 0.f;
    for (int i = threadIdx.x; i < id; i += blockDim.x) a = fmaxf(a, fabsf(row[i]));
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    __shared__ float wm[32];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    a = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) a = fmaxf(a, wm[w]);
    float qs = a / 127.f, iqs = qs > 0.f ? 1.f / qs : 0.f;
    int8_t* o = (int8_t*)(pooled + (size_t)b * (id + 16));
    for (int i = threadIdx.x; i < id; i += blockDim.x) o[i] = (int8_t)__float2int_rn(row[i] * iqs);
    if (threadIdx.x == 0) *(float*)(o + id) = qs;
}
// scores of up to 8 query tokens (t0 ..) against the pooled keys: score[t][b] = sum_h relu(q[t][h] . K[b]) * scale for
// the pools that token sees (b < (pos0 + t + 1) / kp), -inf beyond. Thread per pool, ID = 128, IH = 4.
extern "C" __global__ void __launch_bounds__(256) q4_idx_score(const float* q, const uint8_t* pooled, float* score, int nt, int pos0,
                                                               int kp, int nvmax, int sstride, float scale, int i8) {
    __shared__ float4 qs[8 * 4 * 32];
    for (int i = threadIdx.x; i < nt * 4 * 32; i += blockDim.x) qs[i] = ((const float4*)q)[i];
    __syncthreads();
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nvmax) return;
    float acc[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[t][h] = 0.f;
    const uint8_t* kr = pooled + (size_t)b * (i8 ? 144 : 256);
    float ks = i8 ? *(const float*)(kr + 128) : 1.f;
#pragma unroll 2
    for (int c = 0; c < 16; ++c) {
        float k[8];
        if (i8) {
            uint2 w = ((const uint2*)kr)[c];
#pragma unroll
            for (int j = 0; j < 4; ++j) { k[j] = ks * (float)(int8_t)(w.x >> (8 * j)); k[4 + j] = ks * (float)(int8_t)(w.y >> (8 * j)); }
        } else {
            uint4 w = ((const uint4*)kr)[c];
            h2f2(w.x, k[0], k[1]); h2f2(w.y, k[2], k[3]); h2f2(w.z, k[4], k[5]); h2f2(w.w, k[6], k[7]);
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < nt) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 a = qs[(t * 4 + h) * 32 + 2 * c], bb = qs[(t * 4 + h) * 32 + 2 * c + 1];
                    acc[t][h] += a.x * k[0] + a.y * k[1] + a.z * k[2] + a.w * k[3] + bb.x * k[4] + bb.y * k[5] + bb.z * k[6] + bb.w * k[7];
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        int nv = (pos0 + t + 1) / kp;
        float v = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) v += fmaxf(acc[t][h], 0.f);
        score[(size_t)t * sstride + b] = b < nv ? v * scale : __int_as_float(0xff800000);
    }
}
// exclusive prefix sum over the block (blockDim.x <= 1024, a multiple of 32); returns the block total in *tot
__device__ __forceinline__ unsigned block_scan(unsigned v, unsigned* sh, unsigned* tot) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    unsigned x = v;
    for (int o = 1; o < 32; o <<= 1) { unsigned y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        unsigned s = lane < nw ? sh[lane] : 0, t = s;
        for (int o = 1; o < 32; o <<= 1) { unsigned y = __shfl_up_sync(0xffffffff, t, o); if (lane >= o) t += y; }
        if (lane < nw) sh[lane] = t - s;
        if (lane == 31) *tot = t;
    }
    __syncthreads();
    return sh[w] + x - v;
}
// top `ntop` pools per token by score (radix select on the float bits; scores are >= 0) -> the token's attention cells:
// the cells of the picked pools in ascending order (ties: lowest index first, so the result is deterministic), then
// the incomplete tail. One block (1024 threads) per token t0 + blockIdx.x.
extern "C" __global__ void __launch_bounds__(1024) q4_idx_topk(const float* score, int sstride, int pos0, int kp, int ntop,
                                                               int* cells, int* ncell, int cstride) {
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, want, total;
    __shared__ unsigned scan_sh[32];
    int t = blockIdx.x, p = pos0 + t;
    int nv = (p + 1) / kp;
    const unsigned* sc = (const unsigned*)(score + (size_t)t * sstride);
    int* cl = cells + (size_t)t * cstride;
    int npick = min(nv, ntop);
    if (nv <= ntop) {
        for (int b = threadIdx.x; b < nv; b += blockDim.x)
            for (int m = 0; m < kp; ++m) cl[b * kp + m] = b * kp + m;
    } else {
        if (threadIdx.x == 0) { prefix = 0; want = ntop; }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            unsigned pre = prefix, mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int b = threadIdx.x; b < nv; b += blockDim.x) {
                unsigned v = sc[b];
                if ((v & mask) == pre) atomicAdd(&hist[(v >> shift) & 255], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned need = want, acc = 0;
                int bin = 255;
                for (; bin > 0; --bin) {
                    if (acc + hist[bin] >= need) break;
                    acc += hist[bin];
                }
                prefix = pre | ((unsigned)bin << shift);
                want = need - acc;
            }
            __syncthreads();
        }
        // prefix = the ntop-th largest value: everything above it + the first `want` equal ones, in index order
        unsigned thr = prefix, n_eq = want;
        int per = (nv + blockDim.x - 1) / blockDim.x;
        int b0 = threadIdx.x * per, b1 = min(nv, b0 + per);
        unsigned gt = 0, eq = 0;
        for (int b = b0; b < b1; ++b) { unsigned v = sc[b]; gt += v > thr; eq += v == thr; }
        unsigned gt_before = block_scan(gt, scan_sh, &total);
        unsigned eq_before = block_scan(eq, scan_sh, &total);
        unsigned slot = gt_before + min(eq_before, n_eq), e = eq_before;
        for (int b = b0; b < b1; ++b) {
            unsigned v = sc[b];
            bool take = v > thr;
            if (v == thr) { take = e < n_eq; ++e; }
            if (take) {
                for (int m = 0; m < kp; ++m) cl[slot * kp + m] = b * kp + m;
                ++slot;
            }
        }
    }
    __syncthreads();
    int tail = (p + 1) % kp;
    if (threadIdx.x < tail) cl[npick * kp + threadIdx.x] = p + 1 - tail + threadIdx.x;
    if (threadIdx.x == 0) ncell[t] = npick * kp + tail;
}

// 32 values, one per lane -> one Q8 block (same rounding as quantize_q8)
__device__ __forceinline__ void q8_lanes(float v, int lane, Q8* dst) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    float d = a / 127.f;
    int qi = d > 0.f ? __float2int_rn(v / d) : 0;
    int sum = qi;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    int b0 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 0), b1 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 1);
    int b2 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 2), b3 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 3);
    if ((lane & 3) == 0) dst->qs[lane >> 2] = (b0 & 255) | ((b1 & 255) << 8) | ((b2 & 255) << 16) | ((b3 & 255) << 24);
    if (lane == 0) { dst->d = d; dst->s = d * (float)sum; }
}

// Fused hyper-connection mixer for NT <= 4 tokens, 4 streams, Q6_K weights.
// Part 1: per-stream RMS norms (-> rn), xn = RMSNorm(h_s) * w_s quantized into shared memory, lo = W_down xn / hc.
// Split-K: 2 rows per block, 4 warps per row (warp = one stream's d columns). grid = ceil(rows / 2), 256 threads.
template <int NT> __device__ __forceinline__ void hca_t(const float* h, const float* wn, const uint8_t* W, int rows, int d, float eps, float inv_hc,
                                                         float* lo, float* rn) {
    extern __shared__ Q8 xq[];          // [NT][4][d / 32]
    __shared__ float part[8][NT];
    __shared__ float rs[NT * 4];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = d / 32;
    for (int p = warp; p < NT * 4; p += 8) {
        int t = p >> 2, s = p & 3;
        const float* x = h + (size_t)p * d;
        float ss = 0.f;
        for (int i = lane; i < d; i += 32) ss += x[i] * x[i];
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float r = rsqrtf(ss / d + eps);
        if (lane == 0) rs[p] = r;
        for (int b = 0; b < nb; ++b) q8_lanes(x[b * 32 + lane] * r * wn[s * d + b * 32 + lane], lane, &xq[(t * 4 + s) * nb + b]);
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x < NT * 4) rn[threadIdx.x] = rs[threadIdx.x];
    int row = blockIdx.x * 2 + (warp >> 2), s = warp & 3;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    if (row < rows) {
        const uint8_t* wr = W + ((size_t)row * 4 + s) * (d / 256) * 212;
        for (int sb = lane; sb < nb; sb += 32) {
            const uint8_t* bq = wr + (sb >> 3) * 212;
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += vdot<T_Q6_K>(bq, sb & 7, xq[(t * 4 + s) * nb + sb], 0, 0);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) part[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < 2 * NT) {
        int r2 = threadIdx.x / NT, t = threadIdx.x % NT, rr = blockIdx.x * 2 + r2;
        if (rr < rows) lo[(size_t)t * rows + rr] = (part[4 * r2][t] + part[4 * r2 + 1][t] + part[4 * r2 + 2][t] + part[4 * r2 + 3][t]) * inv_hc;
    }
}
// Part 2: act = silu(lo[:256]) (Q8 in shared), gates of channels [32 b, 32 b + 32) of all 4 streams (W_up: Q6_K rows of
// 256 columns), out = mean_s xn_s * sigmoid(gate_s) -> f32 (+ Q8 block b if outq); block 0 writes the inject weights.
template <int NT> __device__ __forceinline__ void hcb_t(const float* lo, int nd, const uint8_t* W, const float* h, const float* wn, const float* rn,
                                                         int d, float inv_hc, float* inj, float* out, Q8* outq) {
    __shared__ Q8 aq[NT][8];
    __shared__ float g[NT][4][32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int p = warp; p < NT * 8; p += 8) {
        int t = p >> 3, b = p & 7;
        float v = lo[(size_t)t * nd + b * 32 + lane];
        q8_lanes(v / (1.f + __expf(-v)), lane, &aq[t][b]);
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < NT * 4) inj[threadIdx.x] = lo[(size_t)(threadIdx.x >> 2) * nd + 256 + (threadIdx.x & 3)];
    __syncthreads();
    int c0 = blockIdx.x * 32, sub = lane & 7, rl = lane >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int k = warp * 16 + it * 4 + rl, s = k >> 5, j = k & 31;
        const uint8_t* bq = W + (size_t)(s * d + c0 + j) * 212;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float a = vdot<T_Q6_K>(bq, sub, aq[t][sub], 0, 0);
            a += __shfl_xor_sync(0xffffffff, a, 4);
            a += __shfl_xor_sync(0xffffffff, a, 2);
            a += __shfl_xor_sync(0xffffffff, a, 1);
            if (sub == 0) g[t][s][j] = a;
        }
    }
    __syncthreads();
    if (warp < NT) {
        int t = warp, c = c0 + lane;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) acc += h[((size_t)t * 4 + s) * d + c] * rn[t * 4 + s] * wn[s * d + c] / (1.f + __expf(-g[t][s][lane]));
        acc *= inv_hc;
        out[(size_t)t * d + c] = acc;
        if (outq) q8_lanes(acc, lane, &outq[(size_t)t * (d / 32) + blockIdx.x]);
    }
}
#define HCAB(NT) \
extern "C" __global__ void __launch_bounds__(256) q4_hca##NT(const float* h, const float* wn, const uint8_t* W, int rows, int d, float eps, float inv_hc, \
    float* lo, float* rn) { hca_t<NT>(h, wn, W, rows, d, eps, inv_hc, lo, rn); } \
extern "C" __global__ void __launch_bounds__(256) q4_hcb##NT(const float* lo, int nd, const uint8_t* W, const float* h, const float* wn, const float* rn, \
    int d, float inv_hc, float* inj, float* out, Q8* outq) { hcb_t<NT>(lo, nd, W, h, wn, rn, d, inv_hc, inj, out, outq); }
HCAB(1) HCAB(2) HCAB(3) HCAB(4)

// ---- the same fused mixer with the file's BF16 weights (exact): activations stay f32
__device__ __forceinline__ void bf8(uint4 w, float* f) {
    f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xffff0000u);
    f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xffff0000u);
    f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xffff0000u);
}
template <int NT> __device__ __forceinline__ void hca_bf_t(const float* h, const float* wn, const uint16_t* W, int rows, int d, float eps, float inv_hc,
                                                            float* lo, float* rn) {
    __shared__ float rs[NT * 4];
    __shared__ float part[8][NT];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int p = warp; p < NT * 4; p += 8) {
        const float* x = h + (size_t)p * d;
        float ss = 0.f;
        for (int i = lane; i < d; i += 32) ss += x[i] * x[i];
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        if (lane == 0) rs[p] = rsqrtf(ss / d + eps);
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x < NT * 4) rn[threadIdx.x] = rs[threadIdx.x];
    int row = blockIdx.x * 2 + (warp >> 2), s = warp & 3;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    if (row < rows) {
        const uint16_t* wr = W + ((size_t)row * 4 + s) * d;
        for (int c = lane * 8; c < d; c += 256) {
            float wf[8], g[8];
            bf8(*(const uint4*)(wr + c), wf);
            const float4* gp = (const float4*)(wn + s * d + c);
            float4 g0 = gp[0], g1 = gp[1];
            g[0] = wf[0] * g0.x; g[1] = wf[1] * g0.y; g[2] = wf[2] * g0.z; g[3] = wf[3] * g0.w;
            g[4] = wf[4] * g1.x; g[5] = wf[5] * g1.y; g[6] = wf[6] * g1.z; g[7] = wf[7] * g1.w;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = (const float4*)(h + ((size_t)t * 4 + s) * d + c);
                float4 a = xp[0], b = xp[1];
                acc[t] += g[0] * a.x + g[1] * a.y + g[2] * a.z + g[3] * a.w + g[4] * b.x + g[5] * b.y + g[6] * b.z + g[7] * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) part[warp][t] = v * rs[t * 4 + s];
    }
    __syncthreads();
    if (threadIdx.x < 2 * NT) {
        int r2 = threadIdx.x / NT, t = threadIdx.x % NT, rr = blockIdx.x * 2 + r2;
        if (rr < rows) lo[(size_t)t * rows + rr] = (part[4 * r2][t] + part[4 * r2 + 1][t] + part[4 * r2 + 2][t] + part[4 * r2 + 3][t]) * inv_hc;
    }
}
template <int NT> __device__ __forceinline__ void hcb_bf_t(const float* lo, int nd, const uint16_t* W, const float* h, const float* wn, const float* rn,
                                                            int d, float inv_hc, float* inj, float* out, Q8* outq) {
    __shared__ float act[NT][256];
    __shared__ float g[NT][4][32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < NT * 256; i += blockDim.x) {
        float v = lo[(size_t)(i >> 8) * nd + (i & 255)];
        act[i >> 8][i & 255] = v / (1.f + __expf(-v));
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < NT * 4) inj[threadIdx.x] = lo[(size_t)(threadIdx.x >> 2) * nd + 256 + (threadIdx.x & 3)];
    __syncthreads();
    int c0 = blockIdx.x * 32;
    for (int it = 0; it < 16; ++it) {
        int k = warp * 16 + it, s = k >> 5, j = k & 31;
        float wf[8];
        bf8(*(const uint4*)(W + (size_t)(s * d + c0 + j) * 256 + lane * 8), wf);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* a = &act[t][lane * 8];
            float v = wf[0] * a[0] + wf[1] * a[1] + wf[2] * a[2] + wf[3] * a[3] + wf[4] * a[4] + wf[5] * a[5] + wf[6] * a[6] + wf[7] * a[7];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) g[t][s][j] = v;
        }
    }
    __syncthreads();
    if (warp < NT) {
        int t = warp, c = c0 + lane;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) acc += h[((size_t)t * 4 + s) * d + c] * rn[t * 4 + s] * wn[s * d + c] / (1.f + __expf(-g[t][s][lane]));
        acc *= inv_hc;
        out[(size_t)t * d + c] = acc;
        if (outq) q8_lanes(acc, lane, &outq[(size_t)t * (d / 32) + blockIdx.x]);
    }
}
#define HCAB_BF(NT) \
extern "C" __global__ void __launch_bounds__(256) q4_hca_bf##NT(const float* h, const float* wn, const uint16_t* W, int rows, int d, float eps, float inv_hc, \
    float* lo, float* rn) { hca_bf_t<NT>(h, wn, W, rows, d, eps, inv_hc, lo, rn); } \
extern "C" __global__ void __launch_bounds__(256) q4_hcb_bf##NT(const float* lo, int nd, const uint16_t* W, const float* h, const float* wn, const float* rn, \
    int d, float inv_hc, float* inj, float* out, Q8* outq) { hcb_bf_t<NT>(lo, nd, W, h, wn, rn, d, inv_hc, inj, out, outq); }
HCAB_BF(1) HCAB_BF(2) HCAB_BF(3) HCAB_BF(4)

// y[n][rows] = x[n][cols] (f32, rounded to bf16) * W[rows][cols]^T (bf16) on tensor cores (mma m16n8k16, f32 accumulate).
// Block = 128 rows x 64 tokens, 8 warps (4 along rows x 2 along tokens), warp tile 32 x 32; K steps of 32 through shared
// memory (rows padded to 40 values: conflict-free fragment loads). cols % 32 == 0.
extern "C" __global__ void __launch_bounds__(256) gemm_bf16_tc(const uint16_t* W, int rows, int cols, const float* x, float* y, int n) {
    __shared__ uint32_t As[128 * 20];
    __shared__ uint32_t Bs[64 * 20];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    int r0 = blockIdx.x * 128, n0 = blockIdx.y * 64;
    int wr = (warp & 3) * 32, wn = (warp >> 2) * 32;
    float c[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) c[i][j][k] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += 32) {
        // A: 128 rows x 32 bf16 = 128 x 4 uint4; thread -> 2 uint4
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = threadIdx.x + i * 256, r = idx >> 2, q = idx & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r0 + r < rows) v = *(const uint4*)(W + (size_t)(r0 + r) * cols + k0 + q * 8);
            uint32_t* dst = &As[r * 20 + q * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        // B: 64 tokens x 32 f32 -> bf16 pairs; thread -> 8 values
        {
            int t = threadIdx.x >> 2, q = threadIdx.x & 3;
            float f[8];
            if (n0 + t < n) {
                const float4* xp = (const float4*)(x + (size_t)(n0 + t) * cols + k0 + q * 8);
                float4 a = xp[0], b = xp[1];
                f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) f[i] = 0.f;
            }
            uint32_t* dst = &Bs[t * 20 + q * 4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned short l, hh;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(l) : "f"(f[2 * i]));
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hh) : "f"(f[2 * i + 1]));
                dst[i] = (uint32_t)l | ((uint32_t)hh << 16);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int rb = wr + i * 16;
                a[i][0] = As[(rb + g) * 20 + kk * 8 + tq];
                a[i][1] = As[(rb + g + 8) * 20 + kk * 8 + tq];
                a[i][2] = As[(rb + g) * 20 + kk * 8 + tq + 4];
                a[i][3] = As[(rb + g + 8) * 20 + kk * 8 + tq + 4];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int nb = wn + j * 8;
                b[j][0] = Bs[(nb + g) * 20 + kk * 8 + tq];
                b[j][1] = Bs[(nb + g) * 20 + kk * 8 + tq + 4];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(c[i][j][0]), "+f"(c[i][j][1]), "+f"(c[i][j][2]), "+f"(c[i][j][3])
                                 : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = r0 + wr + i * 16 + g, t = n0 + wn + j * 8 + 2 * tq;
            if (r < rows) {
                if (t < n) y[(size_t)t * rows + r] = c[i][j][0];
                if (t + 1 < n) y[(size_t)(t + 1) * rows + r] = c[i][j][1];
            }
            if (r + 8 < rows) {
                if (t < n) y[(size_t)t * rows + r + 8] = c[i][j][2];
                if (t + 1 < n) y[(size_t)(t + 1) * rows + r + 8] = c[i][j][3];
            }
        }
}

// Qwen4 MTP input rows (block per (token, stream)): out[t][s] = [RMSNorm(e_t) * we | RMSNorm(h_ts) * wh_s]  (2d values)
extern "C" __global__ void q4_mtp_in(const float* e, const float* h, const float* we, const float* wh, float* out, int d, int hc, float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x, t = r / hc, s = r % hc;
    const float* er = e + (size_t)t * d;
    const float* hr = h + (size_t)r * d;
    float se = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { se += er[i] * er[i]; sq += hr[i] * hr[i]; }
    se = block_sum(se, sh);
    sq = block_sum(sq, sh);
    float a = rsqrtf(se / d + eps), b = rsqrtf(sq / d + eps);
    float* o = out + (size_t)r * 2 * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { o[i] = er[i] * a * we[i]; o[d + i] = hr[i] * b * wh[s * d + i]; }
}


// ---- QSA with the KV cache partly in host memory: a token group's host cells are fetched once per group.
// 1. one bit per host cell used by any token of the group
extern "C" __global__ void q4_union_mark(const int* cells, const int* ncell, int cstride, int nvram, unsigned* bits) {
    int t = blockIdx.y;
    const int* cl = cells + (size_t)t * cstride;
    int nc = ncell[t];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nc; i += gridDim.x * blockDim.x) {
        int c = cl[i];
        if (c >= nvram) { int h = c - nvram; atomicOr(&bits[h >> 5], 1u << (h & 31)); }
    }
}
// 2. the bit set -> sorted list of host cells (first `cap`), bits cleared for the next group. One block, 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) q4_union_list(unsigned* bits, int nwords, int* list, int* count, int cap) {
    __shared__ unsigned sh[32];
    __shared__ unsigned tot;
    int per = (nwords + blockDim.x - 1) / blockDim.x, w0 = threadIdx.x * per, w1 = min(nwords, w0 + per);
    unsigned c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(bits[w]);
    unsigned before = block_scan(c, sh, &tot);
    for (int w = w0; w < w1; ++w) {
        unsigned b = bits[w];
        if (!b) continue;
        bits[w] = 0;
        while (b) {
            int k = __ffs(b) - 1;
            b &= b - 1;
            if ((int)before < cap) list[before] = w * 32 + k;
            ++before;
        }
    }
    if (threadIdx.x == 0) *count = min((int)tot, cap);
}
// 3. staged rows: K and V of the listed host cells -> device staging (block per cell)
extern "C" __global__ void q4_union_gather(const int* list, const int* count, const unsigned long long* segk, const unsigned long long* segv,
                                           int segsz, int rowb, uint8_t* stk, uint8_t* stv) {
    int u = blockIdx.x;
    if (u >= *count) return;
    int h = list[u];
    const uint4* sk = (const uint4*)((const uint8_t*)segk[h / segsz] + (size_t)(h % segsz) * rowb);
    const uint4* sv = (const uint4*)((const uint8_t*)segv[h / segsz] + (size_t)(h % segsz) * rowb);
    uint4* dk = (uint4*)(stk + (size_t)u * rowb);
    uint4* dv = (uint4*)(stv + (size_t)u * rowb);
    for (int i = threadIdx.x; i < rowb / 16; i += blockDim.x) { dk[i] = sk[i]; dv[i] = sv[i]; }
}
// 4. the group's cell lists: staged host cells -> -(slot + 1)
extern "C" __global__ void q4_union_remap(int* cells, const int* ncell, int cstride, int nvram, const int* list, const int* count) {
    int t = blockIdx.y;
    int* cl = cells + (size_t)t * cstride;
    int nc = ncell[t], n = *count;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nc; i += gridDim.x * blockDim.x) {
        int c = cl[i];
        if (c < nvram) continue;
        int h = c - nvram, lo = 0, hi = n;
        while (lo < hi) { int m = (lo + hi) >> 1; if (list[m] < h) lo = m + 1; else hi = m; }
        if (lo < n && list[lo] == h) cl[i] = -(lo + 1);
    }
}
