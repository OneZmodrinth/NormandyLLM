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

struct Q8 {           // 32 activations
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
#define T_Q4_K 12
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
                  template <> __device__ __forceinline__ void vdotn<T, 2>(const uint8_t* bq, int ib, const Q8* x, int xs, float* r, const void* g, const uint8_t* k) { f<2>(bq, ib, x, xs, r, g, k); }
VDN(T_IQ2_XXS, vdotn_iq2_xxs)
VDN(T_IQ2_XS, vdotn_iq2_xs)
VDN(T_IQ2_S, vdotn_iq2_s)
VDN(T_IQ3_XXS, vdotn_iq3_xxs)
VDN(T_IQ3_S, vdotn_iq3_s)
VDN(T_IQ4_XS, vdotn_iq4_xs)
VDN(T_Q2_K, vdotn_q2_k)
VDN(T_Q4_K, vdotn_q4_k)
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
__device__ __forceinline__ void rope_row(float* v, int pos, int n_rot, float base, int tid, int nt) {
    int half = n_rot / 2;
    for (int i = tid; i < half; i += nt) {
        float theta = (float)pos * powf(base, -2.f * (float)i / (float)n_rot);
        float s, c;
        sincosf(theta, &s, &c);
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

extern "C" __global__ void attn_prep_q(const float* qg, float* q, float* gate, const float* qn, int nh, int hd, int pos0, int n_rot, float base, float eps) {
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
    rope_row(row, pos0 + t, n_rot, base, threadIdx.x, blockDim.x);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) q[((size_t)t * nh + h) * hd + i] = row[i];
}

extern "C" __global__ void attn_prep_k(float* k, const float* kn, int nkv, int hd, int pos0, int n_rot, float base, float eps) {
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
    rope_row(row, pos0 + t, n_rot, base, threadIdx.x, blockDim.x);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) r[i] = row[i];
}

// one block per (token, head); K/V cache [pos][nkv][hd]; scores in dynamic shared memory; out *= sigmoid(gate)
extern "C" __global__ void attention(const float* q, const float* kc, const float* vc, const float* gate, float* out,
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
        const float* kr = kc + ((size_t)p * nkv + kvh) * hd;
        float a = 0.f;
        for (int i = 0; i < hd; ++i) a += qs[i] * kr[i];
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
        for (int p = 0; p < npos; ++p) a += sc[p] * vc[((size_t)p * nkv + kvh) * hd + i];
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
        if (snap && t == t_snap)   // state after token t_snap (speculative decoding rollback)
            for (int j = 0; j < kc - 1; ++j) snap[(size_t)j * ch + c] = hist[j];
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
MMQV4(q6_k, T_Q6_K, 210)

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
extern "C" __global__ void __launch_bounds__(256) attn_flash(const float* q, const float* kc, const float* vc, const float* gate, float* out,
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
        for (int i = tid; i < FA_BK * FA_HD; i += 256) {
            int j = i / FA_HD, d = i % FA_HD;
            int p = k0 + j;
            Ks[j * (FA_HD + 1) + d] = p < kend ? kc[((size_t)p * nkv + kvh) * FA_HD + d] : 0.f;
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
        for (int i = tid; i < FA_BK * FA_HD; i += 256) {
            int j = i / FA_HD, d = i % FA_HD;
            int p = k0 + j;
            Ks[j * (FA_HD + 1) + d] = p < kend ? vc[((size_t)p * nkv + kvh) * FA_HD + d] : 0.f;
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
extern "C" __global__ void gated_norm_q(float* o, const float* z, const float* w, void* q, int nrows, float eps, int q8k) {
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
    for (int i = 0; i < 8; ++i) { float zz = zr[i]; v[i] = v[i] * s * w[base + i] * (zz / (1.f + __expf(-zz))); }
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
        if (snap && t == t_snap) {   // state after token t_snap (speculative decoding rollback)
            float* Sn = snap + (size_t)hv * KDIM * KDIM;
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


#define MMVQ(name, T, BB) \
    extern "C" __global__ void mmvq_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq<T, BB, 8>(W, rows, nb, x, y, n); } \
    extern "C" __global__ void mmvq1_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_s<T, BB, 1>(W, rows, nb, x, y); } \
    extern "C" __global__ void mmvq2_##name(const uint8_t* W, int rows, int nb, const Q8* x, float* y, int n) { mmvq_s<T, BB, 2>(W, rows, nb, x, y); }
MMVQ(iq2_xxs, T_IQ2_XXS, 66)
MMVQ(iq2_xs, T_IQ2_XS, 74)
MMVQ(iq2_s, T_IQ2_S, 82)
MMVQ(iq3_xxs, T_IQ3_XXS, 98)
MMVQ(iq3_s, T_IQ3_S, 110)
MMVQ(iq4_xs, T_IQ4_XS, 136)
MMVQ(iq1_s, T_IQ1_S, 50)
MMVQ(iq1_m, T_IQ1_M, 56)
MMVQ(q2_k, T_Q2_K, 84)
MMVQ(q4_k, T_Q4_K, 144)
MMVQ(q6_k, T_Q6_K, 210)
