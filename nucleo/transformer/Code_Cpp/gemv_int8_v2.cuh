// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// gemv_int8_v2.cuh - GEMV de decode INT8 + dp4a para Clifford polar 2-6b, BLOCK_SIZE=256, T = 1..8 tokens.
//
// Diseno (medido por etapas: lectura+desempaquetado+tabla+dp4a a 700-800 GB/s; lo que hundia la
// velocidad era el epilogo por sub-bloque con shuffles y lecturas dispersas):
//   - 1 warp por fila, persistente (grid-stride sobre filas): la tabla se construye una vez por
//     bloque de hilos, no una vez por cada 8 filas.
//   - Un warp consume 4 bloques de cuantizacion por iteracion: cada lane lee 12 B (3b) / 16 B (4b),
//     coalescido, = 8 cuartetos = 32 pesos = exactamente UN sub-bloque (NSUB=8). Asi la sub-escala,
//     la escala de x, gravity y center son constantes por lane e iteracion: 8 dp4a enteros y un solo
//     epilogo (1 cvt + 2 FMA). Sin shuffles en el bucle.
//   - T tokens (verificacion especulativa MTP): los pesos se leen y se buscan en la tabla UNA vez y
//     se reutilizan para los T vectores x -> verificar 2-4 tokens cuesta casi lo mismo que 1.
//   - 3b: cuarteto de 12 bits MSB-first [th1|r1|th2|r2] (igual en sim y asim), tabla por cuarteto
//     (k1 << 6) | k2 -> u32 con 4 pesos int8 en el orden de x (r1cos, r1sin, r2cos, r2sin).
//   - 4b: 16 bits por cuarteto; byte0 = punto 1, byte1 = punto 2 en sim y asim; tabla por punto.
//   - 5b/6b: cuarteto de 20/24 bits MSB-first [p1|p2] (punto = th << R_BITS | r, 10/12 bits; en 6b sim y asim son th7/r5,
//     el mismo flujo); tabla por punto (1024/4096 entradas).
//   - T hasta 8: verificacion especulativa con K hasta 7 borradores (Gemma: borrador -assistant).
//   - x en INT8 con una escala por grupo de 32 (= lo que cubre una lane) y la suma exacta por bloque de 256.
//     peso = center + gravity * (nib+1)/16 * tabla  =>
//     y += dx*s_lut*gravity/16 * (nib+1)*dot_i32  +  center * sum(x del bloque)
//     (el termino de center solo lo suma la lane 0 de cada grupo de 8 lanes que cubre el bloque).
//   - center y gravity son fp16 en el .xeiron (leerlos como bf16 da ~0).

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float bf16f(uint16_t v) { return __uint_as_float(((uint32_t) v) << 16); }
__device__ __forceinline__ float f16f(uint16_t v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v)); return f; }
__device__ __forceinline__ uint16_t f32_to_bf16(float f)
{
#if __CUDA_ARCH__ >= 800
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
#else
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
#endif
}

// x [T, IN] bf16 -> xq int8, xs [T, IN/32] (escala por GRUPO DE 32 = lo que cubre una lane del GEMV), xsum [T, IN/256] (suma exacta
// por bloque, para el termino de center). grid (IN/256, T), 256 hilos: el warp w del bloque b cuantiza el grupo b*8 + w.
// Escala por 32 en vez de por 256 (medido con las entradas reales de Gemma 4 12B): error relativo de x 2,1 % -> 0,93 % sin coste en el GEMV.
// RES=1: ademas un SEGUNDO plano int8 con el residuo en xq + T*IN (T = gridDim.y): x ~= xs * (q + r/254) -> error ~0,005 %.
#ifdef XEIRON_SIN_CENTRO        // matrices "_sc": el centro del bloque no existe
#define SIN_CENTRO 1
#else
#define SIN_CENTRO 0
#endif

// PASES > 0: orden de las tensor cores (gemm_tc) para 8 * PASES tokens. Cada 64 valores de x van como [lane % 4][subbloque][mitad de 16][4 bytes], y
// xs como [grupo de 32][lane % 4][pase][2 tokens]; xsum, igual que xs pero por bloque de 256.
template <int RES, int HAD64, int PASES = 0>
__device__ __forceinline__ void quant_x_cuerpo(const uint16_t* __restrict__ x, int8_t* __restrict__ xq,
                                              float* __restrict__ xs, float* __restrict__ xsum, int IN)
{
    const int b = blockIdx.x, t = threadIdx.x, tok = blockIdx.y, nb = IN >> 8, w = t >> 5;
    if (b >= nb) return;
    const size_t base = (size_t) tok * IN + (size_t) b * 256;
    float v = bf16f(x[base + t]);
    if (HAD64) {
        float peer;
        peer = __shfl_xor_sync(0xffffffffu, v, 1);  v = (t & 1)  ? (peer - v) : (v + peer);
        peer = __shfl_xor_sync(0xffffffffu, v, 2);  v = (t & 2)  ? (peer - v) : (v + peer);
        peer = __shfl_xor_sync(0xffffffffu, v, 4);  v = (t & 4)  ? (peer - v) : (v + peer);
        peer = __shfl_xor_sync(0xffffffffu, v, 8);  v = (t & 8)  ? (peer - v) : (v + peer);
        peer = __shfl_xor_sync(0xffffffffu, v, 16); v = (t & 16) ? (peer - v) : (v + peer);
        __shared__ float sh_had[256];
        sh_had[t] = v;
        __syncthreads();
        peer = sh_had[t ^ 32];
        v = ((t & 32) ? (peer - v) : (v + peer)) * 0.125f;
    }
    float a = fabsf(v), s = v;
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    __shared__ float ss[8];
    if ((t & 31) == 0) ss[w] = s;
    const float esc = fmaxf(a, 1e-30f) / 127.0f;                  // amax del grupo de 32 (el warp)
    const float q = fminf(fmaxf(rintf(v / esc), -127.0f), 127.0f);
    if (PASES > 0) {
        const int k = t & 63;
        xq[base + (t & ~63) + ((k >> 2) & 3) * 16 + (k >> 5) * 8 + ((k >> 4) & 1) * 4 + (k & 3)] = (int8_t) q;
        const int lugar = ((tok & 7) >> 1) * 2 * PASES + (tok >> 3) * 2 + (tok & 1);
        if ((t & 31) == 0) xs[((size_t) b * 8 + w) * 8 * PASES + lugar] = esc;
        if (SIN_CENTRO) return;
        __syncthreads();
        if (t == 0) { float sum = ss[0]; for (int i = 1; i < 8; ++i) sum += ss[i]; xsum[(size_t) b * 8 * PASES + lugar] = sum; }
        return;
    }
    xq[base + t] = (int8_t) q;
    if (RES) xq[(size_t) gridDim.y * IN + base + t] = (int8_t) fminf(fmaxf(rintf((v - q * esc) * (254.0f / esc)), -127.0f), 127.0f);
    if ((t & 31) == 0) xs[((size_t) tok * nb + b) * 8 + w] = esc;
    __syncthreads();
    if (t == 0) {
        float sum = ss[0];
        for (int i = 1; i < 8; ++i) sum += ss[i];
        xsum[tok * nb + b] = sum;
    }
}

extern "C" __global__ void quant_x_int8_256(const uint16_t* __restrict__ x, int8_t* __restrict__ xq,
                                            float* __restrict__ xs, float* __restrict__ xsum, int IN)
{ quant_x_cuerpo<0, 0>(x, xq, xs, xsum, IN); }

extern "C" __global__ void quant_x_int8_256_res(const uint16_t* __restrict__ x, int8_t* __restrict__ xq,
                                                float* __restrict__ xs, float* __restrict__ xsum, int IN)
{ quant_x_cuerpo<1, 0>(x, xq, xs, xsum, IN); }

extern "C" __global__ void quant_x_had64_int8_256(const uint16_t* __restrict__ x, int8_t* __restrict__ xq,
                                                  float* __restrict__ xs, float* __restrict__ xsum, int IN)
{ quant_x_cuerpo<0, 1>(x, xq, xs, xsum, IN); }

extern "C" __global__ void quant_x_had64_int8_256_res(const uint16_t* __restrict__ x, int8_t* __restrict__ xq,
                                                      float* __restrict__ xs, float* __restrict__ xsum, int IN)
{ quant_x_cuerpo<1, 1>(x, xq, xs, xsum, IN); }

// Polar con ENREJADO (quant_fmt "..._enr{L}_..."): BITS = 100*b + L (208, 312, 412; 408 = 4b sin memoria).
// Una lane lee 32 pesos = 16 parejas de 2b bits (MSB-first) = b palabras. El punto de cada pareja se busca con los L bits que TERMINAN en ella,
// asi que la primera necesita L-2b bits de la lane anterior: `prev` es su ultima palabra (0 al empezar el bloque de 256).
#define ENR_B(BITS) ((BITS) / 100)
#define ENR_L(BITS) ((BITS) % 100)
template <int BITS>
__device__ __forceinline__ void enrejado_pesos(const uint32_t* u, uint32_t prev, const void* lut, uint32_t* w)
{
    constexpr int B = ENR_B(BITS), L = ENR_L(BITS), K = 2 * B, V = L + K;      // V: ventana de un cuarteto (12, 16, 18 o 20 bits)
    uint32_t be[B + 1];
    be[0] = __byte_perm(prev, 0, 0x0123);
    #pragma unroll
    for (int i = 0; i < B; ++i) be[i + 1] = __byte_perm(u[i], 0, 0x0123);
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int fin = 32 + 2 * K * (q + 1), i = fin >> 5, o = fin & 31;      // la ventana acaba en el bit `fin`
        const uint32_t v = o ? __funnelshift_r(be[o ? i : 0], be[i - 1], 32 - o) : be[i - 1];
        if (V <= 12) w[q] = reinterpret_cast<const uint32_t*>(lut)[v & 0xFFF];
        else {
            const uint8_t* l = reinterpret_cast<const uint8_t*>(lut);          // desplazamientos ya en bytes (u16): un corrimiento y una mascara
            constexpr uint32_t M = ((1u << L) - 1) << 1;
            w[q] = (uint32_t) *reinterpret_cast<const uint16_t*>(l + ((v >> (K - 1)) & M)) | ((uint32_t) *reinterpret_cast<const uint16_t*>(l + ((v << 1) & M)) << 16);
        }
    }
}

// Cuerpo comun: BITS 3 o 4, T tokens. Los 8 u32 de pesos int8 (w[]) se calculan una vez por lane e
// iteracion y se reutilizan para cada token.
template <int BITS, int T, int RES, int CENTRO = 0>
__device__ __forceinline__ void gemv_cuerpo(const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                            const float* __restrict__ xsum, const uint8_t* __restrict__ packed,
                                            const uint16_t* __restrict__ centers, const uint16_t* __restrict__ gravity,
                                            const uint8_t* __restrict__ sub, const void* lut_v,
                                            float s_lut, void* __restrict__ out, int IN, int OUT, int NSUB_FLAGS)
{
    const uint32_t* lut = reinterpret_cast<const uint32_t*>(lut_v);
    const uint16_t* lut16 = reinterpret_cast<const uint16_t*>(lut_v);
    const int NSUB = NSUB_FLAGS & 0xFF;
    const bool out_bf16 = (NSUB_FLAGS & 0x100) != 0;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3, sb = lane & 7;
    const int nblk = IN >> 8;
    const float center_mask = (sb == 0) ? 1.0f : 0.0f;
    const int warps_total = gridDim.x * (blockDim.x >> 5);

    for (int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); row < OUT; row += warps_total) {
        const size_t rb = (size_t) row * nblk;
        float acc[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;

        #pragma unroll 2
        for (int j0 = 0; j0 < nblk; j0 += 4) {
            const int j = j0 + g;
            if (j < nblk) {
                const size_t blk = rb + j;
                uint32_t w[8];
                if constexpr (BITS >= 200) {
                    uint32_t u[ENR_B(BITS)];
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(packed) + (blk * 8 + sb) * ENR_B(BITS);
                    if (ENR_B(BITS) == 2) { const uint2 a = __ldg(reinterpret_cast<const uint2*>(p)); u[0] = a.x; u[1] = a.y; }
                    else if (ENR_B(BITS) == 4) { const uint4 a = __ldg(reinterpret_cast<const uint4*>(p)); u[0] = a.x; u[1] = a.y; u[ENR_B(BITS) > 2 ? 2 : 0] = a.z; u[ENR_B(BITS) > 3 ? 3 : 0] = a.w; }
                    else for (int i = 0; i < ENR_B(BITS); ++i) u[i] = __ldg(p + i);
                    const int vivos = nblk - (j - g);
                    const uint32_t ant = ENR_L(BITS) == 2 * ENR_B(BITS) ? 0u : __shfl_up_sync(vivos >= 4 ? 0xffffffffu : (1u << (8 * vivos)) - 1u, u[ENR_B(BITS) - 1], 1);
                    enrejado_pesos<BITS>(u, sb ? ant : 0u, lut, w);
                } else if (BITS == 2) {
                    // 64 B por bloque, 1 byte por cuarteto [p1(4)|p2(4)]: la tabla por cuarteto (256) da los 4 pesos
                    const uint2 pw = __ldg(reinterpret_cast<const uint2*>(packed) + blk * 8 + sb);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) { w[k] = lut[(pw.x >> (8 * k)) & 0xFF]; w[4 + k] = lut[(pw.y >> (8 * k)) & 0xFF]; }
                } else if (BITS == 5) {
                    // 160 B por bloque, 20 bits por cuarteto MSB-first [p1(10)|p2(10)]: 5 u32 por lane
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(packed) + blk * 40 + sb * 5;
                    uint32_t be[6];
                    #pragma unroll
                    for (int k = 0; k < 5; ++k) be[k] = __byte_perm(__ldg(p + k), 0, 0x0123);   // big-endian
                    be[5] = 0;
                        #pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const int bit = 20 * q, i = bit >> 5, off = bit & 31;
                            const uint32_t v = __funnelshift_l(be[i + 1], be[i], off) >> 12;       // 20 bits
                            w[q] = (uint32_t) lut16[v >> 10] | ((uint32_t) lut16[v & 0x3FF] << 16);
                        }
                    } else if (BITS == 6) {
                        // 192 B por bloque, 24 bits por cuarteto MSB-first [p1(12)|p2(12)]: 24 B por lane (alineados a 8)
                        const uint2* p = reinterpret_cast<const uint2*>(packed) + blk * 24 + sb * 3;
                        const uint2 a0 = __ldg(p), a1 = __ldg(p + 1), a2 = __ldg(p + 2);
                        const uint32_t u[6] = {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y};
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t w0 = u[3 * h], w1 = u[3 * h + 1], w2 = u[3 * h + 2];
                            // 4 palabras de 24 bits (bytes b0..b11 MSB-first) = 4 cuartetos, igual que en 3b
                            const uint32_t v[4] = {__byte_perm(w0, 0, 0x0012), __byte_perm(w0, w1, 0x0345),
                                                   __byte_perm(w1, w2, 0x0234), __byte_perm(w2, 0, 0x0123)};
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) w[4 * h + k] = (uint32_t) lut16[(v[k] >> 12) & 0xFFF] | ((uint32_t) lut16[v[k] & 0xFFF] << 16);   // el byte alto de v es basura
                        }
                    } else if (BITS == 3) {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(packed) + blk * 24 + sb * 3;
                        const uint32_t w0 = __ldg(p), w1 = __ldg(p + 1), w2 = __ldg(p + 2);
                        // 4 palabras de 24 bits (bytes b0..b11 MSB-first), 2 cuartetos cada una
                        const uint32_t v0 = __byte_perm(w0, 0, 0x0012), v1 = __byte_perm(w0, w1, 0x0345);
                        const uint32_t v2 = __byte_perm(w1, w2, 0x0234), v3 = __byte_perm(w2, 0, 0x0123);
                        w[0] = lut[(v0 >> 12) & 0xFFF]; w[1] = lut[v0 & 0xFFF];
                        w[2] = lut[(v1 >> 12) & 0xFFF]; w[3] = lut[v1 & 0xFFF];
                        w[4] = lut[(v2 >> 12) & 0xFFF]; w[5] = lut[v2 & 0xFFF];
                        w[6] = lut[(v3 >> 12) & 0xFFF]; w[7] = lut[v3 & 0xFFF];
                    } else if (BITS == 8) {
                        // 256 B por bloque, 32 bits por cuarteto [th1, r1, th2, r2]: 32 B por lane (2 x uint4)
                        // Aritmetica entera fija: tabla lleva round(cos * 32512) en int16, r2 = 2*r_idx+1 in [1..511]
                        const uint4* p = reinterpret_cast<const uint4*>(packed) + blk * 16 + sb * 2;
                        const uint4 a0 = __ldg(p), a1 = __ldg(p + 1);
                        const uint32_t qs[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t q = qs[k];
                            const uint32_t cs1 = lut[q & 0xFF], cs2 = lut[(q >> 16) & 0xFF];
                            const int r1 = (int) (((q >> 7) & 0x1FE) | 1);
                            const int r2 = (int) (((q >> 23) & 0x1FE) | 1);
                            const int w0 = (r1 * (int) (int16_t) (cs1 & 0xFFFF) + 65536) >> 17;
                            const int w1 = (r1 * (int) (int16_t) (cs1 >> 16) + 65536) >> 17;
                            const int w2 = (r2 * (int) (int16_t) (cs2 & 0xFFFF) + 65536) >> 17;
                            const int w3 = (r2 * (int) (int16_t) (cs2 >> 16) + 65536) >> 17;
                            const uint32_t p01 = __byte_perm((uint32_t) w0, (uint32_t) w1, 0x0040);
                            const uint32_t p23 = __byte_perm((uint32_t) w2, (uint32_t) w3, 0x0040);
                            w[k] = __byte_perm(p01, p23, 0x5410);
                        }
                    } else {
                        const uint4 pw = __ldg(reinterpret_cast<const uint4*>(packed) + blk * 8 + sb);
                        const uint32_t ws[4] = {pw.x, pw.y, pw.z, pw.w};
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t v = ws[k];      // 2 cuartetos: bytes [p1 p2 | p1 p2]
                            w[2 * k] = (uint32_t) lut16[v & 0xFF] | ((uint32_t) lut16[(v >> 8) & 0xFF] << 16);
                            w[2 * k + 1] = (uint32_t) lut16[(v >> 16) & 0xFF] | ((uint32_t) lut16[v >> 24] << 16);
                        }
                    }
                int subi = 16;
                if (NSUB > 0) subi = ((__ldg(sub + blk * 4 + (sb >> 1)) >> ((sb & 1) * 4)) & 0xF) + 1;
                const float gs = s_lut * f16f(__ldg(gravity + blk)) * 0.0625f;
                const float cen = CENTRO || SIN_CENTRO ? 0.0f : f16f(__ldg(centers + blk)) * center_mask;
                const float gsb = gs * (float) subi;

                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const uint4* px = reinterpret_cast<const uint4*>(xq + (size_t) t * IN + j * 256 + sb * 32);
                    const uint4 xa = __ldg(px), xb = __ldg(px + 1);
                    int d = 0;
                    d = __dp4a((int) w[0], (int) xa.x, d); d = __dp4a((int) w[1], (int) xa.y, d);
                    d = __dp4a((int) w[2], (int) xa.z, d); d = __dp4a((int) w[3], (int) xa.w, d);
                    d = __dp4a((int) w[4], (int) xb.x, d); d = __dp4a((int) w[5], (int) xb.y, d);
                    d = __dp4a((int) w[6], (int) xb.z, d); d = __dp4a((int) w[7], (int) xb.w, d);
                    const float dx = __ldg(xs + (t * nblk + j) * 8 + sb);   // escala de x por lane (grupo de 32)
                    float df = (float) d;
                    if (RES) {
                        // segundo plano (residuo) en xq + T*IN: d_total = d + d_res / 254
                        const uint4* pr = reinterpret_cast<const uint4*>(xq + (size_t) (T + t) * IN + j * 256 + sb * 32);
                        const uint4 ra = __ldg(pr), rb2 = __ldg(pr + 1);
                        int e = 0;
                        e = __dp4a((int) w[0], (int) ra.x, e); e = __dp4a((int) w[1], (int) ra.y, e);
                        e = __dp4a((int) w[2], (int) ra.z, e); e = __dp4a((int) w[3], (int) ra.w, e);
                        e = __dp4a((int) w[4], (int) rb2.x, e); e = __dp4a((int) w[5], (int) rb2.y, e);
                        e = __dp4a((int) w[6], (int) rb2.z, e); e = __dp4a((int) w[7], (int) rb2.w, e);
                        df = fmaf((float) e, 1.0f / 254.0f, df);
                    }
                    if (CENTRO) {
                        acc[t] = fmaf(df * gsb, dx, acc[t]);
                    } else {
                        acc[t] = fmaf(df * (float) subi, dx * gs, acc[t]);
                        if constexpr (!SIN_CENTRO) acc[t] = fmaf(cen, __ldg(xsum + t * nblk + j), acc[t]);
                    }
                }
            }
        }
        if (CENTRO) {       // el termino del centro, en una pasada aparte sobre los bloques de la fila
            for (int j = lane; j < nblk; j += 32) {
                const float cen = f16f(__ldg(centers + rb + j));
                #pragma unroll
                for (int t = 0; t < T; ++t) acc[t] = fmaf(cen, __ldg(xsum + t * nblk + j), acc[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) {
                if (out_bf16) reinterpret_cast<uint16_t*>(out)[(size_t) t * OUT + row] = f32_to_bf16(a);
                else reinterpret_cast<float*>(out)[(size_t) t * OUT + row] = a;
            }
        }
    }
}

__device__ __forceinline__ void construir_lut_3b(uint32_t* lut, const int8_t* __restrict__ tabla)
{
    const uint16_t* t16 = reinterpret_cast<const uint16_t*>(tabla);          // (x, y) int8 de un punto: una sola lectura
    const uint32_t b = (uint32_t) __ldg(t16 + (threadIdx.x & 63)) << 16;      // el segundo punto es el mismo en todas las vueltas (blockDim.x es multiplo de 64)
    const int H = blockDim.x;
    for (int i = threadIdx.x; i < 4096; i += 4 * H) {                         // de 4 en 4 (H <= 1024) para que las lecturas vayan en vuelo a la vez
        const uint32_t a0 = __ldg(t16 + (i >> 6)), a1 = __ldg(t16 + ((i + H) >> 6)), a2 = __ldg(t16 + ((i + 2 * H) >> 6)), a3 = __ldg(t16 + ((i + 3 * H) >> 6));
        lut[i] = a0 | b; lut[i + H] = a1 | b; lut[i + 2 * H] = a2 | b; lut[i + 3 * H] = a3 | b;
    }
    __syncthreads();
}

// Tabla por PUNTO en uint16 (4b: 512 B, 5b: 2 KB, 6b: 8 KB): (r cos, r sin) int8 empacados
__device__ __forceinline__ void construir_lut_puntos_u16(uint16_t* lut, const int8_t* __restrict__ tabla, int n)
{
    const uint16_t* t16 = reinterpret_cast<const uint16_t*>(tabla);
    for (int i = threadIdx.x; i < n; i += blockDim.x) lut[i] = t16[i];
    __syncthreads();
}

// 2b: tabla por CUARTETO de 256 entradas (punto de 4 bits en cada nibble)
__device__ __forceinline__ void construir_lut_2b(uint32_t* lut, const int8_t* __restrict__ tabla)
{
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const int k1 = i >> 4, k2 = i & 15;
        lut[i] = (uint32_t) (uint8_t) tabla[2 * k1] | ((uint32_t) (uint8_t) tabla[2 * k1 + 1] << 8)
               | ((uint32_t) (uint8_t) tabla[2 * k2] << 16) | ((uint32_t) (uint8_t) tabla[2 * k2 + 1] << 24);
    }
    __syncthreads();
}

// 8b: 256 angulos con (cos, sin) en int16 empacados en uint32 (1 KB en smem); r se aplica en registros
__device__ __forceinline__ void construir_lut_8b(uint32_t* lut, const int8_t* __restrict__ tabla)
{
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tabla);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = t32[i];
    __syncthreads();
}

// Enrejado de 2b con L = 8: la ventana de un cuarteto son 12 bits -> 4 pesos int8 de una vez
__device__ __forceinline__ void construir_lut_208(uint32_t* lut, const int8_t* __restrict__ tabla)
{
    const uint16_t* t16 = reinterpret_cast<const uint16_t*>(tabla);
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) lut[i] = (uint32_t) t16[i >> 4] | ((uint32_t) t16[i & 0xFF] << 16);
    __syncthreads();
}

// Tabla uint16 de n puntos copiada de 8 en 8 (tabla y lut alineadas a 16)
__device__ __forceinline__ void construir_lut_bloque(uint32_t* lut, const int8_t* __restrict__ tabla, int n)
{
    for (int i = threadIdx.x; i < n / 8; i += blockDim.x) reinterpret_cast<uint4*>(lut)[i] = __ldg(reinterpret_cast<const uint4*>(tabla) + i);
    __syncthreads();
}

#define ARGS_GEMV const int8_t* __restrict__ xq, const float* __restrict__ xs, const float* __restrict__ xsum, \
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ centers, const uint16_t* __restrict__ gravity, \
    const uint8_t* __restrict__ sub, const int8_t* __restrict__ tabla, float s_lut, void* __restrict__ out, \
    int IN, int OUT, int NSUB
#define PASA_GEMV xq, xs, xsum, packed, centers, gravity, sub, lut, s_lut, out, IN, OUT, NSUB

// Una variante por (bits, T, RES): RES=1 -> x en dos planos int8 (valor + residuo, ver quant_x_int8_256_res); nombre gemv_int8r_v2_*.
#define UN_KERNEL(PRE, B, T, RES, LUTT, LUTN, CONSTR) \
    extern "C" __global__ void __launch_bounds__(256) PRE##_##B##b_t##T(ARGS_GEMV) \
    { __shared__ __align__(16) LUTT lut[LUTN]; CONSTR; gemv_cuerpo<B, T, RES>(PASA_GEMV); }
#define KERNELS_BITS(PRE, T, RES) \
    UN_KERNEL(PRE, 2, T, RES, uint32_t, 256, construir_lut_2b(lut, tabla)) \
    UN_KERNEL(PRE, 3, T, RES, uint32_t, 4096, construir_lut_3b(lut, tabla)) \
    UN_KERNEL(PRE, 4, T, RES, uint16_t, 256, construir_lut_puntos_u16(lut, tabla, 256)) \
    UN_KERNEL(PRE, 5, T, RES, uint16_t, 1024, construir_lut_puntos_u16(lut, tabla, 1024)) \
    UN_KERNEL(PRE, 6, T, RES, uint16_t, 4096, construir_lut_puntos_u16(lut, tabla, 4096)) \
    UN_KERNEL(PRE, 8, T, RES, uint32_t, 256, construir_lut_8b(lut, tabla))
#define KERNELS_T(T) KERNELS_BITS(gemv_int8_v2, T, 0) KERNELS_BITS(gemv_int8r_v2, T, 1)

// Variantes anchas (gemv_int8w_v2_*): 1024 hilos por bloque y el centro fuera del bucle. Con T = 4..16 son un 22-25 % mas rapidas en la
// 5070 Ti (experimentos/muse_dflash/variantes_gemv16.py). Las usa la verificacion especulativa de decode_dflash_muse.
#define UN_ANCHO(B, T, LUTT, LUTN, CONSTR) \
    extern "C" __global__ void __launch_bounds__(1024) gemv_int8w_v2_##B##b_t##T(ARGS_GEMV) \
    { __shared__ LUTT lut[LUTN]; CONSTR; gemv_cuerpo<B, T, 0, 1>(PASA_GEMV); }
#define KERNELS_ANCHOS(T) \
    UN_ANCHO(2, T, uint32_t, 256, construir_lut_2b(lut, tabla)) \
    UN_ANCHO(3, T, uint32_t, 4096, construir_lut_3b(lut, tabla)) \
    UN_ANCHO(4, T, uint16_t, 256, construir_lut_puntos_u16(lut, tabla, 256)) \
    UN_ANCHO(5, T, uint16_t, 1024, construir_lut_puntos_u16(lut, tabla, 1024)) \
    UN_ANCHO(6, T, uint16_t, 4096, construir_lut_puntos_u16(lut, tabla, 4096)) \
    UN_ANCHO(8, T, uint32_t, 256, construir_lut_8b(lut, tabla))
#ifndef XEIRON_ENREJADO
KERNELS_ANCHOS(4)
KERNELS_ANCHOS(8)
KERNELS_ANCHOS(16)
#endif

// 2b y 3b con R = 4 filas de salida a la vez (gemv_int8f_v2_*): cada lectura de x (32 B por vector) sirve a 4 filas, no a una. Con 16
// vectores el MLP de Muse baja de 0,246 a 0,118 ms (experimentos/muse_dflash/variantes_filas.py). OUT debe ser multiplo de 4.

template <int BITS, int T, int R, int EXACTO = 0>
__device__ __forceinline__ void gemv_filas(ARGS_GEMV)
{
    __shared__ __align__(16) uint32_t lut[BITS == 2 ? 256 : BITS >= 300 ? (1 << ENR_L(BITS)) / 2 : 4096];
    if constexpr (BITS >= 300) construir_lut_bloque(lut, tabla, 1 << ENR_L(BITS));
    else if (BITS == 208) construir_lut_208(lut, tabla); else if (BITS == 2) construir_lut_2b(lut, tabla); else construir_lut_3b(lut, tabla);
    const int nsub = NSUB & 0xFF;
    const bool out_bf16 = (NSUB & 0x100) != 0;
    const int lane = threadIdx.x & 31, g = lane >> 3, sb = lane & 7, nblk = IN >> 8;
    const int warps_total = gridDim.x * (blockDim.x >> 5);
    for (int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R; row0 < OUT; row0 += warps_total * R) {
        float acc[R][T];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
        for (int j = g; j < nblk; j += 4) {
            uint32_t w[R][8];
            float gs[R], cen[R], sc[R];      // escala, centro (solo lane sb == 0) y sub-bloques
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t blk = (size_t) (row0 + r) * nblk + j;
                if constexpr (BITS >= 200) {
                    uint32_t u[ENR_B(BITS)];
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(packed) + (blk * 8 + sb) * ENR_B(BITS);
                    if (ENR_B(BITS) == 2) { const uint2 a = __ldg(reinterpret_cast<const uint2*>(p)); u[0] = a.x; u[1] = a.y; }
                    else if (ENR_B(BITS) == 4) { const uint4 a = __ldg(reinterpret_cast<const uint4*>(p)); u[0] = a.x; u[1] = a.y; u[ENR_B(BITS) > 2 ? 2 : 0] = a.z; u[ENR_B(BITS) > 3 ? 3 : 0] = a.w; }
                    else for (int i = 0; i < ENR_B(BITS); ++i) u[i] = __ldg(p + i);
                    const int vivos = nblk - (j - g);
                    const uint32_t ant = ENR_L(BITS) == 2 * ENR_B(BITS) ? 0u : __shfl_up_sync(vivos >= 4 ? 0xffffffffu : (1u << (8 * vivos)) - 1u, u[ENR_B(BITS) - 1], 1);
                    enrejado_pesos<BITS>(u, sb ? ant : 0u, lut, w[r]);
                } else if (BITS == 2) {
                    const uint2 pw = __ldg(reinterpret_cast<const uint2*>(packed) + blk * 8 + sb);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) { w[r][k] = lut[(pw.x >> (8 * k)) & 0xFF]; w[r][4 + k] = lut[(pw.y >> (8 * k)) & 0xFF]; }
                } else {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(packed) + blk * 24 + sb * 3;
                    const uint32_t w0 = __ldg(p), w1 = __ldg(p + 1), w2 = __ldg(p + 2);
                    const uint32_t v0 = __byte_perm(w0, 0, 0x0012), v1 = __byte_perm(w0, w1, 0x0345);
                    const uint32_t v2 = __byte_perm(w1, w2, 0x0234), v3 = __byte_perm(w2, 0, 0x0123);
                    w[r][0] = lut[(v0 >> 12) & 0xFFF]; w[r][1] = lut[v0 & 0xFFF];
                    w[r][2] = lut[(v1 >> 12) & 0xFFF]; w[r][3] = lut[v1 & 0xFFF];
                    w[r][4] = lut[(v2 >> 12) & 0xFFF]; w[r][5] = lut[v2 & 0xFFF];
                    w[r][6] = lut[(v3 >> 12) & 0xFFF]; w[r][7] = lut[v3 & 0xFFF];
                }
                const int subi = nsub > 0 ? ((__ldg(sub + blk * 4 + (sb >> 1)) >> ((sb & 1) * 4)) & 0xF) + 1 : 16;
                gs[r] = s_lut * f16f(__ldg(gravity + blk)) * 0.0625f;
                cen[r] = EXACTO && sb == 0 ? f16f(__ldg(centers + blk)) : 0.0f;
                sc[r] = (float) subi;
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint4* px = reinterpret_cast<const uint4*>(xq + (size_t) t * IN + j * 256 + sb * 32);
                const uint4 xa = __ldg(px), xb = __ldg(px + 1);
                const float dx = __ldg(xs + (t * nblk + j) * 8 + sb);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int d = 0;
                    d = __dp4a((int) w[r][0], (int) xa.x, d); d = __dp4a((int) w[r][1], (int) xa.y, d);
                    d = __dp4a((int) w[r][2], (int) xa.z, d); d = __dp4a((int) w[r][3], (int) xa.w, d);
                    d = __dp4a((int) w[r][4], (int) xb.x, d); d = __dp4a((int) w[r][5], (int) xb.y, d);
                    d = __dp4a((int) w[r][6], (int) xb.z, d); d = __dp4a((int) w[r][7], (int) xb.w, d);
                    if (EXACTO) {   // mismo orden que gemv_cuerpo con CENTRO = 0: resultado identico bit a bit (MTP)
                        acc[r][t] = fmaf((float) d * sc[r], dx * gs[r], acc[r][t]);
                        acc[r][t] = fmaf(cen[r], __ldg(xsum + t * nblk + j), acc[r][t]);
                    } else {        // mismo orden que los kernels anchos (CENTRO = 1): el centro va aparte
                        acc[r][t] = fmaf((float) d * (gs[r] * sc[r]), dx, acc[r][t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            // Sin centro la pasada no se ejecuta (el bit 0x200 no se activa nunca), pero debe seguir en el codigo: al borrarla el compilador baja de 255 a 191
            // registros, adelanta menos lecturas de x y T = 16 sale un 9 % mas lento (experimentos/polar_enrejado/cadena_centro.py).
            if (!EXACTO && (!SIN_CENTRO || (NSUB & 0x200))) {
                const size_t rb = (size_t) (row0 + r) * nblk;
                for (int j = lane; j < nblk; j += 32) {
                    const float c = f16f(__ldg(centers + rb + j));
                    #pragma unroll
                    for (int t = 0; t < T; ++t) acc[r][t] = fmaf(c, __ldg(xsum + t * nblk + j), acc[r][t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float a = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) {
                    if (out_bf16) reinterpret_cast<uint16_t*>(out)[(size_t) t * OUT + row0 + r] = f32_to_bf16(a);
                    else reinterpret_cast<float*>(out)[(size_t) t * OUT + row0 + r] = a;
                }
            }
        }
    }
}

#define UN_FILAS_COD(NOM, COD, T, H) \
    extern "C" __global__ void __launch_bounds__(H) gemv_int8f_v2_##NOM##b_t##T(ARGS_GEMV) \
    { gemv_filas<COD, T, 4>(xq, xs, xsum, packed, centers, gravity, sub, tabla, s_lut, out, IN, OUT, NSUB); }
#define UN_FILAS(B, T, H) UN_FILAS_COD(B, B, T, H)
#ifndef XEIRON_ENREJADO
UN_FILAS(2, 4, 512)
UN_FILAS(2, 8, 512)
UN_FILAS(2, 16, 256)
UN_FILAS(3, 4, 512)
UN_FILAS(3, 8, 512)
UN_FILAS(3, 16, 256)
UN_FILAS_COD(4, 408, 8, 256)       // 4b: 239 -> 142 us con 16 vectores en el down_proj de Muse
UN_FILAS_COD(4, 408, 16, 256)
#endif
// exactos (mismo redondeo que gemv_int8_v2): para la verificacion del MTP
#define UN_FILAS_X(B, T, H) \
    extern "C" __global__ void __launch_bounds__(H) gemv_int8fx_v2_##B##b_t##T(ARGS_GEMV) \
    { gemv_filas<B, T, 4, 1>(xq, xs, xsum, packed, centers, gravity, sub, tabla, s_lut, out, IN, OUT, NSUB); }
#ifndef XEIRON_ENREJADO
UN_FILAS_X(2, 2, 512)
UN_FILAS_X(2, 3, 512)
UN_FILAS_X(2, 4, 512)
UN_FILAS_X(2, 8, 512)
UN_FILAS_X(2, 16, 256)
UN_FILAS_X(3, 2, 512)
UN_FILAS_X(3, 3, 512)
UN_FILAS_X(3, 4, 512)
UN_FILAS_X(3, 8, 512)
UN_FILAS_X(3, 16, 256)


KERNELS_T(1)
KERNELS_T(2)
KERNELS_T(3)
KERNELS_T(4)
KERNELS_T(5)
KERNELS_T(6)
KERNELS_T(7)
KERNELS_T(8)

// Bloques de tokens (decodificacion en bloque / Jacobi, 2026-10-21): el peso se lee y se decodifica UNA vez por bloque y se reutiliza
// para los T tokens. Solo sin residuo. El despacho rellena con ceros hasta 16/32/64 filas (filas de relleno: escala 0 -> aportan 0).
KERNELS_BITS(gemv_int8_v2, 16, 0)
KERNELS_BITS(gemv_int8_v2, 32, 0)
KERNELS_BITS(gemv_int8_v2, 64, 0)
#else       // XEIRON_ENREJADO: modulo aparte, solo se compila si se carga un modelo con enrejado

// Peso int8 por planos para el GEMM (mismo orden y redondeo que _predecodificar_kernel de gemm_xeiron.py) o peso denso bf16 (reconstruir_peso).
// La tabla llega normalizada a +-127 y su escala ya va dentro de gravity (reader.py).
template <int BITS, int DENSO>
__device__ __forceinline__ void enrejado_expandir(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ sub, const uint16_t* __restrict__ centers,
                                                  const uint16_t* __restrict__ gravity, const int8_t* __restrict__ tabla, void* __restrict__ out, int NB)
{
    __shared__ __align__(16) uint32_t lut[BITS >= 300 ? (1 << ENR_L(BITS)) / 2 : 4096];
    if constexpr (BITS >= 300) construir_lut_bloque(lut, tabla, 1 << ENR_L(BITS)); else construir_lut_208(lut, tabla);
    const int lane = threadIdx.x & 31, g = lane >> 3, sb = lane & 7, warps = gridDim.x * (blockDim.x >> 5);
    for (int b0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4; b0 < NB; b0 += warps * 4) {
        const size_t blk = (size_t) b0 + g;
        const bool hay = blk < (size_t) NB;
        uint32_t u[ENR_B(BITS)], w[8];
        const uint32_t* p = reinterpret_cast<const uint32_t*>(packed) + (blk * 8 + sb) * ENR_B(BITS);
        #pragma unroll
        for (int i = 0; i < ENR_B(BITS); ++i) u[i] = hay ? __ldg(p + i) : 0u;
        const uint32_t ant = __shfl_up_sync(0xffffffffu, u[ENR_B(BITS) - 1], 1);
        if (!hay) continue;
        enrejado_pesos<BITS>(u, sb ? ant : 0u, lut, w);
        const int subi = ((__ldg(sub + blk * 4 + (sb >> 1)) >> ((sb & 1) * 4)) & 0xF) + 1;
        if (DENSO) {
            const float gs = f16f(__ldg(gravity + blk)) * (float) subi / (16.0f * 127.0f), c = f16f(__ldg(centers + blk));
            uint16_t* o = reinterpret_cast<uint16_t*>(out) + blk * 256 + sb * 32;
            #pragma unroll
            for (int q = 0; q < 8; ++q)
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[4 * q + i] = f32_to_bf16(fmaf(gs, (float) (int8_t) (w[q] >> (8 * i)), c));
        } else {
            uint32_t v[4][2] = {};
            #pragma unroll
            for (int q = 0; q < 8; ++q)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int t = (int) (int8_t) (w[q] >> (8 * i)) * subi;
                    v[i][q >> 2] |= ((uint32_t) ((t + (t >= 0 ? 8 : -8)) / 16) & 0xFFu) << (8 * (q & 3));
                }
            #pragma unroll
            for (int i = 0; i < 4; ++i) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + blk * 256 + i * 64 + sb * 8) = make_uint2(v[i][0], v[i][1]);
        }
    }
}

#define KERNELS_ENR_T(B, T, LUTT, LUTN, CONSTR) UN_KERNEL(gemv_int8_v2, B, T, 0, LUTT, LUTN, CONSTR)
#define KERNELS_ENR(B, LUTT, LUTN, CONSTR) \
    KERNELS_ENR_T(B, 1, LUTT, LUTN, CONSTR) KERNELS_ENR_T(B, 2, LUTT, LUTN, CONSTR) KERNELS_ENR_T(B, 3, LUTT, LUTN, CONSTR) \
    UN_FILAS(B, 4, 256) UN_FILAS(B, 8, 256) UN_FILAS(B, 16, 256) \
    extern "C" __global__ void __launch_bounds__(256) enrejado_int8_##B(const uint8_t* p, const uint8_t* s, const uint16_t* c, const uint16_t* g, const int8_t* t, void* o, int NB) \
    { enrejado_expandir<B, 0>(p, s, c, g, t, o, NB); } \
    extern "C" __global__ void __launch_bounds__(256) enrejado_denso_##B(const uint8_t* p, const uint8_t* s, const uint16_t* c, const uint16_t* g, const int8_t* t, void* o, int NB) \
    { enrejado_expandir<B, 1>(p, s, c, g, t, o, NB); }
#ifndef XEIRON_TENSOR
KERNELS_ENR(208, uint32_t, 4096, construir_lut_208(lut, tabla))
KERNELS_ENR(312, uint16_t, 4096, construir_lut_bloque(reinterpret_cast<uint32_t*>(lut), tabla, 4096))
KERNELS_ENR(412, uint16_t, 4096, construir_lut_bloque(reinterpret_cast<uint32_t*>(lut), tabla, 4096))
#else
// ---------------------------------------------------------------------------------------------------------------------------------------
// GEMM con tensor cores (mma.sync m16n8k32, int8) para verificar 8 o 16 tokens a la vez (XEIRON_TENSOR: modulo aparte, sm_80 o posterior).
// Sirve para el enrejado y para el polar de siempre de 2 a 6 bits: los dos guardan cada pareja en 2b bits seguidos y se leen con una tabla por
// pareja de 2^L puntos; sin enrejado L = 2b (codigos 204, 306, 408, 510 y 612). Con centro o sin el. OUT multiplo de 16.
//
// Un warp lleva 16 filas de salida x 1/WK de los bloques de entrada. Por cada subbloque (32 pesos por fila = un anillo) hace una mma por cada
// 8 tokens: 16 filas x 32 pesos x 8 tokens de una vez, en lugar de 8 dp4a por fila y token. Como el anillo cubre justo los 32 pesos que
// multiplica la mma, su escala se aplica a la suma entera, igual que en gemv_filas.
//   - Los pesos van de la VRAM a la memoria compartida con cp.async, NST - 1 bloques por delante. Delante de cada fila hay 16 bytes a cero:
//     son los bits anteriores al primer punto de un bloque.
//   - x llega ya en el orden de la mma (quant_x_*_tc8 y _tc16): una lectura de 16 B por lane trae dos subbloques de 8 tokens.
//   - La suma es siempre (c0 + c1) + (c2 + c3), con c = cada cuarto de los bloques de entrada: el resultado no depende de WK, o sea, del reparto.
//   - Entero a decimal sin cvt (que va a un cuarto de velocidad): la suma empieza en 0x4B400000 = 12582912 + n leido como decimal.
//     Con g = gravity * anillo exacto en 18 bits, fma(f, g, -12582912 g) es n * g redondeado una sola vez.
// Ideas vistas en ember-engine, Basalt y Strata (MIT); codigo propio. Reparto de la mma: manual PTX, 9.7.16.5.10.

__device__ __forceinline__ void tc_copia16(void* s, const void* g)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t) __cvta_generic_to_shared(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void tc_cierra() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void tc_espera() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

#define TC_SESGO 0x4B400000
__device__ __forceinline__ void tc_mma(float (&f)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    int d0 = TC_SESGO, d1 = TC_SESGO, d2 = TC_SESGO, d3 = TC_SESGO;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    f[0] = __int_as_float(d0); f[1] = __int_as_float(d1); f[2] = __int_as_float(d2); f[3] = __int_as_float(d3);
}

#define ARGS_TC const uint8_t* __restrict__ xq, const float* __restrict__ xs, const float* __restrict__ xsum, const uint8_t* __restrict__ packed, \
    const uint16_t* __restrict__ centers, const uint16_t* __restrict__ gravity, \
    const uint8_t* __restrict__ sub, const int8_t* __restrict__ tabla, float s_lut, void* __restrict__ out, int IN, int OUT, int FLAGS

template <int BITS, int PASES, int WR, int WK, int NST>
__device__ __forceinline__ void gemm_tc(ARGS_TC)
{
    constexpr int B = ENR_B(BITS), L = ENR_L(BITS), K = 2 * B, BY = 32 * B, PASO = BY + 16, T8 = 8 * PASES;
    constexpr uint32_t M = ((1u << L) - 1) << 1;
    __shared__ __align__(16) uint8_t W[WR * WK][NST][16 * PASO];      // la ultima palabra que pide una lane puede caer en la fila siguiente o en lut: se lee, no se usa
    __shared__ __align__(16) uint32_t lut[(1 << L) / 2];
    static_assert(WK == 2 || WK == 4, "la suma va por cuartos");
    __shared__ float part[WR][WK][16][T8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3, wr = warp % WR, kp = warp / WR, nblk = IN >> 8;
    uint8_t* const mia = W[warp][0];
    for (int i = lane; i < NST * 16; i += 32) *reinterpret_cast<uint4*>(mia + i * PASO) = make_uint4(0u, 0u, 0u, 0u);
    construir_lut_bloque(lut, tabla, 1 << L);

    // Constantes de la lane. Cuarteto A: pesos 4c..4c+3 del subbloque; B: los 16 siguientes. Cada uno acaba en el bit `fin`; se juntan los 4 bytes
    // que terminan en el byte e = fin / 8 (el primero en los bits altos) y sobran `tr` bits por abajo.
    const int finA = 4 * B * (c + 1), eA = finA >> 3, eB = (finA + 16 * B) >> 3, tr = 8 * (eA + 1) - finA;
    // Primera de las dos palabras que contienen la ventana de cada cuarteto (V = L + 2b bits). Con 2b y 3b las del B empiezan una despues de las del A.
    constexpr int V = L + K, SOLAPA = B <= 3;
    const int w0 = L > K || B < 5 ? (c ? 0 : -1) : (finA - V) >> 5, wB = B <= 4 ? w0 + (SOLAPA ? 1 : 2) : (finA + 16 * B - V) >> 5;
    uint32_t selA = 0, selB = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { selA |= (uint32_t) max(0, min(eA - i - 4 * w0, 7)) << (4 * i); selB |= (uint32_t) max(0, min(eB - i - 4 * wB, 7)) << (4 * i); }
    const int s1 = tr + K - 1, s2 = tr - 1;
    uint32_t de[B], a[B];                                  // origen y destino de las copias de esta lane (32 B vectores de 16 B por bloque y 16 filas)
    #pragma unroll
    for (int r = 0; r < B; ++r) { const int i = 32 * r + lane, f = i / (2 * B), s = i % (2 * B); de[r] = (uint32_t) (f * nblk * BY + s * 16); a[r] = (uint32_t) (f * PASO + 16 + s * 16); }
    const int j0 = kp * nblk / WK, j1 = (kp + 1) * nblk / WK, medio = WK == 2 ? (2 * kp + 1) * nblk / 4 : -1;

    const float inv = 1.0f / s_lut;                        // el centro se suma antes de multiplicar por s_lut
    const bool anillos = (FLAGS & 0xFF) != 0;
    struct Cab { float g0, g1, c0, c1; uint32_t s0, s1; float4 m; };
    struct Ent { uint4 x[PASES]; float4 s[2]; };

    for (int u = blockIdx.x; u * WR * 16 < OUT; u += gridDim.x) {
        const int fila0 = (u * WR + wr) * 16;
        const bool vale = fila0 < OUT;
        float acc[PASES][4], antes[PASES][4];           // antes: primer cuarto del warp, si lleva dos
        #pragma unroll
        for (int p = 0; p < PASES; ++p)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[p][i] = antes[p][i] = 0.0f;
        if (vale && j0 < j1) {
            const uint8_t* base = packed + (size_t) fila0 * nblk * BY;
            auto pide = [&](int st, int j) {
                if (j < j1) {
                    #pragma unroll
                    for (int r = 0; r < B; ++r) tc_copia16(mia + st * (16 * PASO) + a[r], base + (de[r] + (uint32_t) (j * BY)));
                }
                tc_cierra();
            };
            const uint16_t* pg = gravity + (size_t) (fila0 + g) * nblk;
            const uint16_t* pc = centers + (size_t) (fila0 + g) * nblk;
            const float* pm = xsum + c * (2 * PASES);
            const uint32_t* pn = reinterpret_cast<const uint32_t*>(sub) + (size_t) (fila0 + g) * nblk;
            auto cabeza = [&](Cab& h, int j) { h.g0 = f16f(__ldg(pg + j)); h.g1 = f16f(__ldg(pg + 8 * nblk + j)); h.s0 = h.s1 = 0xFFFFFFFFu;
                if (anillos) { h.s0 = __ldg(pn + j); h.s1 = __ldg(pn + 8 * nblk + j); }
                if (!SIN_CENTRO) {
                    h.c0 = f16f(__ldg(pc + j)) * inv; h.c1 = f16f(__ldg(pc + 8 * nblk + j)) * inv;
                    if constexpr (PASES == 2) h.m = __ldg(reinterpret_cast<const float4*>(pm + (size_t) j * 16));
                    else { const float2 p = __ldg(reinterpret_cast<const float2*>(pm + (size_t) j * 8)); h.m = make_float4(p.x, p.y, 0.f, 0.f); }
                }
            };
            const uint4* px = reinterpret_cast<const uint4*>(xq + (size_t) g * IN + (size_t) j0 * 256) + c;
            const float* ps = xs + ((size_t) j0 * 8 * 4 + c) * (2 * PASES);
            auto entrada = [&](Ent& e) {
                e.x[0] = __ldg(px);
                if constexpr (PASES == 2) { e.x[1] = __ldg(px + IN / 2); e.s[0] = __ldg(reinterpret_cast<const float4*>(ps)); e.s[1] = __ldg(reinterpret_cast<const float4*>(ps + 16)); }
                else { const float2 p = __ldg(reinterpret_cast<const float2*>(ps)), q = __ldg(reinterpret_cast<const float2*>(ps + 8)); e.s[0] = make_float4(p.x, p.y, 0.f, 0.f); e.s[1] = make_float4(q.x, q.y, 0.f, 0.f); }
                px += 4; ps += 16 * PASES;
            };
            #pragma unroll
            for (int i = 0; i < NST - 1; ++i) pide(i, j0 + i);
            Cab h, h2; Ent e, e2;
            cabeza(h2, j0); entrada(e2);
            int st = 0;
            #pragma unroll 1
            for (int j = j0; j < j1; ++j) {
                if (WK == 2 && j == medio) {
                    #pragma unroll
                    for (int p = 0; p < PASES; ++p)
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) { antes[p][i] = acc[p][i]; acc[p][i] = 0.0f; }
                }
                int sig = st + NST - 1; if (sig >= NST) sig -= NST;
                pide(sig, j + NST - 1);
                h = h2;
                if (j + 1 < j1) cabeza(h2, j + 1);
                tc_espera<NST - 1>();
                __syncwarp();
                const uint32_t* fw = reinterpret_cast<const uint32_t*>(mia + st * (16 * PASO) + g * PASO + 16) + w0;
                if (!SIN_CENTRO) {
                    #pragma unroll
                    for (int q = 0; q < PASES; ++q) {
                        const float x0 = q ? h.m.z : h.m.x, x1 = q ? h.m.w : h.m.y;
                        acc[q][0] = fmaf(h.c0, x0, acc[q][0]); acc[q][1] = fmaf(h.c0, x1, acc[q][1]); acc[q][2] = fmaf(h.c1, x0, acc[q][2]); acc[q][3] = fmaf(h.c1, x1, acc[q][3]);
                    }
                }
                const float m0 = -0.9375f * h.g0, m1 = -0.9375f * h.g1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    e = e2;
                    if (p < 3 || j + 1 < j1) entrada(e2);
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int sb = 2 * p + s;
                        uint32_t w[4];                       // w[0], w[2]: fila g; w[1], w[3]: fila g + 8
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const uint32_t* q = fw + r * (2 * PASO) + sb * B;
                            const uint32_t* z = B <= 4 ? q + 2 : q + (wB - w0);
                            const uint32_t u0 = q[0], u1 = q[1], u2 = z[0], u3 = SOLAPA ? 0u : z[1];
                            const uint32_t vA = __byte_perm(u0, u1, selA), vB = SOLAPA ? __byte_perm(u1, u2, selB) : __byte_perm(u2, u3, selB);
                            const uint8_t* l = reinterpret_cast<const uint8_t*>(lut);
                            w[r] = __byte_perm(*reinterpret_cast<const uint16_t*>(l + ((vA >> s1) & M)), *reinterpret_cast<const uint16_t*>(l + ((vA >> s2) & M)), 0x5410);
                            w[2 + r] = __byte_perm(*reinterpret_cast<const uint16_t*>(l + ((vB >> s1) & M)), *reinterpret_cast<const uint16_t*>(l + ((vB >> s2) & M)), 0x5410);
                        }
                        // gravity * (nibble + 1) / 16: el nibble entra en la mantisa de un numero entre 1 y 2 (1 + n/16) y se le resta 15/16
                        const uint32_t n0 = 4 * sb <= 19 ? h.s0 << (19 - 4 * sb < 0 ? 0 : 19 - 4 * sb) : h.s0 >> (4 * sb - 19 < 0 ? 0 : 4 * sb - 19);
                        const uint32_t n1 = 4 * sb <= 19 ? h.s1 << (19 - 4 * sb < 0 ? 0 : 19 - 4 * sb) : h.s1 >> (4 * sb - 19 < 0 ? 0 : 4 * sb - 19);
                        const float g0 = fmaf(h.g0, __uint_as_float((n0 & 0x780000u) | 0x3F800000u), m0), g1 = fmaf(h.g1, __uint_as_float((n1 & 0x780000u) | 0x3F800000u), m1);
                        const float r0 = g0 * -12582912.0f, r1 = g1 * -12582912.0f;
                        #pragma unroll
                        for (int q = 0; q < PASES; ++q) {
                            float f[4];
                            tc_mma(f, w[0], w[1], w[2], w[3], s ? e.x[q].z : e.x[q].x, s ? e.x[q].w : e.x[q].y);
                            const float d0 = q ? e.s[s].z : e.s[s].x, d1 = q ? e.s[s].w : e.s[s].y;
                            acc[q][0] = fmaf(fmaf(f[0], g0, r0), d0, acc[q][0]); acc[q][1] = fmaf(fmaf(f[1], g0, r0), d1, acc[q][1]);
                            acc[q][2] = fmaf(fmaf(f[2], g1, r1), d0, acc[q][2]); acc[q][3] = fmaf(fmaf(f[3], g1, r1), d1, acc[q][3]);
                        }
                    }
                }
                __syncwarp();
                if (++st == NST) st = 0;
            }
            tc_espera<0>();
        }
        {
            #pragma unroll
            for (int q = 0; q < PASES; ++q)
                #pragma unroll
                for (int i = 0; i < 4; ++i) { if (WK == 2) acc[q][i] = antes[q][i] + acc[q][i]; part[wr][kp][g + 8 * (i >> 1)][8 * q + 2 * c + (i & 1)] = acc[q][i]; }
            __syncthreads();
        }
        if (vale && kp == 0) {
            #pragma unroll
            for (int q = 0; q < PASES; ++q)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = g + 8 * (i >> 1), t = 8 * q + 2 * c + (i & 1);
                    float v = acc[q][i] + part[wr][1][f][t];
                    if (WK == 4) { const float b = part[wr][WK == 4 ? 2 : 0][f][t] + part[wr][WK == 4 ? 3 : 0][f][t]; v += b; }
                    v *= s_lut;
                    const size_t o = (size_t) t * OUT + fila0 + f;
                    if (FLAGS & 0x100) reinterpret_cast<uint16_t*>(out)[o] = f32_to_bf16(v); else reinterpret_cast<float*>(out)[o] = v;
                }
        }
        __syncthreads();
    }
}

#define UN_TC(BITS, T, WR, WK, OCU) \
    extern "C" __global__ void __launch_bounds__(32 * WR * WK, OCU) gemm_tc_##BITS##b_t##T##_##WR##x##WK(ARGS_TC) \
    { gemm_tc<BITS, T / 8, WR, WK, 2>(xq, xs, xsum, packed, centers, gravity, sub, tabla, s_lut, out, IN, OUT, FLAGS); }
#define TC_FORMAS(BITS, T) UN_TC(BITS, T, 2, 2, 4) UN_TC(BITS, T, 1, 4, 6) UN_TC(BITS, T, 1, 2, 8)
// (4, 2) solo donde no pasa de 48 KB de memoria compartida. Un modulo por formato: solo se compila lo que usa el modelo.
TC_FORMAS(XEIRON_TENSOR, 8) TC_FORMAS(XEIRON_TENSOR, 16)
#if XEIRON_TENSOR < 400
#define TC_ANCHA(BITS, T) UN_TC(BITS, T, 4, 2, 2)          // un nivel mas de macro: con ## el codigo no se sustituiria
TC_ANCHA(XEIRON_TENSOR, 8) TC_ANCHA(XEIRON_TENSOR, 16)
#endif

#define UN_QUANT_TC(NOM, HAD, T) \
    extern "C" __global__ void NOM##_tc##T(const uint16_t* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xs, float* __restrict__ xsum, int IN) \
    { quant_x_cuerpo<0, HAD, T / 8>(x, xq, xs, xsum, IN); }
UN_QUANT_TC(quant_x_int8_256, 0, 8) UN_QUANT_TC(quant_x_int8_256, 0, 16) UN_QUANT_TC(quant_x_had64_int8_256, 1, 8) UN_QUANT_TC(quant_x_had64_int8_256, 1, 16)
#endif
#endif
