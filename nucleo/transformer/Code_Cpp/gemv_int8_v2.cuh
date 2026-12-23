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
template <int RES, int HAD64>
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
                if (BITS == 2) {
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
                const float cen = CENTRO ? 0.0f : f16f(__ldg(centers + blk)) * center_mask;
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
                        acc[t] = fmaf(cen, __ldg(xsum + t * nblk + j), acc[t]);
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
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        const int k1 = i >> 6, k2 = i & 63;
        lut[i] = (uint32_t) (uint8_t) tabla[2 * k1] | ((uint32_t) (uint8_t) tabla[2 * k1 + 1] << 8)
               | ((uint32_t) (uint8_t) tabla[2 * k2] << 16) | ((uint32_t) (uint8_t) tabla[2 * k2 + 1] << 24);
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

#define ARGS_GEMV const int8_t* __restrict__ xq, const float* __restrict__ xs, const float* __restrict__ xsum, \
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ centers, const uint16_t* __restrict__ gravity, \
    const uint8_t* __restrict__ sub, const int8_t* __restrict__ tabla, float s_lut, void* __restrict__ out, \
    int IN, int OUT, int NSUB
#define PASA_GEMV xq, xs, xsum, packed, centers, gravity, sub, lut, s_lut, out, IN, OUT, NSUB

// Una variante por (bits, T, RES): RES=1 -> x en dos planos int8 (valor + residuo, ver quant_x_int8_256_res); nombre gemv_int8r_v2_*.
#define UN_KERNEL(PRE, B, T, RES, LUTT, LUTN, CONSTR) \
    extern "C" __global__ void __launch_bounds__(256) PRE##_##B##b_t##T(ARGS_GEMV) \
    { __shared__ LUTT lut[LUTN]; CONSTR; gemv_cuerpo<B, T, RES>(PASA_GEMV); }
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
KERNELS_ANCHOS(4)
KERNELS_ANCHOS(8)
KERNELS_ANCHOS(16)

// 2b y 3b con R = 4 filas de salida a la vez (gemv_int8f_v2_*): cada lectura de x (32 B por vector) sirve a 4 filas, no a una. Con 16
// vectores el MLP de Muse baja de 0,246 a 0,118 ms (experimentos/muse_dflash/variantes_filas.py). OUT debe ser multiplo de 4.

template <int BITS, int T, int R, int EXACTO = 0>
__device__ __forceinline__ void gemv_filas(ARGS_GEMV)
{
    __shared__ uint32_t lut[BITS == 2 ? 256 : 4096];
    if (BITS == 2) construir_lut_2b(lut, tabla); else construir_lut_3b(lut, tabla);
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
                if (BITS == 2) {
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
            if (!EXACTO) {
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

#define UN_FILAS(B, T, H) \
    extern "C" __global__ void __launch_bounds__(H) gemv_int8f_v2_##B##b_t##T(ARGS_GEMV) \
    { gemv_filas<B, T, 4>(xq, xs, xsum, packed, centers, gravity, sub, tabla, s_lut, out, IN, OUT, NSUB); }
UN_FILAS(2, 4, 512)
UN_FILAS(2, 8, 512)
UN_FILAS(2, 16, 256)
UN_FILAS(3, 4, 512)
UN_FILAS(3, 8, 512)
UN_FILAS(3, 16, 256)
// exactos (mismo redondeo que gemv_int8_v2): para la verificacion del MTP
#define UN_FILAS_X(B, T, H) \
    extern "C" __global__ void __launch_bounds__(H) gemv_int8fx_v2_##B##b_t##T(ARGS_GEMV) \
    { gemv_filas<B, T, 4, 1>(xq, xs, xsum, packed, centers, gravity, sub, tabla, s_lut, out, IN, OUT, NSUB); }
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
