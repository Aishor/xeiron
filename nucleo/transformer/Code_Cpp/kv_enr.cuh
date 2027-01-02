// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// kv_enr.cuh - cache KV de las capas globales con el codec polar con ENREJADO de XEIRON (KV_BITS = 4 o 5, L = 12) y atencion que la lee comprimida.
//
// Antes de comprimir, cada vector de cabeza (128 valores) pasa por una transformada propia de la capa y de la cabeza: k' = Tk (k - mk), v' = Tv (v - mv).
//   - q' = Tk^-T q da q'.k' = q.k - q.mk, y ese termino es igual para todas las posiciones: el softmax no cambia. Restar mk sale gratis.
//   - salida = Tv^-1 o' + mv, porque los pesos del softmax suman 1.
//   - Tk y Tv se aprenden una vez por modelo (tools/calibrar_kv_enr.py): reparten el error del codec segun lo que miran las consultas y lo que sale por
//     o_proj. Sin fichero son el Hadamard de 128 y medias cero.
// Cada vector se guarda como un bloque de pesos en pequeno: gravity fp16 (reajustada por minimos cuadrados tras elegir los puntos), 4 anillos de 4 bits (uno
// cada 32 valores) y 64 parejas de 2 * KV_BITS bits: un byte por pareja y, a 5 bits, un plano mas con los 2 bits altos de las 64. El punto de la pareja t sale
// de una tabla de 4096: a 4 bits, indice = (byte[t-1] & 15) << 8 | byte[t]; a 5, (byte[t-1] & 3) << 10 | alto[t] << 8 | byte[t] (0 antes del primero).
// 68 u 84 B por vector: 4,25 o 5,25 bits por valor.
//
// Los pesos se comprimen una vez; aqui se comprime en marcha cada token (kv_enr_escribir), con Viterbi: un bloque de 256 hilos por vector, 4096 candidatos por pareja.
//
// Atencion (kv_enr_atencion), T = 1..16 consultas de 32 cabezas con 2 cabezas KV (16 consultas por cabeza KV):
//   - Un bloque de 256 hilos lleva 8 tokens (128 filas; un warp = 16 filas = un token) de una cabeza KV y recorre trozos de 64 posiciones, uno de cada S. Cada trozo
//     se descomprime UNA vez para las 128 filas. Los codigos del trozo siguiente viajan con cp.async mientras se multiplica.
//   - q'.k' en int8 (mma m16n8k32): los 32 valores que cubre son justo un anillo de k, asi que su escala se aplica a la suma.
//   - softmax en linea por fila (maximo y suma) y p.v' en fp16 (mma m16n8k16), sumando en fp16 dentro del trozo y en fp32 entre trozos.
//   - kv_enr_reducir junta los S parciales y deshace la transformada.
// La longitud valida sale de un contador en la GPU: el mismo grafo sirve para cualquier contexto. sm_80 o posterior.

#ifndef KV_BITS
#define KV_BITS 4
#endif
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef int int32_t;

#define INF __int_as_float(0x7f800000)
#define HD 128                  // dimension de la cabeza
#define G 16                    // cabezas de consulta por cabeza KV
#define PP 64                   // posiciones por trozo
#define NP 64                   // parejas por vector
#define NB (16 * KV_BITS)       // bytes de codigos por vector

__device__ __forceinline__ float bf16f(uint16_t v) { return __uint_as_float(((uint32_t) v) << 16); }
__device__ __forceinline__ float f16f(uint16_t v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v)); return f; }
__device__ __forceinline__ uint16_t f16r(float f) { uint16_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ uint16_t bf16r(float f) { uint16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ uint32_t f16x2(float a, float b) { return (uint32_t) f16r(a) | ((uint32_t) f16r(b) << 16); }
__device__ __forceinline__ uint32_t suma_f16x2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t por_f16x2(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }

// 16 filas de 128 por una matriz de 128 x 128 con tensor cores: y[f][n] = suma_k M[n][k] x[f][k]. M en fp16 por filas, x en fp16 (B y A de la mma), suma en fp32.
// Un warp calcula 32 de los 128 valores de las 16 filas; carga() trae su parte de M de una sola vez.
struct Matriz {
    uint32_t b[4][8][2];                                  // [grupo de 8 salidas][grupo de 16 entradas]
    __device__ __forceinline__ void carga(const uint16_t* __restrict__ M, int warp, int lane)
    {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t* f = reinterpret_cast<const uint32_t*>(M + (32 * warp + 8 * n + (lane >> 2)) * HD) + (lane & 3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { b[n][k][0] = __ldg(f + 8 * k); b[n][k][1] = __ldg(f + 8 * k + 4); }
        }
    }
    // a[k] = filas g y g + 8, entradas 16k + 2c, +1, +8, +9 (g = lane / 4, c = lane % 4) -> y[n] = filas g, g, g + 8, g + 8 y salidas 32 warp + 8n + 2c, +1
    __device__ __forceinline__ void por(const uint32_t (&a)[8][4], float (&y)[4][4]) const
    {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            y[n][0] = y[n][1] = y[n][2] = y[n][3] = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                             : "+f"(y[n][0]), "+f"(y[n][1]), "+f"(y[n][2]), "+f"(y[n][3]) : "r"(a[k][0]), "r"(a[k][1]), "r"(a[k][2]), "r"(a[k][3]), "r"(b[n][k][0]), "r"(b[n][k][1]));
        }
    }
};
// Lo anterior con x en memoria compartida: [16][128 y 8 de separacion, para que las 8 filas que lee un warp caigan en bancos distintos] fp16
__device__ __forceinline__ void trae_a(const uint16_t (*x)[HD + 8], int lane, uint32_t (&a)[8][4])
{
    const int g = lane >> 2, c = 2 * (lane & 3);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        a[k][0] = *reinterpret_cast<const uint32_t*>(&x[g][16 * k + c]); a[k][1] = *reinterpret_cast<const uint32_t*>(&x[g + 8][16 * k + c]);
        a[k][2] = *reinterpret_cast<const uint32_t*>(&x[g][16 * k + c + 8]); a[k][3] = *reinterpret_cast<const uint32_t*>(&x[g + 8][16 * k + c + 8]);
    }
}
__device__ __forceinline__ uint32_t bf16x2(float a, float b) { return (uint32_t) bf16r(a) | ((uint32_t) bf16r(b) << 16); }

// ---------------------------------------------------------------------------------------------------------------------------------------
// Comprimir y guardar. k, v [NKV, T, 128] bf16 -> kc, vc [NKV, L, NB] y cab [NKV, L, 4] = (gravity k, anillos k, gravity v, anillos v) en pos .. pos+T-1.
// tk, tv [NKV, 128, 128] fp16 y mk, mv [NKV, 128] fp32. grid: hasta 2 * NKV * T bloques de 256 hilos (los que sobren de trabajo dan mas vueltas).
//
// Viterbi en enteros. Una palabra de 12 bits es (estado p del que se sale | m libres | estado s al que se llega): 4 | 4 | 4 bits a 4 bits por valor y 2 | 8 | 2 a 5.
// Cada hilo lleva una p y una s y mira 16 m; con el coste acumulado de p, el minimo entre los hilos de la misma s es el coste nuevo de s.
// puntos [16][256] = tabla en el orden (vuelta, hilo): x | y << 8 | (x^2 + y^2) << 16. Distancias en 1/32 de unidad^2; el indice viaja en los bits bajos del minimo.
#define TOPE 0x1FFFFF
#if KV_BITS == 4
#define HILO(w) (((w) & 15) << 4 | (w) >> 8)              // palabra -> hilo y vuelta en los que se mira
#define VUELTA(w) ((w) >> 4 & 15)
#else
#define HILO(w) (((w) & 3) << 6 | ((w) >> 10) << 4 | ((w) >> 2 & 15))
#define VUELTA(w) ((w) >> 6 & 15)
#endif
extern "C" __global__ void __launch_bounds__(256) kv_enr_escribir(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, uint16_t* __restrict__ cab, const uint4* __restrict__ puntos, const uint16_t* __restrict__ tk, const float* __restrict__ mk,
    const uint16_t* __restrict__ tv, const float* __restrict__ mv, const int64_t* __restrict__ pos, float s_tab, int NKV, int T, int L)
{
    __shared__ __align__(16) uint32_t C[16][256];
    __shared__ __align__(16) float xs[HD];
    __shared__ __align__(8) int2 xq[NP];
    __shared__ float y[HD], rad[4], mc[2][2];
#if KV_BITS == 4
    __shared__ uint32_t J[2][16];                         // coste de cada estado
    __shared__ uint8_t atras[NP][16];                     // p << 4 | m
#else
    __shared__ uint32_t J[2][4][2];                       // (coste << 10 | p << 8 | m) de cada estado, por mitades de p
    __shared__ uint32_t atras[NP][4][2];
#endif
    __shared__ __align__(4) uint8_t cod[NB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if KV_BITS == 4
    const int p = tid & 15, s = tid >> 4;
#else
    const int p = tid >> 4 & 3, s = tid >> 6;
#endif
    #pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(C)[256 * i + tid] = __ldg(puntos + 256 * i + tid);
    const int64_t p0 = pos[0];
    for (int e = blockIdx.x; e < 2 * NKV * T; e += gridDim.x) {
        const int es_v = e & 1, h = (e >> 1) % NKV, t = (e >> 1) / NKV;
        if (tid < HD) xs[tid] = bf16f((es_v ? v : k)[((size_t) h * T + t) * HD + tid]) - (es_v ? mv : mk)[h * HD + tid];
        uint4 f[HD / 8];
        if (tid < HD) {
            const uint4* m = reinterpret_cast<const uint4*>((es_v ? tv : tk) + ((size_t) h * HD + tid) * HD);
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) f[j] = __ldg(m + j);
        }
        __syncthreads();
        if (tid < HD) {
            float a = 0.f;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                const float4 x = reinterpret_cast<const float4*>(xs)[2 * j], z = reinterpret_cast<const float4*>(xs)[2 * j + 1];
                a = fmaf(f16f((uint16_t) f[j].x), x.x, fmaf(f16f((uint16_t) (f[j].x >> 16)), x.y, fmaf(f16f((uint16_t) f[j].y), x.z, fmaf(f16f((uint16_t) (f[j].y >> 16)), x.w, a))));
                a = fmaf(f16f((uint16_t) f[j].z), z.x, fmaf(f16f((uint16_t) (f[j].z >> 16)), z.y, fmaf(f16f((uint16_t) f[j].w), z.z, fmaf(f16f((uint16_t) (f[j].w >> 16)), z.w, a))));
            }
            y[tid] = a;
        }
        __syncthreads();
        float yx = 0.f, yy = 0.f;                         // la pareja de este hilo
        if (tid < NP) {
            yx = y[2 * tid]; yy = y[2 * tid + 1];
            float r = yx * yx + yy * yy;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o));
            if ((lane & 15) == 0) rad[tid >> 4] = sqrtf(r);
        }
        __syncthreads();
        const float g = fmaxf(fmaxf(fmaxf(rad[0], rad[1]), fmaxf(rad[2], rad[3])), 1e-6f);
        uint32_t an = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) an |= (uint32_t) ((int) fminf(fmaxf(ceilf(rad[i] / g * 16.f), 1.f), 16.f) - 1) << (4 * i);
        const float n = (float) ((an >> (4 * (tid >> 4 & 3)) & 15u) + 1u);
        if (tid < NP) {
            const float a = 64.f * 16.f / (g * n * s_tab);        // 2 x en 1/32
            const int X = __float2int_rn(yx * a), Y = __float2int_rn(yy * a);
            xq[tid] = make_int2((-X & 0xFFFF) | (int) ((uint32_t) -Y << 16), (int) (((uint32_t) (X * X) + (uint32_t) (Y * Y)) >> 7) + 4);
        }
#if KV_BITS == 4
        if (tid < 16) J[0][tid] = tid ? TOPE : 0u;
#else
        if (tid < 8) J[0][tid >> 1][tid & 1] = tid >> 1 ? 0xFFFFFFFFu : 0u;
#endif
        __syncthreads();
        for (int q = 0; q < NP; ++q) {
            const int2 x = xq[q];
            uint32_t v1 = 0xFFFFFFFFu;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t w = C[i][tid];
                int d;
                asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(x.x), "r"(w), "r"((int) (w >> 16 << 5) + x.y));      // 32 |c - x|^2
                v1 = min(v1, (uint32_t) d << 4 | i);
            }
#if KV_BITS == 4
            v1 = (min(v1 >> 4, (uint32_t) TOPE) + J[q & 1][p]) << 8 | p << 4 | (v1 & 15u);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) v1 = min(v1, __shfl_xor_sync(0xffffffffu, v1, o));
            if (p == 0) { J[(q & 1) ^ 1][s] = min(v1 >> 8, (uint32_t) TOPE); atras[q][s] = (uint8_t) v1; }
#else
            v1 = (min(v1 >> 4, (uint32_t) TOPE) + min(min(J[q & 1][p][0], J[q & 1][p][1]) >> 10, (uint32_t) TOPE)) << 10 | p << 8 | (v1 & 15u) << 4 | (tid & 15);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v1 = min(v1, __shfl_xor_sync(0xffffffffu, v1, o));
            if (lane == 0) J[(q & 1) ^ 1][s][warp & 1] = atras[q][s][warp & 1] = v1;
#endif
            __syncthreads();
        }
        if (tid == 0) {                                   // hacia atras. NP es par: el ultimo coste esta en J[0]
            int z = 0;
#if KV_BITS == 4
            #pragma unroll
            for (int i = 1; i < 16; ++i) if (J[0][i] < J[0][z]) z = i;
            for (int q = NP - 1; q >= 0; --q) { const int a = atras[q][z]; cod[q] = (uint8_t) ((a & 15) << 4 | z); z = a >> 4; }
#else
            uint32_t b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { b[i] = min(J[0][i][0], J[0][i][1]) >> 10; if (b[i] < b[z]) z = i; }
            for (int i = 0; i < NP / 4; ++i) cod[NP + i] = 0;
            for (int q = NP - 1; q >= 0; --q) {
                const uint32_t a = min(atras[q][z][0], atras[q][z][1]), w = (a & 255u) << 2 | z;      // 10 bits
                cod[q] = (uint8_t) w; cod[NP + (q >> 2)] |= (uint8_t) ((w >> 8) << (2 * (q & 3))); z = a >> 8 & 3;
            }
#endif
        }
        __syncthreads();
        // gravity que mejor encaja con los puntos elegidos: <c, y> / <c, c>
        if (tid < NP) {
            const uint32_t ant = tid ? cod[tid - 1] : 0u;
#if KV_BITS == 4
            const uint32_t w = (ant & 15u) << 8 | cod[tid];
#else
            const uint32_t w = (ant & 3u) << 10 | (cod[NP + (tid >> 2)] >> (2 * (tid & 3)) & 3u) << 8 | cod[tid];
#endif
            const uint32_t u = C[VUELTA(w)][HILO(w)];
            const float a = n * (0.0625f * s_tab), cx = (float) (int8_t) u * a, cy = (float) (int8_t) (u >> 8) * a;
            float r = cx * yx + cy * yy, d = cx * cx + cy * cy;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) { r += __shfl_xor_sync(0xffffffffu, r, o); d += __shfl_xor_sync(0xffffffffu, d, o); }
            if (lane == 0) { mc[warp][0] = r; mc[warp][1] = d; }
        }
        __syncthreads();
        const size_t d = (size_t) h * L + p0 + t;
        if (tid < NB / 4) reinterpret_cast<uint32_t*>((es_v ? vc : kc) + d * NB)[tid] = reinterpret_cast<const uint32_t*>(cod)[tid];
        if (tid == 0) { cab[4 * d + 2 * es_v] = f16r(fmaxf((mc[0][0] + mc[1][0]) / fmaxf(mc[0][1] + mc[1][1], 1e-20f), 0.f)); cab[4 * d + 2 * es_v + 1] = (uint16_t) an; }
        __syncthreads();
    }
}

// Los 4 indices de tabla de la palabra w (parejas 4w .. 4w+3) de un vector; `ant` es la palabra anterior (0 si es la primera) y `alto`, los 2 bits altos de las cuatro (5 bits)
__device__ __forceinline__ void indices(uint32_t u, uint32_t ant, uint32_t alto, uint32_t (&i)[4])
{
#if KV_BITS == 4
    const uint32_t b = __byte_perm(u, 0, 0x0123);
    i[0] = ((ant >> 24 & 15u) << 8) | (b >> 24); i[1] = (b >> 16) & 0xFFFu; i[2] = (b >> 8) & 0xFFFu; i[3] = b & 0xFFFu;
#else
    i[0] = (ant >> 24 & 3u) << 10 | (alto & 3u) << 8 | (u & 255u); i[1] = (u & 3u) << 10 | (alto >> 2 & 3u) << 8 | (u >> 8 & 255u);
    i[2] = (u >> 8 & 3u) << 10 | (alto >> 4 & 3u) << 8 | (u >> 16 & 255u); i[3] = (u >> 16 & 3u) << 10 | (alto >> 6 & 3u) << 8 | (u >> 24);
#endif
}
#if KV_BITS == 4
#define ALTO(v, w) 0u
#else
#define ALTO(v, w) ((uint32_t) reinterpret_cast<const uint8_t*>(v)[NP + (w)])
#endif

// ---------------------------------------------------------------------------------------------------------------------------------------
// Expandir a bf16 las posiciones 0 .. n-1 (lectura del prompt). out [NKV, n, 128]; ti [NKV, 128, 128] = la inversa de la transformada y m [NKV, 128] su media.
// Un bloque de 128 hilos lleva 16 vectores por vuelta (4 por warp), todos de la misma cabeza: n se reparte en grupos de 16.
extern "C" __global__ void __launch_bounds__(128) kv_enr_expandir(const uint8_t* __restrict__ cod, const uint16_t* __restrict__ cab, const int8_t* __restrict__ tabla,
    const uint16_t* __restrict__ ti, const float* __restrict__ m, uint16_t* __restrict__ out, float s_tab, int NKV, int n, int L)
{
    __shared__ __align__(16) uint16_t lut[4096];
    __shared__ __align__(16) uint16_t xs[16][HD + 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gr = (n + 15) / 16;
    for (int i = tid; i < 512; i += 128) reinterpret_cast<uint4*>(lut)[i] = reinterpret_cast<const uint4*>(tabla)[i];
    __syncthreads();
    Matriz M;
    int hm = -1;
    for (int e = blockIdx.x; e < NKV * gr; e += gridDim.x) {
        const int h = e / gr, p0 = (e % gr) * 16;
        if (h != hm) { M.carga(ti + (size_t) h * HD * HD, warp, lane); hm = h; }
        #pragma unroll
        for (int r = 4 * warp; r < 4 * warp + 4; ++r) {
            if (p0 + r >= n) continue;
            const size_t d = (size_t) h * L + p0 + r;
            const uint32_t* c = reinterpret_cast<const uint32_t*>(cod + d * NB);
            const uint32_t cb = __ldg(reinterpret_cast<const uint32_t*>(cab + 4 * d));
            const int w = lane >> 1;                      // dos lanes por palabra: cada una, dos parejas
            const uint32_t u = __ldg(c + w), ant = w ? __ldg(c + w - 1) : 0u;
            uint32_t i[4];
            indices(u, ant, ALTO(c, w), i);
            const uint32_t a = lut[i[2 * (lane & 1)]], b = lut[i[2 * (lane & 1) + 1]];
            const float f = f16f((uint16_t) cb) * (float) ((cb >> (16 + 4 * (w >> 2)) & 15u) + 1u) * (0.0625f * s_tab);
            *reinterpret_cast<uint2*>(&xs[r][4 * lane]) = make_uint2(f16x2((float) (int8_t) a * f, (float) (int8_t) (a >> 8) * f), f16x2((float) (int8_t) b * f, (float) (int8_t) (b >> 8) * f));
        }
        __syncthreads();
        uint32_t a[8][4];
        float x[4][4];
        trae_a(xs, lane, a);
        M.por(a, x);
        const int g = lane >> 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = 32 * warp + 8 * k + 2 * (lane & 3);
            const float2 z = *reinterpret_cast<const float2*>(m + h * HD + j);
            if (p0 + g < n) *reinterpret_cast<uint32_t*>(out + ((size_t) h * n + p0 + g) * HD + j) = bf16x2(x[k][0] + z.x, x[k][1] + z.y);
            if (p0 + g + 8 < n) *reinterpret_cast<uint32_t*>(out + ((size_t) h * n + p0 + g + 8) * HD + j) = bf16x2(x[k][2] + z.x, x[k][3] + z.y);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Consultas: q [NKV * 16, T, 128] bf16 -> q' = tq q en int8 (una escala por fila) y en el orden de la mma: qa [NKV, T, 4 anillos, 32 lanes] uint4, qs [NKV, T, 16].
// tq [NKV, 128, 128] fp16 = Tk^-T. grid (NKV * T), 128 hilos: las 16 filas de un token y una cabeza KV.
extern "C" __global__ void __launch_bounds__(128) kv_enr_consultas(const uint16_t* __restrict__ q, const uint16_t* __restrict__ tq, uint32_t* __restrict__ qa, float* __restrict__ qs, int NKV, int T)
{
    __shared__ __align__(16) float ys[16][HD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h = blockIdx.x / T, t = blockIdx.x % T, g = lane >> 2;
    Matriz M;
    M.carga(tq + (size_t) h * HD * HD, warp, lane);
    uint32_t a[8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t* x = reinterpret_cast<const uint32_t*>(q + ((size_t) (h * G + g + 8 * i) * T + t) * HD) + (lane & 3);
        #pragma unroll
        for (int k = 0; k < 16; ++k) a[k >> 1][i + 2 * (k & 1)] = __ldg(x + 4 * k);
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[k][i] = f16x2(bf16f((uint16_t) a[k][i]), bf16f((uint16_t) (a[k][i] >> 16)));
    float y[4][4];
    M.por(a, y);
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int j = 32 * warp + 8 * n + 2 * (lane & 3);
        *reinterpret_cast<float2*>(&ys[g][j]) = make_float2(y[n][0], y[n][1]); *reinterpret_cast<float2*>(&ys[g + 8][j]) = make_float2(y[n][2], y[n][3]);
    }
    __syncthreads();
    const int anillo = lane >> 3, k = lane & 7;            // palabra k de las 8 (32 valores) del anillo
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int f = 4 * warp + r;
        const float4 v = *reinterpret_cast<const float4*>(&ys[f][4 * lane]);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float esc = fmaxf(m, 1e-20f) / 127.f, inv = 1.f / esc;
        qa[((((size_t) h * T + t) * 4 + anillo) * 32 + (f & 7) * 4 + (k & 3)) * 4 + (k >> 2) * 2 + (f >> 3)] =
            ((uint32_t) (int) rintf(v.x * inv) & 255u) | ((uint32_t) (int) rintf(v.y * inv) & 255u) << 8 | ((uint32_t) (int) rintf(v.z * inv) & 255u) << 16 | (uint32_t) (int) rintf(v.w * inv) << 24;
        if (lane == 0) qs[((size_t) h * T + t) * G + f] = esc;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void copia16(void* s, const void* g)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t) __cvta_generic_to_shared(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void mma_s8(int (&d)[4], uint4 a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Parciales: po [NKV, T, S, 16, 128] (sin dividir por la suma) y pml [NKV, T, S, 16, 2] (maximo, suma). grid (S, NKV, (T + 7) / 8), 256 hilos.
extern "C" __global__ void __launch_bounds__(256) kv_enr_atencion(const uint4* __restrict__ qa, const float* __restrict__ qs, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const uint16_t* __restrict__ cab, const int8_t* __restrict__ tabla, float* __restrict__ po, float* __restrict__ pml,
    const int64_t* __restrict__ pos, float s_tab, float escala, int T, int L, const int32_t* __restrict__ anc)
{
    __shared__ __align__(16) uint16_t lut[4096];
    __shared__ __align__(16) uint8_t ck[PP][NB], cv[PP][NB];
    __shared__ __align__(16) uint16_t ch[PP][4];
    __shared__ __align__(16) uint32_t K8[PP][36];         // k en int8 (128 B) y 16 B de separacion: las 8 filas que lee un warp caen en bancos distintos
    __shared__ __align__(16) uint32_t V2[PP / 2][HD + 8]; // v en fp16, posiciones de dos en dos: [pareja de posiciones][valor] = (par, impar); separacion igual
    __shared__ float fk[4][PP], gv[PP];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int s = blockIdx.x, S = gridDim.x, h = blockIdx.y, t = blockIdx.z * 8 + warp;
    const bool vale = t < T;
    const int64_t p0 = pos[0], n = p0 + T;
    const int32_t anc_t = vale ? anc[t] : 0;              // bit m puesto si el nodo m esta en el camino raiz..t (cadena: (1 << (t + 1)) - 1)
    for (int i = tid; i < 512; i += 256) reinterpret_cast<uint4*>(lut)[i] = __ldg(reinterpret_cast<const uint4*>(tabla) + i);
    const size_t fila = ((size_t) h * T + t);
    uint4 A[4];
    float e0 = 0.f, e1 = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) A[r] = vale ? __ldg(qa + (fila * 4 + r) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    if (vale) { e0 = qs[fila * G + g] * escala; e1 = qs[fila * G + g + 8] * escala; }
    float O[16][4], mx[2] = {-INF, -INF}, sm[2] = {0.f, 0.f};
    #pragma unroll
    for (int d = 0; d < 16; ++d)
        #pragma unroll
        for (int i = 0; i < 4; ++i) O[d][i] = 0.f;
    auto pide = [&](int64_t p) {
        if (p < n) {
            const size_t d = (size_t) h * L + p;
            #pragma unroll
            for (int i = tid; i < PP * NB / 16; i += 256) { copia16(ck[0] + 16 * i, kc + d * NB + 16 * i); copia16(cv[0] + 16 * i, vc + d * NB + 16 * i); }
            if (tid < 32) copia16(ch[0] + 8 * tid, cab + d * 4 + 8 * tid);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    pide((int64_t) s * PP);
    #pragma unroll 1
    for (int64_t ini = (int64_t) s * PP; ini < n; ini += (int64_t) S * PP) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        // --- descomprimir el trozo ---
        if (tid < PP) {
            const float a = f16f(ch[tid][0]) * (0.0625f * s_tab);
            const uint32_t an = ch[tid][1];
            #pragma unroll
            for (int r = 0; r < 4; ++r) fk[r][tid] = a * (float) ((an >> (4 * r) & 15u) + 1u);
            gv[tid] = f16f(ch[tid][2]) * (0.0625f * s_tab * 128.f);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = tid + 256 * j, p = e >> 4, w = e & 15;
            const uint32_t* u = reinterpret_cast<const uint32_t*>(ck[p]) + w;
            uint32_t i[4];
            indices(u[0], w ? u[w ? -1 : 0] : 0u, ALTO(ck[p], w), i);
            *reinterpret_cast<uint2*>(&K8[p][2 * w]) = make_uint2(__byte_perm(lut[i[0]], lut[i[1]], 0x5410), __byte_perm(lut[i[2]], lut[i[3]], 0x5410));
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = tid + 256 * j, pp = e >> 4, w = e & 15, r = w >> 2;
            const uint32_t *ua = reinterpret_cast<const uint32_t*>(cv[2 * pp]) + w, *ub = reinterpret_cast<const uint32_t*>(cv[2 * pp + 1]) + w;
            uint32_t ia[4], ib[4], x[8];
            indices(ua[0], w ? ua[w ? -1 : 0] : 0u, ALTO(cv[2 * pp], w), ia);
            indices(ub[0], w ? ub[w ? -1 : 0] : 0u, ALTO(cv[2 * pp + 1], w), ib);
            const uint32_t an = f16x2((float) ((ch[2 * pp][3] >> (4 * r) & 15) + 1) * 0.0078125f, (float) ((ch[2 * pp + 1][3] >> (4 * r) & 15) + 1) * 0.0078125f);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                // dos int8 -> dos fp16 exactos: 1024 + (v ^ 0x80) entra en la mantisa y se restan 1152
                const uint32_t m = (uint32_t) __byte_perm(lut[ia[q]], lut[ib[q]], 0x5140) ^ 0x80808080u;      // (xa, xb, ya, yb)
                x[2 * q] = por_f16x2(suma_f16x2(__byte_perm(m, 0x64646464u, 0x4140), 0xE480E480u), an);
                x[2 * q + 1] = por_f16x2(suma_f16x2(__byte_perm(m, 0x64646464u, 0x4342), 0xE480E480u), an);
            }
            *reinterpret_cast<uint4*>(&V2[pp][8 * w]) = make_uint4(x[0], x[1], x[2], x[3]);
            *reinterpret_cast<uint4*>(&V2[pp][8 * w + 4]) = make_uint4(x[4], x[5], x[6], x[7]);
        }
        __syncthreads();
        pide(ini + (int64_t) S * PP);                     // los codigos de este trozo ya no hacen falta
        if (vale) {
            // --- puntuaciones: P[j] = posiciones 8j + 2c, 8j + 2c + 1 de las filas g y g + 8 ---
            float P[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                P[j][0] = P[j][1] = P[j][2] = P[j][3] = 0.f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d[4] = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};      // 12582912 + n leido como decimal: evita el cvt
                    const uint32_t* b = &K8[8 * j + g][8 * r + c];
                    mma_s8(d, A[r], b[0], b[4]);
                    const float2 f = *reinterpret_cast<const float2*>(&fk[r][8 * j + 2 * c]);
                    P[j][0] = fmaf(__int_as_float(d[0]) - 12582912.f, f.x, P[j][0]); P[j][1] = fmaf(__int_as_float(d[1]) - 12582912.f, f.y, P[j][1]);
                    P[j][2] = fmaf(__int_as_float(d[2]) - 12582912.f, f.x, P[j][2]); P[j][3] = fmaf(__int_as_float(d[3]) - 12582912.f, f.y, P[j][3]);
                }
                P[j][0] *= e0; P[j][1] *= e0; P[j][2] *= e1; P[j][3] *= e1;
            }
            if (ini + PP > p0) {                          // trozo que toca el bloque: la consulta t solo ve p < p0 o los nodos de su camino
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int64_t p = ini + 8 * j + 2 * c + (i & 1);
                        if (p >= p0 && ((anc_t >> (p - p0)) & 1) == 0) P[j][i] = -INF;
                    }
            }
            // --- softmax en linea ---
            float m[2] = {-INF, -INF}, l[2] = {0.f, 0.f}, a[2];
            #pragma unroll
            for (int j = 0; j < 8; ++j) { m[0] = fmaxf(m[0], fmaxf(P[j][0], P[j][1])); m[1] = fmaxf(m[1], fmaxf(P[j][2], P[j][3])); }
            bool pesa = false;
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                m[f] = fmaxf(m[f], __shfl_xor_sync(0xffffffffu, m[f], 1)); m[f] = fmaxf(m[f], __shfl_xor_sync(0xffffffffu, m[f], 2));
                const float M = fmaxf(mx[f], m[f]);
                pesa |= m[f] > M - 25.f;                  // exp(-25) = 1e-11: por debajo, el trozo no cambia ningun bit de la fila
                a[f] = mx[f] == M ? 1.f : __expf(mx[f] - M);
                mx[f] = M;
            }
            if (__any_sync(0xffffffffu, pesa)) {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        P[j][2 * f] = __expf(P[j][2 * f] - mx[f]); P[j][2 * f + 1] = __expf(P[j][2 * f + 1] - mx[f]);
                        l[f] += P[j][2 * f] + P[j][2 * f + 1];
                    }
                #pragma unroll
                for (int f = 0; f < 2; ++f) { l[f] += __shfl_xor_sync(0xffffffffu, l[f], 1); l[f] += __shfl_xor_sync(0xffffffffu, l[f], 2); sm[f] = fmaf(sm[f], a[f], l[f]); }
                // --- p.v ---
                uint32_t W[4][4];
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    #pragma unroll
                    for (int z = 0; z < 2; ++z) {
                        const float2 y = *reinterpret_cast<const float2*>(&gv[16 * k + 8 * z + 2 * c]);
                        const float* q = P[2 * k + z];
                        W[k][2 * z] = f16x2(q[0] * y.x, q[1] * y.y); W[k][2 * z + 1] = f16x2(q[2] * y.x, q[3] * y.y);
                    }
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    uint32_t z[2] = {0u, 0u};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) mma_f16(z, W[k], V2[8 * k + c][8 * d + g], V2[8 * k + c + 4][8 * d + g]);
                    O[d][0] = fmaf(O[d][0], a[0], f16f((uint16_t) z[0])); O[d][1] = fmaf(O[d][1], a[0], f16f((uint16_t) (z[0] >> 16)));
                    O[d][2] = fmaf(O[d][2], a[1], f16f((uint16_t) z[1])); O[d][3] = fmaf(O[d][3], a[1], f16f((uint16_t) (z[1] >> 16)));
                }
            }
        }
        __syncthreads();                                  // K8 y V2 se reescriben en el trozo siguiente
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    if (vale) {
        const size_t b = (fila * S + s) * G;
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) *reinterpret_cast<float2*>(po + (b + g + 8 * f) * HD + 8 * d + 2 * c) = make_float2(O[d][2 * f], O[d][2 * f + 1]);
            if (c == 0) { pml[(b + g + 8 * f) * 2] = mx[f]; pml[(b + g + 8 * f) * 2 + 1] = sm[f]; }
        }
    }
}

// Junta los S parciales de cada fila y deshace la transformada: out = ti o' + m. out [T, NKV * 16, 128] bf16; ti [NKV, 128, 128] fp16 = Tv^-1, m [NKV, 128] = mv.
// grid (NKV * T), 128 hilos: las 16 filas de un token y una cabeza KV.
extern "C" __global__ void __launch_bounds__(128) kv_enr_reducir(const float* __restrict__ po, const float* __restrict__ pml, const uint16_t* __restrict__ ti, const float* __restrict__ m,
    uint16_t* __restrict__ out, int NKV, int T, int S)
{
    __shared__ __align__(16) uint16_t xs[16][HD + 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ht = blockIdx.x, h = ht / T, t = ht % T, g = lane >> 2;
    Matriz mt;
    mt.carga(ti + (size_t) h * HD * HD, warp, lane);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int f = 4 * warp + r;
        float M = -INF, l = 0.f, x[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < S; s += 8) {                  // de ocho en ocho: las lecturas viajan a la vez
            float m[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) m[i] = s + i < S ? __ldg(pml + (((size_t) ht * S + s + i) * G + f) * 2) : -INF;
            #pragma unroll
            for (int i = 0; i < 8; ++i) M = fmaxf(M, m[i]);
        }
        for (int s = 0; s < S; s += 8) {
            float2 a[8];
            float4 o[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const size_t b = ((size_t) ht * S + s + i) * G + f;
                a[i] = make_float2(-INF, 0.f); o[i] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (s + i < S) { a[i] = __ldg(reinterpret_cast<const float2*>(pml) + b); o[i] = __ldg(reinterpret_cast<const float4*>(po + b * HD) + lane); }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float w = __expf(a[i].x - M);       // 0 si el parcial no vio ninguna posicion (maximo -inf)
                l = fmaf(w, a[i].y, l);
                x[0] = fmaf(w, o[i].x, x[0]); x[1] = fmaf(w, o[i].y, x[1]); x[2] = fmaf(w, o[i].z, x[2]); x[3] = fmaf(w, o[i].w, x[3]);
            }
        }
        *reinterpret_cast<uint2*>(&xs[f][4 * lane]) = make_uint2(f16x2(x[0] / l, x[1] / l), f16x2(x[2] / l, x[3] / l));
    }
    __syncthreads();
    uint32_t a[8][4];
    float y[4][4];
    trae_a(xs, lane, a);
    mt.por(a, y);
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int j = 32 * warp + 8 * n + 2 * (lane & 3);
        const float2 z = *reinterpret_cast<const float2*>(m + h * HD + j);
        uint32_t* o = reinterpret_cast<uint32_t*>(out + (size_t) (t * NKV + h) * G * HD + j);
        o[g * HD / 2] = bf16x2(y[n][0] + z.x, y[n][1] + z.y); o[(g + 8) * HD / 2] = bf16x2(y[n][2] + z.x, y[n][3] + z.y);
    }
}
