// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// kv_q4.cuh - cache KV de atencion completa a 4 bits + atencion de decode (flash-decoding) sin
// descomprimir la cache.
//
// Codec (misma idea que la cuantizacion de pesos XEIRON / TurboQuant): cada vector de cabeza
// (head_dim = 256) llega YA ROTADO por Hadamard (coordenadas ~gaussianas), se normaliza por su RMS
// (una escala fp32 por vector) y cada coordenada se cuantiza con el cuantizador de Lloyd-Max de 16
// niveles para una gaussiana de varianza 1 (optimo teorico, ~20.2 dB). 128 B de codigos + 4 B de escala
// por vector: ~4.1 bits/valor frente a 16 en bf16.
//
// La atencion se hace en el espacio rotado: q.k = (Hq).(Hk) y sum_j a_j (H v_j) = H (sum_j a_j v_j), asi
// que basta rotar q y desrotar la salida una vez (fuera de estos kernels).
//
// Decode con T <= 4 tokens de consulta (verificacion MTP) y GQA: G cabezas de consulta por cabeza KV.
// grid (S, NKV): S bloques por cabeza KV, cada uno recorre los trozos de CH = 128 posiciones
// c = s, s+S, s+2S, ... con softmax online (max y suma por fila en SMEM), para las R = T*G filas de
// consulta que comparten la cabeza (la cache se lee una vez para todas). Por trozo: fase 1, hilo =
// posicion -> puntuaciones; fase 2, softmax por fila; fase 3, hilo = dimension -> acumula V. Un kernel
// de reduccion combina los S bloques. La longitud valida sale de un contador en GPU (pos base): grid
// fijo, valido dentro de un CUDA Graph, y solo se leen las posiciones realmente ocupadas.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;

#define INFINITY __int_as_float(0x7f800000)   // NVRTC sin cabeceras de math
#define HD 256          // head_dim
#define CH 128          // posiciones por trozo (= hilos por bloque)

// Lloyd-Max, 16 niveles, gaussiana N(0,1)
__constant__ float LM_NIVEL[16] = {-2.7326f, -2.0690f, -1.6181f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
                                     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6181f,  2.0690f,  2.7326f};

__device__ __forceinline__ float bf16f(uint16_t v) { return __uint_as_float(((uint32_t) v) << 16); }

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

// Transformada rapida de Walsh-Hadamard de 256 puntos (1 hilo por dimension, blockDim.x == 256).
// Orden de Sylvester identico a hadamard(256) / sqrt(256).
__device__ __forceinline__ float fwht256_cta(float v, float* smem)
{
    const int d = threadIdx.x;
    float p;
    p = __shfl_xor_sync(0xffffffffu, v, 1);  v = (d & 1)  ? (p - v) : (v + p);
    p = __shfl_xor_sync(0xffffffffu, v, 2);  v = (d & 2)  ? (p - v) : (v + p);
    p = __shfl_xor_sync(0xffffffffu, v, 4);  v = (d & 4)  ? (p - v) : (v + p);
    p = __shfl_xor_sync(0xffffffffu, v, 8);  v = (d & 8)  ? (p - v) : (v + p);
    p = __shfl_xor_sync(0xffffffffu, v, 16); v = (d & 16) ? (p - v) : (v + p);
    smem[d] = v;
    __syncthreads();
    v = (d & 32) ? (smem[d ^ 32] - v) : (v + smem[d ^ 32]);
    __syncthreads();
    smem[d] = v;
    __syncthreads();
    v = (d & 64) ? (smem[d ^ 64] - v) : (v + smem[d ^ 64]);
    __syncthreads();
    smem[d] = v;
    __syncthreads();
    v = (d & 128) ? (smem[d ^ 128] - v) : (v + smem[d ^ 128]);
    __syncthreads();
    return v * 0.0625f;
}

__device__ __forceinline__ void cuantizar_y_guardar_kv(float v, uint8_t* __restrict__ codigos,
                                                       float* __restrict__ escalas, int64_t p,
                                                       int h, int Lmax, int d, float* parc)
{
    float s = v * v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) parc[d >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; ++i) tot += parc[i];
    const float esc = fmaxf(sqrtf(tot / HD), 1e-12f);
    const float y = v / esc;
    int c = 0;
    #pragma unroll
    for (int i = 0; i < 15; ++i) c += y > 0.5f * (LM_NIVEL[i] + LM_NIVEL[i + 1]);
    const int vecino = __shfl_down_sync(0xffffffffu, c, 1);
    if ((d & 1) == 0) codigos[((size_t) h * Lmax + p) * (HD / 2) + d / 2] = (uint8_t) (c | (vecino << 4));
    if (d == 0) escalas[(size_t) h * Lmax + p] = esc;
}

// ---------------------------------------------------------------------------------------------------
// Escritura: x [T, NKV, 256] bf16 (rotado) -> codigos [NKV, Lmax, 128] + escalas [NKV, Lmax] en pos+t.
// grid (T * NKV), 256 hilos (uno por dimension).
extern "C" __global__ void kv_q4_escribir(const uint16_t* __restrict__ x, uint8_t* __restrict__ codigos,
                                          float* __restrict__ escalas, const int64_t* __restrict__ pos,
                                          int NKV, int Lmax)
{
    const int t = blockIdx.x / NKV, h = blockIdx.x % NKV, d = threadIdx.x;
    const float v = bf16f(x[((size_t) t * NKV + h) * HD + d]);
    float s = v * v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __shared__ float parc[8];
    if ((d & 31) == 0) parc[d >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; ++i) tot += parc[i];
    const float esc = fmaxf(sqrtf(tot / HD), 1e-12f);
    const float y = v / esc;
    int c = 0;                                   // indice del nivel mas cercano = umbrales superados
    #pragma unroll
    for (int i = 0; i < 15; ++i) c += y > 0.5f * (LM_NIVEL[i] + LM_NIVEL[i + 1]);
    const int vecino = __shfl_down_sync(0xffffffffu, c, 1);
    const int64_t p = pos[0] + t;
    if ((d & 1) == 0) codigos[((size_t) h * Lmax + p) * (HD / 2) + d / 2] = (uint8_t) (c | (vecino << 4));
    if (d == 0) escalas[(size_t) h * Lmax + p] = esc;
}

// ---------------------------------------------------------------------------------------------------
// Atencion de decode. q [T, NKV*G, 256] bf16 (rotado). Salidas parciales por bloque:
//   po [NKV, R, S, 256] (sin normalizar), pml [NKV, R, S, 2] (max, suma). Fila r = t*G + g <-> cabeza
//   de consulta h = kvh*G + g del token t.
template <int T, int G>
__device__ __forceinline__ void atencion_cuerpo(const uint16_t* __restrict__ q,
                                                const uint8_t* __restrict__ kc, const float* __restrict__ ks,
                                                const uint8_t* __restrict__ vc, const float* __restrict__ vs,
                                                float* __restrict__ po, float* __restrict__ pml,
                                                const int64_t* __restrict__ pos, int NKV, int Lmax,
                                                float escala_sm)
{
    constexpr int R = T * G;
    constexpr int RP = (R + 3) & ~3;            // filas redondeadas a multiplo de 4 (lecturas float4)
    __shared__ __align__(16) float sq[R][HD];   // consultas en fp32: se leen de 4 en 4 (broadcast)
    __shared__ __align__(16) float sp[CH][RP];  // puntuaciones -> pesos, [posicion][fila]
    __shared__ uint32_t sv[CH][HD / 8];         // codigos de V del trozo (8 nibbles por u32)
    __shared__ float svs[CH];                   // escalas de V del trozo
    __shared__ float sm_m[R], sm_l[R], sm_a[R]; // max, suma y factor de reescalado por fila
    const int s = blockIdx.x, S = gridDim.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t base = pos[0];
    const int64_t n = base + T;                 // posiciones validas: [0, n)
    const size_t fila0 = (size_t) kvh * R * S + s;   // (kvh*R + r)*S + s  =  fila0 + r*S

    for (int i = tid; i < R * HD; i += CH) {
        const int r = i / HD, d = i % HD, t = r / G, g = r % G;
        sq[r][d] = bf16f(q[((size_t) t * NKV * G + kvh * G + g) * HD + d]);
    }
    __shared__ float sl[16];                    // niveles Lloyd-Max en memoria compartida (la constante se serializa con indices por dato)
    if (tid < 16) sl[tid] = LM_NIVEL[tid];
    if (tid < R) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.f; }
    float o0[R], o1[R];                         // salida acumulada en las dimensiones tid y tid+128
    #pragma unroll
    for (int r = 0; r < R; ++r) { o0[r] = 0.f; o1[r] = 0.f; }
    __syncthreads();

    for (int64_t p0 = (int64_t) s * CH; p0 < n; p0 += (int64_t) S * CH) {
        // fase 1: hilo = posicion
        const int64_t P = p0 + tid;
        const bool valida = P < n;
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.f;
        if (valida) {
            const uint4* vp = reinterpret_cast<const uint4*>(vc + ((size_t) kvh * Lmax + P) * (HD / 2));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 vv = __ldg(vp + i);
                sv[tid][4 * i] = vv.x; sv[tid][4 * i + 1] = vv.y; sv[tid][4 * i + 2] = vv.z; sv[tid][4 * i + 3] = vv.w;
            }
            svs[tid] = vs[(size_t) kvh * Lmax + P];
            const uint4* kp = reinterpret_cast<const uint4*>(kc + ((size_t) kvh * Lmax + P) * (HD / 2));
            for (int i = 0; i < 8; ++i) {
                const uint4 kk = __ldg(kp + i);
                const uint32_t pal[4] = {kk.x, kk.y, kk.z, kk.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float kvd[8];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) kvd[b] = sl[(pal[w] >> (4 * b)) & 0xF];
                    const int d = (i * 4 + w) * 8;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[r][d]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[r][d + 4]);
                        acc[r] = fmaf(qa.x, kvd[0], acc[r]); acc[r] = fmaf(qa.y, kvd[1], acc[r]);
                        acc[r] = fmaf(qa.z, kvd[2], acc[r]); acc[r] = fmaf(qa.w, kvd[3], acc[r]);
                        acc[r] = fmaf(qb.x, kvd[4], acc[r]); acc[r] = fmaf(qb.y, kvd[5], acc[r]);
                        acc[r] = fmaf(qb.z, kvd[6], acc[r]); acc[r] = fmaf(qb.w, kvd[7], acc[r]);
                    }
                }
            }
        } else {
            svs[tid] = 0.f;
            #pragma unroll
            for (int i = 0; i < HD / 8; ++i) sv[tid][i] = 0u;
        }
        const float esk = valida ? ks[(size_t) kvh * Lmax + P] * escala_sm : 0.f;
        #pragma unroll
        for (int r = 0; r < R; ++r)                // causal entre los T tokens nuevos
            sp[tid][r] = (valida && P <= base + r / G) ? acc[r] * esk : -INFINITY;
        __syncthreads();
        // fase 2: softmax online por fila (cada warp, filas r = warp, warp+4, ...)
        for (int r = warp; r < R; r += CH / 32) {
            float mc = -INFINITY;
            for (int j = lane; j < CH; j += 32) mc = fmaxf(mc, sp[j][r]);
            for (int o = 16; o > 0; o >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, o));
            const float mv = sm_m[r], M = fmaxf(mv, mc);
            float l = 0.f;
            for (int j = lane; j < CH; j += 32) {
                const float e = (M == -INFINITY) ? 0.f : __expf(sp[j][r] - M);
                sp[j][r] = e * svs[j];          // escala de V incluida en el peso
                l += e;
            }
            for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            if (lane == 0) {
                const float a = (mv == -INFINITY) ? 0.f : __expf(mv - M);
                sm_a[r] = a; sm_l[r] = sm_l[r] * a + l; sm_m[r] = M;
            }
        }
        __syncthreads();
        // fase 3: hilo = dimension (tid y tid + 128)
        const int d0 = tid, d1 = tid + CH;
        #pragma unroll
        for (int r = 0; r < R; ++r) { o0[r] *= sm_a[r]; o1[r] *= sm_a[r]; }
        for (int j = 0; j < CH; ++j) {
            const float v0 = sl[(sv[j][d0 >> 3] >> (4 * (d0 & 7))) & 0xF];
            const float v1 = sl[(sv[j][d1 >> 3] >> (4 * (d1 & 7))) & 0xF];
            #pragma unroll
            for (int k4 = 0; k4 < RP / 4; ++k4) {
                const float4 p4 = *reinterpret_cast<const float4*>(&sp[j][4 * k4]);
                const float pr[4] = {p4.x, p4.y, p4.z, p4.w};
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = 4 * k4 + e;
                    if (r < R) { o0[r] = fmaf(pr[e], v0, o0[r]); o1[r] = fmaf(pr[e], v1, o1[r]); }
                }
            }
        }
        __syncthreads();                        // sp/sv se reutilizan en el siguiente trozo
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        po[(fila0 + (size_t) r * S) * HD + tid] = o0[r];
        po[(fila0 + (size_t) r * S) * HD + tid + CH] = o1[r];
    }
    if (tid < R) { pml[(fila0 + (size_t) tid * S) * 2] = sm_m[tid]; pml[(fila0 + (size_t) tid * S) * 2 + 1] = sm_l[tid]; }
}

#define ARGS_AT const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc, const float* __restrict__ ks, \
    const uint8_t* __restrict__ vc, const float* __restrict__ vs, float* __restrict__ po, float* __restrict__ pml, \
    const int64_t* __restrict__ pos, int NKV, int Lmax, float escala_sm
#define PASA_AT q, kc, ks, vc, vs, po, pml, pos, NKV, Lmax, escala_sm
extern "C" __global__ void __launch_bounds__(CH) kv_q4_atencion_t1(ARGS_AT) { atencion_cuerpo<1, 6>(PASA_AT); }
extern "C" __global__ void __launch_bounds__(CH) kv_q4_atencion_t2(ARGS_AT) { atencion_cuerpo<2, 6>(PASA_AT); }
extern "C" __global__ void __launch_bounds__(CH) kv_q4_atencion_t3(ARGS_AT) { atencion_cuerpo<3, 6>(PASA_AT); }
extern "C" __global__ void __launch_bounds__(CH) kv_q4_atencion_t4(ARGS_AT) { atencion_cuerpo<4, 6>(PASA_AT); }

// ---------------------------------------------------------------------------------------------------
// Reduccion de los S bloques de cada fila. out [T, NKV*G, 256] fp32 (aun rotado).
// grid (NKV * R), 256 hilos (uno por dimension).
extern "C" __global__ void kv_q4_reducir(const float* __restrict__ po, const float* __restrict__ pml,
                                         float* __restrict__ out, int NKV, int R, int G, int S)
{
    const int fila = blockIdx.x, kvh = fila / R, r = fila % R, d = threadIdx.x;
    const int t = r / G, g = r % G;
    const size_t b = ((size_t) kvh * R + r) * S;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pml[(b + s) * 2]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < S; ++s) {
        const float m = pml[(b + s) * 2];
        if (m == -INFINITY) continue;
        const float f = __expf(m - M);
        L += f * pml[(b + s) * 2 + 1];
        O += f * po[(b + s) * HD + d];
    }
    out[((size_t) t * NKV * G + kvh * G + g) * HD + d] = O / L;
}

// ---------------------------------------------------------------------------------------------------
// Escritura con FWHT-256 integrada (sin GEMM @ H previo). x [T, NKV, 256] bf16 sin rotar.
extern "C" __global__ void kv_q4_escribir_fwht(const uint16_t* __restrict__ x, uint8_t* __restrict__ codigos,
                                                float* __restrict__ escalas, const int64_t* __restrict__ pos,
                                                int NKV, int Lmax)
{
    __shared__ float smem[HD];
    const int t = blockIdx.x / NKV, h = blockIdx.x % NKV, d = threadIdx.x;
    const float v = fwht256_cta(bf16f(x[((size_t) t * NKV + h) * HD + d]), smem);
    cuantizar_y_guardar_kv(v, codigos, escalas, pos[0] + t, h, Lmax, d, smem);
}

// FWHT-256 sobre filas bf16: grid (N_filas, 1, 1), block (256, 1, 1).
extern "C" __global__ void kv_q4_fwht256_bf16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out)
{
    __shared__ float smem[HD];
    const size_t off = (size_t) blockIdx.x * HD + threadIdx.x;
    out[off] = f32_to_bf16(fwht256_cta(bf16f(x[off]), smem));
}

// Reduccion + FWHT-256 inversa (sin @ H.float()): out [T, NKV*G, 256] fp32.
extern "C" __global__ void kv_q4_reducir_fwht(const float* __restrict__ po, const float* __restrict__ pml,
                                              float* __restrict__ out, int NKV, int R, int G, int S)
{
    __shared__ float smem[HD];
    const int fila = blockIdx.x, kvh = fila / R, r = fila % R, d = threadIdx.x;
    const int t = r / G, g = r % G;
    const size_t b = ((size_t) kvh * R + r) * S;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pml[(b + s) * 2]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < S; ++s) {
        const float m = pml[(b + s) * 2];
        if (m == -INFINITY) continue;
        const float f = __expf(m - M);
        L += f * pml[(b + s) * 2 + 1];
        O += f * po[(b + s) * HD + d];
    }
    out[((size_t) t * NKV * G + kvh * G + g) * HD + d] = fwht256_cta(O / L, smem);
}

// ---------------------------------------------------------------------------------------------------
// Via rapida fusionada para atencion completa kv4 (T <= 4):
//   q_proj [T, NQ, 512] (q|gate intercalados), k_proj [T, NKV, 256], v_proj [T, NKV, 256]
//   -> q_norm/k_norm (rms1p) + MRoPE parcial + FWHT-256 + escritura kc/ks/vc/vs y qr [T, NQ, 256] bf16.
// grid (T * (NQ + 2*NKV), 1, 1), block (256, 1, 1).
__device__ __forceinline__ float rms1p_256(float v, const uint16_t* __restrict__ w, float eps, int d, float* smem)
{
    float s = v * v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) smem[d >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; ++i) tot += smem[i];
    __syncthreads();
    const float r = rsqrtf(tot / (float) HD + eps);
    const float wn = (v * r) * (1.0f + bf16f(w[d]));
    return bf16f(f32_to_bf16(wn));
}

__device__ __forceinline__ float mrope_parcial_256(float v, const uint16_t* __restrict__ cos_t,
                                                   const uint16_t* __restrict__ sin_t,
                                                   int rotary_dim, int d, float* smem)
{
    smem[d] = v;
    __syncthreads();
    float out = v;
    if (d < rotary_dim) {
        const int half = rotary_dim >> 1;
        const float peer = smem[(d < half) ? (d + half) : (d - half)];
        const float c = bf16f(cos_t[d]);
        const float s = bf16f(sin_t[d]);
        out = bf16f(f32_to_bf16((d < half) ? (v * c - peer * s) : (v * c + peer * s)));
    }
    __syncthreads();
    return out;
}

extern "C" __global__ void kv_q4_prep_qkv(
    const uint16_t* __restrict__ q_proj, const uint16_t* __restrict__ k_proj, const uint16_t* __restrict__ v_proj,
    const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
    const uint16_t* __restrict__ cos_p, const uint16_t* __restrict__ sin_p,
    uint16_t* __restrict__ qr, uint8_t* __restrict__ kc, float* __restrict__ ks,
    uint8_t* __restrict__ vc, float* __restrict__ vs, const int64_t* __restrict__ pos,
    int T, int NQ, int NKV, int Lmax, int rotary_dim, float eps)
{
    __shared__ float smem[HD];
    const int d = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_q_blk = T * NQ;
    const int n_k_blk = T * NKV;

    if (bid < n_q_blk) {
        const int t = bid / NQ, h = bid % NQ;
        const float x = bf16f(q_proj[((size_t) t * NQ + h) * (HD * 2) + d]);
        float v = rms1p_256(x, wq, eps, d, smem);
        v = mrope_parcial_256(v, cos_p + (size_t) t * rotary_dim, sin_p + (size_t) t * rotary_dim, rotary_dim, d, smem);
        v = fwht256_cta(v, smem);
        qr[((size_t) t * NQ + h) * HD + d] = f32_to_bf16(v);
    } else if (bid < n_q_blk + n_k_blk) {
        const int idx = bid - n_q_blk;
        const int t = idx / NKV, kh = idx % NKV;
        const float x = bf16f(k_proj[((size_t) t * NKV + kh) * HD + d]);
        float v = rms1p_256(x, wk, eps, d, smem);
        v = mrope_parcial_256(v, cos_p + (size_t) t * rotary_dim, sin_p + (size_t) t * rotary_dim, rotary_dim, d, smem);
        v = fwht256_cta(v, smem);
        cuantizar_y_guardar_kv(v, kc, ks, pos[0] + t, kh, Lmax, d, smem);
    } else {
        const int idx = bid - n_q_blk - n_k_blk;
        const int t = idx / NKV, vh = idx % NKV;
        const float x = bf16f(v_proj[((size_t) t * NKV + vh) * HD + d]);
        const float v = fwht256_cta(x, smem);
        cuantizar_y_guardar_kv(v, vc, vs, pos[0] + t, vh, Lmax, d, smem);
    }
}

// Reduccion + FWHT-256 inversa + multiplicacion por sigmoid(gate) de q_proj -> out_bf16 [T, NQ, 256] bf16.
extern "C" __global__ void kv_q4_reducir_fwht_gate(
    const float* __restrict__ po, const float* __restrict__ pml,
    const uint16_t* __restrict__ q_proj, uint16_t* __restrict__ out_bf16,
    int NKV, int R, int G, int S)
{
    __shared__ float smem[HD];
    const int fila = blockIdx.x, kvh = fila / R, r = fila % R, d = threadIdx.x;
    const int t = r / G, g = r % G, h = kvh * G + g, NQ = NKV * G;
    const size_t b = ((size_t) kvh * R + r) * S;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pml[(b + s) * 2]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < S; ++s) {
        const float m = pml[(b + s) * 2];
        if (m == -INFINITY) continue;
        const float f = __expf(m - M);
        L += f * pml[(b + s) * 2 + 1];
        O += f * po[(b + s) * HD + d];
    }
    const float att = bf16f(f32_to_bf16(fwht256_cta(O / L, smem)));
    const float gate = bf16f(q_proj[((size_t) t * NQ + h) * (HD * 2) + HD + d]);
    const float sig = bf16f(f32_to_bf16(1.0f / (1.0f + expf(-gate))));
    out_bf16[((size_t) t * NQ + h) * HD + d] = f32_to_bf16(att * sig);
}
