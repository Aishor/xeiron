// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// arbol.cuh - construccion mejor-primero del arbol de candidatos DFlash-2.
// NVRTC no tiene cabeceras C++: typedefs propios de los tipos fijos.
typedef int int32_t;
typedef long long int64_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
// Un bloque de 512 hilos (16 warps = 16 candidatos, 32 hilos por warp, cada hilo 8 de los 256
// valores de la fila). Mismo algoritmo que construir() de tests/arbol_ref.py:
// los hijos de un nodo a profundidad d son los candidatos cand[d]; la puntuacion de un hijo k es
// u[d][k] + (pre[tok_padre] * z[d]) . suc[cand[d][k]]; la probabilidad condicional es
// softmax(4 * 20*tanh(puntuacion * 0.19611613513818404 / 20)) sobre la fila. Cada paso anade el
// candidato de mayor probabilidad acumulada entre los abiertos (empates: d, k del padre, k del
// hijo, nodo padre, en ese orden). pre/suc son bf16 (uint16_t) y cand es int64_t, como en el
// motor; u y z son float32. El resultado es el mismo arbol que arbol_ref.construir.
extern "C" __global__ void __launch_bounds__(512) arbol_construir(
    const float* __restrict__ u, const int64_t* __restrict__ cand,
    const float* __restrict__ z, const uint16_t* __restrict__ pre, const uint16_t* __restrict__ suc,
    const int64_t* __restrict__ ancla_p, int32_t N, int32_t K, int32_t R,
    int32_t* __restrict__ tok, int32_t* __restrict__ prof,
    int32_t* __restrict__ padre, int32_t* __restrict__ anc) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float clave[256];
    __shared__ float score[16];
    __shared__ float front[16 * 16];
    __shared__ int32_t depth[16];
    __shared__ int32_t row_of[16];
    __shared__ float np[16];
    __shared__ float bv[16];
    __shared__ int32_t bi[16];
    __shared__ int32_t parent[16];
    __shared__ int32_t anc_mask[16];
    if (tid == 0) {
        depth[0] = 0; row_of[0] = -1; np[0] = 1.0f; parent[0] = -1; anc_mask[0] = 1;
    }
    if (tid < N) tok[tid] = (int32_t)ancla_p[0];      
    __syncthreads();
    for (int n = 0; n < N; ++n) {
        if (tid < 16) {
            prof[n] = depth[n];
            padre[n] = parent[n];
            anc[n] = anc_mask[n];
        }
        if (n == N - 1) break;
        const int d = depth[n];
        if (d < 15) {
            // clave = pre[tok_padre] * z[d]: los primeros 256 hilos cargan un valor cada uno.
            const uint16_t* pr = pre + (int64_t)tok[n] * R;
            if (tid < 256) clave[tid] = __uint_as_float(((uint32_t)pr[tid]) << 16) * z[d * R + tid];
            __syncthreads();
            // Producto escalar de suc[cand[d][warp]] con clave: 8 valores por hilo.
            const uint16_t* sv = suc + (int64_t)cand[d * 16 + warp] * R;
            float dot = 0.0f;
            for (int i = 0; i < 8; ++i) {
                const int r = lane + 32 * i;
                dot += __uint_as_float(((uint32_t)sv[r]) << 16) * clave[r];
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) score[warp] = 20.0f * tanhf((u[d * 16 + warp] + dot) * 0.19611613513818404f / 20.0f);
            __syncthreads();
            if (tid < 16) {
                float mx = score[0];
                for (int i = 1; i < 16; ++i) if (score[i] > mx) mx = score[i];
                float suma = 0.0f;
                for (int i = 0; i < 16; ++i) suma += expf(4.0f * (score[i] - mx));
                front[n * 16 + tid] = np[n] * expf(4.0f * (score[tid] - mx)) / suma;
            }
        } else if (tid < 16) {
            front[n * 16 + tid] = -1.0f;
        }
        __syncthreads();
        // Mejor abierto: un hilo por entrada, reduccion por warp y luego entre warps.
        if (tid < 16 * 16) {
            float v = tid < (n + 1) * 16 ? front[tid] : -2.0f;
            int i = tid;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, v, o);
                const int pi = __shfl_xor_sync(0xffffffffu, i, o);
                if (pv > v || (pv == v && pi < i)) { v = pv; i = pi; }
            }
            if (lane == 0) { bv[warp] = v; bi[warp] = i; }
        }
        __syncthreads();
        if (tid == 0) {
            int b = 0;
            for (int i = 1; i < 8; ++i) if (bv[i] > bv[b]) b = i;      // 256 hilos reducen: solo 8 warps
            const int at = bi[b], u = at / 16, k = at % 16, du = depth[u];
            front[at] = -1.0f;
            depth[n + 1] = du + 1;
            row_of[n + 1] = du * 16 + k;
            np[n + 1] = bv[b];
            tok[n + 1] = (int32_t)cand[du * 16 + k];
            parent[n + 1] = u;
            anc_mask[n + 1] = anc_mask[u] | (1 << (n + 1));
        }
        __syncthreads();
    }
}

// Mueve la rama aceptada a sus huecos en todas las capas de la cache a la vez: hueco (p0 + m[j]) % R -> (p0 + j) % R, j = 1..n-1.
// tabla: un bloque por fila {puntero, R, bytes por hueco} = un tensor y una cabeza. Cada hilo lleva siempre las mismas columnas y va en orden
// de j: m crece y m[j] >= j, asi que nunca pisa un hueco que le falte por leer.
struct Camino { int32_t m[16]; };
extern "C" __global__ void arbol_compactar(const int64_t* __restrict__ tabla, int64_t p0, Camino c, int32_t n) {
    const int64_t* f = tabla + 3 * blockIdx.x;
    uint16_t* base = reinterpret_cast<uint16_t*>(f[0]);
    const int64_t R = f[1], U = f[2] / 2;
    for (int j = 1; j < n; ++j) {
        if (c.m[j] == j) continue;
        const uint16_t* src = base + ((p0 + c.m[j]) % R) * U;
        uint16_t* dst = base + ((p0 + j) % R) * U;
        for (int64_t i = threadIdx.x; i < U; i += blockDim.x) dst[i] = src[i];
    }
}
