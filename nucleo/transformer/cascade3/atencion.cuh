// SPDX-License-Identifier: GPL-3.0-only
// Atencion de UN token en fp32: 2 pares clave/valor, 16 cabezas de consulta por par, 128 por cabeza. Una sola pasada por la cache y
// solo hasta `pos`. Un warp por posicion (cada hilo, 4 de las 128 dimensiones); el softmax se acumula con maximo corriente.
#define HQ 16
extern "C" __global__ void __launch_bounds__(256) atencion_1(const float* __restrict__ q, const float4* __restrict__ K, const float4* __restrict__ V,
    const long long* __restrict__ pos, float* __restrict__ parcial, int n)
{
    __shared__ float sm[8][HQ], ss[8][HQ], sa[HQ][128];
    const int t = threadIdx.x & 31, w = threadIdx.x >> 5, g = blockIdx.y, NW = gridDim.x * 8;
    const int fin = (int) pos[0];
    float qx[HQ][4], acc[HQ][4];
    #pragma unroll
    for (int h = 0; h < HQ; ++h)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { qx[h][j] = q[(g * HQ + h) * 128 + 4 * t + j]; acc[h][j] = 0.0f; }
    float m = -1e30f, sum = 0.0f;                    // de la cabeza t >> 1
    for (int p = blockIdx.x * 8 + w; p <= fin; p += NW) {
        const size_t f = ((size_t) g * n + p) * 32 + t;
        const float4 k = K[f];
        float l[HQ];
        #pragma unroll
        for (int h = 0; h < HQ; ++h) l[h] = qx[h][0] * k.x + qx[h][1] * k.y + qx[h][2] * k.z + qx[h][3] * k.w;
        // suma entre los 32 hilos partiendo las cabezas por la mitad en cada paso: 16 intercambios en vez de 80
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
            const bool alto = t & (2 * s);
            #pragma unroll
            for (int i = 0; i < s; ++i) {
                const float mio = alto ? l[i + s] : l[i], otro = alto ? l[i] : l[i + s];
                l[i] = mio + __shfl_xor_sync(0xffffffffu, otro, 2 * s);
            }
        }
        const float x = (l[0] + __shfl_xor_sync(0xffffffffu, l[0], 1)) * 0.08838834764831845f;
        const float nm = fmaxf(m, x), esc = __expf(m - nm), pe = __expf(x - nm);
        sum = sum * esc + pe;
        const bool sube = x > m;
        m = nm;
        const float4 v = V[f];
        if (__any_sync(0xffffffffu, sube)) {
            #pragma unroll
            for (int h = 0; h < HQ; ++h) {
                const float e = __shfl_sync(0xffffffffu, esc, 2 * h);
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[h][j] *= e;
            }
        }
        #pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const float a = __shfl_sync(0xffffffffu, pe, 2 * h);
            acc[h][0] += a * v.x; acc[h][1] += a * v.y; acc[h][2] += a * v.z; acc[h][3] += a * v.w;
        }
    }
    if (!(t & 1)) { sm[w][t >> 1] = m; ss[w][t >> 1] = sum; }
    if (threadIdx.x < 256) for (int i = threadIdx.x; i < HQ * 128; i += 256) sa[i >> 7][i & 127] = 0.0f;
    __syncthreads();
    float M[HQ], Z[HQ];
    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        M[h] = sm[0][h];
        for (int i = 1; i < 8; ++i) M[h] = fmaxf(M[h], sm[i][h]);
        Z[h] = 0.0f;
        for (int i = 0; i < 8; ++i) Z[h] += __expf(sm[i][h] - M[h]) * ss[i][h];
    }
    for (int i = 0; i < 8; ++i) {
        if (i == w)
            for (int h = 0; h < HQ; ++h) {
                const float e = __expf(sm[w][h] - M[h]);
                for (int j = 0; j < 4; ++j) sa[h][4 * t + j] += e * acc[h][j];
            }
        __syncthreads();
    }
    float* o = parcial + ((size_t) g * gridDim.x + blockIdx.x) * HQ * 130;
    for (int i = threadIdx.x; i < HQ * 128; i += 256) o[(i >> 7) * 130 + (i & 127)] = sa[i >> 7][i & 127];
    if (threadIdx.x < HQ) { o[threadIdx.x * 130 + 128] = M[threadIdx.x]; o[threadIdx.x * 130 + 129] = Z[threadIdx.x]; }
}

// Junta los B parciales de cada cabeza. blockIdx.x = cabeza, blockIdx.y = par.
extern "C" __global__ void atencion_2(const float* __restrict__ parcial, float* __restrict__ y, int B)
{
    const float* p = parcial + ((size_t) blockIdx.y * B * HQ + blockIdx.x) * 130;
    const int s = HQ * 130;
    float M = -1e30f, Z = 0.0f, a = 0.0f;
    for (int b = 0; b < B; ++b) M = fmaxf(M, p[b * s + 128]);
    for (int b = 0; b < B; ++b) {
        const float e = __expf(p[b * s + 128] - M);
        Z += e * p[b * s + 129];
        a += e * p[b * s + threadIdx.x];
    }
    y[(blockIdx.y * HQ + blockIdx.x) * 128 + threadIdx.x] = a / Z;
}
