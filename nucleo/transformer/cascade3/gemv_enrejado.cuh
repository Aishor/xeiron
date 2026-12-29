// SPDX-License-Identifier: GPL-3.0-only
// Expertos con enrejado y sin centro (se compila detras de gemv_fila.cuh). Mismos bytes por fila que antes; cada pareja aporta 2B bits y su
// punto sale de una LUT con los ultimos L bits leidos del bloque de 256 columnas (ceros antes de empezarlo): L = 8 a 2 bits y 12 a 3 y 4.
// LUT: cada punto en 32 bits, x en bf16 en la mitad alta e y en la baja (los valores son enteros de -127 a 127, exactos en bf16): se separan con
// una mascara y un desplazamiento, sin conversiones. luts = [256 de 2 bits][4096 de 3][4096 de 4]; esc = su escala.
#ifndef ADEL
#define ADEL 4
#endif
template <int B> struct Enr { enum { L = B == 2 ? 8 : 12, N = 1 << L, INI = B == 2 ? 0 : B == 3 ? 256 : 4352 }; };

template <int B>
__device__ __forceinline__ void cargar_lut(const u32* __restrict__ luts, u32* lut)
{
    const uint4* g = reinterpret_cast<const uint4*>(luts + Enr<B>::INI);
    for (int i = threadIdx.x; i < Enr<B>::N / 4; i += blockDim.x) reinterpret_cast<uint4*>(lut)[i] = g[i];
}

__device__ __forceinline__ float px(u32 v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float py(u32 v) { return __uint_as_float(v << 16); }

// Punto que elige la ventana de L bits que acaba en el bit r (contando desde abajo) de `lo`; `hi` es la palabra anterior. La direccion en bytes
// sale directamente del desplazamiento.
template <int B>
__device__ __forceinline__ u32 punto(const u32* lut, u32 hi, u32 lo, int r)
{
    const u32 d = (r >= 2 ? __funnelshift_r(lo, hi, r - 2) : lo << (2 - r)) & ((Enr<B>::N - 1) << 2);
    return *reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(lut) + d);
}

template <int B, int K> struct FilaE {
    enum { UNI = K / 32, IT = (UNI + 31) / 32, P = (K + 255) / 256 };
    u32 w[IT][B];
    u16 g[IT];
    u8 s[IT];
    __device__ __forceinline__ static bool hay(int i, int t) { return i < IT - 1 || t + 32 * i < UNI; }
    __device__ __forceinline__ void pedir(const u8* __restrict__ pk, const u16* __restrict__ gra, const u8* __restrict__ sub, size_t m, int t)
    {
        #pragma unroll
        for (int i = 0; i < IT; ++i)
            {
                const int u = min(t + 32 * i, UNI - 1);                         // los hilos que sobran leen el ultimo anillo y no suman
                const u32* p = reinterpret_cast<const u32*>(pk) + (m * UNI + u) * B;
                if (B == 4) { const uint4 v = *reinterpret_cast<const uint4*>(p); w[i][0] = v.x; w[i][1] = v.y; w[i][2 % B] = v.z; w[i][3 % B] = v.w; }
                else if (B == 2) { const uint2 v = *reinterpret_cast<const uint2*>(p); w[i][0] = v.x; w[i][1] = v.y; }
                else {
                    #pragma unroll
                    for (int j = 0; j < B; ++j) w[i][j] = p[j];
                }
                g[i] = gra[m * P + (u >> 3)]; s[i] = sub[(m * P + (u >> 3)) * 4 + ((u & 7) >> 1)];
            }
    }
    __device__ __forceinline__ float por(const float* x, const u32* lut, int t) const
    {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < IT; ++i) {
            u32 v[B + 1];                                                      // v[0]: ultima palabra del anillo anterior del mismo bloque
            #pragma unroll
            for (int j = 0; j < B; ++j) v[j + 1] = __byte_perm(w[i][j], 0, 0x0123);
            const u32 ant = __shfl_sync(0xffffffffu, v[B], (t + 31) & 31);
            v[0] = (t & 7) ? ant : 0u;
            {
                const int u = min(t + 32 * i, UNI - 1);
                float a = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const int e = 32 + (k + 1) * 2 * B, q = (e - 1) >> 5, r = q * 32 + 32 - e;      // la ventana acaba en el bit e
                    const u32 y = punto<B>(lut, v[q - 1], v[q], r);
                    const float2 z = *reinterpret_cast<const float2*>(x + 32 * u + 2 * k);
                    a += px(y) * z.x + py(y) * z.y;
                }
                acc += medio(g[i]) * (((s[i] >> (4 * (u & 1))) & 15) + 1) * (hay(i, t) ? a : 0.0f);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        return acc * 0.0625f;
    }
};

template <int B, int K>
__device__ __forceinline__ void cuerpo_e(const u8* pk, const u16* gra, const u8* sub, const float* xs, const u32* luts, float esc,
                                         u32* lut, float* __restrict__ out, int M)
{
    cargar_lut<B>(luts, lut);
    __syncthreads();
    const int t = threadIdx.x & 31, NW = blockDim.x >> 5, salto = gridDim.x * NW;
    int m = blockIdx.x * NW + (threadIdx.x >> 5);
    if (m >= M) return;
    // ADEL filas en curso a la vez, por turnos: las lecturas de una se solapan con el calculo de las otras. Sin saltos por hilo dentro de la fila
    // el compilador las adelanta de verdad (con ellos se quedaba en 80 registros y tardaba 2,6 ms en vez de 1,8).
    FilaE<B, K> f[ADEL];
    #pragma unroll
    for (int i = 0; i < ADEL; ++i) if (m + i * salto < M) f[i].pedir(pk, gra, sub, m + i * salto, t);
    while (true) {
        #pragma unroll
        for (int i = 0; i < ADEL; ++i) {
            if (m >= M) return;
            const int s = m + ADEL * salto;
            const FilaE<B, K> a = f[i];
            if (s < M) f[i].pedir(pk, gra, sub, s, t);
            const float v = a.por(xs, lut, t);
            if (t == 0) out[m] = v * esc;
            m += salto;
        }
    }
}

#define EXPERTO_E(NOMBRE, LADO, K, M) \
extern "C" __global__ void __launch_bounds__(HILOS) NOMBRE(const long long* __restrict__ dirs, const int* __restrict__ bits, \
    const long long* __restrict__ top, const float* __restrict__ x, float* __restrict__ out, int por_token, const u32* __restrict__ luts, \
    const float* __restrict__ esc) \
{ \
    __shared__ __align__(16) float xs[K]; \
    __shared__ float xr[K / 32]; \
    __shared__ __align__(16) u32 lut[4096]; \
    const int par = blockIdx.y, e = (int) top[par]; \
    cargar_x<K, LADO != 0>(x + (size_t) (LADO ? par : par / por_token) * K, xs, xr); \
    const long long* d = dirs + 8 * e + 4 * LADO; \
    const u8* pk = (const u8*) d[0]; const u16* gra = (const u16*) d[2]; const u8* sub = (const u8*) d[3]; \
    float* o = out + (size_t) par * M; \
    const int b = bits[e]; \
    if (b == 2) cuerpo_e<2, K>(pk, gra, sub, xs, luts, esc[0], lut, o, M); \
    else if (b == 3) cuerpo_e<3, K>(pk, gra, sub, xs, luts, esc[1], lut, o, M); \
    else cuerpo_e<4, K>(pk, gra, sub, xs, luts, esc[2], lut, o, M); \
}
EXPERTO_E(experto_up_e, 0, 2688, 1856)
EXPERTO_E(experto_down_e, 1, 1856, 2688)

// Lectura por trozos: varios expertos descomprimidos a fp16. Un warp por bloque de 256 columnas; cada hilo saca 4 parejas seguidas (8 pesos, un
// uint4), cuyos bits y su historia caben siempre en dos palabras. Asi cada espera a la memoria rinde 256 pesos.
template <int B>
__device__ __forceinline__ void densa_e(const u8* pk, const u16* gra, const u8* sub, const u32* luts, float esc, u16* __restrict__ out, int K, int M, int filas)
{
    __shared__ __align__(16) u32 lut[Enr<B>::N];
    cargar_lut<B>(luts, lut);
    __syncthreads();
    const int P = (K + 255) / 256, t = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int q = (8 * B * (t + 1) - 1) >> 5, fin = min(M, (int) (blockIdx.x + 1) * filas) * P;
    int g = blockIdx.x * filas * P + (threadIdx.x >> 5), m = g / P, bl = g % P;
    for (; g < fin; g += NW) {
        if (bl * 256 + 8 * t < K) {                                            // el ultimo bloque puede ser corto
            const u32* p = reinterpret_cast<const u32*>(pk + (size_t) m * (K / 8 * B)) + bl * 8 * B;
            const u32 lo = __byte_perm(p[q], 0, 0x0123), hi = q ? __byte_perm(p[q - 1], 0, 0x0123) : 0u;
            const size_t h = (size_t) m * P + bl;
            const float s = medio(gra[h]) * (((sub[h * 4 + (t >> 3)] >> (t & 4)) & 15) + 1) * 0.0625f * esc;
            u32 v[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const u32 y = lut[(u32) (((((unsigned long long) hi) << 32) | lo) >> (q * 32 + 32 - (8 * B * t + (k + 1) * 2 * B))) & (Enr<B>::N - 1)];
                v[k] = (u32) a_medio(s * px(y)) | ((u32) a_medio(s * py(y)) << 16);
            }
            reinterpret_cast<uint4*>(out + (size_t) m * K + bl * 256)[t] = make_uint4(v[0], v[1], v[2], v[3]);
        }
        bl += NW;
        while (bl >= P) { bl -= P; ++m; }
    }
}
extern "C" __global__ void __launch_bounds__(256) densa_varios_e(const long long* __restrict__ dirs, const int* __restrict__ bits,
    const long long* __restrict__ lista, int lado, u16* __restrict__ out, int K, int M, int filas, const u32* __restrict__ luts, const float* __restrict__ esc)
{
    const int e = (int) lista[blockIdx.y], b = bits[e];
    const long long* d = dirs + 8 * e + 4 * lado;
    const u8* pk = (const u8*) d[0]; const u16* gra = (const u16*) d[2]; const u8* sub = (const u8*) d[3];
    u16* o = out + (size_t) blockIdx.y * K * M;
    if (b == 2) densa_e<2>(pk, gra, sub, luts, esc[0], o, K, M, filas);
    else if (b == 3) densa_e<3>(pk, gra, sub, luts, esc[1], o, K, M, filas);
    else densa_e<4>(pk, gra, sub, luts, esc[2], o, K, M, filas);
}

// Cache de expertos por capa. Todos estan en la RAM fijada y los usados hace menos, tambien en huecos de la tarjeta (una clase de hueco por nivel de
// bits: de ini[b] a ini[6 + b], que crece al escribir y encoge al leer). `decidir` corre en un solo hilo: busca los que pide el token y, por cada uno que falta, echa al que lleva mas sin usarse.
// Cada clase tiene al menos tantos huecos como expertos pide un token (o todos los de su nivel), asi que nunca echa a uno de este token.
extern "C" __global__ void decidir(const long long* __restrict__ top, int t, const int* __restrict__ bits, const long long* __restrict__ base,
    const long long* __restrict__ hueco, const int* __restrict__ ini, const long long* __restrict__ rel, int* __restrict__ donde, int* __restrict__ quien,
    int* __restrict__ edad, int* __restrict__ reloj, long long* __restrict__ dirs2, int* __restrict__ bits2, long long* __restrict__ copia)
{
    if (threadIdx.x) return;
    const int r = ++reloj[0];
    for (int p = 0; p < t; ++p) { const int s = donde[top[p]]; if (s >= 0) edad[s] = r; }
    for (int p = 0; p < t; ++p) {
        const int e = (int) top[p], b = bits[e];
        int s = donde[e];
        copia[2 * p] = 0;
        if (s < 0) {
            s = ini[b];
            for (int i = s + 1; i < ini[6 + b]; ++i) if (edad[i] < edad[s]) s = i;
            if (quien[s] >= 0) donde[quien[s]] = -1;
            quien[s] = e; donde[e] = s; edad[s] = r;
            copia[2 * p] = base[e];
        }
        copia[2 * p + 1] = hueco[s];
        bits2[p] = b;
        for (int c = 0; c < 8; ++c) dirs2[8 * p + c] = hueco[s] + rel[8 * b + c];
    }
}

// Copia por PCIe los que faltaban. blockIdx.y = puesto.
extern "C" __global__ void traer(const long long* __restrict__ copia, const int* __restrict__ bits2, const long long* __restrict__ tam)
{
    const uint4* s = reinterpret_cast<const uint4*>(copia[2 * blockIdx.y]);
    if (!s) return;
    uint4* d = reinterpret_cast<uint4*>(copia[2 * blockIdx.y + 1]);
    const long long n = tam[bits2[blockIdx.y]] >> 4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) d[i] = s[i];
}

// Filas enteras de una tabla que esta en la RAM fijada (embeddings): una por bloque, de `ancho` bytes (multiplo de 16, hasta 4096).
extern "C" __global__ void filas_ram(const long long* __restrict__ base, const long long* __restrict__ ids, u8* __restrict__ out, int ancho)
{
    const uint4* s = reinterpret_cast<const uint4*>(base[0] + ids[blockIdx.x] * ancho);
    uint4* d = reinterpret_cast<uint4*>(out + (size_t) blockIdx.x * ancho);
    if (threadIdx.x < ancho / 16) d[threadIdx.x] = s[threadIdx.x];
}
