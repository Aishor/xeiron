// SPDX-License-Identifier: GPL-3.0-only
// GEMV del formato polar con disposicion "fila" (bloque final corto). Ancho K multiplo de 32; W y x en fp32 dentro del kernel.
// Unidad de trabajo de un hilo: un anillo = 32 columnas = 16 planos = BITS palabras de 32 bits (leidas como big-endian).
// Un warp calcula una fila; la fila n empieza en n*K*BITS/8 bytes y tiene ceil(K/256) cabeceras.
#ifndef HILOS
#define HILOS 256
#endif
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

__device__ __forceinline__ float medio(u16 h)
{
    const u32 m = h & 0x7fffu, s = (u32) (h & 0x8000u) << 16;
    const float v = m < 0x400u ? __uint_as_float((m << 13) + (113u << 23)) - __uint_as_float(113u << 23)
                               : __uint_as_float((m << 13) + (112u << 23));
    return __uint_as_float(__float_as_uint(v) | s);
}

// fp32 -> bits de fp16, redondeando al mas cercano.
__device__ __forceinline__ u16 a_medio(float v)
{
    u16 r;
    asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(r) : "f"(v));
    return r;
}

template <int B> struct Rep;                       // bits de angulo y de radio
template <> struct Rep<2> { enum { TH = 3, R = 1 }; };
template <> struct Rep<3> { enum { TH = 4, R = 2 }; };
template <> struct Rep<4> { enum { TH = 5, R = 3 }; };
template <> struct Rep<6> { enum { TH = 7, R = 5 }; };

template <int B>
__device__ __forceinline__ u32 codigo(const u32* w, int i)
{
    const int n = 2 * B, o = i * n, p = o >> 5, r = o & 31;
    const u32 m = (1u << n) - 1u;
    return r + n <= 32 ? (w[p] >> (32 - r - n)) & m : ((w[p] << (r + n - 32)) | (w[p + 1] >> (64 - r - n))) & m;
}

// Tabla en memoria compartida: hasta 4 bits, el punto (r cos, r sin) de cada codigo; a 6 bits, (cos, sin) de cada angulo.
template <int B>
__device__ __forceinline__ void hacer_tabla(float2* lut)
{
    const int TH = Rep<B>::TH, R = Rep<B>::R, N = B <= 4 ? 1 << (TH + R) : 1 << TH;
    for (int c = threadIdx.x; c < N; c += blockDim.x) {
        const int th = B <= 4 ? c >> R : c;
        float s, k;
        sincospif(-1.0f + (th + 0.5f) * 2.0f / (1 << TH), &s, &k);
        const float r = B <= 4 ? ((c & ((1 << R) - 1)) + 0.5f) / (1 << R) : 1.0f;
        lut[c] = make_float2(r * k, r * s);
    }
}

// Una fila en registros: cada hilo lleva los anillos t, t+32, ... Se pide la fila siguiente antes de calcular la actual, para que la
// latencia de la memoria se solape con el calculo.
template <int B, int K> struct Fila {
    enum { UNI = K / 32, IT = (UNI + 31) / 32, P = (K + 255) / 256 };
    u32 w[IT][B];
    u16 c[IT], g[IT];
    u8 s[IT];
    __device__ __forceinline__ static bool hay(int i, int t) { return i < IT - 1 || t + 32 * i < UNI; }
    __device__ __forceinline__ void pedir(const u8* __restrict__ pk, const u16* __restrict__ cen, const u16* __restrict__ gra,
                                          const u8* __restrict__ sub, size_t m, int t)
    {
        #pragma unroll
        for (int i = 0; i < IT; ++i)
            if (hay(i, t)) {
                const int u = t + 32 * i;
                const u32* p = reinterpret_cast<const u32*>(pk) + (m * UNI + u) * B;
                if (B == 4) { const uint4 v = *reinterpret_cast<const uint4*>(p); w[i][0] = v.x; w[i][1] = v.y; w[i][2 % B] = v.z; w[i][3 % B] = v.w; }
                else if (B % 2 == 0) {
                    #pragma unroll
                    for (int j = 0; j < B; j += 2) { const uint2 v = *reinterpret_cast<const uint2*>(p + j); w[i][j] = v.x; w[i][j + 1] = v.y; }
                } else {
                    #pragma unroll
                    for (int j = 0; j < B; ++j) w[i][j] = p[j];
                }
                c[i] = cen[m * P + (u >> 3)]; g[i] = gra[m * P + (u >> 3)]; s[i] = sub[(m * P + (u >> 3)) * 4 + ((u & 7) >> 1)];
            }
    }
    __device__ __forceinline__ float por(const float* x, const float* xr, const float2* lut, int t) const
    {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < IT; ++i)
            if (hay(i, t)) {
                const int u = t + 32 * i;
                u32 v[B];
                #pragma unroll
                for (int j = 0; j < B; ++j) v[j] = __byte_perm(w[i][j], 0, 0x0123);
                float a = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const u32 q = codigo<B>(v, k);
                    const float2 z = *reinterpret_cast<const float2*>(x + 32 * u + 2 * k);
                    if (B <= 4) { const float2 e = lut[q]; a += e.x * z.x + e.y * z.y; }
                    else {
                        const float2 e = lut[q >> Rep<B>::R];
                        a += ((q & ((1 << Rep<B>::R) - 1)) + 0.5f) / (1 << Rep<B>::R) * (e.x * z.x + e.y * z.y);
                    }
                }
                acc += medio(g[i]) * (((s[i] >> (4 * (u & 1))) & 15) + 1) * 0.0625f * a + medio(c[i]) * xr[u];
            }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        return acc;
    }
};

// x a memoria compartida (con relu^2 si RELU2) y la suma de cada anillo, para el centro.
template <int K, bool RELU2>
__device__ __forceinline__ void cargar_x(const float* __restrict__ x, float* xs, float* xr)
{
    for (int j = threadIdx.x; j < K / 4; j += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(x)[j];
        if (RELU2) {
            v.x = fmaxf(v.x, 0.0f); v.y = fmaxf(v.y, 0.0f); v.z = fmaxf(v.z, 0.0f); v.w = fmaxf(v.w, 0.0f);
            v.x *= v.x; v.y *= v.y; v.z *= v.z; v.w *= v.w;
        }
        reinterpret_cast<float4*>(xs)[j] = v;
    }
    __syncthreads();
    if (threadIdx.x < K / 32) {
        const int u = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) s += xs[32 * u + i];
        xr[u] = s;
    }
}

// Los bloques se reparten las filas a turnos de 8 (una por warp): bloque b hace las filas b*8, (b+B)*8, ...
template <int B, int K>
__device__ __forceinline__ void cuerpo(const u8* pk, const u16* cen, const u16* gra, const u8* sub, const float* xs, const float* xr,
                                       float2* lut, float* __restrict__ out, int M)
{
    hacer_tabla<B>(lut);
    __syncthreads();
    const int t = threadIdx.x & 31, NW = blockDim.x >> 5, salto = gridDim.x * NW;
    int m = blockIdx.x * NW + (threadIdx.x >> 5);
    if (m >= M) return;
    Fila<B, K> a, b;
    a.pedir(pk, cen, gra, sub, m, t);
    while (true) {
        const int s = m + salto;
        if (s < M) b.pedir(pk, cen, gra, sub, s, t);
        const float v = a.por(xs, xr, lut, t);
        if (t == 0) out[m] = v;
        if (s >= M) break;
        a = b;
        m = s;
    }
}

// Capas lineales (6 bits). blockIdx.y = token.
#define LINEAL6(K) \
extern "C" __global__ void __launch_bounds__(256) lineal6_##K(const u8* pk, const u16* cen, const u16* gra, const u8* sub, \
    const float* __restrict__ x, float* __restrict__ out, int M) \
{ \
    __shared__ __align__(16) float xs[K]; \
    __shared__ float xr[K / 32]; \
    __shared__ float2 lut[128]; \
    const size_t n = blockIdx.y; \
    cargar_x<K, false>(x + n * K, xs, xr); \
    cuerpo<6, K>(pk, cen, gra, sub, xs, xr, lut, out + n * M, M); \
}
LINEAL6(2688)
LINEAL6(4096)
LINEAL6(3712)

// Expertos. blockIdx.y = par (token, puesto); top[par] = experto. dirs[8*e + 4*LADO + campo] = direccion en VRAM; bits[e] = 2, 3 o 4.
// LADO 0 (up): x es la entrada del token. LADO 1 (down): x es la activacion del par, a la que se aplica relu^2 al cargarla.
#define EXPERTO(NOMBRE, LADO, K, M) \
extern "C" __global__ void __launch_bounds__(HILOS) NOMBRE(const long long* __restrict__ dirs, const int* __restrict__ bits, \
    const long long* __restrict__ top, const float* __restrict__ x, float* __restrict__ out, int por_token) \
{ \
    __shared__ __align__(16) float xs[K]; \
    __shared__ float xr[K / 32]; \
    __shared__ float2 lut[256]; \
    const int par = blockIdx.y, e = (int) top[par]; \
    cargar_x<K, LADO != 0>(x + (size_t) (LADO ? par : par / por_token) * K, xs, xr); \
    const long long* d = dirs + 8 * e + 4 * LADO; \
    const u8* pk = (const u8*) d[0]; const u16* cen = (const u16*) d[1]; const u16* gra = (const u16*) d[2]; const u8* sub = (const u8*) d[3]; \
    float* o = out + (size_t) par * M; \
    if (bits[e] == 2) cuerpo<2, K>(pk, cen, gra, sub, xs, xr, lut, o, M); \
    else if (bits[e] == 3) cuerpo<3, K>(pk, cen, gra, sub, xs, xr, lut, o, M); \
    else cuerpo<4, K>(pk, cen, gra, sub, xs, xr, lut, o, M); \
}
EXPERTO(experto_up, 0, 2688, 1856)
EXPERTO(experto_down, 1, 1856, 2688)

// Descomprime filas a fp16 para la lectura por trozos (una vez por trozo, no por token). Un warp por anillo.
template <int B>
__device__ __forceinline__ void densa(const u8* pk, const u16* cen, const u16* gra, const u8* sub, u16* __restrict__ out, int K, int M, int filas)
{
    __shared__ float2 lut[256];
    hacer_tabla<B>(lut);
    __syncthreads();
    const int uni = K / 32, P = (K + 255) / 256, t = threadIdx.x & 31, i = t >> 1;
    const int fin = min(M, (int) (blockIdx.x + 1) * filas) * uni;
    for (int g = blockIdx.x * filas * uni + (threadIdx.x >> 5); g < fin; g += blockDim.x >> 5) {
        const int m = g / uni, u = g % uni, bl = u >> 3, an = u & 7;
        const u32* p = reinterpret_cast<const u32*>(pk) + (size_t) g * B;
        const int n = 2 * B, o = i * n, q = o >> 5, r = o & 31;
        const u32 a = __byte_perm(p[q], 0, 0x0123), b = r + n > 32 ? __byte_perm(p[q + 1], 0, 0x0123) : 0u;
        const u32 c = (r + n <= 32 ? a >> (32 - r - n) : (a << (r + n - 32)) | (b >> (64 - r - n))) & ((1u << n) - 1u);
        float v;
        if (B <= 4) v = (t & 1) ? lut[c].y : lut[c].x;
        else v = ((c & ((1 << Rep<B>::R) - 1)) + 0.5f) / (1 << Rep<B>::R) * ((t & 1) ? lut[c >> Rep<B>::R].y : lut[c >> Rep<B>::R].x);
        const size_t h = (size_t) m * P + bl;
        const int nib = (sub[h * 4 + (an >> 1)] >> (4 * (an & 1))) & 15;
        out[(size_t) g * 32 + t] = a_medio(medio(cen[h]) + medio(gra[h]) * (nib + 1) * 0.0625f * v);
    }
}

extern "C" __global__ void __launch_bounds__(256) densa6(const u8* pk, const u16* cen, const u16* gra, const u8* sub,
    u16* __restrict__ out, int K, int M, int filas) { densa<6>(pk, cen, gra, sub, out, K, M, filas); }
#define DENSA(B) \
extern "C" __global__ void __launch_bounds__(256) densa##B(const long long* __restrict__ dirs, int e, int lado, \
    u16* __restrict__ out, int K, int M, int filas) \
{ \
    const long long* d = dirs + 8 * e + 4 * lado; \
    densa<B>((const u8*) d[0], (const u16*) d[1], (const u16*) d[2], (const u8*) d[3], out, K, M, filas); \
}
DENSA(2)
DENSA(3)
DENSA(4)

// Varios expertos de una vez: blockIdx.y = posicion en `lista`; cada uno sale en out[y] (M x K).
extern "C" __global__ void __launch_bounds__(256) densa_varios(const long long* __restrict__ dirs, const int* __restrict__ bits,
    const long long* __restrict__ lista, int lado, u16* __restrict__ out, int K, int M, int filas)
{
    const int e = (int) lista[blockIdx.y];
    const long long* d = dirs + 8 * e + 4 * lado;
    const u8* pk = (const u8*) d[0]; const u16* cen = (const u16*) d[1]; const u16* gra = (const u16*) d[2]; const u8* sub = (const u8*) d[3];
    u16* o = out + (size_t) blockIdx.y * K * M;
    if (bits[e] == 2) densa<2>(pk, cen, gra, sub, o, K, M, filas);
    else if (bits[e] == 3) densa<3>(pk, cen, gra, sub, o, K, M, filas);
    else densa<4>(pk, cen, gra, sub, o, K, M, filas);
}

// Entre las dos mitades de un experto, en la lectura: v [R, K] fp16 con la escala sx de su token -> relu(v)^2 en el sitio, dividido por su maximo,
// que sale en s. Un warp por fila.
extern "C" __global__ void relu2_16(u16* __restrict__ v, const float* __restrict__ sx, const long long* __restrict__ fila, float* __restrict__ s, int K, int R)
{
    const int t = threadIdx.x & 31, NW = blockDim.x >> 5;
    for (int r = blockIdx.x * NW + (threadIdx.x >> 5); r < R; r += gridDim.x * NW) {
        uint4* f = reinterpret_cast<uint4*>(v + (size_t) r * K);
        float mx = 0.0f;
        for (int i = t; i < K / 8; i += 32) {
            const uint4 a = f[i];
            const u32 w[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(medio((u16) w[j]), medio((u16) (w[j] >> 16))));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
        for (int i = t; i < K / 8; i += 32) {
            const uint4 a = f[i];
            u32 w[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = fmaxf(medio((u16) w[j]), 0.0f) * inv, q = fmaxf(medio((u16) (w[j] >> 16)), 0.0f) * inv;
                w[j] = (u32) a_medio(p * p) | ((u32) a_medio(q * q) << 16);
            }
            f[i] = make_uint4(w[0], w[1], w[2], w[3]);
        }
        if (t == 0) { const float e = mx * sx[fila[r]]; s[r] = e * e; }
    }
}

// Suma de los T expertos de cada token, siempre en el mismo orden: out[n] = suma_k y[sitio[n, k]] * s[sitio[n, k]] * pesos[n, k]. Un warp por token.
extern "C" __global__ void sumar_pares(const u16* __restrict__ y, const float* __restrict__ s, const long long* __restrict__ sitio, const float* __restrict__ pesos,
    float* __restrict__ out, int K, int T, int N)
{
    const int t = threadIdx.x & 31, NW = blockDim.x >> 5;
    for (int n = blockIdx.x * NW + (threadIdx.x >> 5); n < N; n += gridDim.x * NW)
        for (int i = t; i < K / 8; i += 32) {
            float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < T; ++k) {
                const long long r = sitio[(size_t) n * T + k];
                const uint4 v = reinterpret_cast<const uint4*>(y + (size_t) r * K)[i];
                const u32 w[4] = {v.x, v.y, v.z, v.w};
                const float e = s[r] * pesos[(size_t) n * T + k];
                #pragma unroll
                for (int j = 0; j < 4; ++j) { a[2 * j] += e * medio((u16) w[j]); a[2 * j + 1] += e * medio((u16) (w[j] >> 16)); }
            }
            float4* o = reinterpret_cast<float4*>(out + (size_t) n * K + 8 * i);
            o[0] = make_float4(a[0], a[1], a[2], a[3]); o[1] = make_float4(a[4], a[5], a[6], a[7]);
        }
}
