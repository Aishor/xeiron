// SPDX-License-Identifier: GPL-3.0-only
// Escritura de un token: lo que en PyTorch eran cientos de operaciones sueltas (normas, Mamba, router y sumas), en un punado de lanzamientos.
// Se compila detras de gemv_fila.cuh. Todo en fp32.
__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }
__device__ __forceinline__ float suma_warp(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// h += d (la salida de la capa anterior) y x = h / rms(h) * w. Un bloque de 256 hilos.
extern "C" __global__ void sumar_y_norma(float* __restrict__ h, const float* __restrict__ d, const float* __restrict__ w, float* __restrict__ x, int n, float eps)
{
    __shared__ float par[8];
    const int j = threadIdx.x, wp = j >> 5;
    float v[16], a = 0.0f;
    for (int i = j, k = 0; i < n; i += 256, ++k) { v[k] = h[i] + d[i]; h[i] = v[k]; a += v[k] * v[k]; }
    a = suma_warp(a);
    if ((j & 31) == 0) par[wp] = a;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += par[i];
    const float r = 1.0f / sqrtf(s / n + eps);
    for (int i = j, k = 0; i < n; i += 256, ++k) x[i] = v[k] * r * w[i];
}

// Convolucion de 4 por canal con su estado [C, 3], y SiLU.
extern "C" __global__ void mamba_conv(const float* __restrict__ e, float* __restrict__ est, const float4* __restrict__ cw, const float* __restrict__ cb,
    float* __restrict__ out, int C)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    const float a = est[3 * i], b = est[3 * i + 1], c = est[3 * i + 2], d = e[i];
    const float4 w = cw[i];
    est[3 * i] = b; est[3 * i + 1] = c; est[3 * i + 2] = d;
    out[i] = silu(w.x * a + w.y * b + w.z * c + w.w * d + cb[i]);
}

// Recurrencia: 64 cabezas (blockIdx.y) x 64 canales (un warp cada uno) x 128 estados. hbc = [4096 entradas][8 x 128 B][8 x 128 C].
extern "C" __global__ void mamba_ssm(const float* __restrict__ hbc, const float* __restrict__ puerta, const float* __restrict__ dt, const float* __restrict__ dtb,
    const float* __restrict__ A, const float* __restrict__ D, float4* __restrict__ S, float* __restrict__ y)
{
    const int c = blockIdx.y, d = blockIdx.x * 8 + (threadIdx.x >> 5), t = threadIdx.x & 31, g = c >> 3;
    const float z = dt[c] + dtb[c], p = z > 20.0f ? z : log1pf(__expf(z));
    const float h = hbc[c * 64 + d], f = __expf(A[c] * p), x = h * p;
    const float4 B = reinterpret_cast<const float4*>(hbc + 4096 + g * 128)[t], C = reinterpret_cast<const float4*>(hbc + 5120 + g * 128)[t];
    float4* s = S + (c * 64 + d) * 32 + t;
    float4 v = *s;
    v.x = v.x * f + x * B.x; v.y = v.y * f + x * B.y; v.z = v.z * f + x * B.z; v.w = v.w * f + x * B.w;
    *s = v;
    const float a = suma_warp(v.x * C.x + v.y * C.y + v.z * C.z + v.w * C.w);
    if (t == 0) y[c * 64 + d] = (a + D[c] * h) * silu(puerta[c * 64 + d]);
}

// Norma por grupos de 512 (blockIdx.x = grupo), en el sitio.
extern "C" __global__ void mamba_norma(float* __restrict__ y, const float* __restrict__ w, float eps)
{
    __shared__ float par[8];
    const int j = threadIdx.x, o = blockIdx.x * 512 + j;
    const float a = y[o], b = y[o + 256], q = suma_warp(a * a + b * b);
    if ((j & 31) == 0) par[j >> 5] = q;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += par[i];
    const float r = 1.0f / sqrtf(s / 512.0f + eps);
    y[o] = a * r * w[o]; y[o + 256] = b * r * w[o + 256];
}

// Router: p = sigmoide(R x), un warp por experto.
extern "C" __global__ void router_p(const float4* __restrict__ x, const float4* __restrict__ R, float* __restrict__ p, int K)
{
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5), t = threadIdx.x & 31;
    float a = 0.0f;
    for (int i = t; i < K / 4; i += 32) { const float4 u = R[(size_t) e * (K / 4) + i], v = x[i]; a += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w; }
    a = suma_warp(a);
    if (t == 0) p[e] = 1.0f / (1.0f + __expf(-a));
}

// Los T expertos con mayor p + sesgo (a igualdad, el de menor numero) y sus pesos. Un bloque de 128 hilos, uno por experto.
extern "C" __global__ void router_elige(const float* __restrict__ p, const float* __restrict__ sesgo, long long* __restrict__ top, float* __restrict__ w, int T, float total)
{
    __shared__ float q[128], v[8];
    const int e = threadIdx.x;
    const float yo = p[e] + sesgo[e];
    q[e] = yo;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < 128; ++i) r += q[i] > yo || (q[i] == yo && i < e);
    if (r < T) { top[r] = e; v[r] = p[e]; }
    __syncthreads();
    if (e < T) {
        float s = 0.0f;
        for (int i = 0; i < T; ++i) s += v[i];
        w[e] = v[e] / (s + 1e-20f) * total;
    }
}

// Salida del MoE de un token: suma de los T expertos por su peso, mas el compartido.
extern "C" __global__ void moe_suma(const float* __restrict__ y, const float* __restrict__ w, const float* __restrict__ com, float* __restrict__ out, int T, int K)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    float a = com[i];
    for (int t = 0; t < T; ++t) a += y[t * K + i] * w[t];
    out[i] = a;
}

// Capa lineal de 6 bits con relu^2 en la entrada (la bajada del experto compartido).
extern "C" __global__ void __launch_bounds__(256) lineal6r_3712(const u8* pk, const u16* cen, const u16* gra, const u8* sub,
    const float* __restrict__ x, float* __restrict__ out, int M)
{
    __shared__ __align__(16) float xs[3712];
    __shared__ float xr[3712 / 32];
    __shared__ float2 lut[128];
    cargar_x<3712, true>(x, xs, xr);
    cuerpo<6, 3712>(pk, cen, gra, sub, xs, xr, lut, out, M);
}
