// One FP32 query, 16 heads of width 64. Match the numerical schedule of the
// PyTorch 2.6 CUDA memory-efficient attention backend for SM90. This is a
// specialized inference kernel. No padding, no masks, no dropout.
// Each tile computes independent score and numerator fragments. The final
// reduction follows the original 64-key order, including changes of maximum.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
struct Parts {
    unsigned hi, lo;
    __device__ __forceinline__ Parts(float x) {
        hi = __float_as_uint(x) & 0xffffe000u;
        lo = (__float_as_uint(x - __uint_as_float(hi)) + 0x1000u) & 0xffffe000u;
    }
};

// Duplicate the query along M. Only row zero survives.
__device__ __forceinline__ void mma(float4 &acc, unsigned a, unsigned aa,
                                    unsigned b, unsigned bb) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(a), "r"(aa), "r"(b), "r"(bb));
}

__device__ __forceinline__ void dot8(float4 &z, float a, float aa, float b, float bb) {
    Parts x(a), y(aa), u(b), v(bb);
    mma(z, x.lo,y.lo,u.hi,v.hi);
    mma(z, x.hi,y.hi,u.lo,v.lo);
    mma(z, x.hi,y.hi,u.hi,v.hi);
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, i));
    return v;
}

__global__ void scores(const float *q, const float *k, float *s, float *maxima) {
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int t = lane % 4, g = lane / 4;
    q += blockIdx.y * 64;
    int id = blockIdx.y * gridDim.x + blockIdx.x;
    k += (id * 64 + w * 8 + g) * 64;
    float4 z = {};
    float x = 0, y = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = j * 8 + t;
        dot8(z, q[i],q[i+4],k[i],k[i+4]);
        if (j == 0 || j == 4 || j == 7) {
            x += z.x;
            y += z.y;
            z = {};
        }
    }
    constexpr float factor = 0.125f * 1.4426950408889634f;
    x *= factor;
    y *= factor;
    __shared__ float peak[8];
    float local = fmaxf(x,y);
    local = warp_max(local);
    if (lane == 0) peak[w] = local;
    if (g == 0) {
        int dst = id * 64 + w * 8 + t * 2;
        s[dst] = x;
        s[dst+1] = y;
    }
    __syncthreads();
    if (w == 0) {
        float m = warp_max(peak[lane % 8]);
        if (lane == 0) maxima[id] = m;
    }
}

// A row of scratch is 3x64 partial numerators plus the scale and two 32-key sums.
constexpr int pitch = 196;
__global__ void weighted(const float *s, const float *maxima, const float *v, float *tmp) {
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int t = lane % 4, g = lane / 4;
    int id = blockIdx.y * gridDim.x + blockIdx.x;
    tmp += id * pitch;
    v += id * 64 * 64 + w * 8 + g;
    __shared__ float weights[64];
    __shared__ float peak;
    if (w == 0) {
        float m = -CUDART_INF_F;
        for (int j = lane; j < blockIdx.x; j += 32)
            m = fmaxf(m, maxima[blockIdx.y * gridDim.x+j]);
        float prev = warp_max(m);
        if (lane == 0) {
            peak = fmaxf(prev, maxima[id]);
            tmp[192] = exp2f(prev - peak);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64) weights[threadIdx.x] = exp2f(s[id*64 + threadIdx.x] - peak);
    __syncthreads();
    if (w == 0) {
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            int j = (g % 2) * 32 + i + 2*t;
            sum += weights[j];
            sum += weights[j+1];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        if (lane == 0 || lane == 4) tmp[193 + g] = sum;
    }
    float4 z = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = 8*j + t;
        dot8(z, weights[i], weights[i+4], v[i*64], v[(i+4)*64]);
        if (j == 0 || j == 4 || j == 7) {
            int stage = (j==0 ? 0 : (j==4 ? 1 : 2));
            if (g == 0) {
                int a = stage * 64 + w * 8 + t * 2;
                tmp[a] = z.x;
                tmp[a+1] = z.y;
            }
            z = {};
        }
    }
}

__global__ void fold(const float *tmp, float *out, int count) {
    int ch = threadIdx.x;
    tmp += blockIdx.x * count * pitch;
    float n = 0, d = 0;
    #pragma unroll 4
    for (int i=0;i<count;++i) {
        const float *p = tmp + i*pitch;
        n = ((n * p[192] + p[ch]) + p[ch+64]) + p[ch+128];
        d = (d * p[192] + p[193]) + p[194];
    }
    out[blockIdx.x * 64 + ch] = n * (1.0f / d);
}
} // namespace

extern "C" int ap_single_query(const float* q, const float* k, const float* v, float* out,
                               float* scratch, int n, cudaStream_t stream) {
    if (!q || !k || !v || !out || !scratch || n<=0 || n>9600 || n%64) return -1;
    dim3 grid(n/64,16);
    float *maxima = scratch + n*16;
    float *tmp = maxima + n*16/64;
    scores<<<grid,256,0,stream>>>(q,k,scratch,maxima);
    weighted<<<grid,256,0,stream>>>(scratch,maxima,v,tmp);
    fold<<<16,64,0,stream>>>(tmp,out,n/64);
    return int(cudaGetLastError());
}
