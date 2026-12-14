#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <cuda.h>
#include <cuda_fp16.h>
#include "cuda_runtime.h"

template <typename T, int Size>
struct alignas(sizeof(T) * Size) AlignedVector {
  T val[Size];
  __host__ __device__ inline const T& operator[](int i) const { return val[i]; }
  __host__ __device__ inline T& operator[](int i) { return val[i]; }
};

__device__ __forceinline__ float TanhApprox(float x) {
#if (__CUDA_ARCH__ >= 750)
  // SM75 (Turing) 及以上架构支持 PTX 硬件快速近似指令 tanh.approx.f32
  float r;
  asm("tanh.approx.f32 %0,%1; \n\t" : "=f"(r) : "f"(x));
  return r;
#else
  return tanhf(x);
#endif
}

// GELU 近似公式：0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044714998453855515 * x^3)))
template <typename T>
struct GeluFunctor {
  static constexpr T alpha = static_cast<T>(0.7978845608028654);
  static constexpr T beta = static_cast<T>(0.044714998453855515);

  __device__ GeluFunctor() {}

  __device__ T operator()(T x) const {
    const T half_val = static_cast<T>(0.5);
    const T one = static_cast<T>(1);
    const T tanh_in = alpha * (x + beta * x * x * x);
    return half_val * x * (one + TanhApprox(tanh_in));
  }
};

template <>
struct GeluFunctor<half> {
  static constexpr float alpha = GeluFunctor<float>::alpha;
  static constexpr float beta = GeluFunctor<float>::beta;
  GeluFunctor<float> float_functor;

  __device__ GeluFunctor() {}

  // 单元素标量版本（用于 VecSize == 1 或尾部非对齐元素）
  __device__ half operator()(const half x) const {
#if (__CUDA_ARCH__ >= 530)
    const half h_alpha = __float2half_rn(alpha);
    const half h_beta = __float2half_rn(beta);
    const float tanh_in =
        __half2float(__hmul(h_alpha, __hadd(x, __hmul(__hmul(__hmul(h_beta, x), x), x))));
    const float tanh_out = TanhApprox(tanh_in);
    return __hmul(__hmul(__float2half_rn(0.5f), x),
                  __hadd(__float2half_rn(1.0f), __float2half_rn(tanh_out)));
#else
    return __float2half(float_functor(__half2float(x)));
#endif
  }

  // half2 向量化计算版本：写入寄存器缓冲 y，再由外部统一向量化写回显存
  __device__ void apply2(half* y, const half* x) const {
#if (__CUDA_ARCH__ >= 530)
    const half2 x2 = *reinterpret_cast<const half2*>(x);
    const float2 tanh_in = __half22float2(
        __hmul2(__float2half2_rn(alpha),
                __hadd2(x2, __hmul2(__hmul2(__hmul2(__float2half2_rn(beta), x2), x2), x2))));
    float2 tanh_out;
    tanh_out.x = TanhApprox(tanh_in.x);
    tanh_out.y = TanhApprox(tanh_in.y);
    const half2 y2 = __hmul2(__hmul2(__float2half2_rn(0.5f), x2),
                             __hadd2(__float2half2_rn(1.0f), __float22half2_rn(tanh_out)));
    *reinterpret_cast<half2*>(y) = y2;
#else
    y[0] = (*this)(x[0]);
    y[1] = (*this)(x[1]);
#endif
  }
};

template <int VecSize>
__global__ void FP16GeluCUDAKernel(const __half* x, __half* y, int n) {
  static_assert(VecSize == 1 || VecSize % 2 == 0, "VecSize must be 1 or an even number.");

  int offset = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x) * VecSize;
  int stride = static_cast<int>(blockDim.x * gridDim.x) * VecSize;

  GeluFunctor<half> gelu_fwd;
  using ArrT = AlignedVector<__half, VecSize>;

  for (; offset < n; offset += stride) {
    // 1. 向量化读取（保证寄存器缓冲本身满足对齐要求）
    const ArrT in_vec = *reinterpret_cast<const ArrT*>(x + offset);
    ArrT y_reg;

    // 2. 计算（写入对齐的寄存器缓冲 y_reg，避免与后续向量化写回冲突）
    if (VecSize == 1) {
      y_reg[0] = gelu_fwd(in_vec[0]);
    } else {
      #pragma unroll
      for (int i = 0; i < VecSize; i += 2) {
        gelu_fwd.apply2(&y_reg[i], &in_vec[i]);
      }
    }

    // 3. 向量化写回显存
    *reinterpret_cast<ArrT*>(y + offset) = y_reg;
  }
}

// CPU 参考实现，用于校验 GPU 结果
float GeluCPU(float x) {
  constexpr float alpha = 0.7978845608028654f;
  constexpr float beta = 0.044714998453855515f;
  return 0.5f * x * (1.0f + tanhf(alpha * (x + beta * x * x * x)));
}

int main() {
  // 故意取一个非 8 倍数的长度，测试向量化主体 + 标量尾部的完整逻辑
  int n = 1003;

  __half* x = new __half[n];
  __half* y = new __half[n];
  for (int i = 0; i < n; i++) {
    // 初始化在 [-5.0, 5.0) 区间，避免 x^3 超过 FP16 最大表示范围 (65504)
    float val = ((i % 100) - 50) * 0.1f;
    x[i] = __float2half(val);
  }

  __half *d_x = nullptr, *d_y = nullptr;
  cudaMalloc(reinterpret_cast<void**>(&d_x), n * sizeof(__half));
  cudaMalloc(reinterpret_cast<void**>(&d_y), n * sizeof(__half));
  cudaMemcpy(d_x, x, sizeof(__half) * n, cudaMemcpyHostToDevice);

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, 0);

  auto is_aligned = [](const void* p, size_t alignment) {
    return reinterpret_cast<uintptr_t>(p) % alignment == 0;
  };

  constexpr int kVecSize = 8;
  constexpr auto kAlignment = alignof(AlignedVector<__half, kVecSize>);
  int thread = std::min<int>(512, deviceProp.maxThreadsPerBlock);

  // 修复：检查 GPU 显存指针 d_x / d_y 的对齐情况，而非 Host 指针 x / y
  if (is_aligned(d_x, kAlignment) && is_aligned(d_y, kAlignment)) {
    int vec_n = (n / kVecSize) * kVecSize;
    int tail_n = n - vec_n;

    if (vec_n > 0) {
      int num_vecs = vec_n / kVecSize;
      int block = (num_vecs + thread - 1) / thread;
      block = std::min<int>(block, deviceProp.maxGridSize[0]);
      FP16GeluCUDAKernel<kVecSize><<<block, thread>>>(d_x, d_y, vec_n);
    }
    // 处理不能被 8 整除的尾部剩余元素
    if (tail_n > 0) {
      FP16GeluCUDAKernel<1><<<1, tail_n>>>(d_x + vec_n, d_y + vec_n, tail_n);
    }
  } else {
    // 非对齐地址回退到标量 Kernel
    int block = (n + thread - 1) / thread;
    block = std::min<int>(block, deviceProp.maxGridSize[0]);
    FP16GeluCUDAKernel<1><<<block, thread>>>(d_x, d_y, n);
  }

  cudaMemcpy(y, d_y, sizeof(__half) * n, cudaMemcpyDeviceToHost);

  // 精度校验
  float max_diff = 0.0f;
  for (int i = 0; i < n; i++) {
    float ref = GeluCPU(__half2float(x[i]));
    float got = __half2float(y[i]);
    max_diff = std::max(max_diff, fabsf(ref - got));
  }

  if (max_diff < 1e-2f) {
    printf("pass (max_diff = %f)\n", max_diff);
  } else {
    printf("fail (max_diff = %f)\n", max_diff);
  }

  // 修复：数组应使用 delete[] 释放
  delete[] x;
  x = nullptr;
  delete[] y;
  y = nullptr;
  cudaFree(d_x);
  cudaFree(d_y);
  return 0;
}
