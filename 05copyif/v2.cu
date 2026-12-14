#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>
//0.72ms
using namespace std;


__device__ __forceinline__ int atomicAggInc(int *ctr) {
    // 获取当前走入 if(val > 0) 分支的活跃线程掩码
    unsigned int active = __activemask();
    // 找到第一个活跃线程的 lane ID 作为 leader
    int leader = __ffs(active) - 1;
    // 统计当前 Warp 中满足条件的活跃线程总数
    int change = __popc(active);

    // 获取比当前线程 lane ID 小的位掩码，计算当前线程在活跃线程中的局部排名 rank
    unsigned int lane_id = threadIdx.x & 31; // 若是多维 Block 可用 ((threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x) & 31
    unsigned int lane_mask_lt = (1u << lane_id) - 1u;
    unsigned int rank = __popc(active & lane_mask_lt);

    // 仅由 leader 线程（rank == 0）代表整个 Warp 执行一次全局原子加
    int warp_res;
    if (rank == 0) {
        warp_res = atomicAdd(ctr, change);
    }

    // 将 leader 获得的全局基址广播给所有活跃线程
    warp_res = __shfl_sync(active, warp_res, leader);
    return warp_res + rank;
}

__global__ void filter_warp_k(int *dst, int *nres, const int *src, int n) {
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = gtid; i < n; i += stride) {
        int val = src[i];
        if (val > 0) {
            dst[atomicAggInc(nres)] = val;
        }
    }
}

int main()
{
    int N = 25600000;
    const int blocksize = 256;

    cudaSetDevice(0);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    int gridSize = min((N + blocksize - 1) / blocksize, prop.maxGridSize[0]);

    int *src_h = (int*) malloc(N * sizeof(int));
    int nres_h = 0, ground_truth = 0;
    for (int i = 0; i < N; i++)
    {
        /* code */
        src_h[i] = (i % 2 == 0) ? 1 : -1;
        if (src_h[i] > 0)
        {
            /* code */
            ground_truth++;
        }
        
    }

    int *src_d, *dst_d, *nres_d;
    cudaMalloc(&src_d, N * sizeof(int));
    cudaMalloc(&dst_d, N * sizeof(int));
    cudaMalloc(&nres_d, sizeof(int));

    cudaMemcpy(src_d,src_h,N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(nres_d, 0, sizeof(int));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    filter_warp_k<<<gridSize,blocksize>>>(dst_d, nres_d, src_d, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(&nres_h, nres_d, sizeof(int), cudaMemcpyDeviceToHost);

     if (nres_h == ground_truth) {
        printf("[Naive] Ans is right (%d), latency = %f ms\n", nres_h, ms);
    } else {
        printf("[Naive] Ans is wrong: got %d, expected %d\n", nres_h, ground_truth);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(src_d);
    cudaFree(dst_d);
    cudaFree(nres_d);
    free(src_h);
    return 0;
    
}