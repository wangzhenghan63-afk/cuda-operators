#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>

using namespace std;

//0.41ms

template<int blocksize, int n>
__global__ void histogram(const int* ghist, int* gbin)
{
    constexpr int NUM_WARPS = blocksize / 32;

    __shared__ int sbin[NUM_WARPS][265];
    int idx = blocksize * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    int stride = blocksize * gridDim.x;
    int warp_id = tid >> 5;
    #pragma unroll
    for (int i = tid; i < NUM_WARPS * 265; i+= blocksize)
    {
        /* code */
        (&sbin[0][0])[i] = 0;

    }
    __syncthreads();
    
    // 2. int4 128-bit 向量化读取 + Bank Swizzling: v + (v >> 5)
    constexpr int n4 = n >> 2;
    const int4* ghist4 = reinterpret_cast<const int4*>(ghist);

    #pragma unroll 4
    for (int i = idx; i < n4; i += stride)
    {
        int4 v = ghist4[i];
        atomicAdd(&sbin[warp_id][v.x + (v.x >> 5)], 1);
        atomicAdd(&sbin[warp_id][v.y + (v.y >> 5)], 1);
        atomicAdd(&sbin[warp_id][v.z + (v.z >> 5)], 1);
        atomicAdd(&sbin[warp_id][v.w + (v.w >> 5)], 1);
    }

    // 处理末尾不足 4 个的元素
    for (int i = (n4 << 2) + idx; i < n; i += stride) {
        int val = ghist[i];
        atomicAdd(&sbin[warp_id][val + (val >> 5)], 1);
    }
    __syncthreads();

    // 3. 汇总 8 个 Warp 的子直方图，写回全局内存
    if (tid < 256) {
        int pos = tid + (tid >> 5);
        int sum = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            sum += sbin[w][pos];
        }
        atomicAdd(&gbin[tid], sum);
    }
}
    
int main()
{
    float millseconds = 0;
    cudaSetDevice(0);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
   
    const int N = 25600000;
    int *hist = (int*)malloc(N * sizeof(int));
    int *bin = (int*)malloc(256 * sizeof(int));
    int *ghist,*gbin;

    cudaMalloc((void**)&ghist, N * sizeof(int));
    cudaMalloc((void**)&gbin, 256 * sizeof(int));

    for (int i = 0; i < N; i++)
    {
        hist[i] = i & 255;        
    }

    int *groudtruth = (int *)malloc(256 * sizeof(int));;
    for(int j = 0; j < 256; j++){
        groudtruth[j] = 100000;
    }

    const int blocksize = 256;
    int gridsize = prop.multiProcessorCount * 6;

    cudaMemcpy(ghist, hist, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(gbin, 0, sizeof(int)*256);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    histogram<blocksize, N><<<gridsize,blocksize>>>(ghist, gbin);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&millseconds, start, stop);

    cudaMemcpy(bin, gbin, 256* sizeof(int), cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < 256; i++)
    {
        /* code */
        if (bin[i] != groudtruth[i])
        {
            /* code */
            cout << "Error!" << "i:" << i << endl;

            cudaFree(gbin);
            cudaFree(ghist);
            free(hist);
            free(bin);
            free(groudtruth);
            return -1;
        }
        
    }

    cout << "Time:" << millseconds << "ms" << endl;

    cudaFree(gbin);
    cudaFree(ghist);
    free(hist);
    free(bin);
    free(groudtruth);

    return 0;    
   
}