#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>
//0.72ms
using namespace std;


__global__ void filter_v0(int *dst, int *nres, const int*src, int n)
{
    __shared__ int s_nres;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int base = blockIdx.x * blockDim.x; base < n; base += stride)
    {
        int i = base + threadIdx.x;
        /* code */
        if(threadIdx.x == 0)
        {
            s_nres = 0;
        }
        __syncthreads();

        int d = 0, pos = 0;
        if (i < n)
        {
            /* code */
            d = src[i];
            if (d > 0)
            {
                /* code */
                pos = atomicAdd(&s_nres, 1);
            }
            
        }
        __syncthreads();

        if (threadIdx.x == 0 && s_nres > 0) {
            s_nres = atomicAdd(nres, s_nres);
        }

        __syncthreads();

        if (i < n && d > 0) {
            dst[s_nres + pos] = d;
        }
        __syncthreads();

    }
    

    

    for (int i = gtid; i < n; i+=stride)
    {
        int val = src[i];
        if (val > 0)
        {
            /* code */
            dst[atomicAdd(&s_nres,1)] = val;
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
    filter_v0<<<gridSize,blocksize>>>(dst_d, nres_d, src_d, N);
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