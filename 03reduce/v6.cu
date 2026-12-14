//0.54
#include<iostream>
#include<cuda_runtime.h>
#include<cuda.h>

using namespace std;

template<int blocksize>
__global__ void reduce_v6(const int* NUM, int* out, int n)
{
    __shared__ int smem[blocksize];

    unsigned int tid  = threadIdx.x;
    unsigned int gtid = blocksize * blockIdx.x + threadIdx.x;
    unsigned int stride = blocksize * gridDim.x;

    int sum = 0;
    #pragma unroll 4
    for (unsigned int i = gtid; i < n; i += stride)
    {
        /* code */
        sum += NUM[i];
    }
    smem[tid] = sum;
    __syncthreads();

    // v5 核心改进：利用编译期模板常量 blocksize 完全展开跨 Warp 循环
    if (blocksize >= 1024) {
        if (tid < 512) { smem[tid] += smem[tid + 512]; }
        __syncthreads();
    }
    if (blocksize >= 512) {
        if (tid < 256) { smem[tid] += smem[tid + 256]; }
        __syncthreads();
    }
    if (blocksize >= 256) {
        if (tid < 128) { smem[tid] += smem[tid + 128]; }
        __syncthreads();
    }
    if (blocksize >= 128) {
        if (tid < 64)  { smem[tid] += smem[tid + 64]; }
        __syncthreads();
    }

    // 最后一个 Warp 展开（保留 __syncwarp() 适配 RTX 3060 Ampere 架构）
    if (tid < 32)
    {
        volatile int* vsmem = smem;
        if (blocksize >= 64) {
            vsmem[tid] += vsmem[tid + 32]; __syncwarp();
        }
        int x = vsmem[tid];
        x += vsmem[tid + 16]; __syncwarp(); vsmem[tid] = x; __syncwarp();
        x += vsmem[tid + 8];  __syncwarp(); vsmem[tid] = x; __syncwarp();
        x += vsmem[tid + 4];  __syncwarp(); vsmem[tid] = x; __syncwarp();
        x += vsmem[tid + 2];  __syncwarp(); vsmem[tid] = x; __syncwarp();
        x += vsmem[tid + 1];  __syncwarp(); vsmem[tid] = x; __syncwarp();
    }

    if (tid == 0)
    {
        out[blockIdx.x] = smem[0];
    }
}

int main()
{
    const int N = 25600000;
    float millseconds = 0;

    cudaSetDevice(0);
    cudaDeviceProp deviceprop;
    cudaGetDeviceProperties(&deviceprop,0);

    const int blocksize = 256;
    const int gridsize = min((N + blocksize - 1)/blocksize, 1024);

    int *a = (int*)malloc(N*sizeof(int));
    int * d_a;
    cudaMalloc((void**)&d_a, N * sizeof(int));


    int *out = (int*)malloc(1*sizeof(int));
    int *d_part,*d_out;
    cudaMalloc((void**)&d_out, 1 * sizeof(int));
    cudaMalloc((void**)&d_part, gridsize * sizeof(int));

    for (size_t i = 0; i < N; i++)
    {
        a[i] = 1;
    }
    cudaMemcpy(d_a,a,N*sizeof(int),cudaMemcpyHostToDevice);
    
    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    reduce_v6<blocksize><<<gridsize,blocksize>>>(d_a,d_part,N);
    reduce_v6<blocksize><<<1,blocksize>>>(d_part,d_out,gridsize);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&millseconds,start,stop);

    cudaMemcpy(out,d_out,1*sizeof(int),cudaMemcpyDeviceToHost);
    if (*out == 25600000)
    {
        /* code */
        cout << "Answer correct!" << endl;
    }
    else
    {
        cout << "Answer WRONG! out = " << *out << ", expected = " << N << endl;
    }

    cout << "Time use:" << millseconds << " ms" << endl;
    
    free(a);
    free(out);
    cudaFree(d_a);
    cudaFree(d_part);
    cudaFree(d_out);

}