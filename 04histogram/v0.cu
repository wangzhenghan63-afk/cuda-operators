//1.37
#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>

using namespace std;

template<int blocksize, int n>
__global__ void histogram(const int* ghist, int* gbin)
{
    int idx = blocksize * blockIdx.x + threadIdx.x;

    atomicAdd(&gbin[ghist[idx]],1);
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
    int gridsize = min((N + blocksize - 1)/blocksize, prop.maxGridSize[0]);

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