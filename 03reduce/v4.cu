//0.54
#include<iostream>
#include<cuda_runtime.h>
#include<cuda.h>

using namespace std;

template<int blocksize>
__global__ void reduce_v0(int* NUM,int* out, int n)
{
    __shared__ int smem[blocksize];

    unsigned int tid = threadIdx.x;
    unsigned int gtid = (blocksize*2) * blockIdx.x + threadIdx.x;

    smem[tid] = NUM[gtid] + NUM[gtid + blocksize];
    __syncthreads();

    for (unsigned int i = blocksize / 2; i > 32; i >>= 1)
    {
        /* code */
        if(tid < i)
        {
            smem[tid] += smem[tid + i];
        }
        __syncthreads();

    }

    if (tid < 32)
    {
        /* code */
        
        if (blocksize >= 64)
        {
            /* code */
            smem[tid] += smem[tid + 32];

        }
        __syncwarp();
        int x = smem[tid];
        x += smem[tid+16];__syncwarp();
        smem[tid] = x;__syncwarp();
        x += smem[tid+8];__syncwarp();
        smem[tid] = x;__syncwarp();
        x += smem[tid+4];__syncwarp();
        smem[tid] = x;__syncwarp();
        x += smem[tid+2];__syncwarp();
        smem[tid] = x;__syncwarp();
        x += smem[tid+1];__syncwarp();
        smem[tid] = x;__syncwarp();
    }
    
    if (tid == 0)
    {
        /* code */
        atomicAdd(out, smem[0]);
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
    const int gridsize = min((N + blocksize*2 - 1)/(blocksize*2), deviceprop.maxGridSize[0]);

    int *a = (int*)malloc(N*sizeof(int));
    int * d_a;
    cudaMalloc((void**)&d_a, N * sizeof(int));


    int *out = (int*)malloc(1*sizeof(int));
    int *d_out;
    cudaMalloc((void**)&d_out, 1 * sizeof(int));
    cudaMemset(d_out, 0, sizeof(int));

    for (size_t i = 0; i < N; i++)
    {
        a[i] = 1;
    }
    cudaMemcpy(d_a,a,N*sizeof(int),cudaMemcpyHostToDevice);
    
    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    reduce_v0<blocksize><<<gridsize,blocksize>>>(d_a,d_out,N);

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
    cudaFree(d_out);

}