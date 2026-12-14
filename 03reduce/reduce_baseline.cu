//1400ms

#include<iostream>
#include<cuda_runtime.h>
#include<cuda.h>

using namespace std;

__global__ void reduce_base(int* NUM,int* out, size_t n)
{
    *out = 0;
    for (size_t i = 0; i < n; i++)
    {
        /* code */
        *out += NUM[i];
    }
    
}

int main()
{
    const int N = 25600000;
    float millseconds = 0;

    cudaSetDevice(0);
    cudaDeviceProp deviceprop;
    cudaGetDeviceProperties(&deviceprop,0);

    const int blocksize = 1;
    const int gridsize = 1;

    int *a = (int*)malloc(N*sizeof(int));
    int * d_a;
    cudaMalloc((void**)&d_a, N * sizeof(int));


    int *out = (int*)malloc(1*sizeof(int));
    int *d_out;
    cudaMalloc((void**)&d_out, 1 * sizeof(int));

    for (size_t i = 0; i < N; i++)
    {
        a[i] = 1;
    }
    cudaMemcpy(d_a,a,N*sizeof(int),cudaMemcpyHostToDevice);
    
    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    reduce_base<<<gridsize,blocksize>>>(d_a,d_out,N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&millseconds,start,stop);

    cudaMemcpy(out,d_out,1*sizeof(int),cudaMemcpyDeviceToHost);
    if (*out == 25600000)
    {
        /* code */
        cout << "Answer correct!" << endl;
    }

    cout << "Time use:" << millseconds << " ms" << endl;
    
    free(a);
    free(out);
    cudaFree(d_a);
    cudaFree(d_out);

}