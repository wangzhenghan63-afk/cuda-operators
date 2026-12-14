#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>
using namespace std;


__global__ void vec_add_gpu(const float* A, const float* B, float* C, int N)
{
    int idx = threadIdx.x + blockDim.x * (blockIdx.y * gridDim.x + blockIdx.x);
    if(idx < N)
    {
        C[idx] = A[idx] + B[idx];
    }
}

void vec_add_cpu(const float* A, const float* B, float* C, int N)
{
    for(int i = 0; i < N; i++)
    {
        C[i] = A[i] + B[i];
    }
}

int main()
{
    int N = 10000;

    float* h_A = new float[N];
    float* h_B = new float[N];
    float* h_C = new float[N];
    for(int i = 0; i < N; i++)
    {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i);
    }

    float *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, N * sizeof(float));
    cudaMalloc((void**)&d_B, N * sizeof(float));
    cudaMalloc((void**)&d_C, N * sizeof(float));

    cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * sizeof(float), cudaMemcpyHostToDevice);

    unsigned int blockSize = 256;
    unsigned int gs = ceil(sqrt((N + blockSize - 1) / blockSize));
    dim3 grid(gs, gs);


    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);    
    vec_add_gpu<<<grid,blockSize>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "GPU time: " << milliseconds << " ms" << std::endl;

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        cerr << "Error: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    cudaMemcpy(h_C, d_C, N * sizeof(float), cudaMemcpyDeviceToHost);
    float* h_C_cpu = new float[N];
    vec_add_cpu(h_A, h_B, h_C_cpu, N);
    for(int i = 0; i < N; i++)
    {
        if(h_C_cpu[i] != h_C[i])
        {
            cout << "Mismatch at index " << i << ": CPU result = " << h_C_cpu[i] << ", GPU result = " << h_C[i] << std::endl;
            cudaFree(d_A);
            cudaFree(d_B);
            cudaFree(d_C);
            delete[] h_A;
            delete[] h_B;
            delete[] h_C;
            delete[] h_C_cpu;
            return -1;
        }
    }
    cout << "Results match!" << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_C_cpu;
    return 0;
}