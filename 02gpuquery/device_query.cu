#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>
#include<string>

using namespace std;

int main()
{
    int deviceCount = 0;
    cudaError_t error_id = cudaGetDeviceCount(&deviceCount);
    if(deviceCount == 0)
    {
        cout << "There are no available device(s) that support CUDA" << endl;
    }
    else
    {
        cout << "Detected " << deviceCount << " CUDA Capable device(s)" << endl;
    }
    for(int dev = 0; dev <deviceCount; ++dev)
    {
        cudaSetDevice(dev);
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);
        cout << "Device"<< dev << ":" << deviceProp.name << endl;

        //global memory
        cout << "Global Memory: " << deviceProp.totalGlobalMem << endl;

        //shared memory
        cout << "Shared Memory per Block: " << deviceProp.sharedMemPerBlock << endl;

        //shared memory
        cout << "Shared Memory per Multiprocessor: " << deviceProp.sharedMemPerMultiprocessor << endl;

        //registers
        cout << "Registers per Block: " << deviceProp.regsPerBlock << endl;

        //warp size
        cout << "Warp Size: " << deviceProp.warpSize << endl;

        //max threads per block
        cout << "Max Threads per Block: " << deviceProp.maxThreadsPerBlock << endl;

        //Clock rate
        int clockRate = 0;
        cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, dev);
        cout << "Clock Rate: " << clockRate / 1e6 << " GHz (" << clockRate << " kHz)" << endl;

        
    }
}