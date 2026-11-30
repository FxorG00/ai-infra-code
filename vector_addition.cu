#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define CUDA_CHECK(call) \
    do{\
        cudaError_t err=call;\
        if(err!=cudaSuccess) {\
            fprintf(stderr,"CUDA error at %s:%d - %s\n",__FILE__,__LINE__,cudaGetErrorString(err));\
            exit(EXIT_FAILURE);\
        }\
    } while(0)
__global__ void vector_add(const float* A,const float* B,float* C,int N) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<N) {
        C[idx]=A[idx]+B[idx];
    }
}

int main() {
    int N=1<<20;
    size_t size=N*sizeof(float);

    // 分配 host 内存
    float* h_A=(float*)malloc(size);
    float* h_B=(float*)malloc(size);
    float* h_C=(float*)malloc(size);

    for(int i=0;i<N;i++) {
        h_A[i]=(float)i;
        h_B[i]=(float)(i*2);
    }
    // 分配 device 内存
    // 因为要修改 d_A 的值，所以我们要把 d_A 的地址传进去
    float *d_A,*d_B,*d_C;
    cudaMalloc(&d_A,size);
    cudaMalloc(&d_B,size);
    cudaMalloc(&d_C,size);

    // 把 input 从 host 拷贝到 device
    cudaMemcpy(d_A,h_A,size,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,h_B,size,cudaMemcpyHostToDevice);

    // 配置并且启动 kernel
    int block_size=256;
    int grid_size=(N+block_size-1)/block_size;
    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    vector_add<<<grid_size,block_size>>>(d_A,d_B,d_C,N);

    // 先向 gpu 队列放 stop 这个标记
    cudaEventRecord(stop);
    // 再等待 gpu 跑到 stop 标记，再继续 cpu
    // 所以这里 cpu 会阻塞等待；等到 gpu 跑到 stop 再说
    cudaEventSynchronize(stop);
    
    float miliiseconds=0;
    cudaEventElapsedTime(&miliiseconds,start,stop);
    printf("GPU Kernel time: %.4f ms\n",miliiseconds);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    // 把结果从 device copy 回 host
    cudaMemcpy(h_C,d_C,size,cudaMemcpyDeviceToHost);

    // 在 host 中验证结果
    for(int i=0;i<N;i++) {
        if(fabsf(h_C[i]-(h_A[i]+h_B[i]))>1e-5f) {
            printf("failed\n");
            break ;
        }
    }
    printf("passed\n");

    // 释放内存
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}