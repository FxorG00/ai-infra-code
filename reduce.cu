#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#define block_reduce_kernel block_reduce_kernel_v7<block_size> 
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            fprintf(stderr, "CUDA error at %s:%d - %s\n",     \
                    __FILE__, __LINE__,                       \
                    cudaGetErrorString(err));                \
            exit(EXIT_FAILURE);                              \
        }                                                     \
    } while (0)

__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(
            0xFFFFFFFF, val, offset
        );
    }

    return val;
}

// V0: 朴素的树形规约（步长从小到大）
__global__ void block_reduce_kernel_v0(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 将全局内存数据加载到共享内存
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 树形规约：步长从 1 开始逐步翻倍
    for (int step = 1; step < blockDim.x; step *= 2) {
        if (tid % (2 * step) == 0) {
            smem[tid] += smem[tid + step];
        }
        __syncthreads();
    }

    // 每个 Block 的结果写回全局内存
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

__global__ void block_reduce_kernel_v1_temp(float* input,float* output,int n) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    for(int block_size=2;block_size<=blockDim.x;block_size<<=1) {
        int temp;
        if(tid*block_size<blockDim.x) {
            temp=smem[tid*2]+smem[tid*2+1];
        }
        __syncthreads();
        if(tid*block_size<blockDim.x) {
            smem[tid]=temp;
        }
        __syncthreads();
    }
    if(tid==0) {
        output[blockIdx.x]=smem[0];
    }
}

__global__ void block_reduce_kernel_hw_v1_left_end_point(float* input,float* output,int n) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    for(int block_size=2;block_size<=blockDim.x;block_size<<=1) {
        if(tid*block_size<blockDim.x) {
            smem[tid*block_size]+=smem[tid*block_size+(block_size>>1)];
        }
        __syncthreads();
    }
    if(tid==0) {
        output[blockIdx.x]=smem[0];
    }
}

// V1: strided index 方式，减少 Warp Divergence
__global__ void block_reduce_kernel_v1(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 步长从 1 开始逐步翻倍，但用 strided index 映射活跃线程
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        int index = threadIdx.x * 2 * s;
        if (index < blockDim.x) {
            smem[index] += smem[index + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

__global__ void block_reduce_kernel_v2_step(float* input,float* output,int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    for(int step=blockDim.x/2;step>=1;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

__global__ void block_reduce_kernel_v3_one_thread_carry_two_elem(float* input,float* output,int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x*2 + threadIdx.x;

    if(gid<n) smem[tid]=input[gid];
    if(gid+blockDim.x<n) smem[tid]+=input[gid+blockDim.x];
    __syncthreads();
    for(int step=blockDim.x/2;step>=1;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

__global__ void block_reduce_kernel_v4_warp_reduce(float* input,float* output,int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x*2 + threadIdx.x;

    smem[tid]=gid<n?input[gid]:0.0f;
    if(gid+blockDim.x<n) smem[tid]+=input[gid+blockDim.x];
    __syncthreads();
    for(int step=blockDim.x/2;step>=32;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
    // 现在只需要处理 [0,32) 的 smem 和
    // 我让 tid[0,32) 去处理
    if(tid<32) {
        smem[tid]=warp_reduce_sum(smem[tid]);
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

template<int BLOCKSIZE>
__global__ void block_reduce_kernel_v4_loop_unrolling(float* input,float* output,int n) {
    static_assert(BLOCKSIZE==512||BLOCKSIZE==1024||BLOCKSIZE==256||BLOCKSIZE==128);
    __shared__ float smem[BLOCKSIZE];

    int tid = threadIdx.x;
    int gid = blockIdx.x * BLOCKSIZE*2 + threadIdx.x;

    smem[tid]=gid<n?input[gid]:0.0f;
    if(gid+BLOCKSIZE<n) smem[tid]+=input[gid+BLOCKSIZE];
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*512) {
        if(tid<512) smem[tid]+=smem[tid+512];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*256) {
        if(tid<256) smem[tid]+=smem[tid+256];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*128) {
        if(tid<128) smem[tid]+=smem[tid+128];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*64) {
        if(tid<64) smem[tid]+=smem[tid+64];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*32) {
        if(tid<32) smem[tid]+=smem[tid+32];
    }
    __syncthreads();
    // 现在只需要处理 [0,32) 的 smem 和
    // 我让 tid[0,32) 去处理
    if(tid<32) {
        smem[tid]=warp_reduce_sum(smem[tid]);
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

template<int BLOCKSIZE>
__global__ void block_reduce_kernel_v6_warp_reduce(float* input,float* output,int n) {
    __shared__ float warp_sum[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * BLOCKSIZE*2 + threadIdx.x;
    float val=0.0f;
    val+=gid<n?input[gid]:0.0f;
    if(gid+BLOCKSIZE<n) val+=input[gid+BLOCKSIZE];
    int lane=tid%32,warp_id=tid/32;
    val=warp_reduce_sum(val);
    if(lane==0) {
        warp_sum[warp_id]=val;
    }
    __syncthreads();
    // 让所有的 warp_sum 都完成写入
    // 然后我对 warp_sum 再进行一次规约
    // 现在，我 warp_reduce 工作的 thread 都是第 0 个 warp 的！
    // 且满足 tid<总 warp 数量
    if(tid<32) {
        val=tid*32<BLOCKSIZE?warp_sum[tid]:0.0f;
        val=warp_reduce_sum(val);
        if(tid==0) output[blockIdx.x]=val;
    }
}

template<int BLOCKSIZE>
__global__ void block_reduce_kernel_v7(float* input,float* output,int n) {
    __shared__ float warp_sum[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * BLOCKSIZE + threadIdx.x;
    int stride=gridDim.x*BLOCKSIZE;
    // grid stride loop 拿到每个 thread 对应管辖的值
    float val=0.0f;
    const float4* input_4=reinterpret_cast<float4*>(input);
    int n4=n/4;
    float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
    for(int i=gid;i<n4;i+=stride) {
        float4 data=input_4[i];
        s0+=data.x;
        s1+=data.y;
        s2+=data.z;
        s3+=data.w;
    }
    int tail_start=n4*4;
    if(gid+tail_start<n) val+=input[gid+tail_start];
    val+=s0+s1+s2+s3;
    int lane=tid%32,warp_id=tid/32;
    val=warp_reduce_sum(val);
    if(lane==0) {
        warp_sum[warp_id]=val;
    }
    __syncthreads();
    // 让所有的 warp_sum 都完成写入
    // 然后我对 warp_sum 再进行一次规约
    // 现在，我 warp_reduce 工作的 thread 都是第 0 个 warp 的！
    // 且满足 tid<总 warp 数量
    if(tid<32) {
        val=tid*32<BLOCKSIZE?warp_sum[tid]:0.0f;
        val=warp_reduce_sum(val);
        if(tid==0) output[blockIdx.x]=val;
    }
}

int main() {
    printf("RTX4060 LAPTOP\n");
    int N = 1 << 27;
    int device_id;

    cudaGetDevice(&device_id);

    int num_sms;

    cudaDeviceGetAttribute(
        &num_sms,
        cudaDevAttrMultiProcessorCount,
        device_id
    );
    constexpr int block_size = 256;
    int grid_size = num_sms*4;

    size_t input_bytes = (size_t)N * sizeof(float);
    size_t output_bytes =
        (size_t)grid_size * sizeof(float);

    // 所有输入初始化为 1，方便验证
    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_output(grid_size);

    float *d_input, *d_output;

    CUDA_CHECK(cudaMalloc(&d_input, input_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, output_bytes));

    CUDA_CHECK(cudaMemcpy(
        d_input,
        h_input.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // 预热
    int warmup = 5;

    for (int i = 0; i < warmup; ++i) {
        block_reduce_kernel<<<grid_size, block_size>>>(
            d_input, d_output, N
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 创建计时 Event
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 正式测试
    int repeat = 20;

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        block_reduce_kernel<<<grid_size, block_size>>>(
            d_input, d_output, N
        );
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &total_ms, start, stop
    ));

    double avg_ms = total_ms / repeat;

    // 计算有效带宽
    double bytes =
        (double)input_bytes + output_bytes;

    double bandwidth =
        bytes / (avg_ms / 1000.0) / 1e9;

    printf("Average time: %.4f ms\n", avg_ms);

    printf("Effective bandwidth: %.2f GB/s\n",
           bandwidth);
    int device;
    CUDA_CHECK(cudaGetDevice(&device));

    int memoryClockRate;
    int memoryBusWidth;

    CUDA_CHECK(cudaDeviceGetAttribute(
        &memoryClockRate,
        cudaDevAttrMemoryClockRate,
        device
    ));

    CUDA_CHECK(cudaDeviceGetAttribute(
        &memoryBusWidth,
        cudaDevAttrGlobalMemoryBusWidth,
        device
    ));

    // 理论峰值带宽，单位 GB/s
    double peak_bandwidth =
        2.0 * memoryClockRate * (memoryBusWidth / 8.0) / 1e6;

    // 带宽利用率
    double utilization =
        bandwidth / peak_bandwidth * 100.0;

    printf("Peak bandwidth: %.2f GB/s\n", peak_bandwidth);
    printf("Bandwidth utilization: %.2f%%\n", utilization);
    // 验证正确性
    CUDA_CHECK(cudaMemcpy(
        h_output.data(),
        d_output,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    double sum = 0;

    for (float x : h_output) {
        sum += x;
    }

    printf("Result: %.0f\n", sum);
    printf("Expected: %d\n", N);

    printf("Verification: %s\n",
           sum == N ? "PASSED" : "FAILED");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    return 0;
}