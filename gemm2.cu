#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define GEMM_KERNEL gemm_v11_5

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

// ==================================================
// Kernel 部分：自己实现
// A: M × K
// B: K × N
// C: M × N
// 所有矩阵均为 Row-major
// ==================================================

#define TILESIZE 32
__global__ void gemm_kernel_v1(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    // A:M*K,B:K*N
    // TODO: 自己实现 GEMM
    __shared__ float A_tile[TILESIZE][TILESIZE],B_tile[TILESIZE][TILESIZE];
    int row_offset=blockIdx.y*blockDim.y;
    int col_offset=blockIdx.x*blockDim.x;
    int row=threadIdx.y+row_offset,col=threadIdx.x+col_offset;
    // 然后我来滑动窗口
    int i=threadIdx.x,j=threadIdx.y;
    float val=0.0f;
    
    for(int k_offset=0;k_offset<K;k_offset+=TILESIZE) {
        // thread(i,j) 取相对的第 [j][i] 个
        // 然后相对->实际,需要加上对应 offset
        // 比如拿 A[j][i],那么 j 加上 row_offset,i 加上 k_offset
        
        A_tile[j][i]=(j+row_offset<M&&i+k_offset<K)?A[(j+row_offset)*K+i+k_offset]:0.0f;
        B_tile[j][i]=(j+k_offset<K&&i+col_offset<N)?B[(j+k_offset)*N+i+col_offset]:0.0f;
        __syncthreads();
        // 都拿完了之后就可以贡献了
        #pragma unroll
        for(int k=0;k<TILESIZE;k++) val+=A_tile[j][k]*B_tile[k][i];
        __syncthreads();
        // 等待这一轮的 A_tile,B_tile 都被用完
    }
    if(row<M&&col<N) C[row*N+col]=val;
}

#define BM 128
#define BN 128
#define BK 8
#define BLOCK_SIZE 256
__global__ void gemm_v2(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        
        row=tid/8,col=tid%8;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完
        row=tid/16; col=tid%16;
        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        #pragma unroll
        for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
            #pragma unroll
            for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
                int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
                if(real_row<M&&real_col<N) {
                    #pragma unroll
                    for(int k=0;k<BK;k++) {
                        C_result[c_row_offset/16][c_col_offset/16]+=A_tile[c_row_offset+row][k]*B_tile[k][c_col_offset+col];
                    }
                }
            }
        }
        __syncthreads();
    }
    row=tid/16; col=tid%16;
    for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
        #pragma unroll
        for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
            // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
            int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[c_row_offset/16][c_col_offset/16];
            }
        }
    }
}

__global__ void gemm_v3(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col;
    float A_frag[8],B_frag[8];
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        
        row=tid/8,col=tid%8;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完
        row=tid/16; col=tid%16;
        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
                // row 0~15,c_row_offset 最大是 112
                // 所以一定<128
                A_frag[c_row_offset/16]=A_tile[c_row_offset+row][k];
            }
            #pragma unroll
            for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                B_frag[c_col_offset/16]=B_tile[k][c_col_offset+col];
            }
            #pragma unroll
            for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
                #pragma unroll
                for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                    // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
                    int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[c_row_offset/16][c_col_offset/16]+=A_frag[c_row_offset/16]*B_frag[c_col_offset/16];
                    }
                }
            }

        }
        __syncthreads();
    }
    row=tid/16; col=tid%16;
    for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
        #pragma unroll
        for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
            // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
            int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[c_row_offset/16][c_col_offset/16];
            }
        }
    }
}

__global__ void gemm_v4(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        // 取数据是不变的
        row=tid/8,col=tid%8;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=lane_id/8; col=lane_id%8;
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                // row: 0~3
                // warp_row_step 最大是 28
                // 反正不会越界就对了，因为只是对应到 tile 上
                // 存到第几个行上
                A_frag[warp_row_step/4]=A_tile[row+warp_row_step+warp_row_offset][k];
            }
            #pragma unroll
            for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                B_frag[warp_col_step/8]=B_tile[k][col+warp_col_step+warp_col_offset];
            }
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    int real_row=row+warp_row_step+warp_row_offset+row_offset;
                    int real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step/4][warp_col_step/8]+=A_frag[warp_row_step/4]*B_frag[warp_col_step/8];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=lane_id/8; col=lane_id%8;
    #pragma unroll
    for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            int real_row=row+warp_row_step+warp_row_offset+row_offset;
            int real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step/4][warp_col_step/8];
            }
        }
    }
}

__global__ void gemm_v5(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile[row][col]=data->x;
        A_tile[row][col+1]=data->y;
        A_tile[row][col+2]=data->z;
        A_tile[row][col+3]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=lane_id/8; col=lane_id%8;
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                // row: 0~3
                // warp_row_step 最大是 28
                // 反正不会越界就对了，因为只是对应到 tile 上
                // 存到第几个行上
                A_frag[warp_row_step/4]=A_tile[row+warp_row_step+warp_row_offset][k];
            }
            #pragma unroll
            for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                B_frag[warp_col_step/8]=B_tile[k][col+warp_col_step+warp_col_offset];
            }
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    real_row=row+warp_row_step+warp_row_offset+row_offset;
                    real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step/4][warp_col_step/8]+=A_frag[warp_row_step/4]*B_frag[warp_col_step/8];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=lane_id/8; col=lane_id%8;
    #pragma unroll
    for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            real_row=row+warp_row_step+warp_row_offset+row_offset;
            real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step/4][warp_col_step/8];
            }
        }
    }
}

__global__ void gemm_v6(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile[row][col]=data->x;
        A_tile[row][col+1]=data->y;
        A_tile[row][col+2]=data->z;
        A_tile[row][col+3]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=(lane_id/8)*8; col=(lane_id%8)*8;
        // 这个 thread 负责 C 的 [row,row+8) [col,col+8) 
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
                A_frag[warp_row_step]=A_tile[row+warp_row_step+warp_row_offset][k];
            }
            #pragma unroll
            for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
                B_frag[warp_col_step]=B_tile[k][col+warp_col_step+warp_col_offset];
            }
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    real_row=row+warp_row_step+warp_row_offset+row_offset;
                    real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step]+=A_frag[warp_row_step]*B_frag[warp_col_step];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=(lane_id/8)*8; col=(lane_id%8)*8;
    for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
            real_row=row+warp_row_step+warp_row_offset+row_offset;
            real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step];
            }
        }
    }
}


__global__ void gemm_v7(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ __align__(16) float A_tile_transposed[BK][BM],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile_transposed[col][row]=data->x;
        A_tile_transposed[col+1][row]=data->y;
        A_tile_transposed[col+2][row]=data->z;
        A_tile_transposed[col+3][row]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=(lane_id/8)*8; col=(lane_id%8)*8;
        // 这个 thread 负责 C 的 [row,row+8) [col,col+8) 
        #pragma unroll
        for(int k=0;k<BK;k++) {
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row+warp_row_offset]);
            A_frag[0]=data->x;
            A_frag[1]=data->y;
            A_frag[2]=data->z;
            A_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row+warp_row_offset+4]);
            A_frag[4]=data->x;
            A_frag[5]=data->y;
            A_frag[6]=data->z;
            A_frag[7]=data->w;
            // #pragma unroll
            // for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
            //     B_frag[warp_col_step]=B_tile[k][col+warp_col_step+warp_col_offset];
            // }
            data=reinterpret_cast<const float4*>(&B_tile[k][col+warp_col_offset]);
            B_frag[0]=data->x;
            B_frag[1]=data->y;
            B_frag[2]=data->z;
            B_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&B_tile[k][col+warp_col_offset+4]);
            B_frag[4]=data->x;
            B_frag[5]=data->y;
            B_frag[6]=data->z;
            B_frag[7]=data->w;
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    real_row=row+warp_row_step+warp_row_offset+row_offset;
                    real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step]+=A_frag[warp_row_step]*B_frag[warp_col_step];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=(lane_id/8)*8; col=(lane_id%8)*8;
    for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
            real_row=row+warp_row_step+warp_row_offset+row_offset;
            real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step];
            }
        }
    }
}


__global__ void gemm_v8(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ __align__(16) float A_tile_transposed[BK][BM],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    int lane_group_id,row_0,row_1,col_0,col_1;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile_transposed[col][row]=data->x;
        A_tile_transposed[col+1][row]=data->y;
        A_tile_transposed[col+2][row]=data->z;
        A_tile_transposed[col+3][row]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        lane_group_id=lane_id/8;
        row_0=lane_group_id*4;
        row_1=row_0+16;
        col_0=(lane_id%8)*4;
        col_1=col_0+32;
        #pragma unroll
        for(int k=0;k<BK;k++) {
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row_0+warp_row_offset]);
            A_frag[0]=data->x;
            A_frag[1]=data->y;
            A_frag[2]=data->z;
            A_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row_1+warp_row_offset]);
            A_frag[4]=data->x;
            A_frag[5]=data->y;
            A_frag[6]=data->z;
            A_frag[7]=data->w;
            data=reinterpret_cast<const float4*>(&B_tile[k][col_0+warp_col_offset]);
            B_frag[0]=data->x;
            B_frag[1]=data->y;
            B_frag[2]=data->z;
            B_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&B_tile[k][col_1+warp_col_offset]);
            B_frag[4]=data->x;
            B_frag[5]=data->y;
            B_frag[6]=data->z;
            B_frag[7]=data->w;
            // 我们现在只能分开写 2*2=4 个循环，让 row0/1 配对 col0/1
            // row_0 col_0
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    // row_0+warp_row_step 是在 warp 内定位
                    // +warp_row_offset 是在 block 内定位
                    // +row_offset 是在全局定位
                    real_row=row_0+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_0+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step]+=A_frag[warp_row_step]*B_frag[warp_col_step];
                    }
                }
            }
            // row_0 col_1
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    real_row=row_0+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_1+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step+4]+=A_frag[warp_row_step]*B_frag[warp_col_step+4];
                    }
                }
            }
            // row_1 col_0
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    real_row=row_1+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_0+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step+4][warp_col_step]+=A_frag[warp_row_step+4]*B_frag[warp_col_step];
                    }
                }
            }
            // row_1 col_1
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    real_row=row_1+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_1+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step+4][warp_col_step+4]+=A_frag[warp_row_step+4]*B_frag[warp_col_step+4];
                    }
                }
            }
        }
        __syncthreads();
    }
    lane_group_id=lane_id/8;
    row_0=lane_group_id*4;
    row_1=row_0+16;
    col_0=(lane_id%8)*4;
    col_1=col_0+32;
    // 把 C 的结果从 register 加载回 global memory
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            // row_0+warp_row_step 是在 warp 内定位
            // +warp_row_offset 是在 block 内定位
            // +row_offset 是在全局定位
            real_row=row_0+warp_row_step+warp_row_offset+row_offset;
            real_col=col_0+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step];
            }
        }
    }
    // row_0 col_1
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            real_row=row_0+warp_row_step+warp_row_offset+row_offset;
            real_col=col_1+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step+4];
            }
        }
    }
    // row_1 col_0
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            real_row=row_1+warp_row_step+warp_row_offset+row_offset;
            real_col=col_0+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step+4][warp_col_step];
            }
        }
    }
    // row_1 col_1
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            real_row=row_1+warp_row_step+warp_row_offset+row_offset;
            real_col=col_1+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step+4][warp_col_step+4];
            }
        }
    }
}

__global__ void gemm_v8_5(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[BK][BM], B_tile[BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        float4 a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset + a_col);
        A_tile_transposed[a_col + 0][a_row] = a.x;
        A_tile_transposed[a_col + 1][a_row] = a.y;
        A_tile_transposed[a_col + 2][a_row] = a.z;
        A_tile_transposed[a_col + 3][a_row] = a.w;

        float4 b = *reinterpret_cast<const float4*>(B + (k_offset + b_row) * N + col_offset + b_col);
        *reinterpret_cast<float4*>(&B_tile[b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
        __syncthreads();

        // ---- 计算：只剩 LDS + FFMA ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 t;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[k][row_0]);
            A_frag[0] = t.x; A_frag[1] = t.y; A_frag[2] = t.z; A_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[k][row_1]);
            A_frag[4] = t.x; A_frag[5] = t.y; A_frag[6] = t.z; A_frag[7] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[k][col_0]);
            B_frag[0] = t.x; B_frag[1] = t.y; B_frag[2] = t.z; B_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[k][col_1]);
            B_frag[4] = t.x; B_frag[5] = t.y; B_frag[6] = t.z; B_frag[7] = t.w;

            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[i] * B_frag[j];   // 64 条纯 FFMA
        }
        __syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}

__global__ __launch_bounds__(256, 2) void gemm_v9(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    // ---- global → shared ----
    // 先发起 k_offset=0 的 LDG
    float4 a,b;
    a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + a_col);
    A_tile_transposed[0][a_col + 0][a_row] = a.x;
    A_tile_transposed[0][a_col + 1][a_row] = a.y;
    A_tile_transposed[0][a_col + 2][a_row] = a.z;
    A_tile_transposed[0][a_col + 3][a_row] = a.w;

    b = *reinterpret_cast<const float4*>(B + (b_row) * N + col_offset + b_col);
    *reinterpret_cast<float4*>(&B_tile[0][b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
    __syncthreads();
    bool current_dim=0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        // 先发起下一次 k_offset 的 LDG
        // 以及注意判断是否还有下一次
        if(k_offset+BK<K) {
            a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset+BK + a_col);
            b = *reinterpret_cast<const float4*>(B + (k_offset+BK + b_row) * N + col_offset + b_col);
            // 我们不需要在这里 syncthreads，因为我们还不需要去让所有的 thread 正确覆盖 shared memory
            // 因为这里只是发射 LDG
        }

        // ---- 计算：只剩 LDS + FFMA ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 t;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[current_dim][k][row_0]);
            A_frag[0] = t.x; A_frag[1] = t.y; A_frag[2] = t.z; A_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[current_dim][k][row_1]);
            A_frag[4] = t.x; A_frag[5] = t.y; A_frag[6] = t.z; A_frag[7] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[current_dim][k][col_0]);
            B_frag[0] = t.x; B_frag[1] = t.y; B_frag[2] = t.z; B_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[current_dim][k][col_1]);
            B_frag[4] = t.x; B_frag[5] = t.y; B_frag[6] = t.z; B_frag[7] = t.w;

            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[i] * B_frag[j];   // 64 条纯 FFMA
        }
        // 中间计算后，我们可以 STS 了
        // 就是把 register 里的 data 存入 shared memory
        // 这里我们要求所有的 thread 都要同步完成这步，才能进入下一个循环
        // 不然 shared_memory 的轮次对不上；所以需要 syncthreads
        if(k_offset+BK<K) {
            current_dim^=1;
            A_tile_transposed[current_dim][a_col + 0][a_row] = a.x;
            A_tile_transposed[current_dim][a_col + 1][a_row] = a.y;
            A_tile_transposed[current_dim][a_col + 2][a_row] = a.z;
            A_tile_transposed[current_dim][a_col + 3][a_row] = a.w;
            *reinterpret_cast<float4*>(&B_tile[current_dim][b_row][b_col]) = b;
            
        }__syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}


// ---- cp.async 小工具 ----
__device__ __forceinline__ void cp_async_4(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);   // 把普通指针转成 shared memory 地址
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__global__ __launch_bounds__(256, 2) void gemm_v10(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    const float* A_ptr = A + (row_offset + a_row) * K + a_col;   // 加上 k_offset 就是本轮要搬的位置
    const float* B_ptr = B + b_row * N + col_offset + b_col;
    int stage=0;
    // 发起"把第 k_offset 个 tile 搬进 stage 号 buffer"
    auto load_tile = [&](int stage, int k_offset) {
        const float* a_src = A_ptr + k_offset;
        cp_async_4(&A_tile_transposed[stage][a_col + 0][a_row], a_src + 0);   // 转置：4 个 float 分别放到 4 行
        cp_async_4(&A_tile_transposed[stage][a_col + 1][a_row], a_src + 1);
        cp_async_4(&A_tile_transposed[stage][a_col + 2][a_row], a_src + 2);
        cp_async_4(&A_tile_transposed[stage][a_col + 3][a_row], a_src + 3);
        cp_async_16(&B_tile[stage][b_row][b_col], B_ptr + k_offset * N);
        cp_async_commit();
    };
    load_tile(0, 0);
    cp_async_wait_all();
    __syncthreads();
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        // 先发起下一次 k_offset 的 LDG
        // 以及注意判断是否还有下一次
        if(k_offset+BK<K) {
            load_tile(stage^1,k_offset+BK);
        }

        // ---- 计算：只剩 LDS + FFMA ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 t;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0]);
            A_frag[0] = t.x; A_frag[1] = t.y; A_frag[2] = t.z; A_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1]);
            A_frag[4] = t.x; A_frag[5] = t.y; A_frag[6] = t.z; A_frag[7] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[stage][k][col_0]);
            B_frag[0] = t.x; B_frag[1] = t.y; B_frag[2] = t.z; B_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[stage][k][col_1]);
            B_frag[4] = t.x; B_frag[5] = t.y; B_frag[6] = t.z; B_frag[7] = t.w;

            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[i] * B_frag[j];   // 64 条纯 FFMA
        }
        // 中间计算后，我们可以 STS 了
        // 就是把 register 里的 data 存入 shared memory
        // 这里我们要求所有的 thread 都要同步完成这步，才能进入下一个循环
        // 不然 shared_memory 的轮次对不上；所以需要 syncthreads
        if(k_offset+BK<K) {
            stage^=1;
            cp_async_wait_all();
        }
        __syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}

__global__ __launch_bounds__(256, 2) void gemm_v10b(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    const float* A_ptr = A + (row_offset + a_row) * K + a_col;   // 加上 k_offset 就是本轮要搬的位置
    const float* B_ptr = B + b_row * N + col_offset + b_col;
    int stage=0;
    float4 a = *reinterpret_cast<const float4*>(A_ptr);
    cp_async_16(&B_tile[0][b_row][b_col], B_ptr);
    cp_async_commit();
    A_tile_transposed[0][a_col+0][a_row] = a.x;
    A_tile_transposed[0][a_col+1][a_row] = a.y;
    A_tile_transposed[0][a_col+2][a_row] = a.z;
    A_tile_transposed[0][a_col+3][a_row] = a.w;
    cp_async_wait_all();
    __syncthreads();
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        bool has_next = k_offset + BK < K;
        if (has_next) {
            a = *reinterpret_cast<const float4*>(A_ptr + k_offset + BK);        // A：普通 LDG
            cp_async_16(&B_tile[stage ^ 1][b_row][b_col], B_ptr + (k_offset + BK) * N);  // B：cp.async
            cp_async_commit();
        }

        // ---- 计算：只剩 LDS + FFMA ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 t;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0]);
            A_frag[0] = t.x; A_frag[1] = t.y; A_frag[2] = t.z; A_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1]);
            A_frag[4] = t.x; A_frag[5] = t.y; A_frag[6] = t.z; A_frag[7] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[stage][k][col_0]);
            B_frag[0] = t.x; B_frag[1] = t.y; B_frag[2] = t.z; B_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[stage][k][col_1]);
            B_frag[4] = t.x; B_frag[5] = t.y; B_frag[6] = t.z; B_frag[7] = t.w;

            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[i] * B_frag[j];   // 64 条纯 FFMA
        }
        if (has_next) {
            A_tile_transposed[stage ^ 1][a_col+0][a_row] = a.x;
            A_tile_transposed[stage ^ 1][a_col+1][a_row] = a.y;
            A_tile_transposed[stage ^ 1][a_col+2][a_row] = a.z;
            A_tile_transposed[stage ^ 1][a_col+3][a_row] = a.w;
            cp_async_wait_all();
        }
        __syncthreads();
        stage ^= 1;
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}

__global__ __launch_bounds__(256, 2) void gemm_v11(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[2][8], B_frag[2][8];
    int k_stage=0;
    // ---- global → shared ----
    // 先发起 k_offset=0 的 LDG
    float4 a,b;
    a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + a_col);
    A_tile_transposed[0][a_col + 0][a_row] = a.x;
    A_tile_transposed[0][a_col + 1][a_row] = a.y;
    A_tile_transposed[0][a_col + 2][a_row] = a.z;
    A_tile_transposed[0][a_col + 3][a_row] = a.w;

    b = *reinterpret_cast<const float4*>(B + (b_row) * N + col_offset + b_col);
    *reinterpret_cast<float4*>(&B_tile[0][b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
    float4 ta0,ta1,tb0,tb1;
    __syncthreads();
    int stage=0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        // 先发起下一次 k_offset 的 LDG
        // 以及注意判断是否还有下一次
        if(k_offset+BK<K) {
            a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset+BK + a_col);
            b = *reinterpret_cast<const float4*>(B + (k_offset+BK + b_row) * N + col_offset + b_col);
            // 我们不需要在这里 syncthreads，因为我们还不需要去让所有的 thread 正确覆盖 shared memory
            // 因为这里只是发射 LDG
        }

        // ---- 计算：只剩 LDS + FFMA ----
        k_stage=0;
        ta0 = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][0][row_0]);
        A_frag[k_stage][0] = ta0.x; A_frag[k_stage][1] = ta0.y; A_frag[k_stage][2] = ta0.z; A_frag[k_stage][3] = ta0.w;
        ta1 = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][0][row_1]);
        A_frag[k_stage][4] = ta1.x; A_frag[k_stage][5] = ta1.y; A_frag[k_stage][6] = ta1.z; A_frag[k_stage][7] = ta1.w;
        tb0 = *reinterpret_cast<const float4*>(&B_tile[stage][0][col_0]);
        B_frag[k_stage][0] = tb0.x; B_frag[k_stage][1] = tb0.y; B_frag[k_stage][2] = tb0.z; B_frag[k_stage][3] = tb0.w;
        tb1 = *reinterpret_cast<const float4*>(&B_tile[stage][0][col_1]);
        B_frag[k_stage][4] = tb1.x; B_frag[k_stage][5] = tb1.y; B_frag[k_stage][6] = tb1.z; B_frag[k_stage][7] = tb1.w;
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            if(k+1<BK) {
                ta0 = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][k+1][row_0]);
                ta1 = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][k+1][row_1]);
                tb0 = *reinterpret_cast<const float4*>(&B_tile[stage][k+1][col_0]);
                tb1 = *reinterpret_cast<const float4*>(&B_tile[stage][k+1][col_1]);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[k_stage][i] * B_frag[k_stage][j];   // 64 条纯 FFMA
            if(k+1<BK) {
                k_stage^=1;
                A_frag[k_stage][0] = ta0.x; A_frag[k_stage][1] = ta0.y; A_frag[k_stage][2] = ta0.z; A_frag[k_stage][3] = ta0.w;
                A_frag[k_stage][4] = ta1.x; A_frag[k_stage][5] = ta1.y; A_frag[k_stage][6] = ta1.z; A_frag[k_stage][7] = ta1.w;
                B_frag[k_stage][0] = tb0.x; B_frag[k_stage][1] = tb0.y; B_frag[k_stage][2] = tb0.z; B_frag[k_stage][3] = tb0.w;
                B_frag[k_stage][4] = tb1.x; B_frag[k_stage][5] = tb1.y; B_frag[k_stage][6] = tb1.z; B_frag[k_stage][7] = tb1.w;
            }
        }
        // 中间计算后，我们可以 STS 了
        // 就是把 register 里的 data 存入 shared memory
        // 这里我们要求所有的 thread 都要同步完成这步，才能进入下一个循环
        // 不然 shared_memory 的轮次对不上；所以需要 syncthreads
        if(k_offset+BK<K) {
            stage^=1;
            A_tile_transposed[stage][a_col + 0][a_row] = a.x;
            A_tile_transposed[stage][a_col + 1][a_row] = a.y;
            A_tile_transposed[stage][a_col + 2][a_row] = a.z;
            A_tile_transposed[stage][a_col + 3][a_row] = a.w;
            *reinterpret_cast<float4*>(&B_tile[stage][b_row][b_col]) = b;
            
        }__syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}

// 去掉 register 中转；增加蛇形遍历
__global__ __launch_bounds__(256, 2) void gemm_v11_5(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[2][8], B_frag[2][8];
    int k_stage=0;
    // ---- global → shared ----
    // 先发起 k_offset=0 的 LDG
    float4 a,b;
    a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + a_col);
    A_tile_transposed[0][a_col + 0][a_row] = a.x;
    A_tile_transposed[0][a_col + 1][a_row] = a.y;
    A_tile_transposed[0][a_col + 2][a_row] = a.z;
    A_tile_transposed[0][a_col + 3][a_row] = a.w;

    b = *reinterpret_cast<const float4*>(B + (b_row) * N + col_offset + b_col);
    *reinterpret_cast<float4*>(&B_tile[0][b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
    __syncthreads();
    int stage=0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        // 先发起下一次 k_offset 的 LDG
        // 以及注意判断是否还有下一次
        if(k_offset+BK<K) {
            a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset+BK + a_col);
            b = *reinterpret_cast<const float4*>(B + (k_offset+BK + b_row) * N + col_offset + b_col);
            // 我们不需要在这里 syncthreads，因为我们还不需要去让所有的 thread 正确覆盖 shared memory
            // 因为这里只是发射 LDG
        }

        // ---- 计算：只剩 LDS + FFMA ----
        k_stage=0;
        auto load_frag=[&](int k_stage,int k) {
            A_frag[k_stage][0] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->x; 
            A_frag[k_stage][1] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->y; 
            A_frag[k_stage][2] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->z; 
            A_frag[k_stage][3] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->w;

            A_frag[k_stage][4] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->x; 
            A_frag[k_stage][5] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->y; 
            A_frag[k_stage][6] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->z; 
            A_frag[k_stage][7] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->w;

            B_frag[k_stage][0] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->x; 
            B_frag[k_stage][1] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->y; 
            B_frag[k_stage][2] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->z; 
            B_frag[k_stage][3] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->w;

            B_frag[k_stage][4] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->x; 
            B_frag[k_stage][5] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->y; 
            B_frag[k_stage][6] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->z; 
            B_frag[k_stage][7] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->w;
        };
        load_frag(0,0);
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            if(k+1<BK) {
                load_frag(k_stage^1,k+1);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                if(i&1) {
                    #pragma unroll
                    for (int j = 7;j>=0;j--)
                        C_result[i][j] += A_frag[k_stage][i] * B_frag[k_stage][j];   // 64 条纯 FFMA
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; j++)
                        C_result[i][j] += A_frag[k_stage][i] * B_frag[k_stage][j];   // 64 条纯 FFMA
                }
            }
            if(k+1<BK) {
                k_stage^=1;
            }
        }
        // 中间计算后，我们可以 STS 了
        // 就是把 register 里的 data 存入 shared memory
        // 这里我们要求所有的 thread 都要同步完成这步，才能进入下一个循环
        // 不然 shared_memory 的轮次对不上；所以需要 syncthreads
        if(k_offset+BK<K) {
            stage^=1;
            A_tile_transposed[stage][a_col + 0][a_row] = a.x;
            A_tile_transposed[stage][a_col + 1][a_row] = a.y;
            A_tile_transposed[stage][a_col + 2][a_row] = a.z;
            A_tile_transposed[stage][a_col + 3][a_row] = a.w;
            *reinterpret_cast<float4*>(&B_tile[stage][b_row][b_col]) = b;
            
        }__syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}


// ==================================================
// Benchmark
// ==================================================

int main() {
    // freopen("test.txt","w",stdout);
    int M = 2048;
    int N = 2048;
    int K = 2048;

    // 获取 GPU 信息
    int device_id;
    CUDA_CHECK(cudaGetDevice(&device_id));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    printf("GPU: %s\n", prop.name);
    printf("M = %d, N = %d, K = %d\n", M, N, K);
    if (M % BM != 0 || N % BN != 0 || K % BK != 0) {
        printf("V8.5 only supports M,N multiple of %d and K multiple of %d\n", BM, BK);
        return 0;
    }
    // ==================================================
    // Kernel 启动配置
    // 根据自己实现的 Kernel 修改这里
    // ==================================================

    // constexpr int BM = TILESIZE;
    // constexpr int BN = TILESIZE;

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f, beta = 0.0f;

    dim3 block_size(BLOCK_SIZE);

    // x 维对应的是列，y 对应的是行
    dim3 grid_size(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    size_t shared_bytes = 0;

    // ==================================================
    // 计算矩阵大小
    // ==================================================

    size_t A_size = (size_t)M * K;
    size_t B_size = (size_t)K * N;
    size_t C_size = (size_t)M * N;

    size_t A_bytes = A_size * sizeof(float);
    size_t B_bytes = B_size * sizeof(float);
    size_t C_bytes = C_size * sizeof(float);

    // ==================================================
    // 初始化 Host 内存
    // ==================================================

    std::vector<float> h_A(A_size);
    std::vector<float> h_B(B_size);
    std::vector<float> h_C(C_size);

    // 使用随机数，避免全 1 输入掩盖索引错误
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : h_A) {
        x = dist(rng);
    }

    for (float& x : h_B) {
        x = dist(rng);
    }

    // ==================================================
    // 分配 Device 内存
    // ==================================================

    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, A_bytes));
    CUDA_CHECK(cudaMalloc(&d_B, B_bytes));
    CUDA_CHECK(cudaMalloc(&d_C, C_bytes));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), A_bytes,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B.data(), B_bytes,
        cudaMemcpyHostToDevice
    ));

    // 将 C 初始化为 NaN，方便发现遗漏写回的元素
    CUDA_CHECK(cudaMemset(d_C, 0xFF, C_bytes));

    // ==================================================
    // Warmup
    // ==================================================

    int warmup = 20;

    for (int i = 0; i < warmup; ++i) {
        cublasSgemm(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_B, N,
            d_A, K,
            &beta,
            d_C, N
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ==================================================
    // 创建计时 Event
    // ==================================================

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ==================================================
    // 正式测试
    // ==================================================

    int repeat = 100;

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        cublasSgemm(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_B, N,
            d_A, K,
            &beta,
            d_C, N
        );
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &total_ms, start, stop
    ));

    double avg_ms = (double)total_ms / repeat;

    // ==================================================
    // 计算实际算力 TFLOPS
    // ==================================================

    double flops = 2.0 * M * N * K;

    double tflops =
        flops / (avg_ms / 1000.0) / 1e12;

    // ==================================================
    // 计算理论峰值 FP32 算力
    // ==================================================

    int num_sms;
    int clock_khz;

    CUDA_CHECK(cudaDeviceGetAttribute(
        &num_sms,
        cudaDevAttrMultiProcessorCount,
        device_id
    ));

    CUDA_CHECK(cudaDeviceGetAttribute(
        &clock_khz,
        cudaDevAttrClockRate,
        device_id
    ));

    // RTX 4060 Laptop：Ada 架构
    // 每个 SM 有 128 个 FP32 CUDA Core
    constexpr int fp32_cores_per_sm = 128;

    double peak_tflops =
        2.0 * num_sms
        * fp32_cores_per_sm
        * clock_khz / 1e9;

    double utilization =
        tflops / peak_tflops * 100.0;

    // ==================================================
    // 输出性能数据
    // ==================================================

    printf("SM count: %d\n", num_sms);
    printf("GPU clock: %.2f MHz\n", clock_khz / 1000.0);

    printf("Average time: %.4f ms\n", avg_ms);

    printf("Performance: %.4f TFLOPS\n", tflops);

    printf("Peak FP32: %.4f TFLOPS\n", peak_tflops);

    printf("FP32 utilization: %.2f%%\n", utilization);

    // ==================================================
    // 将结果拷回 Host
    // ==================================================

    CUDA_CHECK(cudaMemcpy(
        h_C.data(), d_C, C_bytes,
        cudaMemcpyDeviceToHost
    ));

    // ==================================================
    // CPU 验证正确性
    // 小矩阵完整验证，大矩阵随机抽样验证
    // ==================================================

    bool passed = true;
    double max_error = 0.0;

    bool full_check = C_size <= 16384;

    size_t check_count = full_check ? C_size : 1024;

    std::uniform_int_distribution<size_t> index_dist(
        0, C_size - 1
    );

    for (size_t i = 0; i < check_count; ++i) {

        size_t idx = full_check ? i : index_dist(rng);

        // 额外检查四个角
        if (!full_check) {
            if (i == 0) idx = 0;
            if (i == 1) idx = N - 1;
            if (i == 2) idx = (size_t)(M - 1) * N;
            if (i == 3) idx = C_size - 1;
        }

        int row = idx / N;
        int col = idx % N;

        double expected = 0.0;

        // CPU 参考结果，使用 double 累加
        for (int k = 0; k < K; ++k) {
            expected +=
                (double)h_A[(size_t)row * K + k]
                * h_B[(size_t)k * N + col];
        }

        double actual = h_C[idx];

        double error = std::fabs(actual - expected);

        if (error > max_error) {
            max_error = error;
        }

        // 绝对误差 + 相对误差
        double tolerance =
            1e-3 + 1e-3 * std::fabs(expected);

        if (!std::isfinite(actual) || error > tolerance) {

            printf(
                "Mismatch at C[%d][%d]\n",
                row, col
            );

            printf("Expected: %.8f\n", expected);
            printf("Actual: %.8f\n", actual);

            passed = false;
            break;
        }
    }

    printf("Max checked error: %.8f\n", max_error);

    printf("Verification mode: %s\n",
           full_check ? "FULL" : "SAMPLED");

    printf("Verification: %s\n",
           passed ? "PASSED" : "FAILED");

    // ==================================================
    // 释放资源
    // ==================================================

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    cublasDestroy(handle);
    return passed ? 0 : 1;
}