#include <cuda_runtime.h>
#include <cstdio>

#define TILE_DIM   32
#define BLOCK_ROWS 8

__global__ void transpose(float* output,
                          const float* input,
                          int width,
                          int height)
{
    // tile 表示当前 block 负责的 32×32 小块
    // +1 主要用于避免 shared memory bank conflict
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int i = threadIdx.x;   // 0~31，理解成局部列
    int j = threadIdx.y;   // 0~7， 理解成局部行

    // =========================================================
    // 第一部分：确定这个 block 在 input 里面负责哪一个 32×32 区域
    // =========================================================

    int input_offset_col = blockIdx.x * TILE_DIM;
    int input_offset_row = blockIdx.y * TILE_DIM;

    /*
        比如：

        blockIdx.x = 2
        blockIdx.y = 1

        那么这个 block 负责 input：

        row: 32 ~ 63
        col: 64 ~ 95
    */


    // =========================================================
    // 第二部分：input -> shared memory
    // =========================================================

    for (int offset = 0; offset < TILE_DIM; offset += BLOCK_ROWS) {

        int input_row = input_offset_row + j + offset;
        int input_col = input_offset_col + i;

        if (input_row < height && input_col < width) {

            // global memory -> shared memory
            tile[j + offset][i]
                = input[input_row * width + input_col];
        }
    }

    /*
        一个 thread (i,j) 负责：

        input[j][i]       -> tile[j][i]
        input[j+8][i]     -> tile[j+8][i]
        input[j+16][i]    -> tile[j+16][i]
        input[j+24][i]    -> tile[j+24][i]

        当然上面省略了 block 的 offset。
    */

    // 等整个 32×32 tile 搬完
    __syncthreads();


    // =========================================================
    // 第三部分：计算转置之后，这个 32×32 块应该去 output 的哪里
    // =========================================================

    /*
        input 中：

        row offset = blockIdx.y * 32
        col offset = blockIdx.x * 32

        转置之后：

        原来的 col -> output 的 row
        原来的 row -> output 的 col

        所以交换：
    */

    int output_offset_row = input_offset_col;
    int output_offset_col = input_offset_row;

    // 等价于：
    //
    // output_offset_row = blockIdx.x * 32;
    // output_offset_col = blockIdx.y * 32;


    // =========================================================
    // 第四部分：shared memory -> output
    // =========================================================

    for (int offset = 0; offset < TILE_DIM; offset += BLOCK_ROWS) {

        int output_row = output_offset_row + j + offset;
        int output_col = output_offset_col + i;

        /*
            注意这里：

            写：
                output[j+offset][i]

            但是读：
                tile[i][j+offset]

            行列交换了！
        */

        if (output_row < width && output_col < height) {

            output[output_row * height + output_col]
                = tile[i][j + offset];
        }
    }
}

int main() {
    
}