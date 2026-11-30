#define TILE_DIM 32
#define ROW_STRIDE 8
extern "C" __global__ void solve(const float* A, const float* B, float* C, int N, int M, int K) {
    __shared__ float tile[TILE_DIM][TILE_DIM+1];
    // 考虑块内的 (i,j) 取取得 input[j][i] input[j+8][i]...
    // 那么对于同一条指令，也就是固定的 offset，同一个 warp 对应 j 一样
    // 所以第一维一样，warp 内只有 i 不一样，但是连续，所以在内存上访问也是连续的
    // 符合我们 global memory 合并访问的需要
    // 需要注意，我们需要先得到这个 block 负责的 A 的区间
    // 对第一维，那么就是每 tile_dim 个对应一个 block
    int i=threadIdx.x,j=threadIdx.y;
    int input_row_offset=blockIdx.y*TILE_DIM;
    int input_col_offset=blockIdx.x*TILE_DIM;
    int real_row,real_col;
    for(int offset=0;offset<TILE_DIM;offset+=ROW_STRIDE) {
        real_row=j+offset+input_row_offset,real_col=i+input_col_offset;
        if(real_row<N&&real_col<M) {
            tile[j+offset][i]=A[real_row*M+real_col];
        }
    }
    __syncthreads();
    // 还是一样 我们负责把 output 的 (j+offset,i) 找到，并且往回填充
    // 比如原先负责的行是 32~63 列是 0~31
    // 那么比如 [33][1]->[1][33]
    // 那么现在我们要填充 output 的位置是行 0~31，列 32~63
    int output_row_offset=input_col_offset,output_col_offset=input_row_offset;
    for(int offset=0;offset<TILE_DIM;offset+=ROW_STRIDE) {
        real_row=j+offset+output_row_offset,real_col=i+output_col_offset;
        if(real_row<M&&real_col<N) {
            C[real_row*N+real_col]=tile[i][j+offset];
        }
    }
}