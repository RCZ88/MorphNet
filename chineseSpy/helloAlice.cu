//
// Created by clementzhao on 05/12/2026.
//
#include <iostream>
#include <cuda_runtime.h>
#include "Matrix.hpp"
#include <random>
__global__ void hello() {
    printf("Hello from GPU thread %d\n", threadIdx.x);
}

__global__ void multiplyByTwo(const float* data, float* result, uint16_t size) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > size) {
        return;
    }
    result[i] *= data[i] * 2.0f;
}

__device__ static void printKernelState(const unsigned int row, const unsigned int col, unsigned int k, unsigned int threadId) {
    printf("\nrow: %d col: %d k: %d threadId: %d\n", row, col, k, threadId);
    // for (int i = 0; i < k; i++) {
    //     printf("treadIdx.x:%d = %f\n===\n", threadIdx.x, mat_a[row * k + threadIdx.x]);
}

__device__ static void dot_p(const float *a, const float *b, const unsigned int k, const unsigned int row, const unsigned int col, const unsigned int b_col_size, float *result) {
    //z the k, in the mat mul of shape (m,k) * (k,n). works horizontally(m_a) and vertically (m_b) with same index for both matrix
    const unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;

    //check overflow to the extra space size of the block thread.
    if (i < k) {
        //relative value of matrix a since its bought in tht way.
        atomicAdd(&result[row * b_col_size + col], a[threadIdx.z] * b[i * b_col_size + col]);
    }
    // return sum;
}


__global__ static void multiply_gpu(const float *mat_a, const float *mat_b, const unsigned int m, const unsigned int n, const unsigned int k, float *result) {
    //blockId = 0 (size 1 unless matrix cols > 32) blockDim = min(col_b %32, 32) threadId = cur col
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x; //col index of result matrix
    //blockId = row_a (dim ALWAYS = 1, hence grid handles the rows) block dim = 1, threadId = 0
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y; //row index of result matrix

    //shared array for one block, representing one row of mat_a for all of the columns in mat_b.
    //hence one block needs to only contain 1 row to split the shared into its correct block data
    extern __shared__ float cache[];

    cache[threadIdx.x] = mat_a[row * k + threadIdx.x];
    printf("(col:%d) cache[%d] = mat_a[%d * %d + %d] = %f\n", col, threadIdx.x, row, k, threadIdx.x, cache[threadIdx.x]);
    printKernelState(row, col, k, threadIdx.x);

    //wait for it to be assigned to all of the threads in one block (rows in one column of mat b
    __syncthreads();


    if (row < m && col < n) {
        result[row * n + col] = 0;
        dot_p (cache, mat_b, k, row, col, n, result);
    }

}

__global__ static void operation_gpu(const float *mat_a, const float *mat_b, const unsigned int m, const unsigned int n, const unsigned int k, float *result) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        const unsigned index = row * n + col;
        result[index] = mat_a[index] + mat_b[index];
    }

}

typedef struct Matrices {
    float *a;
    float *b;
    float *cpu_res;
    size_t size_c;
    float *result;

    Matrices(float *a_gpu, float *b_gpu): a(a_gpu), b(b_gpu){

    }
    Matrices(const Matrix &a, const Matrix &b) {
        size_c = static_cast<int>(std::ceil(a.getRows() * b.getCols()));
        cudaMalloc(&result, size_c * sizeof(float));

        cudaMalloc(&this->a, a.getElementCount() * sizeof(float));
        cudaMalloc(&this->b, b.getElementCount() * sizeof(float));

        cudaMemcpy(this->a, a.getData().data(), a.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(this->b, b.getData().data(), b.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);
    }
    ~Matrices() {
        free(a);
        free(b);
        free(cpu_res);
    }

     float *gpu_to_cpu() {
        cpu_res = static_cast<float*>(malloc(size_c * sizeof(float)));

        cudaMemcpy(cpu_res, result, size_c * sizeof(float), cudaMemcpyDeviceToHost);
        free(result);
        return cpu_res;
    }

}MatrixKernel;

/*
static Matrices cpu_to_gpu(const Matrix &a, const Matrix &b) {
    float *a_gpu = nullptr;
    float *b_gpu = nullptr;

    cudaMalloc(&a_gpu, a.getElementCount() * sizeof(float));
    cudaMalloc(&b_gpu, b.getElementCount() * sizeof(float));

    cudaMemcpy(a_gpu, a.getData().data(), a.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b_gpu, b.getData().data(), b.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);

    return {a_gpu, b_gpu};
}
*/

class Meth {
    // dim3 grid;

public :
Meth(const int vx) {

}


};

[[nodiscard]] static dim3 get_block_dim(const Matrix &a, const Matrix &b) {
    return {b.getCols(), 1, a.getCols()};
}

static dim3 get_grid_dim(const Matrix *a, const Matrix *b) {
    const unsigned int row = a->getRows();
    const unsigned int  col = b->getCols();
    return {(col + 31)/32, row, (a->getCols() + 31)/32};
}


Matrix Matrix::multiply_kernel(const Matrix &a, const Matrix &b) const {


    MatrixKernel matrices(a, b);

    dim3 blockDim = get_block_dim(a, b);
    std::cout << "Block Dimensions X:"<< blockDim.x << " Y:" << blockDim.y << " Z:" << blockDim.z << std::endl;
    unsigned int blockVol = blockDim.x * blockDim.y * blockDim.z;
    std::cout << "Block Volume: " << blockVol << std::endl;
    dim3 gridDim = get_grid_dim(&a,&b);
    std::cout << "Grid Dimensions X:" << gridDim.x << " Y:" << gridDim.y << " Z: " << gridDim.z << std::endl;
    unsigned int gridVol =  gridDim.x * gridDim.y * gridDim.z;
    std::cout << "Grid Volume: " << gridVol << std::endl;

    std::cout << "Total Iterations" << blockVol * gridVol << std::endl;

    multiply_gpu<<<
        gridDim,
        blockDim,
        a.getCols()>>>
    (matrices.a, matrices.b, a.getRows(), b.getCols(), a.getCols(), matrices.result);

    cudaDeviceSynchronize();


    float *cpu_res = matrices.gpu_to_cpu();

    return {a.getRows(), b.getCols(), cpu_res};
}
 Matrix Matrix::operation_kernel(const Matrix &a, const Matrix &b)const {
    MatrixKernel matrices(a, b);

}

inline void checkCuda(
    const cudaError_t status,
    const char* expression,
    const char* file,
    const int line
) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(file) + ":" + std::to_string(line) +
            " | CUDA call failed: " + expression +
            " | Reason: " + cudaGetErrorString(status)
        );
    }
}

#define CUDA_CHECK(call) \
    checkCuda((call), #call, __FILE__, __LINE__)

int main() {
    // hello<<<2, 4>>>();
    //
    // float numbers[] = {3.2, 2.1, 4.86, 1.32, 2.32};
    // float res[5];
    // multiplyByTwo<<<2, 4>>>(numbers, res, sizeof(numbers)/sizeof(float));

    // const uint8_t vx = 16;


    int a_size[] = {4,2};
    int b_size[] = {2,3};
    Matrix m_a(a_size[0], a_size[1]);
    Matrix m_b(b_size[0],b_size[1]);


    std::random_device rd;
    std::mt19937 gen(rd());
    // for (unsigned int i = 0; i<a_size[0]; i++) {
    //     for (unsigned int j = 0; j<b_size[1]; j++) {
    //         std::uniform_real_distribution dist(0.01f, 5.55f);
    //         auto *index = new unsigned int[]{i, j};
    //     }
    // }
    // dim3 block(vx, vx);
    // dim3 grid((a_size[0] + vx-1)/vx, (b_size[1] + vx-1)/vx);
    Meth meth(16);

    std::vector<float> a(m_a.getElementCount());
    std::uniform_real_distribution dist(0.01f, 5.55f);
    for (int i = 0; i<m_a.getElementCount(); i++) {
        a[i] = dist(gen);
    }
    m_a.setData(a);
    a = std::vector(m_b.getElementCount(), 0.0f);
    for (int i  = 0; i<m_b.getElementCount(); i++) {
        a[i] = dist(gen);
    }
    m_b.setData(a);

    std::cout << "Matrix A\n" << m_a << std::endl;
    std::cout << "Matrix B\n" << m_b << std::endl;
    auto c = multiply_kernel(m_a, m_b);

    cudaDeviceSynchronize();
    std::cout << "Matrix C\n" << c << std::endl;

    return 0;
}