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

__device__ static void dot_p(const float *a, const float *b, const unsigned int k, const unsigned int row, const unsigned int col, const unsigned int b_col_size, float *result) {
    const unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;

    // float sum = 0.0f;
    if (i < k) {
        // printf("i: %d", i);
        // a[row][i] * b[i][col]
        atomicAdd(&result[row * b_col_size + col], a[row * k + i] * b[i * b_col_size + col]);
    }
    // return sum;
}

__global__ static void multiply_gpu(const float *mat_a, const float *mat_b, const unsigned int m, const unsigned int n, const unsigned int k, float *result) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;

    // printf("Row: %d Col: %d \n", row, col);
    if (row < m && col < n) {
        result[row * n + col] = 0;
        dot_p (mat_a, mat_b, k, row, col, n, result);
    }

}

class Meth {
    unsigned int vx;
    dim3 block;
    // dim3 grid;

public :
Meth(const int vx) {
    this->vx = vx;
    this->block = dim3(vx, vx);

}
[[nodiscard]]
Matrix multiply(const Matrix &a, const Matrix &b) const {
    float *result = nullptr;
    int size_c = static_cast<int>(std::ceil(a.getRows() * b.getCols()));
    cudaMalloc(&result, size_c * sizeof(float));

    float *a_gpu = nullptr;
    float *b_gpu = nullptr;

    cudaMalloc(&a_gpu, a.getElementCount() * sizeof(float));
    cudaMalloc(&b_gpu, b.getElementCount() * sizeof(float));

    cudaMemcpy(a_gpu, a.getData().data(), a.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b_gpu, b.getData().data(), b.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);
    multiply_gpu<<<this->get_grid_dim(&a,&b), this->block>>>(a_gpu, b_gpu, a.getRows(), b.getCols(), a.getCols(), result);

    cudaDeviceSynchronize();

    auto *cpu_res = static_cast<float*>(malloc(size_c * sizeof(float)));

    cudaMemcpy(cpu_res, result, size_c * sizeof(float), cudaMemcpyDeviceToHost);

    Matrix matrix(a.getRows(), b.getCols());
    matrix.of(cpu_res);

    cudaFree(a_gpu);
    cudaFree(b_gpu);
    free(cpu_res);

    return matrix;
}

dim3 get_grid_dim(const Matrix *a, const Matrix *b) const {
    return {(a->getRows() + vx-1)/vx,  (b->getCols() + vx-1)/vx};
}

};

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
    hello<<<2, 4>>>();

    float numbers[] = {3.2, 2.1, 4.86, 1.32, 2.32};
    float res[5];
    multiplyByTwo<<<2, 4>>>(numbers, res, sizeof(numbers)/sizeof(float));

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
    auto c = meth.multiply(m_a, m_b);

    cudaDeviceSynchronize();
    std::cout << "Matrix C\n" << c << std::endl;

    return 0;
}