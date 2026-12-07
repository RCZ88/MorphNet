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

__device__ float dot_p(const float *a, const float *b, const unsigned int k, const unsigned int row, const unsigned int col, const unsigned int b_col_size) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    if (i < k) {
        printf("i: %d", i);
        // a[row][i] * b[i][col]
        sum += a[row * k + (k+i)] * b[i * b_col_size + col];
    }
    return sum;
}

__global__ void multiply(const float *mat_a, const float *mat_b, const unsigned int m, const unsigned int n, const unsigned int k, float *result) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;

    printf("Row: %d Col: %d \n", row, col);
    if (row < m && col < n) {
        result[row * col + col] = dot_p (mat_a, mat_b, k, row, col, n);
    }

}


int main() {
    hello<<<2, 4>>>();

    auto *numbers = new float[]{3.2, 2.1, 4.86, 1.32, 2.32};
    auto *res = new float[5]{};
    multiplyByTwo<<<2, 4>>>(numbers, res, sizeof(numbers)/sizeof(float));

    const uint8_t vx = 16;


    int *a_size = new int[]{4,2};
    int *b_size = new int[]{2,3};
    Matrix m_a(a_size[0], a_size[1]);
    Matrix m_b(b_size[0],b_size[1]);

    std::random_device rd;
    std::mt19937 gen(rd());
    for (unsigned int i = 0; i<a_size[0]; i++) {
        for (unsigned int j = 0; j<b_size[1]; j++) {
            std::uniform_real_distribution<float> dist(0.01f, 5.55f);
            auto *index = new unsigned int[]{i, j};
            m_a.insert(index, dist(gen));
        }
    }
    dim3 block(vx, vx);
    dim3 grid((a_size[0] + vx-1)/vx, (b_size[1] + vx-1)/vx);
    cudaDeviceSynchronize();

    return 0;
}