//
// Created by clementzhao on 05/12/2026.
//

#include <cassert>
#include <iostream>
#include <cuda_runtime.h>
#include "Matrix.hpp"
#include <random>
#include <chrono>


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
    //blockId = 0 (size 1 unless matrix cols > MAX_THREAD) blockDim = min(col_b %32, 32) threadId = cur col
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
template<OperationTypes OT>
__global__ static void operation_gpu(const float *mat_a, const float *mat_b, const unsigned int m, const unsigned int n, const OT ot, float *result, const bool constant = false) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        const unsigned index = row * n + col;
        result[index] = ot(mat_a[index], mat_b[constant ? 0 : index]);
    }

}


__global__ static void sum_kernel(const float *mat, const unsigned int rows, const unsigned int cols, float *result,  unsigned int strides = 1) {
    assert(mat != nullptr && result != nullptr);

    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x * strides;

    if (const unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; c < cols && r < rows) {
        const unsigned int index = r * cols * c;
        atomicAdd(&result[index], mat[index]);
    }

}

__device__ static void sum_element(const float *mat, const unsigned int rows, const unsigned int cols, float *result,  unsigned int strides = 1) {
    assert(mat != nullptr && result != nullptr);

    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x * strides;

    if (const unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; c < cols && r < rows) {
        const unsigned int index = r * cols * c;
        atomicAdd(&result[index], mat[index]);
    }

}

__global__ static void sum_axis(float *mat, unsigned int x, unsigned y, unsigned int axis, float *result) {
    assert(mat != nullptr && result != nullptr);
    assert(axis == 1 || axis == 0);

    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    //swap x with y since if x , then avg of row x, width of x is 1. expands on the y

    if (unsigned int size = axis == 0 ? x : y; i < size) {
        sum_element(mat, y, x, result, axis == 0 ? x : 1);
    }

}


template <Numeric T>
static dim3 get_block_dim(const Matrix<T> &a, const Matrix<T> &b = {}, const KernelSetup ks = DOT) {
    unsigned int col = std::min(b.getCols(), MAX_THREAD);
    unsigned int row = std::min(a.getRows(), MAX_THREAD);
    unsigned int k = std::min(a.getCols(), MAX_THREAD);
    if (ks != DOT && (b.getRows() == 0 || b.getCols() == 0) ) {
        throw std::invalid_argument("Matrix B must be a Valid Matrix for Non DOT operation!");
    }
    switch (ks) {
        case MATMUL: {
            return {col, 1, k};
        }
        case STD_OPER || DOT: {
            return {col, row, k};
        }
        default: throw std::invalid_argument("Invalid Kernel Setup");
    }

    throw std::invalid_argument("Invalid Kernel Setup");
}

template <Numeric T>
static dim3 get_grid_dim(const Matrix<T> &a, const Matrix<T> &b = {}, KernelSetup ks = DOT) {
    const unsigned int row = a.getRows();
    const unsigned int  col = b.getCols();
    if (ks != DOT && (b.getRows() == 0 || b.getCols() == 0) ) {
        throw std::invalid_argument("Matrix B must be a Valid Matrix for Non DOT operation!");
    }
    switch (ks) {
        case MATMUL: {
            return {(col + 31)/MAX_THREAD, row, (a.getCols() + 31)/MAX_THREAD};
        }
        case STD_OPER || DOT: {
            return {(col + 31)/MAX_THREAD, (row + 31)/MAX_THREAD, (a.getCols() + 31)/MAX_THREAD};
        }
        default: throw std::invalid_argument("Invalid Kernel Setup");
    }
    throw std::invalid_argument("invalid kernel setup!");
}

namespace {
    template <Numeric T>
    struct MatrixKernel {
        float *a = nullptr;
        float *b = nullptr;
        float *cpu_res = nullptr;
        size_t size_c;
        float *result = nullptr;
        dim3 blockDim;
        dim3 gridDim;


        MatrixKernel(const Matrix<T> &a, const Matrix<T> &b, const KernelSetup ks, const std::initializer_list<MatrixGpuDebug> debugs = {}) {
            size_c = static_cast<int>(std::ceil(a.getRows() * b.getCols()));
            cudaMalloc(&result, size_c * sizeof(float));

            cudaMalloc(&this->a, a.getElementCount() * sizeof(float));
            cudaMalloc(&this->b, b.getElementCount() * sizeof(float));

            cudaMemcpy(this->a, a.getData().data(), a.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(this->b, b.getData().data(), b.getElementCount() * sizeof(float), cudaMemcpyHostToDevice);

            blockDim = get_block_dim(a, b, ks);
            gridDim = get_grid_dim(a, b, ks);

            if (!empty(debugs)) {
                print_debug(debugs);
            }
        }
        ~MatrixKernel() {
            free(a);
            free(b);
            free(cpu_res);
        }

        void print_debug(const std::initializer_list<MatrixGpuDebug> debugs) {

            bool complete = false;
            for (MatrixGpuDebug debug : debugs) {
                if (complete == true) {
                    break;
                }
                switch (debug) {
                    case COMPLETE: {
                        complete = true;
                        print_debug({VOLUME, XYZ, TOTAL_ITER});
                    }
                    case VOLUME: {
                        std::cout << "Block Volume: " << get_block_vol() << std::endl;
                        std::cout << "Grid Volume: " << get_grid_vol() << std::endl;
                        break;
                    }
                    case XYZ: {
                        std::cout << "Block Dimensions X:"<< blockDim.x << " Y:" << blockDim.y << " Z:" << blockDim.z << std::endl;
                        std::cout << "Grid Dimensions X:" << gridDim.x << " Y:" << gridDim.y << " Z: " << gridDim.z << std::endl;
                        break;
                    }
                    case X: {
                        std::cout << "BLOCK X:" << blockDim.x << "\n GRID X" << gridDim.x;
                    }
                    case Y: {
                        std::cout << "BLOCK X:" << blockDim.y << "\n GRID X" << gridDim.y;
                    }
                    case Z: {
                        std::cout << "BLOCK X:" << blockDim.z << "\n GRID X" << gridDim.z;
                    }
                    case TOTAL_ITER: {
                        std::cout << "Total Iterations" << get_block_vol() * get_grid_vol() << std::endl;
                    }
                }
            }
        }

        [[nodiscard]] unsigned int get_block_vol() const {
            return blockDim.x * gridDim.y * gridDim.z;
        }
        [[nodiscard]] unsigned int get_grid_vol() const {
            return gridDim.x * gridDim.y * gridDim.z;
        }

        float *gpu_to_cpu() {
            cpu_res = static_cast<float*>(malloc(size_c * sizeof(float)));

            cudaMemcpy(cpu_res, result, size_c * sizeof(float), cudaMemcpyDeviceToHost);
            free(result);
            return cpu_res;
        }

    };
}

template <Numeric T>
Matrix<T> Matrix<T>::multiply_kernel(const Matrix &a, const Matrix &b, const bool benchmark) {

    MatrixKernel mk(a, b, MATMUL, {COMPLETE});

    cudaEvent_t start, stop;
    if (benchmark) {

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
    }

    multiply_gpu<<<
        mk.gridDim,
        mk.blockDim,
        a.getCols()>>>
    (mk.a, mk.b, a.getRows(), b.getCols(), a.getCols(), mk.result);


    if (benchmark) {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms;

        cudaEventElapsedTime(&ms, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    cudaDeviceSynchronize();


    float *cpu_res = mk.gpu_to_cpu();

    return {a.getRows(), b.getCols(), cpu_res};
}

template <Numeric T>
template <OperationTypes OT>
Matrix<T> Matrix<T>::operation_kernel(const Matrix &a, const Matrix &b, const OT ot) {
    MatrixKernel mk(a, b, STD_OPER, {COMPLETE});

    operation_gpu<<<mk.gridDim, mk.blockDim>>>(mk.a, mk.b, a.getRows(), b.getCols(), ot, mk.result);

    cudaDeviceSynchronize();

    float *cpu_res = mk.gpu_to_cpu();

    return {a.getRows(), a.getCols(), cpu_res};
}


template <Numeric T>
template <OperationTypes OT>
Matrix<T> Matrix<T>::operation_kernel(const Matrix &a, const T rvalue, const OT ot) {
    Matrix single(1,1, {rvalue});
    MatrixKernel mk(a, single, STD_OPER, {COMPLETE}, true);

    operation_gpu<<<mk.gridDim, mk.blockDim>>>(mk.a, mk.b, a.getRows(), 1, ot, mk.result);

    cudaDeviceSynchronize();

    float *cpu_res = mk.gpu_to_cpu();

    return {a.getRows(), a.getCols(), cpu_res};
}



template<Numeric T>
T Matrix<T>::sum() {
    T *result;
    sum_kernel<<<get_grid_dim(*this), get_block_dim(*this)>>>(this->getData().data(), this->rows, this->cols, this->getData().data());
    cudaDeviceSynchronize();

    return *result;
}

template<Numeric T>
T Matrix<T>::mean() {
    // T *result;
    return sum() / getRows() * getCols();
}

template<Numeric T>
Matrix<T> Matrix<T>::mean(unsigned int axis) {
    if (axis != 0 || axis != 1) {
        throw std::runtime_error("Only axis 0 and 1 are supported");
    }
    unsigned size_0 = axis == 0 ? 1 : getCols();
    unsigned size_1 = axis == 1 ? 1 : getRows();

    T *result;

    sum_axis(this, getCols(), getRows(), axis, result);
    operation_kernel(this, 1/(size_0 == 1 ? size_1 : size_0), result);
    cudaDeviceSynchronize();


    Matrix mat(size_0, size_1);
    mat.of(result);

    return mat;
}

template<Numeric T>
T Matrix<T>::dot(const Matrix &a, const Matrix &b){
    constexpr OuterProd out;
    Matrix m = operation_kernel(a, b, out);

    return m.sum();
}

template<Numeric T>
T Matrix<T>::dot(const Matrix& other) {
    return dot<T>(*this, other);
}

//
// template Matrix Matrix::operation_kernel<OuterProd>(
//     const Matrix& a,
//     const Matrix& b,
//     OuterProd ot
// );
//
// template Matrix Matrix::operation_kernel<Add>(
//     const Matrix& a,
//     const Matrix& b,
//     Add ot
// );
//
// template Matrix Matrix::operation_kernel<Subtract>(
//     const Matrix& a,
//     const Matrix& b,
//     Subtract ot
// );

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
    // float numbers[] = {3.2, 2.1, 4.86, 1.MAX_THREAD, 2.MAX_THREAD};
    // float res[5];
    // multiplyByTwo<<<2, 4>>>(numbers, res, sizeof(numbers)/sizeof(float));

    // const uint8_t vx = 16;


    int a_size[] = {4,2};
    int b_size[] = {2,3};
    Matrix<float> m_a(a_size[0], a_size[1]);
    Matrix<float> m_b(b_size[0],b_size[1]);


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
    // Meth meth(16);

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
    // auto c = multiply_kernel(m_a, m_b);

    cudaDeviceSynchronize();
    // std::cout << "Matrix C\n" << c << std::endl;

    return 0;
}