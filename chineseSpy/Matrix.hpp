
#pragma once

#include <vector>
#include <expected>
#include <string>
#include <concepts>
#include <cstdint>
#include <bits/exception_ptr.h>

#ifdef __CUDACC__
    #define MORPH_HOST_DEVICE __host__ __device__
#else
    #define MORPH_HOST_DEVICE
#endif

template<typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

enum ProcessingMethod{
    SEQUENTIAL,
    PARALLEL
};

enum KernelSetup{
    MATMUL,
    STD_OPER,
    DOT,

};

enum MatrixGpuDebug {
    VOLUME,
    XYZ,
    X, Y, Z,
    TOTAL_ITER,
    COMPLETE,
};


inline constexpr unsigned int MAX_THREAD = 32;

namespace Operations {
    struct OuterProd {
        template <typename T >
        MORPH_HOST_DEVICE
        float operator()(T a, T b) const{
            return a * b;
        }
    };

    struct Add {
        template <typename T >
        MORPH_HOST_DEVICE
        float operator()(T a, T b) const{
            return a + b;
        }
    };

    struct Subtract{
        template <typename T >
        MORPH_HOST_DEVICE
        float operator()(T a, T b) const{
            return a - b;
        }
    };

    template <typename T >
    concept OperationTypes =
        std::same_as<T, OuterProd> ||
        std::same_as<T, Add> ||
        std::same_as<T, Subtract>;

}
using namespace Operations;
template <Numeric T>
class Matrix {
    unsigned int rows;
    unsigned int cols;
    std::vector<T> data;
    unsigned int rowStrides{};
    int colStrides{};
    ProcessingMethod operationMethod;


public:
    // Matrix(unsigned int rows, unsigned int cols);

    Matrix(unsigned int rows, unsigned int cols, ProcessingMethod operationMethod = PARALLEL);

    Matrix();

    ~Matrix();
    Matrix(const Matrix& other); // Copy constructor

    Matrix(Matrix&& other) noexcept;      // Move constructor


    static constexpr int ROW = 0;
    static constexpr int COL = 1;

    [[nodiscard]] unsigned int getRows() const;

    [[nodiscard]] unsigned int getCols() const;

    [[nodiscard]] unsigned int getElementCount() const;

    [[nodiscard]] static Matrix multiply_kernel(const Matrix &a, const Matrix &b, bool benchmark = false);

    template <OperationTypes OT>
    [[nodiscard]] static Matrix operation_kernel(const Matrix &a, const Matrix &b, OT ot);

    template<OperationTypes OT>
    Matrix operation_kernel(const Matrix &a, T rvalue, OT ot);

    static T dot(const Matrix &a, const Matrix &b);

    T dot(const Matrix& other);

    T sum();

    T mean();

    Matrix<T> mean(unsigned int axis);

    void printMatrix() const;

    [[nodiscard]] std::vector<T> getData() const;
    void setData(const std::vector<T>& input);

    [[nodiscard]] std::string shapeString() const;

    [[nodiscard]] Matrix transform() const;

    // Matrix operator+(const Matrix &other) const;
    void toString(bool print_shape = false) const;

    void insert(const unsigned int *index, T value);
    void insert(uint32_t index, T value);

    std::expected<Matrix, std::exception_ptr> multiply(const Matrix &other) const;


    Matrix(unsigned int rows, unsigned int cols,T *data, ProcessingMethod operationMethod = PARALLEL );

    template<OperationTypes OT>
    std::expected<Matrix, std::exception_ptr> operation(const Matrix &other, OT operation) const;

    template<OperationTypes OT>
    std::expected<Matrix, std::exception_ptr> operation(T num, OT operation) const;

    void of(const T *matrix);

    // template<Numeric T>
    // Matrix Hadamard(T number) const;

    Matrix operator%(const Matrix &other) const;

    Matrix operator*(const Matrix &other) const;
    Matrix operator*(T number)const;
    template <Numeric U>
    friend Matrix<U> operator*(U number, const Matrix<U> &matrix);

    Matrix operator+(const Matrix &other) const;
    Matrix operator+(T number) const;
    template <Numeric U>
    friend Matrix<U> operator+(U number, const Matrix<U> &matrix);

    Matrix operator-(const Matrix &other) const;
    Matrix operator-(T number) const;
    template <Numeric U>
    friend Matrix<U> operator-(U number, const Matrix<U> &matrix);

};

template <Numeric T>
std::ostream &operator<<(std::ostream &os, const Matrix<T> &matrix);

#include "Matrix.tpp"
