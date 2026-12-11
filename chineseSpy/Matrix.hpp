
#pragma once

#include <vector>
#include <expected>
#include <string>
#include <concepts>
#include <cstdint>
#include <expected>
#include <bits/exception_ptr.h>


template<typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

enum ProcessingMethod{
    SEQUENTIAL,
    PARALLEL
};

enum KernelSetup{
    MATMUL,
    STD_OPER
};

enum MatrixGpuDebug {
    VOLUME,
    XYZ,
    X, Y, Z,
    TOTAL_ITER,
    COMPLETE,
};

namespace Operations {
    struct OuterProd {
        template <typename T >
        float operator()(T a, T b){
            return a * b;
        }
    };

    struct Add {
        template <typename T >
        float operator()(T a, T b) {
            return a + b;
        }
    };

    struct Subtract{
        template <typename T >
        float operator()(T a, T b) {
            return a - b;
        }
    };

    template <typename T >
    concept OperationTypes =
        std::same_as<T, OuterProd> ||
        std::same_as<T, Add> ||
        std::same_as<T, Subtract>;

}
class Matrix {
private:
    unsigned int rows;
    unsigned int cols;
    std::vector<float> data;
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

    [[nodiscard]] static Matrix multiply_kernel(const Matrix &a, const Matrix &b);

    static Matrix operation_kernel(const Matrix &a, const Matrix &b);

    void printMatrix() const;

    [[nodiscard]] std::vector<float> getData() const;
    void setData(const std::vector<float>& input);

    [[nodiscard]] std::string shapeString() const;

    [[nodiscard]] Matrix transform() const;

    Matrix operator+(const Matrix &other) const;
    void toString(bool print_shape = false) const;

    void insert(const unsigned int *index, float value);
    void insert(uint32_t index, float value);

    std::expected<Matrix, std::exception_ptr> multiply(const Matrix &other) const;

    [[nodiscard]] Matrix Hadamard(const Matrix &other) const;


    template<Numeric T>
    Matrix(unsigned int rows, unsigned int cols,T *data, ProcessingMethod operationMethod = PARALLEL );

    template<Operations::OperationTypes OT>
    std::expected<Matrix, std::exception_ptr> operation(const Matrix &other, OT operation) const;

    template<Numeric T, Operations::OperationTypes OT>
    std::expected<Matrix, std::exception_ptr> operation(T num, OT operation) const;

    template<Numeric T>
    void of(const T *matrix);

    template<Numeric T>
    Matrix Hadamard(T number) const;
};

std::ostream &operator<<(std::ostream &os, const Matrix &matrix);

// #include "Matrix.tpp"
