#pragma once
#include <expected>
#include <stdexcept>
#include <string>

#include "Matrix.hpp"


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

template<Numeric T>
Matrix::Matrix(const unsigned int rows, const unsigned int cols, T *data, const OperationMethod operationMethod):
rows(rows), cols(cols), data(std::vector<float>(data, data+rows*cols)), operationMethod(operationMethod)
{}

template <typename Operation>
std::expected<Matrix, std::string> Matrix::operation(const Matrix &other, Operation operation) const {
    if (rows != other.rows || cols != other.cols) {
        return std::unexpected("Error: Shape Mismatch! " + shapeString() + " != " + other.shapeString());
    }
    Matrix added(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            added.data[i * cols + j] =  operation(data[i * cols + j], other.data[i * other.cols + j]);
        }
    }
    return added;
}


template<Numeric T, class Operation>
std::expected<Matrix, std::string> Matrix::operation(T num, Operation operation) {
    Matrix operated(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            operated.data[i * cols + j] =  operation(data[i * cols + j], num);
        }
    }
    return operated;
}


template<Numeric T, typename Operation>
Matrix Matrix::operation(const T num, Operation operation) const {

    Matrix added(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            added.data[i * cols + j] =  operation(data[i * cols + j], num);
        }
    }
    return added;
}

template <Numeric T>
static std::expected<Matrix, std::string> operator+(const T number, const Matrix &matrix) {
    Add add;
    auto res = matrix.operation(number, add);
    if (res.has_value()) {
        return res.value();
    }
    return std::unexpected(res.error);
}

template <Numeric T>
static std::expected<Matrix, std::string> operator+(const Matrix &matrix, const T number) {
    Add add;
    auto res = matrix.operation(number, add);
    if (res.has_value()) {
        return res.value();
    }
    return std::unexpected(res.error);
}

template <Numeric T>
static std::expected<Matrix, std::string> operator-(const T number, const Matrix &matrix) {
    Subtract subtract;
    if (auto res = matrix.operation(number, subtract); res.has_value()) {
        return res.value();
    }
    throw std::logic_error("Unable to Multiply with Inputted Constant");
}

template <Numeric T>
static std::expected<Matrix, std::string> operator-(const Matrix &matrix, const T number) {
    Subtract subtract;
    auto res = matrix.operation(number, subtract);
    if (res.has_value()) {
        return res.value();
    }
    return std::unexpected(res.error);
}



template <Numeric T>
void Matrix::of(const T *matrix) {
    if (matrix == nullptr) {
        throw std::invalid_argument("Matrix is null");
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            this->data[i * cols + j] = matrix[i * cols + j];
        }
    }
}

template void Matrix::of(const float *matrix);
template<Numeric T>
Matrix Matrix::Hadamard(T number) const {
    constexpr OuterProd op;
    return this->operation(number, op);
}
template<Numeric T>
static Matrix Hadamard(T number, const Matrix &matrix) {
    constexpr OuterProd op;
    return matrix.operation(number, op);
}

