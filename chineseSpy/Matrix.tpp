#pragma once
#include <expected>
#include <exception>
#include <stdexcept>
#include <string>



using namespace Operations;
template <Numeric T>
Matrix<T>::Matrix(const unsigned int rows, const unsigned int cols, T *data, const ProcessingMethod operationMethod):
rows(rows), cols(cols), data(std::vector<T>(data, data+rows*cols)), operationMethod(operationMethod)
{}

template <Numeric T>
template <OperationTypes OT>
std::expected<Matrix<T>, std::exception_ptr> Matrix<T>::operation(const Matrix<T> &other, OT operation) const {
    if (rows != other.rows || cols != other.cols) {
        try {
            throw std::invalid_argument("Matrix size does not match matrix size");
        }catch (...) {
            return std::unexpected(std::current_exception());
        }

    }
    Matrix added(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            added.data[i * cols + j] =  operation(data[i * cols + j], other.data[i * other.cols + j]);
        }
    }
    return added;
}


template<Numeric T> template<OperationTypes OT>
std::expected<Matrix<T>, std::exception_ptr> Matrix<T>::operation(const T num, OT operation) const {
    if (rows == 0 || cols == 0) {
        try {
            throw std::invalid_argument("Matrix is null");
        }catch (...) {
            return std::unexpected(std::current_exception());
        }
    }
    Matrix operated(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            operated.data[i * cols + j] =  operation(data[i * cols + j], num);
        }
    }
    return operated;
}

template <Numeric T>
Matrix<T> operator+(const T number, const Matrix<T> &matrix) {
    Add add;
    auto res = matrix.operation(number, add);
    if (res.has_value()) {
        return res.value();
    }
    std::rethrow_exception(res.error());
}

template <Numeric T>
static Matrix<T> operator+(const Matrix<T> &matrix, const T number) {
    Add add;
    auto res = matrix.operation(number, add);
    if (res.has_value()) {
        return res.value();
    }
    std::rethrow_exception(res.error());
}

template <Numeric T>
Matrix<T> Matrix<T>::operator+(const T number) const {
    constexpr Add op;
    auto res = operation(number, op);
    if (res.has_value()) {
        return res.value();
    }
    std::rethrow_exception(res.error());
}


template <Numeric T>
Matrix<T> operator-(const T number, const Matrix<T> &matrix) {
    Subtract subtract;
    if (auto res = matrix.operation(number, subtract); res.has_value()) {
        return res.value();
    }
    throw std::logic_error("Unable to Multiply with Inputted Constant");
}

template <Numeric T>
Matrix<T> Matrix<T>::operator-(T number) const {
    Subtract subtract;
    auto res = operation(number, subtract);
    if (res.has_value()) {
        return res.value();
    }
    std::rethrow_exception(res.error());
}


template <Numeric T>
void Matrix<T>::of(const T *matrix) {
    if (matrix == nullptr) {
        throw std::invalid_argument("Matrix is null");
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            this->data[i * cols + j] = matrix[i * cols + j];
        }
    }
}



template void Matrix<float>::of(const float *matrix);

template<Numeric T>
Matrix<T> Matrix<T>::operator*(T number) const{
    constexpr OuterProd op;
    auto res = this->operation(number, op);
    if (res.has_value()) {
        return res.value();
    }
    std::rethrow_exception(res.error());
}

template<Numeric T>
Matrix<T> operator*(T number, const Matrix<T> &matrix) {
    constexpr OuterProd op;
    auto res = matrix.operation(number, op);
    if (res.has_value()) {
        return res.value();
    }
    std::rethrow_exception(res.error());
}
