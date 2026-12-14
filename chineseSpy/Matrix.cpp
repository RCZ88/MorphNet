//
// Created by clementzhao on 22/11/2026.
//

#include "Matrix.hpp"
#include "Matrix.tpp"

#include <iostream>
#include <expected>
#include <functional>
// #include <pybind11/pybind11.h>


using namespace std;
template <Numeric T>
Matrix<T>::Matrix(const unsigned int rows, const unsigned int cols, ProcessingMethod operationMethod)
    : rows(rows), cols(cols), data(rows * cols, T(0)), rowStrides(cols), colStrides(1), operationMethod(operationMethod) {
    cout << "Created Matrix(" << rows << "x" << cols << ")" << endl;
}
template <Numeric T>
Matrix<T>::Matrix()
    : rows(0), cols(0), colStrides(1), operationMethod(SEQUENTIAL)  {
    cout << "Created Empty Matrix" << endl;
}

template <Numeric T>
Matrix<T>::~Matrix() {
    cout << "Deleted Matrix(" << rows << "x" << cols << ")" << endl;
}

template <Numeric T>
Matrix<T>::Matrix(const Matrix<T> &other) : rows(other.rows), cols(other.cols), rowStrides(other.rowStrides), colStrides(other.colStrides), operationMethod(SEQUENTIAL)  {
}


template <Numeric T>
Matrix<T>::Matrix(Matrix<T>&& other) noexcept : rows(other.rows),
                                          cols(other.cols),
                                          data(std::move(other.data)),
                                          rowStrides(other.rowStrides),
                                          colStrides(other.colStrides), operationMethod() {
}


template <Numeric T>
unsigned int Matrix<T>::getRows() const {
    return rows;
}


template <Numeric T>
unsigned int Matrix<T>::getCols() const {
    return cols;
}

template <Numeric T>
unsigned int Matrix<T>::getElementCount() const {
    return rows * cols;
}

template <Numeric T>
void Matrix<T>::printMatrix() const {
    using namespace std;
    cout << "Rows: " << rows << "\nCols: " << cols << "\nTotal Elements: " << getElementCount() << endl;
}


template <Numeric T>
std::vector<T> Matrix<T>::getData() const {
    return this->data;
}

template <Numeric T>
void Matrix<T>::setData(const std::vector<T> &input) {
    this->data = input;
}

template <Numeric T>
std::string Matrix<T>::shapeString() const {
    return  "(" + std::to_string(rows) +  "x" + std::to_string(cols) + ")";
}



template <Numeric T>
Matrix<T> Matrix<T>::transform() const {
    Matrix transform(cols, rows);
    for (int i = 0; i<rows; i++) {
        for (int j = 0; j<cols; j++) {
            transform.data[i * rowStrides + j * colStrides] = data[i * cols + j];
        }
    }
    return transform;
}

template <Numeric T>
Matrix<T> Matrix<T>::operator+(const Matrix<T> &other) const {
    constexpr Add add;
    switch (this->operationMethod) {
        case SEQUENTIAL: {
            auto result = this->operation(other, add);
            if (result.has_value()) {
                return result.value();
            }
            std::rethrow_exception(result.error());
        }

        case PARALLEL: {
            return operation_kernel(*this, other, add);
        }

    }

    throw std::invalid_argument("Operation Method has not been initialized!");
}


template <Numeric T>
void Matrix<T>::toString(const bool print_shape) const {
    for (int i = 0; i < rows; i++) {
        cout << "[";
        for (int j = 0; j < cols; j++) {
            cout << data[i * cols + j] << " ";
        }
        cout << "]" << endl;
    }
    if (print_shape){cout << "(" << rows << "x" << cols << ")" << endl;}
}

template <Numeric T>
std::ostream &operator<<(std::ostream &os, const Matrix<T> &matrix) {
    const unsigned int rows = matrix.getRows();
    const unsigned int cols = matrix.getCols();
    for (int i = 0; i < rows; i++) {
        os << "[ ";
        for (int j = 0; j < cols; j++) {
            os << matrix.getData()[i * cols + j] << " ";
        }
        os << "]" << endl;
    }
    return os;
}

template <Numeric T>
void Matrix<T>::insert(const unsigned int *index, const T value) {
    if (index[ROW] < 0 || index[ROW] >= rows) {
        throw std::out_of_range("Row Index out of range");
    }
    if (index[COL] < 0 || index[COL] >= cols) {
        throw std::out_of_range("Column Index out of range");
    }
    this->data[index[ROW] * cols + index[COL]] = value;
}

template <Numeric T>
void Matrix<T>::insert(const uint32_t index, const T value) {
    if (index < 0 || index >= getElementCount()) {
        throw std::out_of_range("Index out of range");
    }
    this->data[index] = value;
}


template <Numeric T>
expected<Matrix<T>, exception_ptr> Matrix<T>::multiply(const Matrix &other) const {
    if (other.rows != cols) {
        try {
            throw std::invalid_argument("Invalid Shape! multiplying" + shapeString()  + " with " + other.shapeString());
        }catch (...) {
            return std::unexpected(std::current_exception());
        }
    }
    Matrix multiplied(rows, other.cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < other.cols; j++) {
            T sum = 0;
            for (int k = 0; k < cols; k++) {
                // Accumulate A[i][k] * B[k][j]
                sum += data[i * cols + k] * other.data[k * other.cols + j];
            }
            multiplied.data[i * other.cols + j] = sum;
        }
    }

    return multiplied;

}



template <Numeric T>
Matrix<T> Matrix<T>::operator*(const Matrix<T> &other) const {
    constexpr OuterProd op;
    auto result = operation(other, op);
    if (result.has_value()) {
        return result.value();
    }
    std::rethrow_exception(result.error());

}


template <Numeric T>
Matrix<T> Matrix<T>::operator%(const Matrix<T> &other) const {
    auto result = this->multiply(other);
    if (result.has_value()) {
        return result.value();
    }
    std::rethrow_exception(result.error());

}

template <Numeric T>
static Matrix<T> operator+(const Matrix<T> &self, const Matrix<T> &other) {
    constexpr Add add;
    auto result = self.operation(other, add);
    if (result.has_value()) {
        return result.value();
    }
    std::rethrow_exception(result.error());
}


template <Numeric T>
Matrix<T> Matrix<T>::operator-(const Matrix<T> &other) const{
    constexpr Subtract subtract;
    auto result = this->operation(other, subtract);
    if (result.has_value()) {
        return result.value();
    }
    std::rethrow_exception(result.error());
}

template Matrix<float>::Matrix(unsigned int, unsigned int, ProcessingMethod);
template Matrix<float>::Matrix();
template Matrix<float>::~Matrix();
template Matrix<float>::Matrix(const Matrix<float> &);
template Matrix<float>::Matrix(Matrix<float> &&) noexcept;
template unsigned int Matrix<float>::getRows() const;
template unsigned int Matrix<float>::getCols() const;
template unsigned int Matrix<float>::getElementCount() const;
template void Matrix<float>::printMatrix() const;
template std::vector<float> Matrix<float>::getData() const;
template void Matrix<float>::setData(const std::vector<float> &);
template std::string Matrix<float>::shapeString() const;
template Matrix<float> Matrix<float>::transform() const;
template void Matrix<float>::toString(bool) const;
template std::ostream &operator<<(std::ostream &, const Matrix<float> &);
template void Matrix<float>::insert(const unsigned int *, float);
template void Matrix<float>::insert(uint32_t, float);
template std::expected<Matrix<float>, std::exception_ptr> Matrix<float>::multiply(const Matrix<float> &) const;
template Matrix<float> Matrix<float>::operator*(const Matrix<float> &) const;
template Matrix<float> Matrix<float>::operator%(const Matrix<float> &) const;
template Matrix<float> Matrix<float>::operator-(const Matrix<float> &) const;


