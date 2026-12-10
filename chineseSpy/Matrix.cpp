//
// Created by clementzhao on 22/11/2026.
//

#include "Matrix.hpp"
#include "Matrix.tpp"

#include <iostream>
#include <expected>
#include <functional>
#include <pybind11/pybind11.h>


using namespace std;
Matrix::Matrix(const unsigned int rows, const unsigned int cols, OperationMethod operationMethod)
    : rows(rows), cols(cols), data(rows * cols, 0.0f), rowStrides(cols), colStrides(1), operationMethod(operationMethod) {
    cout << "Created Matrix(" << rows << "x" << cols << ")" << endl;
}
Matrix::Matrix()
    : rows(0), cols(0), rowStrides(0), colStrides(1), operationMethod(SEQUENTIAL)  {
    cout << "Created Empty Matrix" << endl;
}

Matrix::~Matrix() {
    cout << "Deleted Matrix(" << rows << "x" << cols << ")" << endl;
}

Matrix::Matrix(const Matrix &other) : rows(other.rows), cols(other.cols), rowStrides(other.rowStrides), colStrides(other.colStrides), operationMethod(SEQUENTIAL)  {
}


Matrix::Matrix(Matrix&& other) noexcept : rows(other.rows),
                                          cols(other.cols),
                                          data(std::move(other.data)),
                                          rowStrides(other.rowStrides),
                                          colStrides(other.colStrides), operationMethod() {
}


unsigned int Matrix::getRows() const {
    return rows;
}


unsigned int Matrix::getCols() const {
    return cols;
}

unsigned int Matrix::getElementCount() const {
    return rows * cols;
}

void Matrix::printMatrix() const {
    using namespace std;
    cout << "Rows: " << rows << "\nCols: " << cols << "\nTotal Elements: " << getElementCount() << endl;
}


std::vector<float> Matrix::getData() const {
    return this->data;
}

void Matrix::setData(const std::vector<float> &input) {
    this->data = input;
}

std::string Matrix::shapeString() const {
    return  "(" + std::to_string(rows) +  "x" + std::to_string(cols) + ")";
}



Matrix Matrix::transform() const {
    Matrix transform(cols, rows);
    for (int i = 0; i<rows; i++) {
        for (int j = 0; j<cols; j++) {
            transform.data[i * rowStrides + j * colStrides] = data[i * cols + j];
        }
    }
    return transform;
}

Matrix Matrix::operator+(const Matrix &other) const {
    constexpr Add add;
    switch (this->operationMethod) {
        case SEQUENTIAL: {
            auto result = this->operation(other, add);
            if (result.has_value()) {
                return result.value();
            }
            throw std::invalid_argument(result.error());
        }

        case PARALLEL: {
            return operation_kernel(*this, other);
        }

    }

    throw std::invalid_argument("Operation Method has not been initialized!");
}

void Matrix::toString(const bool print_shape) const {
    for (int i = 0; i < rows; i++) {
        cout << "[";
        for (int j = 0; j < cols; j++) {
            cout << data[i * cols + j] << " ";
        }
        cout << "]" << endl;
    }
    if (print_shape){cout << "(" << rows << "x" << cols << ")" << endl;}
}

std::ostream &operator<<(std::ostream &os, const Matrix &matrix) {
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

void Matrix::insert(const unsigned int *index, const float value) {
    if (index[ROW] < 0 || index[ROW] >= rows) {
        throw std::out_of_range("Row Index out of range");
    }
    if (index[COL] < 0 || index[COL] >= cols) {
        throw std::out_of_range("Column Index out of range");
    }
    this->data[index[ROW] * cols + index[COL]] = value;
}

void Matrix::insert(const uint32_t index, const float value) {
    if (index < 0 || index >= getElementCount()) {
        throw std::out_of_range("Index out of range");
    }
    this->data[index] = value;
}


expected<Matrix, std::string> Matrix::multiply(const Matrix &other) const {
    if (other.rows != cols) {
        std::string error_msg("Invalid Shape! multiplying" + shapeString()  + " with " + other.shapeString());
        // throw std::invalid_argument("Matrix multiply only supports the same dimension");
        return std::unexpected(error_msg);
    }
    Matrix multiplied(rows, other.cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < other.cols; j++) {
            float sum = 0;
            for (int k = 0; k < cols; k++) {
                // Accumulate A[i][k] * B[k][j]
                sum += data[i * cols + k] * other.data[k * other.cols + j];
            }
            multiplied.data[i * other.cols + j] = sum;
        }
    }

    return multiplied;

}

Matrix Matrix::Hadamard(const Matrix &other) const {


    constexpr OuterProd op;
    auto result = operation(other, op);
    if (result.has_value()) {
        return result.value();
    }
    throw std::invalid_argument(result.error());

}


static expected<Matrix, std::string> operator*(const Matrix &self, const Matrix &other) {
    auto result = self.multiply(other);
    if (result.has_value()) {
        return result.value();
    }
    return std::unexpected(result.error());

}

static expected<Matrix, std::string> operator+(const Matrix &self, const Matrix &other) {
    constexpr Add add;
    auto result = self.operation(other, add);
    if (result.has_value()) {
        return result.value();
    }
    return std::unexpected(result.error());
}


static expected<Matrix, std::string> operator-(const Matrix &self, const Matrix &other) {
    const Subtract subtract;
    auto result = self.operation(other, subtract);
    if (result.has_value()) {
        return result.value();
    }
    return std::unexpected(result.error());
}


