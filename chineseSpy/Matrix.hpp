
#pragma once

#include <vector>
#include <expected>
#include <string>
#include <concepts>


template<typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

class Matrix {
private:
    int rows;
    int cols;
    std::vector<float> data;
    int rowStrides;
    int colStrides;
public:
    Matrix(int rows, int cols);
    Matrix();
    ~Matrix();
    Matrix(const Matrix& other); // Copy constructor
    Matrix(Matrix&& other) noexcept;      // Move constructor


    [[nodiscard]] int getRows() const;

    [[nodiscard]] int getCols() const;

    [[nodiscard]] int getElementCount() const;

    void printMatrix() const;

    [[nodiscard]] std::string shapeString() const;

    [[nodiscard]] Matrix transform() const;

    Matrix operator+(const Matrix &other) const;


    std::expected<Matrix, std::string> multiply(const Matrix &other) const;

    Matrix Hadamard(const Matrix &other) const;

    template<class Operation>
    std::expected<Matrix, std::string> operation(const Matrix &other, Operation operation) const;

    template<Numeric T>
    Matrix Hadamard(T number) const;


    template<class T, class Operation>
    std::expected<Matrix, std::string> operation(T num, Operation operation) const;


};
