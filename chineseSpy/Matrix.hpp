
#pragma once

#include <vector>
#include <expected>
#include <string>
#include <concepts>
#include <cstdint>


template<typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

typedef enum {
    SEQUENTIAL,
    PARALLEL
}OperationMethod;

class Matrix {
private:
    unsigned int rows;
    unsigned int cols;
    std::vector<float> data;
    unsigned int rowStrides{};
    int colStrides{};
    OperationMethod operationMethod;


public:
    // Matrix(unsigned int rows, unsigned int cols);

    Matrix(unsigned int rows, unsigned int cols, OperationMethod operationMethod = PARALLEL);

    Matrix();
    ~Matrix();
    Matrix(const Matrix& other); // Copy constructor

    Matrix(Matrix&& other) noexcept;      // Move constructor

    static constexpr int ROW = 0;
    static constexpr int COL = 1;

    [[nodiscard]] unsigned int getRows() const;

    [[nodiscard]] unsigned int getCols() const;

    [[nodiscard]] unsigned int getElementCount() const;

    Matrix multiply_kernel(const Matrix &a, const Matrix &b) const;

    Matrix operation_kernel(const Matrix &a, const Matrix &b) const;

    void printMatrix() const;

    [[nodiscard]] std::vector<float> getData() const;
    void setData(const std::vector<float>& input);

    [[nodiscard]] std::string shapeString() const;

    [[nodiscard]] Matrix transform() const;

    Matrix operator+(const Matrix &other) const;
    void toString(bool print_shape = false) const;

    void insert(const unsigned int *index, float value);
    void insert(uint32_t index, float value);

    std::expected<Matrix, std::string> multiply(const Matrix &other) const;

    [[nodiscard]] Matrix Hadamard(const Matrix &other) const;

    template<Numeric T, class Operation>
    Matrix operation(T num, Operation operation) const;


    template<Numeric T>
    Matrix(unsigned int rows, unsigned int cols,T *data, OperationMethod operationMethod = PARALLEL );

    template<class Operation>
    std::expected<Matrix, std::string> operation(const Matrix &other, Operation operation) const;

    template<Numeric T>
    void of(const T *matrix);



    template<Numeric T, class Operation>
    std::expected<Matrix, std::string> operation(T num, Operation operation);

    template<Numeric T>
    Matrix Hadamard(T number) const;
};

std::ostream &operator<<(std::ostream &os, const Matrix &matrix);

// #include "Matrix.tpp"
