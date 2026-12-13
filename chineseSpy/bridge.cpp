#include <pybind11/pybind11.h>
#include <pybind11/operators.h>

#include <utility>
#include "Matrix.hpp"

namespace py = pybind11;

PYBIND11_MODULE(MethCZ, m)
{
    m.doc() = "MorphNet C++ computational backend";

    py::class_<Matrix>(m, "CZM")
        .def(py::init<int, int>())
        .def(py::self +py::self)
        .def(float() + py::self)
        .def(py::self * py::self)
        .def(float() * py::self)
        .def(py::self - py::self)
        .def(float() * py::self)
        .def(py::self % py::self)
        .def_property_readonly("rows", &Matrix::getRows)
        .def_property_readonly("cols", &Matrix::getCols)
        .def_property_readonly("element#", &Matrix::getElementCount)
        .def("transform",
            &Matrix::transform)
        .def("__str__", [](const Matrix &m) {
            std::ostringstream oss;
            oss << m;
            return oss.str();
        })
        .def("shape", [](Matrix &m) {
            return  m.shapeString();
        })
        .def_static("dot",
            [] (const Matrix &a, const Matrix &b) {
               return  Matrix::dot<float>(a, b);
            },
            py::arg("mat_a"),
            py::arg("mat_b"))
        .def("dot",
            [](Matrix &a, Matrix b) {
                return a.dot<float>(std::move(b));
            })
        .def("set_value",
            [](Matrix &m, unsigned int x, unsigned int y, float value) {
                m.insert(y* m.getCols() * x, value);
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("value"))
        .def("of", [](Matrix &m, float nums []) {
            m.of(nums);
        }, py::arg("values"));



}