#include <pybind11/pybind11.h>
#include <pybind11/operators.h>

#include <utility>
#include "Matrix.hpp"

namespace py = pybind11;



template <Numeric T>
void bind_matrix(py::module_& m, const char *name) {
    using M = Matrix<T>;

    py::class_<M> cls(m, name);
    cls
        .def(py::init<unsigned int, unsigned int, ProcessingMethod>(),
            py::arg("rows"),
            py::arg("cols"),
            py::arg("method") = PARALLEL)
        .def(py::init<unsigned int, unsigned int, T*, ProcessingMethod>(),
            py::arg("rows"),
            py::arg("cols"),
            py::arg("data"),
            py::arg("method") = PARALLEL)
        .def(py::self +py::self)
        .def(M() + py::self)
        .def(py::self * py::self)
        .def(M() * py::self)
        .def(py::self - py::self)
        .def(M() * py::self)
        .def(py::self % py::self)
        .def_property_readonly("rows", &M::getRows)
        .def_property_readonly("cols", &M::getCols)
        .def_property_readonly("element#", &M::getElementCount)
        .def("transform",
            &M::transform)
        .def("__str__", [](const M &m) {
            std::ostringstream oss;
            oss << m;
            return oss.str();
        })
        .def("shape", [](const M &m) {
            return  m.shapeString();
        })
        .def_static("dot_static",
            [] (const M &a, const M &b) {
               return  M::dot(a, b);
            },
            py::arg("mat_a"),
            py::arg("mat_b"))
        .def("dot",
            [](M &a, const M &b) {
                return a.dot(b);
            })
        .def("mean", [](M &mat) {
            return mat.mean();
        })
        .def("mean", [](M &mat, int axis) {
            return mat.mean(axis);
        },
        py::arg("axis"))
        .def("sum", [](M &mat) {
            return mat.sum();
        })
        .def("set_value",
            [](M &m, unsigned int x, unsigned int y, const T& value) {

                m.insert(y* m.getCols() * x, value);
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("value"))
        .def("of", [](M &m, T nums []) {
            m.of(nums);
        }, py::arg("values"));

}
// using MatrixD = Matrix<double>;
// using MatrixF = Matrix<float>;
// using MatrixI = Matrix<int>;

PYBIND11_MODULE(backend, M)
{
    M.doc() = "MorphNet C++ computational backend";

    bind_matrix<double>(M, "MatrixD");
    bind_matrix<float>(M, "MatrixF");
    bind_matrix<int>(M, "MatrixI");

}
