#include "tensor/tensor.h"
#include "tensor/params.h"

#include <boost/python.hpp>
#include <boost/python/object.hpp>
#include <boost/python/return_internal_reference.hpp>


namespace bp = boost::python;

#define WRAP_TENSOR_METHOD(method) \
    +[](const Tensor& self, const Tensor& other) -> std::shared_ptr<Tensor> { \
        return std::make_shared<Tensor>(self.method(other)); \
    }

#define WRAP_SCALAR(method, type) \
    +[](const Tensor& self, type scalar) -> std::shared_ptr<Tensor> { \
        return std::make_shared<Tensor>(self.method(scalar)); \
    }

#define WRAP_SCALAR_REVERSE(method, type) \
    +[](const Tensor& self, type scalar) -> std::shared_ptr<Tensor> { \
        return std::make_shared<Tensor>(scalar method self); \
    }

BOOST_PYTHON_MODULE(baretorch) {
    bp::class_<Tensor, std::shared_ptr<Tensor>, boost::noncopyable>("Tensor", bp::no_init)
        .def("__init__", bp::make_constructor(
            +[](const bp::object& iterable) {
                // auto due to function / variable ambiguity
                auto dims = std::vector<tensorDim_t> (
                    bp::stl_input_iterator<tensorDim_t>(iterable),
                    bp::stl_input_iterator<tensorDim_t>()
                );
                return std::make_shared<Tensor>(dims);
            }
        ))
        .add_property("dims", bp::make_function(&Tensor::getDims, bp::return_internal_reference<>()))
        .def("__add__", WRAP_TENSOR_METHOD(operator+))
        .def("__add__", WRAP_SCALAR(operator+, ftype))
        .def("__radd__", WRAP_SCALAR_REVERSE(+, ftype))
        .def("__mul__", WRAP_TENSOR_METHOD(operator*))
        .def("__mul__", WRAP_SCALAR(operator*, ftype))
        .def("__rmul__", WRAP_SCALAR_REVERSE(*, ftype));

    bp::class_<Dimension>("Dimension", bp::no_init)
        .def("__init__", bp::make_constructor(
            +[](const bp::object& iterable) -> Dimension* {
                // auto due to function / variable ambiguity
                auto dims = std::vector<tensorDim_t> (
                    bp::stl_input_iterator<tensorDim_t>(iterable),
                    bp::stl_input_iterator<tensorDim_t>() // end iterator
                );
                return new Dimension(dims);
            }
        ))
        .def("__len__", &Dimension::nDim)
        .def("__getitem__", &Dimension::get)
        .add_property("size", &Dimension::getSize);
}