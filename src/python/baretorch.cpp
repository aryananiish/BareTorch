#include "tensor/tensor.h"
#include "tensor/params.h"
#include "graph/graph.h"

#include <boost/python.hpp>
#include <boost/python/object.hpp>
#include <boost/python/return_internal_reference.hpp>


namespace bp = boost::python;

#define WRAP_GRAPH_TENSOR(method) \
    +[](const Tensor& self, const Tensor& other) -> std::shared_ptr<Tensor> { \
        return method(self.getSharedPtr(), other.getSharedPtr()); \
    }

#define WRAP_GRAPH_SCALAR(method) \
    +[](const Tensor& self, ftype scalar) -> std::shared_ptr<Tensor> { \
        return method(self.getSharedPtr(), scalar); \
    }

#define WRAP_GRAPH_SCALAR_REV(method) \
    +[](const Tensor& self, ftype scalar) ->std::shared_ptr<Tensor> { \
        return method(scalar, self.getSharedPtr()); \
    }

BOOST_PYTHON_MODULE(baretorch) {
    bp::class_<Tensor, std::shared_ptr<Tensor>, boost::noncopyable>("Tensor", bp::no_init)
        .def("__init__", bp::make_constructor(
            +[](const bp::object& iterable, bool requiresGrad) {
                // auto due to function / variable ambiguity
                auto dims = std::vector<tensorDim_t> (
                    bp::stl_input_iterator<tensorDim_t>(iterable),
                    bp::stl_input_iterator<tensorDim_t>()
                );
                return std::make_shared<Tensor>(dims, requiresGrad);
            },
            bp::default_call_policies(),
            (bp::arg("dims"), bp::arg("requires_grad") = false) 
        ))
        .add_property("dims", bp::make_function(&Tensor::getDims, bp::return_internal_reference<>()))
        .add_property("grad", &Tensor::getGrad)
        .add_property("requires_grad", &Tensor::getRequiresGrad, &Tensor::setRequiresGrad)
        .add_property("size", &Tensor::getSize)
        .def("backward", &Tensor::backward)
        .def("get", &Tensor::get)
        .def("set", &Tensor::set)
        .def("reset", &Tensor::reset)
        .def("transpose",
            +[](const Tensor&self, int i, int j) {
                return std::make_shared<Tensor>(self.transpose(i, j));
            },
            (bp::arg("i") = -1, bp::arg("j") = -2)
        )
        .def("__add__", WRAP_GRAPH_TENSOR(Graph::add))
        .def("__add__", WRAP_GRAPH_SCALAR(Graph::add))
        .def("__radd__", WRAP_GRAPH_SCALAR_REV(Graph::add))
        .def("__sub__", WRAP_GRAPH_TENSOR(Graph::sub))
        .def("__sub__", WRAP_GRAPH_SCALAR(Graph::sub))
        .def("__rsub__", WRAP_GRAPH_SCALAR_REV(Graph::sub))
        .def("__mul__", WRAP_GRAPH_TENSOR(Graph::mul))
        .def("__mul__", WRAP_GRAPH_SCALAR(Graph::mul))
        .def("__rmul__", WRAP_GRAPH_SCALAR_REV(Graph::mul))
        .def("__truediv__", WRAP_GRAPH_SCALAR(Graph::div))
        .def("__matmul__", WRAP_GRAPH_TENSOR(Graph::matMul));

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