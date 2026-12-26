#include "graph.h"
#include "node.h"
#include "tensor/tensor.h"


std::shared_ptr<Tensor> Graph::add(const std::shared_ptr<Tensor> tensor, ftype scalar) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*tensor) + scalar);
    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ScalarAddNode>(tensor));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::add(ftype scalar, const std::shared_ptr<Tensor> tensor) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*tensor) + scalar);
    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ScalarAddNode>(tensor));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::add(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*left) + (*right));
    if (left->getRequiresGrad() || right->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::AddNode>(left, right));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::sub(const std::shared_ptr<Tensor> tensor, ftype scalar) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*tensor) - scalar);
    if (tensor->getRequiresGrad()) {
        // derivative is 1
        res->setGraphNode(std::make_shared<Graph::ScalarAddNode>(tensor));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::sub(ftype scalar, const std::shared_ptr<Tensor> tensor) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(scalar - (*tensor));
    if (tensor->getRequiresGrad()) {
        // derivative is -1
        res->setGraphNode(std::make_shared<Graph::ScalarMulNode>(tensor, -1));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::sub(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*left) - (*right));
    if (left->getRequiresGrad() || right->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::SubNode>(left, right));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::matMul(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(left->matMul(*right));
    if (left->getRequiresGrad() || right->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::MatMulNode>(left, right));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::mul(const std::shared_ptr<Tensor> tensor, ftype scalar) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*tensor) * scalar);
    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ScalarMulNode>(tensor, scalar));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::mul(ftype scalar, const std::shared_ptr<Tensor> tensor) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*tensor) * scalar);
    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ScalarMulNode>(tensor, scalar));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::mul(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*left) * (*right));
    if (left->getRequiresGrad() || right->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ElemMulNode>(left, right));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::div(const std::shared_ptr<Tensor> tensor, ftype scalar) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*tensor) / scalar);
    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ScalarMulNode>(tensor, 1 / scalar));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::sum(const std::shared_ptr<Tensor> tensor) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(std::vector<tensorDim_t>{1});
    res->reset(0);

    for (tensorSize_t i = 0; i < tensor->getSize(); i++) {
        res->set(res->get(0) + tensor->get(i), 0);
    }
    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::SumNode>(tensor));
    }
    return res;
}

std::shared_ptr<Tensor> Graph::sum(const std::shared_ptr<Tensor> tensor, int dim, bool keepDim) {
    std::vector<tensorDim_t> dims = tensor->getDims().toVector();
    if (dim < 0) dim += dims.size();

    const tensorDim_t dimSize = dims[dim];
    tensorSize_t outerSize = 1;
    for (tensorSize_t i = 0; i < dim; i++) outerSize *= dims[i];
    tensorSize_t innerSize = 1;
    for (tensorSize_t i = dim + 1; i < dims.size(); i++) innerSize *= dims[i];

    if (keepDim) dims[dim] = 1;
    else dims.erase(dims.begin() + dim);
    if (dims.empty()) dims.push_back(1);

    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(dims);
    
    // outer = 0:
    // j = 0:  [ a00, a01, a02, a03 ]   <- inner = 0, 1, 2, 3
    // j = 1:  [ a10, a11, a12, a13 ]
    // j = 2:  [ a20, a21, a22, a23 ]

    // outer = 1:
    // j = 0:  [ b00, b01, b02, b03 ]
    // j = 1:  [ b10, b11, b12, b13 ]
    // j = 2:  [ b20, b21, b22, b23 ]
    for (tensorSize_t outer = 0; outer < outerSize; outer++) {
        for (tensorSize_t inner = 0; inner < innerSize; inner++) {
            ftype rowSum = 0;
            for (tensorSize_t i = 0; i < dimSize; i++) {
                rowSum += tensor->get((outer * dimSize + i) * innerSize + inner);
            }
            res->set(rowSum, outer * innerSize + inner);
        }
    }

    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::SumDimNode>(tensor, dim));
    }
    return res;
}