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
