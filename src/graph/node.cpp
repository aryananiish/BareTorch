#include "node.h"


std::vector<std::shared_ptr<Tensor>> Graph::ScalarAddNode::backward(const Tensor& upstreamGrad) {
    return {std::make_shared<Tensor>(upstreamGrad.createDeepCopy())};
}

std::vector<std::shared_ptr<Tensor>> Graph::ScalarMulNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(upstreamGrad.createDeepCopy());
    for (tensorSize_t i = 0; i < res->getSize(); i++) {
        res->set(res->get(i) * scalar, i);
    }
    return {std::move(res)};
}

std::vector<std::shared_ptr<Tensor>> Graph::AddNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> grad = std::make_shared<Tensor>(upstreamGrad.createDeepCopy());
    return {grad, std::move(grad)};
}

std::vector<std::shared_ptr<Tensor>> Graph::MatMulNode::backward(const Tensor& upstreamGrad) {
    return {
        std::make_shared<Tensor>(upstreamGrad.matMul(parents[1]->transpose())),
        std::make_shared<Tensor>(parents[0]->transpose().matMul(upstreamGrad))
    };
}