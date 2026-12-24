#include "activation.h"


std::vector<std::shared_ptr<Tensor>> Graph::ReLUNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(upstreamGrad.getDims().toVector());

    constexpr ftype zero = 0;
    const std::shared_ptr<Tensor>& parent = parents[0];
    for (tensorSize_t i = 0; i < parent->getSize(); i++) {
        res->set(parent->get(i) > zero ? upstreamGrad.get(i) : zero, i);
    }
    return {std::move(res)};
}

std::vector<std::shared_ptr<Tensor>> Graph::SigmoidNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(upstreamGrad.getDims().toVector());

    // using sigmoid result to directly calculate gradients
    for (tensorSize_t i = 0; i < sigmoid->getSize(); i++) {
        const ftype s = sigmoid->get(i);
        res->set((s * (1 - s)) * upstreamGrad.get(i), i);
    }
    return {std::move(res)};
}

std::vector<std::shared_ptr<Tensor>> Graph::SoftmaxNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(upstreamGrad.getDims().toVector());

    const tensorDim_t stride = softmax->getDims()[-1];
    for (tensorSize_t i = 0; i < softmax->getSize(); i+=stride) {
        ftype dotProduct = 0;
        for (tensorSize_t j = 0; j < stride; j++) {
            dotProduct += softmax->get(i + j) * upstreamGrad.get(i + j);
        }

        for (tensorSize_t j = 0; j < stride; j++) {
            res->set(softmax->get(i + j) * (upstreamGrad.get(i + j) - dotProduct), i + j);
        }
    }
    return {std::move(res)};
}