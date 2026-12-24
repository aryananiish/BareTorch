#include <cmath>

#include "activation.h"
#include "graph/activation.h"


Tensor Module::ReLU::operator()(const Tensor& tensor) const {
    tensor.makeContiguous();
    Tensor res = tensor.createDeepCopy();

    constexpr ftype zero = 0;
    for (tensorSize_t i = 0; i < tensor.getSize(); i++) {
        if (tensor.get(i) < zero) {
            res.set(0, i);
        }
    }
    return res;
}

std::shared_ptr<Tensor> Module::ReLU::operator()(const std::shared_ptr<Tensor>& tensor) const {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*this)(*tensor));

    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::ReLUNode>(tensor));
    }
    return res;
}

Tensor Module::Sigmoid::operator()(const Tensor& tensor) const {
    tensor.makeContiguous();
    Tensor res(tensor.getDims().toVector());

    constexpr ftype one = 1;
    for (tensorSize_t i = 0; i < tensor.getSize(); i++) {
        ftype x = tensor.get(i);
        if (x >= 0) {
            res.set(one / (one + std::exp(-x)), i);
        } else {
            const ftype e = std::exp(x);
            res.set(e / (one + e), i);
        }
    }
    return res;
}

std::shared_ptr<Tensor> Module::Sigmoid::operator()(const std::shared_ptr<Tensor>& tensor) const {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*this)(*tensor));

    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::SigmoidNode>(tensor, res));
    }
    return res;
}

Tensor Module::Softmax::operator()(const Tensor& tensor) const {
    // since we are working with strides
    tensor.makeContiguous();
    Tensor res(tensor.getDims().toVector());

    const tensorDim_t stride = tensor.getDims()[-1];
    for (tensorSize_t i = 0; i < tensor.getSize(); i+=stride) {
        // cuz its christmas lol
        ftype xMax = tensor.get(i);
        for (tensorSize_t j = 1; j < stride; j++) {
            const ftype value = tensor.get(i + j);
            if (value > xMax) xMax = value;
        }

        ftype xSum = 0;
        for (tensorSize_t j = 0; j < stride; j++) {
            const ftype e = std::exp(tensor.get(i + j) - xMax);
            res.set(e, i + j);
            xSum += e;
        }

        for (tensorSize_t j = 0; j < stride; j++) {
            res.set(res.get(i + j) / xSum, i + j);
        }
    }
    return res;
}

std::shared_ptr<Tensor> Module::Softmax::operator()(const std::shared_ptr<Tensor>& tensor) const {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>((*this)(*tensor));

    if (tensor->getRequiresGrad()) {
        res->setGraphNode(std::make_shared<Graph::SoftmaxNode>(tensor, res));
    }
    return res;
}