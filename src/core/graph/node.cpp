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
    std::shared_ptr<Tensor> leftGrad = std::make_shared<Tensor>(upstreamGrad.createDeepCopy());
    std::shared_ptr<Tensor> rightGrad;
    if (!broadcasted) {
        std::shared_ptr<Tensor> rightGrad = std::make_shared<Tensor>(upstreamGrad.createDeepCopy());
    } else {
        std::shared_ptr<Tensor> rightGrad = std::make_shared<Tensor>(parents[1]->getDims().toVector());
        tensorSize_t stride = rightGrad->getSize();
        for (tensorSize_t offset = 0; offset < upstreamGrad.getSize(); offset+=stride) {
            for (tensorSize_t i = 0; i < stride; i++) {
                rightGrad->set(rightGrad->get(i) + upstreamGrad.get(offset + i), i);
            }
        }
    }
    return {std::move(leftGrad), std::move(rightGrad)};
}

std::vector<std::shared_ptr<Tensor>> Graph::SubNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> leftGrad = std::make_shared<Tensor>(upstreamGrad.createDeepCopy());
    std::shared_ptr<Tensor> rightGrad;
    if (!broadcasted) {
        rightGrad = std::make_shared<Tensor>(-1 * upstreamGrad);
    } else {
        rightGrad = std::make_shared<Tensor>(parents[1]->getDims().toVector());
        rightGrad->reset(0);
        tensorSize_t stride = rightGrad->getSize();
        for (tensorSize_t offset = 0; offset < upstreamGrad.getSize(); offset+=stride) {
            for (tensorSize_t i = 0; i < stride; i++) {
                rightGrad->set(rightGrad->get(i) - upstreamGrad.get(offset + i), i);
            }
        }
    }
    return {std::move(leftGrad), std::move(rightGrad)};
}

std::vector<std::shared_ptr<Tensor>> Graph::ElemMulNode::backward(const Tensor& upstreamGrad) {
    return {
        std::make_shared<Tensor>(upstreamGrad * (*parents[1])),
        std::make_shared<Tensor>(upstreamGrad * (*parents[0]))
    };
}

std::vector<std::shared_ptr<Tensor>> Graph::MatMulNode::backward(const Tensor& upstreamGrad) {
    return {
        std::make_shared<Tensor>(upstreamGrad.matMul(parents[1]->transpose())),
        std::make_shared<Tensor>(parents[0]->transpose().matMul(upstreamGrad))
    };
}