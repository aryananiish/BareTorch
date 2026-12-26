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
        rightGrad = std::make_shared<Tensor>(upstreamGrad.createDeepCopy());
    } else {
        rightGrad = std::make_shared<Tensor>(parents[1]->getDims().toVector());
        rightGrad->reset(0);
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

std::vector<std::shared_ptr<Tensor>> Graph::SumNode::backward(const Tensor& upstreamGrad) {
    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(parents[0]->getDims().toVector());

    const ftype grad = upstreamGrad.get(0);
    for (tensorSize_t i = 0; i < res->getSize(); i++) {
        res->set(grad, i);
    }
    return {std::move(res)};
}

std::vector<std::shared_ptr<Tensor>> Graph::SumDimNode::backward(const Tensor& upstreamGrad) {
    const std::vector<tensorDim_t> dims = parents[0]->getDims().toVector();
    const tensorDim_t dimSize = dims.size();

    std::shared_ptr<Tensor> res = std::make_shared<Tensor>(dims);

    tensorSize_t outerSize = 1;
    for (tensorSize_t i = 0; i < dim; i++) outerSize *= dims[i];
    tensorSize_t innerSize = 1;
    for (tensorSize_t i = dim + 1; i < dims.size(); i++) innerSize *= dims[i];

    for (tensorSize_t outer = 0; outer < outerSize; outer++) {
        for (tensorSize_t inner = 0; inner < innerSize; inner++) {
            const ftype grad = upstreamGrad.get(outer * innerSize + inner);
            for (tensorSize_t i = 0; i < dimSize; i++) {
                res->set(grad, (outer * dimSize + i) * innerSize + inner);
            }
        }
    }
    return {std::move(res)};
}