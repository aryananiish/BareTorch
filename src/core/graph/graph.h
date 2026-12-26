#pragma once

#include "tensor/tensor.h"


namespace Graph {
    std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor> tensor, ftype scalar);
    std::shared_ptr<Tensor> add(ftype scalar, const std::shared_ptr<Tensor>);
    std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right);

    std::shared_ptr<Tensor> sub(const std::shared_ptr<Tensor> tensor, ftype scalar);
    std::shared_ptr<Tensor> sub(ftype scalar, const std::shared_ptr<Tensor>);
    std::shared_ptr<Tensor> sub(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right);

    std::shared_ptr<Tensor> matMul(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right);

    std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor> tensor, ftype scalar);
    std::shared_ptr<Tensor> mul(ftype scalar, const std::shared_ptr<Tensor>);
    std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor> left, const std::shared_ptr<Tensor> right);

    std::shared_ptr<Tensor> div(const std::shared_ptr<Tensor> tensor, ftype scalar);

    std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> tensor);
    std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> tensor, int dim, bool keepDim = false);
};
