#pragma once

#include <memory>
#include "tensor/tensor.h"


namespace Train {
    class LossBase {
        public:
            LossBase() = default;

            LossBase(const LossBase& other) = delete;
            LossBase& operator=(const LossBase& other) = delete;

            LossBase(LossBase&& other) = default;
            LossBase& operator=(LossBase&& other) = default;

            virtual ~LossBase() = default;

            virtual std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor> y, const std::shared_ptr<Tensor> yPred) const = 0;
    };

    class MSELoss final : public LossBase {
        public:
            MSELoss() = default;

            std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor> y, const std::shared_ptr<Tensor> yPred) const override;
    };
}