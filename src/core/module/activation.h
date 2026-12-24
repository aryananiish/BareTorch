#pragma once

#include "module.h"


namespace Module {
    class ReLU final : public ModuleBase {
        public:
            ReLU() = default;

            Tensor operator()(const Tensor& tensor) const override;
            std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor>& tensor) const override;
    };

    class Sigmoid final : public ModuleBase {
        public:
            Sigmoid() = default;

            Tensor operator()(const Tensor& tensor) const override;
            std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor>& tensor) const override;
    };

    class Softmax final : public ModuleBase {
        public:
            Softmax() = default;

            Tensor operator()(const Tensor& tensor) const override;
            std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor>& tensor) const override;
    };
}
