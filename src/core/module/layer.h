#pragma once

#include "module.h"


namespace Module {
    class FeedForward final : public ModuleBase {
        private:
            bool useBias = true;
            std::shared_ptr<Tensor> weights = nullptr;
            std::shared_ptr<Tensor> bias = nullptr;

        public:
            FeedForward(tensorDim_t inSize, tensorDim_t outSize, bool useBias = true);

            Tensor operator()(const Tensor& tensor) const override;
            std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor>& tensor) const override;

            std::vector<std::shared_ptr<Tensor>> params() const override {
                if (useBias) return {weights, bias};
                else return {weights};
            }

            std::shared_ptr<Tensor> getWeights() const noexcept { return weights; }
            std::shared_ptr<Tensor> getBias() const noexcept { return bias; }
    };
}