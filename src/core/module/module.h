#pragma once

#include <memory>
#include <vector>
#include "tensor/tensor.h"


namespace Module {
    class ModuleBase {
        public:
            ModuleBase() = default;

            ModuleBase(const ModuleBase& other) = delete;
            ModuleBase& operator=(const ModuleBase& other) = delete;

            ModuleBase(ModuleBase&& other) = default;
            ModuleBase& operator=(ModuleBase&& other) = default;

            virtual ~ModuleBase() noexcept = default;

            virtual Tensor operator()(const Tensor& tensor) const = 0;
            virtual std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor>& tensor) const = 0;
            virtual std::vector<std::shared_ptr<Tensor>> params() const { return {}; };
    };
}