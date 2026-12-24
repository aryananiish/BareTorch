#pragma once

#include "node.h"


namespace Graph {
    class ReLUNode final : public GraphNode {
        public:
            explicit ReLUNode(std::shared_ptr<Tensor> parent) : GraphNode({std::move(parent)}) {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class SigmoidNode final : public GraphNode {
        private:
            std::shared_ptr<const Tensor> sigmoid;

        public:
            explicit SigmoidNode(std::shared_ptr<Tensor> parent, std::shared_ptr<Tensor> sigmoid) : GraphNode({std::move(parent)}), sigmoid{std::move(sigmoid)} {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class SoftmaxNode final : public GraphNode {
        private:
            std::shared_ptr<const Tensor> softmax;

        public:
            explicit SoftmaxNode(std::shared_ptr<Tensor> parent, std::shared_ptr<Tensor> softmax) : GraphNode({std::move(parent)}), softmax{std::move(softmax)} {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };
}
