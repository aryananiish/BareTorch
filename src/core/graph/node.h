#pragma once

#include "tensor/tensor.h"


namespace Graph {
    class GraphNode {
        protected:
            std::vector<std::shared_ptr<Tensor>> parents;
            // only copy during constructor and move to member
            explicit GraphNode(std::vector<std::shared_ptr<Tensor>> parents) : parents{std::move(parents)} {};
            
        public:
            GraphNode(const GraphNode& other) = delete;
            GraphNode& operator=(const GraphNode& other) = delete;

            GraphNode(GraphNode&& other) = default;
            GraphNode& operator=(GraphNode&& other) = default;

            virtual ~GraphNode() noexcept = default;

            virtual std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) = 0;

            const std::vector<std::shared_ptr<Tensor>>& getParents() const noexcept {
                return parents;
            }
    };

    class ScalarAddNode final : public GraphNode {
        public:
            explicit ScalarAddNode(std::shared_ptr<Tensor> tensor) : GraphNode({std::move(tensor)}) {};
            
            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class ScalarMulNode final : public GraphNode {
        private:
            const ftype scalar;
        
        public:
            explicit ScalarMulNode(std::shared_ptr<Tensor> tensor, ftype scalar) : GraphNode({std::move(tensor)}), scalar{scalar} {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class AddNode final : public GraphNode {
        private:
            bool broadcasted;

        public:
            explicit AddNode(std::shared_ptr<Tensor> left, std::shared_ptr<Tensor> right) : GraphNode({std::move(left), std::move(right)}) {
                broadcasted = (parents[0]->getDims().toVector() != parents[1]->getDims().toVector());
            };

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class SubNode final : public GraphNode {
        private:
            bool broadcasted;

        public:
            explicit SubNode(std::shared_ptr<Tensor> left, std::shared_ptr<Tensor> right) : GraphNode({std::move(left), std::move(right)}) {
                broadcasted = (parents[0]->getDims().toVector() != parents[1]->getDims().toVector());
            };

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class ElemMulNode final : public GraphNode {
        public:
            explicit ElemMulNode(std::shared_ptr<Tensor> left, std::shared_ptr<Tensor> right) : GraphNode({std::move(left), std::move(right)}) {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class MatMulNode final : public GraphNode {
        public:
            explicit MatMulNode(std::shared_ptr<Tensor> left, std::shared_ptr<Tensor> right) : GraphNode({std::move(left), std::move(right)}) {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class SumNode final : public GraphNode {
        public:
            explicit SumNode(std::shared_ptr<Tensor> tensor) : GraphNode({std::move(tensor)}) {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };

    class SumDimNode final : public GraphNode {
        private:
            int dim;

        public:
            explicit SumDimNode(std::shared_ptr<Tensor> tensor, int dim) : GraphNode({std::move(tensor)}), dim{dim} {};

            std::vector<std::shared_ptr<Tensor>> backward(const Tensor& upstreamGrad) override;
    };
}