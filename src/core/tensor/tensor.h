#pragma once

#include <memory>
#include <cstdlib>

#include "params.h"
#include "dimension.h"


namespace Graph {
    class GraphNode;
}

class Tensor final : public std::enable_shared_from_this<Tensor> {
    private:
        class tensorValues_t final {
            private:
                tensorSize_t size = 0;
                ftype *values = nullptr;

            public:
                explicit tensorValues_t() = default;

                tensorValues_t(const tensorValues_t& other) = delete;
                tensorValues_t& operator=(const tensorValues_t& other) = delete;

                tensorValues_t(tensorValues_t&& other) noexcept : size{other.size}, values{other.values} {
                    other.size = 0;
                    other.values = nullptr;
                };
                tensorValues_t& operator=(tensorValues_t&& other) noexcept {
                    if (this == &other) return *this;
                    if (values) std::free(values);
                    
                    size = other.size;
                    values = other.values;
                    other.size = 0;
                    other.values = nullptr;
                    return *this;
                };

                ~tensorValues_t() noexcept {
                    if (values) std::free(values);
                };

                ftype& operator[](tensorSize_t idx) {
                    return values[idx];
                }

                void resize(const tensorSize_t size) {
                    if (values) std::free(values);

                    this->size = size;
                    values = static_cast<ftype*>(std::malloc(this->size * sizeof(ftype)));
                }

                tensorSize_t getSize() const noexcept {
                    return size;
                }
        };

        struct shallowCopyToken {};

        Tensor(const Tensor& other, shallowCopyToken);

        mutable Dimension dims;
        mutable std::shared_ptr<tensorValues_t> values = nullptr;

        std::shared_ptr<Tensor> grad = nullptr;
        // TODO: Switch to unqiue_ptr
        std::shared_ptr<Graph::GraphNode> graphNode = nullptr;
        bool requiresGrad = false;
    
    public:
        // constructor that takes dims as param
        explicit Tensor(const std::vector<tensorDim_t>& dims, bool requiresGrad = false) : dims{dims}, values{std::make_shared<tensorValues_t>()}, requiresGrad{requiresGrad} {
            values->resize(this->dims.getSize());
        }

        static tensorSize_t computeLinearIdx(const std::vector<tensorDim_t>& idx, Dimension& dims);
        
        Tensor operator+(ftype scalar) const;
        Tensor operator+(const Tensor& other) const;
        friend Tensor operator+(ftype scalar, const Tensor& tensor);

        void operator+=(ftype scalar);
        void operator+=(const Tensor& other);

        Tensor operator-(ftype scalar) const;
        Tensor operator-(const Tensor& other) const;
        friend Tensor operator-(ftype scalar, const Tensor& tensor);

        Tensor operator*(ftype scalar) const;
        Tensor operator*(const Tensor& other) const;
        friend Tensor operator*(ftype scalar, const Tensor& tensor);

        // TODO: tensor / tensor & scalar / tensor
        Tensor operator/(ftype scalar) const;

        static void matMul2D(Tensor& res, const Tensor& left, const Tensor& right, const tensorSize_t resOffset, const tensorSize_t leftOffset, const tensorSize_t rightOffset);
        Tensor matMul(const Tensor& other) const;

        Graph::GraphNode* getGraphNode() const {
            return graphNode.get();
        }
        void setGraphNode(std::shared_ptr<Graph::GraphNode> graphNode);

        Tensor createDeepCopy() const;
        Tensor createShallowCopy() const;

        Tensor createContiguousCopy() const;
        void makeContiguous() const;

        Tensor transpose(int i = -1, int j = -2) const;

        void backward();

        void reset(ftype value);

        ftype get(const tensorSize_t i) const {
            return (*values)[i];
        }

        void set(ftype value, const tensorSize_t i) {
            (*values)[i] = value;
        }

        tensorSize_t getSize() const noexcept {
            return values->getSize();
        }

        const Dimension& getDims() const noexcept {
            return dims;
        }

        std::shared_ptr<Tensor> getGrad() const noexcept {
            return grad;
        }

        bool hasGrad() const noexcept {
            return grad != nullptr;
        }

        void setGrad(std::shared_ptr<Tensor> grad) noexcept {
            this->grad = std::move(grad);
        }

        void setRequiresGrad(bool requiresGrad) noexcept {
            this->requiresGrad = requiresGrad;
        }

        bool getRequiresGrad() const noexcept {
            return requiresGrad;
        }

        std::shared_ptr<Tensor> getSharedPtr() const {
            return std::const_pointer_cast<Tensor>(shared_from_this());
        }
};