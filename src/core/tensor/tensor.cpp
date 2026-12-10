#include <cassert>

#include "tensor.h"
#include "graph/node.h"
#include "graph/sort.h"


tensorSize_t Tensor::computeLinearIdx(const std::vector<tensorDim_t>& idx, Dimension& dims) {
    assert(idx.size() == dims.nDim() && idx.size() > 0);

    tensorDim_t lastIdx = idx.size() - 1;
    tensorSize_t offset = dims.get(lastIdx);

    tensorSize_t res = idx[lastIdx];
    for (int i = lastIdx - 1; i >= 0; i--) {
        res += idx[i] * offset;
        offset *= dims.get(i);
    }

    return res;
}

Tensor Tensor::operator+(const Tensor& other) const {
    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] + (*other.values)[i];
    }
    return res;
}

Tensor Tensor::operator+(ftype scalar) const {
    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] + scalar;
    }
    return res;
}

// call the forward operator
Tensor operator+(ftype scalar, const Tensor& tensor) {
    return tensor + scalar;
}

Tensor Tensor::operator*(ftype scalar) const {
    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] * scalar;
    }
    return res;
}

Tensor Tensor::operator*(const Tensor& other) const {
    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] * (*other.values)[i];
    }

    return res;
}

// call the forward operator
Tensor operator*(ftype scalar, const Tensor& tensor) {
    return tensor * scalar;
}

void Tensor::matMul2D(Tensor& res, const Tensor& left, const Tensor& right, const tensorSize_t resOffset, const tensorSize_t leftOffset, const tensorSize_t rightOffset) {
    const tensorSize_t nRowsLeft = static_cast<tensorSize_t>(left.dims.get(-2));
    const tensorSize_t nColsLeft = static_cast<tensorSize_t>(left.dims.get(-1));

    const tensorSize_t nColsRight = static_cast<tensorSize_t>(right.dims.get(-1));

    tensorDim_t resIdx = 0;
    for (tensorSize_t leftRowIdx = 0; leftRowIdx < nRowsLeft; leftRowIdx++) {
        for (tensorSize_t rightColIdx = 0; rightColIdx < nColsRight; rightColIdx++) {
            ftype scalar = 0;

            tensorSize_t leftIdx = leftOffset + leftRowIdx * nColsLeft;
            tensorSize_t rightIdx = rightOffset + rightColIdx;
            for (tensorSize_t leftColIdx = 0; leftColIdx < nColsLeft; leftColIdx++) {
                scalar += (*left.values)[leftIdx] * (*right.values)[rightIdx];
                leftIdx++;
                rightIdx += nColsRight;
            }

            (*res.values)[resOffset + resIdx] = scalar;
            resIdx++;
        }
    }
}

Tensor Tensor::matMul(const Tensor& other) const {
    assert(dims.get(-1) == other.dims.get(-2));

    // primitive broadcasting
    std::vector<tensorDim_t> resDims = dims.nDim() > other.dims.nDim() ? dims.toVector() : other.dims.toVector();
    resDims[resDims.size() - 2] = dims.get(-2);
    resDims[resDims.size() - 1] = other.dims.get(-1);

    Tensor res(resDims);

    const tensorSize_t leftSize = dims.get(-1) * dims.get(-2);
    const tensorSize_t rightSize = other.dims.get(-2) * other.dims.get(-1);
    const tensorSize_t resSize = other.dims.get(-1) * dims.get(-2);

    tensorSize_t leftOffset = 0;
    tensorSize_t rightOffset = 0;
    tensorSize_t resOffset = 0;

    // assuming matching batch size
    while (leftOffset < getSize()) {
        Tensor::matMul2D(res, *this, other, resOffset, leftOffset, rightOffset);
        leftOffset += leftSize;
        rightOffset += rightSize;
        resOffset += resSize;
    }

    return res;
}

void Tensor::setGraphNode(std::shared_ptr<Graph::GraphNode> node) {
    graphNode = std::move(node);
    requiresGrad = true;
}

void Tensor::backward() {
    // initialize gradients as ones
    if (!grad) {
        // btw since this is itself the grad it shud not require grad lol
        grad = std::make_unique<Tensor>(dims);
        for (tensorSize_t i = 0; i < grad->getSize(); i++) {
            (*grad->values)[i] = 1;
        }
    }

    // sorted will only have tensors with gradients
    std::vector<Tensor*> sorted = topologicalSort(this);
    for (Tensor* node : sorted) {
        std::vector<std::shared_ptr<Tensor>> currentGrads = node->getGraphNode()->backward(*node->grad);
        std::vector<std::shared_ptr<Tensor>> parents = node->getGraphNode()->getParents();

        for (tensorSize_t i = 0; i < parents.size(); i++) {
            if (!parents[i]->getRequiresGrad()) {
                continue;
            }

            if (!parents[i]->grad) {
                parents[i]->grad = std::make_unique<Tensor>(currentGrads[i]->createDeepCopy());
            } else {
                for (tensorSize_t j = 0; j < parents[i]->getSize(); j++) {
                    (*parents[i]->grad->values)[j] += (*currentGrads[i]->values)[j];
                }
            }
        }
    }
}