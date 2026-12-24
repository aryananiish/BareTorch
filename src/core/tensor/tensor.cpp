#include <cassert>

#include "tensor.h"
#include "graph/node.h"
#include "graph/sort.h"


tensorSize_t Tensor::computeLinearIdx(const std::vector<tensorDim_t>& idx, Dimension& dims) {
    assert(idx.size() == dims.nDim() && idx.size() > 0);

    tensorSize_t res = 0;
    for (int i = 0; i < idx.size(); i++) {
        res += idx[i] * dims.getStride(i);
    }

    return res;
}

Tensor Tensor::createDeepCopy() const {
    Tensor res = Tensor(dims.toVector(), requiresGrad);
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i];
    }
    return res;
}

// shallowCopyToken to avoid signature to be same as copy constructor
Tensor::Tensor(const Tensor& other, shallowCopyToken) : dims{other.dims}, values{other.values}, grad{other.grad}, graphNode{other.graphNode}, requiresGrad{other.requiresGrad} {};

Tensor Tensor::createShallowCopy() const {
    return Tensor(*this, shallowCopyToken{});
}

Tensor Tensor::transpose(int i, int j) const {
    Tensor res = createShallowCopy();
    res.dims.swap(i, j);
    return res;
}

Tensor Tensor::createContiguousCopy() const {
    Tensor res = Tensor(dims.toVector(), requiresGrad);
    for (tensorSize_t i = 0; i < getSize(); i++) {
        tensorSize_t temp = i;
        tensorSize_t offset = 0;
        for (int j = static_cast<int>(dims.nDim()) - 1; j >= 0; j--) {
            offset += (temp % dims[j]) * dims.getStride(j);
            temp /= dims[j];
            if (temp == 0) break;
        }
        (*res.values)[i] = (*values)[offset];
    }
    return res;
}

void Tensor::makeContiguous() const {
    if (dims.isContiguous()) return;
    Tensor temp = createContiguousCopy();
    values = std::move(temp.values);
    dims = std::move(temp.dims);

    if (grad) grad->makeContiguous();
}

Tensor Tensor::operator+(const Tensor& other) const {
    makeContiguous();
    other.makeContiguous();

    Tensor res(dims.toVector());
    if (dims.toVector() == other.dims.toVector()) {
        for (tensorSize_t i = 0; i < values->getSize(); i++) {
            (*res.values)[i] = (*values)[i] + (*other.values)[i];
        }
    } else if (other.dims.nDim() == 1 && other.dims.get(0) == dims.get(-1)) {
        tensorSize_t stride = other.getSize();
        for (tensorSize_t offset = 0; offset < getSize(); offset+=stride) {
            for (tensorSize_t i = 0; i < stride; i++) {
                (*res.values)[offset + i] = (*values)[offset + i] + (*other.values)[i];
            }
        }
    }

    return res;
}

Tensor Tensor::operator+(ftype scalar) const {
    makeContiguous();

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

void Tensor::operator+=(ftype scalar) {
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*values)[i] += scalar;
    }
}

void Tensor::operator+=(const Tensor& other) {
    makeContiguous();
    other.makeContiguous();

    if (dims.toVector() == other.dims.toVector()) {
        for (tensorSize_t i = 0; i < values->getSize(); i++) {
            (*values)[i] += (*other.values)[i];
        }
    } else if (other.dims.nDim() == 1 && other.dims.get(0) == dims.get(-1)) {
        tensorSize_t stride = other.getSize();
        for (tensorSize_t offset = 0; offset < getSize(); offset+=stride) {
            for (tensorSize_t i = 0; i < stride; i++) {
                (*values)[offset + i] += (*other.values)[i];
            }
        }
    }
}

Tensor Tensor::operator-(const Tensor& other) const {
    makeContiguous();
    other.makeContiguous();

    Tensor res(dims.toVector());
    if (dims.toVector() == other.dims.toVector()) {
        for (tensorSize_t i = 0; i < values->getSize(); i++) {
            (*res.values)[i] = (*values)[i] - (*other.values)[i];
        }
    } else if (other.dims.nDim() == 1 && dims.get(-1) == other.dims.get(0)) {
        tensorSize_t stride = other.getSize();
        for (tensorSize_t offset = 0; offset < values->getSize(); offset+=stride) {
            for (tensorSize_t i = 0; i < stride; i++) {
                (*res.values)[offset + i] = (*values)[offset + i] - (*other.values)[i];
            }
        }
    }
    
    return res;
}

Tensor Tensor::operator-(ftype scalar) const {
    makeContiguous();

    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] - scalar;
    }
    return res;
}

// unlike addition case not commutative
Tensor operator-(ftype scalar, const Tensor& tensor) {
    tensor.makeContiguous();

    Tensor res(tensor.dims.toVector());
    for (tensorSize_t i = 0; i < tensor.getSize(); i++) {
        (*res.values)[i] = scalar - (*tensor.values)[i];
    }
    return res;
}

Tensor Tensor::operator*(ftype scalar) const {
    makeContiguous();

    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] * scalar;
    }
    return res;
}

Tensor Tensor::operator*(const Tensor& other) const {
    makeContiguous();
    other.makeContiguous();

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

Tensor Tensor::operator/(ftype scalar) const {
    makeContiguous();

    Tensor res(dims.toVector());
    for (tensorSize_t i = 0; i < values->getSize(); i++) {
        (*res.values)[i] = (*values)[i] / scalar;
    }
    return res;
}

void Tensor::matMul2D(Tensor& res, const Tensor& left, const Tensor& right, const tensorSize_t resOffset, const tensorSize_t leftOffset, const tensorSize_t rightOffset) {
    const tensorSize_t nRowsLeft = static_cast<tensorSize_t>(left.dims.get(-2));
    const tensorSize_t nColsLeft = static_cast<tensorSize_t>(left.dims.get(-1));

    const tensorSize_t nColsRight = static_cast<tensorSize_t>(right.dims.get(-1));

    tensorSize_t resIdx = 0;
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

    makeContiguous();
    other.makeContiguous();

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

void Tensor::reset(ftype value) {
    for (tensorSize_t i = 0; i < getSize(); i++) {
        (*values)[i] = value;
    }
}

void Tensor::backward() {
    if (!requiresGrad || !graphNode) return;

    // initialize gradients as ones
    if (!grad) {
        // btw since this is itself the grad it shud not require grad lol
        grad = std::make_shared<Tensor>(dims.toVector());
        for (tensorSize_t i = 0; i < grad->getSize(); i++) {
            (*grad->values)[i] = 1;
        }
    }

    // sorted will only have tensors with gradients
    std::vector<Tensor*> sorted = topologicalSort(this);
    for (Tensor* node : sorted) {
        node->makeContiguous();

        std::vector<std::shared_ptr<Tensor>> currentGrads = node->getGraphNode()->backward(*node->grad);
        std::vector<std::shared_ptr<Tensor>> parents = node->getGraphNode()->getParents();

        for (tensorSize_t i = 0; i < parents.size(); i++) {
            if (!parents[i]->getRequiresGrad()) {
                continue;
            }

            if (!parents[i]->grad) {
                parents[i]->grad = std::make_shared<Tensor>(currentGrads[i]->createDeepCopy());
            } else {
                for (tensorSize_t j = 0; j < parents[i]->getSize(); j++) {
                    (*parents[i]->grad->values)[j] += (*currentGrads[i]->values)[j];
                }
            }
        }
    }
}