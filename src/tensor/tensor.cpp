#include <cassert>

#include "tensor.h"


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

Tensor Tensor::matMulImpl(const Tensor& left, const Tensor& right) {
    assert(left.dims.get(-1) == right.dims.get(-2));

    // primitive broadcasting
    std::vector<tensorDim_t> resDims = left.dims.nDim() > right.dims.nDim() ? left.dims.toVector() : right.dims.toVector();
    resDims[resDims.size() - 2] = left.dims.get(-2);
    resDims[resDims.size() - 1] = right.dims.get(-1);

    Tensor res(resDims);

    const tensorSize_t leftSize = left.dims.get(-1) * left.dims.get(-2);
    const tensorSize_t rightSize = right.dims.get(-2) * right.dims.get(-1);
    const tensorSize_t resSize = right.dims.get(-1) * left.dims.get(-2);

    tensorSize_t leftOffset = 0;
    tensorSize_t rightOffset = 0;
    tensorSize_t resOffset = 0;

    // assuming matching batch size
    while (leftOffset < left.getSize()) {
        matMul2D(res, left, right, resOffset, leftOffset, rightOffset);
        leftOffset += leftSize;
        rightOffset += rightSize;
        resOffset += resSize;
    }

    return res;
}