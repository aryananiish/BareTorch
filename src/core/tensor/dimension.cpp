#include "dimension.h"
#include "params.h"


Dimension::Dimension(const std::vector<tensorDim_t>& dims) : dims{dims} {
    if (this->dims.empty()) {
        size = 0;
        return;
    }
    
    strides.resize(this->dims.size());
    tensorSize_t stride = 1;
    for (int i = static_cast<int>(this->dims.size()) - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= static_cast<tensorSize_t>(this->dims[i]);
    }
    contiguousStrides = strides;

    size = stride;
}

void Dimension::swap(int dim1, int dim2) {
    if (dim1 < 0) dim1 = static_cast<int>(dims.size()) + dim1;
    if (dim2 < 0) dim2 = static_cast<int>(dims.size()) + dim2;
    if (dim1 == dim2) return;
    std::swap(dims[dim1], dims[dim2]);
    std::swap(strides[dim1], strides[dim2]);
}

bool Dimension::isContiguous() const {
    return contiguousStrides == strides;
}