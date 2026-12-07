#include "dimension.h"
#include "params.h"


Dimension::Dimension(const std::vector<tensorDim_t>& dims) : dims{dims} {
    if (this->dims.empty()) {
        size = 0;
        return;
    }
    size = 1;
    for (tensorDim_t dim : this->dims) {
        size *= static_cast<tensorSize_t>(dim);
    }
}
