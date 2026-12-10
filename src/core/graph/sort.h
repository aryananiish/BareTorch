#pragma once

#include <vector>
#include "tensor/tensor.h"

std::vector<Tensor*> topologicalSort(Tensor* root);
