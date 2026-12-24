#include <cmath>
#include <random>
#include "layer.h"
#include "graph/graph.h"


Module::FeedForward::FeedForward(tensorDim_t inSize, tensorDim_t outSize, bool useBias) : useBias{useBias} {
    weights = std::make_shared<Tensor>(std::vector<tensorDim_t>({inSize, outSize}), true);

    // TODO: seperate intializer from layer
    const ftype sigma = std::sqrt(static_cast<ftype>(2) / (inSize + outSize));
    std::random_device rnd{};
    std::mt19937 gen{rnd()};
    std::normal_distribution<ftype> dist{0, sigma};
    for (tensorSize_t i = 0; i < weights->getSize(); i++) {
        weights->set(dist(gen), i);
    }

    if (useBias) {
        bias = std::make_shared<Tensor>(std::vector<tensorDim_t>({outSize}), true);
        bias->reset(0);
    }
}

Tensor Module::FeedForward::operator()(const Tensor& input) const {
    Tensor res = input.matMul(*weights);
    if (useBias) res = res + *bias;
    return res;
}

std::shared_ptr<Tensor> Module::FeedForward::operator()(const std::shared_ptr<Tensor>& input) const {
    std::shared_ptr<Tensor> res = Graph::matMul(input, weights);
    if (useBias) res = Graph::add(res, bias);
    return res;
}