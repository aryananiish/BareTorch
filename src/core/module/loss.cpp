#include "loss.h"
#include "graph/graph.h"


std::shared_ptr<Tensor> Train::MSELoss::operator()(const std::shared_ptr<Tensor> y, const std::shared_ptr<Tensor> yPred) const {
    std::shared_ptr<Tensor> diff = Graph::sub(y, yPred);
    std::shared_ptr<Tensor> product = Graph::mul(diff, diff);
    std::shared_ptr<Tensor> total = Graph::sum(product);
    return Graph::div(total, static_cast<ftype>(y->getSize()));
}
