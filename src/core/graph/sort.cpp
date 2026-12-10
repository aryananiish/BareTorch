#include <queue>
#include <vector>
#include <unordered_map>

#include "tensor/tensor.h"
#include "graph/node.h"

std::vector<Tensor*> topologicalSort(Tensor* root) {
    std::unordered_map<Tensor*, size_t> indegree;
    std::queue<Tensor*> indegreeQueue;

    indegree[root] = 0;
    indegreeQueue.push(root);
    while (!indegreeQueue.empty()) {
        Tensor* node = indegreeQueue.front();
        indegreeQueue.pop();

        for (const std::shared_ptr<Tensor>& parent : node->getGraphNode()->getParents()) {
            if (!parent->getGraphNode()) {
                continue;
            }
            // shared_ptr to ptr
            Tensor* parentPtr = parent.get();

            if (indegree.find(parentPtr) == indegree.end()) {
                indegree[parentPtr] = 1;
                indegreeQueue.push(parentPtr);
            } else {
                indegree[parentPtr]++;
            }
        }
    }

    std::vector<Tensor*> sorted;
    std::queue<Tensor*> nodeQueue;
    
    // root is the only zero indegree for the autograd case
    nodeQueue.push(root);
    while (!nodeQueue.empty()) {
        Tensor* node = nodeQueue.front();
        nodeQueue.pop();

        sorted.push_back(node);
        
        for (const std::shared_ptr<Tensor>& parent : node->getGraphNode()->getParents()) {
            if (!parent->getGraphNode()) {
                continue;
            }

            Tensor* parentPtr = parent.get();
            indegree[parentPtr]--;

            if (indegree[parentPtr] == 0) {
                nodeQueue.push(parentPtr);
            }
        }
    }
    return sorted;
}