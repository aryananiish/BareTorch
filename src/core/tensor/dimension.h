#pragma once

#include <vector>

#include "params.h"


class Dimension final {
    private:
        std::vector<tensorDim_t> dims;
        std::vector<tensorSize_t> strides;
        std::vector<tensorSize_t> contiguousStrides;
        tensorSize_t size = 0;
    
    public:
        // constructor
        Dimension() = default;

        // initialization
        Dimension(const std::vector<tensorDim_t>& dims);

        // copying
        Dimension(const Dimension& other) = default;
        Dimension& operator=(const Dimension& other) = default;

        // moving
        Dimension(Dimension&& other) noexcept = default;
        Dimension& operator=(Dimension&& other) noexcept = default;

        // destructor
        ~Dimension() noexcept = default;

        void resize(const std::vector<tensorDim_t>& dims);
        
        void swap(int dim1, int dim2);
        bool isContiguous() const;

        tensorSize_t getSize() const noexcept {
            return size;
        }

        tensorSize_t getStride(int idx) const {
            if (idx < 0) {
                idx = dims.size() + idx;
            }

            return strides[idx];
        }

        tensorDim_t get(int idx) const {
            return (*this)[idx];
        }

        tensorDim_t operator[](int idx) const {
            if (idx < 0) {
                idx = dims.size() + idx;
            }

            return dims[idx];
        }

        tensorDim_t nDim() const noexcept {
            return dims.size();
        }

        std::vector<tensorDim_t> toVector() const {
            return dims;
        }
};