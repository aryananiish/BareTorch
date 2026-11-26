#include <vector>
#include <memory>

#include "./params.h"
#include "./dimension.h"


class Tensor final {
    private:
        class tensorValues_t final {
            private:
                tensorSize_t size = 0;
                ftype *values = nullptr;

            public:
                explicit tensorValues_t() = default;

                tensorValues_t(const tensorValues_t& other) = delete;
                tensorValues_t& operator=(const tensorValues_t& other) = delete;

                tensorValues_t(tensorValues_t&& other) noexcept;
                tensorValues_t& operator=(tensorValues_t&& other) noexcept;

                ~tensorValues_t() noexcept = default;

                ftype& operator[](tensorSize_t idx) {
                    return values[idx];
                }

                void resize(const tensorSize_t size) {
                    this->size = size;
                    values = static_cast<ftype*>(std::malloc(this->size * sizeof(ftype)));
                }

                tensorSize_t getSize() const noexcept {
                    return size;
                }

        };

        Dimension dims;
        std::unique_ptr<tensorValues_t> values = nullptr;
    
    public:
        // constructor that takes dims as param
        explicit Tensor(std::vector<tensorDim_t>& dims) : dims{dims}, values{std::make_unique<tensorValues_t>()} {
            values->resize(this->dims.getSize());
        }

        static tensorSize_t computeLinearIdx(const std::vector<tensorDim_t>& idx, Dimension& dims);
        
        Tensor operator+(ftype scalar) const;
        Tensor operator*(const Tensor& other) const;

        Tensor matMul2D(Tensor& res, const Tensor& left, const Tensor& right, const tensorSize_t resOffset, const tensorSize_t leftOffset, const tensorSize_t rightOffset);
        Tensor matMulImpl(const Tensor& left, const Tensor& right);

        tensorSize_t getSize() const noexcept {
            return values->getSize();
        }
};