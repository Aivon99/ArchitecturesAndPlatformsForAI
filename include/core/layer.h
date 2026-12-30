#pragma once
#include "core/tensor.h"
#include <string>

struct Layer {
    virtual ~Layer() = default;

    // Allocating forward: returns a fresh output tensor. Convenient, but every
    // call allocates (cudaMalloc on GPU), so it is not used for timing.
    virtual Tensor forward(const Tensor& x) = 0;

    // Allocation-free forward: writes into `out`, which must already have the
    // right shape and device. In-place layers are called with &out == &x.
    virtual void forward_into(const Tensor& x, Tensor& out) = 0;

    // Feature count of the output, given the input feature count.
    virtual size_t out_features(size_t in_features) const = 0;

    // True if forward_into may be called with out aliasing x (no new buffer needed).
    virtual bool in_place() const { return false; }

    virtual std::string name() const = 0;
};
