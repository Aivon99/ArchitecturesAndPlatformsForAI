#pragma once
#include "core/layer.h"
#include "core/kernel.h"

// Element-wise ReLU. forward() works on a copy; forward_into() works in place.
struct ReLU : Layer {
    explicit ReLU(Kernel kernel) : kernel(kernel) {}

    Tensor forward(const Tensor& x) override;
    void   forward_into(const Tensor& x, Tensor& out) override;
    size_t out_features(size_t in_features) const override { return in_features; }
    bool   in_place() const override { return true; }

    std::string name() const override { return "ReLU"; }

    Kernel kernel;
};
