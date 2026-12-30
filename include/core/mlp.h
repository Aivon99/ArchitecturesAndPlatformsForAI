#pragma once
#include "core/layer.h"
#include "core/kernel.h"
#include <vector>
#include <memory>

// Linear -> ReLU -> ... -> Linear. `widths` has one entry per layer boundary,
// e.g. {784, 512, 512, 10} builds three Linear layers with ReLU between them.
struct MLP {
    MLP(const std::vector<size_t>& widths, Kernel kernel);

    // Allocating forward (one new tensor per layer). Simple; used by the tests.
    Tensor forward(const Tensor& x) const;

    // Allocates the activation buffers for batch size B on the kernel's device.
    // Call once, outside any timed region.
    void reserve(size_t B);

    // Allocation-free forward into the buffers from reserve(): only kernel
    // launches (GEMM + in-place ReLU), so timing it measures kernel time.
    // x.rows() must equal the B given to reserve(). The returned reference is
    // valid until the next reserve() or destruction.
    const Tensor& forward_prealloc(const Tensor& x);

    Kernel kernel;

private:
    std::vector<size_t>                 widths;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<Tensor>                 buffers;     // one per non-in-place layer
    size_t                              reserved_B = 0;
};
