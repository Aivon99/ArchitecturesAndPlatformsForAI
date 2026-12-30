#include "core/relu.h"
#include "backend/cpu_backend.h"
#include "backend/gpu_naive_backend.h"
#include "backend/gpu_tiled_backend.h"

Tensor ReLU::forward(const Tensor& x) {
    Tensor out = x;   // deep copy, modified in place below
    forward_into(out, out);
    return out;
}

void ReLU::forward_into(const Tensor& x, Tensor& out) {
    if (&out != &x) out = x;   // copy only when not called in place

    switch (kernel) {
        case Kernel::CPU_NAIVE: Backend::CPU::relu_forward(out);      break;
        case Kernel::GPU_NAIVE: Backend::GPUNaive::relu_forward(out); break;
        case Kernel::GPU_TILED: Backend::GPUTiled::relu_forward(out); break;
    }
}
