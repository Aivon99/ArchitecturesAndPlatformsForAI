#include "core/mlp.h"
#include "core/linear.h"
#include "core/relu.h"
#include <stdexcept>

MLP::MLP(const std::vector<size_t>& widths_, Kernel kernel_)
    : kernel(kernel_), widths(widths_)
{
    if (widths.size() < 2)
        throw std::runtime_error("MLP requires at least an input and an output width");

    for (size_t i = 0; i + 1 < widths.size(); ++i) {
        layers.push_back(std::make_unique<Linear>(widths[i], widths[i + 1], kernel));
        if (i + 2 < widths.size())
            layers.push_back(std::make_unique<ReLU>(kernel));
    }
}

Tensor MLP::forward(const Tensor& x) const {
    Tensor out = x;
    for (const auto& layer : layers)
        out = layer->forward(out);
    return out;
}

void MLP::reserve(size_t B) {
    buffers.clear();
    const Device dev = device_for(kernel);
    size_t features = widths.front();
    for (const auto& layer : layers) {
        features = layer->out_features(features);
        if (!layer->in_place())
            buffers.push_back(Tensor::zeros({B, features}, dev));
    }
    reserved_B = B;
}

const Tensor& MLP::forward_prealloc(const Tensor& x) {
    if (buffers.empty() || x.rows() != reserved_B)
        throw std::runtime_error("MLP::forward_prealloc: call reserve(B) with B == x.rows() first");
    if (x.device != device_for(kernel))
        throw std::runtime_error("MLP::forward_prealloc: input is on the wrong device");

    const Tensor* cur = &x;
    size_t next_buf = 0;
    for (const auto& layer : layers) {
        if (layer->in_place()) {
            // Never modify the caller's input; the first layer is always Linear.
            if (cur == &x)
                throw std::runtime_error("MLP::forward_prealloc: in-place layer on the input");
            Tensor& t = buffers[next_buf - 1];
            layer->forward_into(t, t);
        } else {
            Tensor& out = buffers[next_buf++];
            layer->forward_into(*cur, out);
            cur = &out;
        }
    }
    return *cur;
}
