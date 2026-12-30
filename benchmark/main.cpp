// Benchmark sweep for batched MLP inference.
//
// Timing measures only the forward pass's compute: activation buffers are
// allocated by MLP::reserve() before the timed region, ReLU runs in place,
// and inputs already live on the kernel's device (no host<->device copies).
// GPU time comes from CUDA events around each forward; CPU time from
// std::chrono::steady_clock.
//
// Each configuration gets a time budget (--time-budget, seconds): a first
// "probe" forward measures how long one pass takes, and the number of timed
// repeats is cut so the configuration fits the budget. A pass that alone
// exceeds the budget is measured once (the probe itself). This keeps the
// full CPU sweep at roughly one pass over every configuration.
//
// Before each GPU kernel's sweep the GPU is kept busy for --gpu-warmup seconds
// so it reaches its boost clock; otherwise the first configurations after an
// idle period (such as the CPU sweep) run partly at idle clocks.

#include "core/mlp.h"
#include "core/kernel.h"
#include "backend/gpu_naive_backend.h"
#include "backend/gpu_tiled_backend.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>

namespace {

struct Args {
    std::vector<Kernel> kernels     = {Kernel::CPU_NAIVE, Kernel::GPU_NAIVE, Kernel::GPU_TILED};
    std::vector<size_t> batch_sizes = {1, 8, 64, 256, 1024, 4096};
    std::vector<size_t> widths      = {128, 512, 2048};
    std::vector<size_t> depths      = {1, 2, 4, 8, 16};
    int    repeats       = 10;    // upper bound on timed repeats per configuration
    int    warmup        = 3;     // warm-up passes (skipped when one pass exceeds the budget)
    double time_budget_s = 2.0;   // target timed seconds per configuration
    double cpu_max_gflop = 0.0;   // skip CPU configs above this many GFLOP per pass (0 = no cap)
    double gpu_warmup_s  = 2.0;   // seconds of GPU work before each GPU kernel's sweep
    std::string out_path = "results/benchmark.csv";
};

Kernel parse_kernel(const std::string& s) {
    if (s == "cpu" || s == "cpu_naive") return Kernel::CPU_NAIVE;
    if (s == "gpu_naive")               return Kernel::GPU_NAIVE;
    if (s == "gpu_tiled")               return Kernel::GPU_TILED;
    throw std::runtime_error("unknown kernel: " + s);
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> parts;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) parts.push_back(item);
    if (parts.empty()) throw std::runtime_error("empty list: '" + s + "'");
    return parts;
}

std::vector<size_t> parse_sizes(const std::string& s) {
    std::vector<size_t> out;
    for (const auto& p : split_commas(s)) out.push_back(static_cast<size_t>(std::stoul(p)));
    return out;
}

void print_usage() {
    std::cout <<
        "usage: benchmark [options]\n"
        "  --kernel LIST        cpu_naive,gpu_naive,gpu_tiled (default: all)\n"
        "  --batch LIST         batch sizes (default: 1,8,64,256,1024,4096)\n"
        "  --width LIST         layer widths (default: 128,512,2048)\n"
        "  --depth LIST         number of Linear layers (default: 1,2,4,8,16)\n"
        "  --max-batch N        drop batch sizes above N\n"
        "  --repeats N          max timed repeats per configuration (default: 10)\n"
        "  --warmup N           warm-up passes (default: 3)\n"
        "  --time-budget S      target timed seconds per configuration (default: 2)\n"
        "  --cpu-max-gflop G    skip CPU configurations above G GFLOP per pass (default: no cap)\n"
        "  --gpu-warmup S       seconds of GPU work before each GPU kernel's sweep, so the\n"
        "                       GPU is at its boost clock (default: 2; 0 = off)\n"
        "  --out PATH           output CSV (default: results/benchmark.csv);\n"
        "                       device_info.csv is written next to it\n";
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
            return argv[++i];
        };
        if (flag == "--help" || flag == "-h") {
            print_usage();
            std::exit(0);
        } else if (flag == "--kernel") {
            args.kernels.clear();
            for (const auto& k : split_commas(next())) args.kernels.push_back(parse_kernel(k));
        } else if (flag == "--batch") {
            args.batch_sizes = parse_sizes(next());
        } else if (flag == "--width") {
            args.widths = parse_sizes(next());
        } else if (flag == "--depth") {
            args.depths = parse_sizes(next());
        } else if (flag == "--repeats") {
            args.repeats = std::max(1, std::stoi(next()));
        } else if (flag == "--warmup") {
            args.warmup = std::max(0, std::stoi(next()));
        } else if (flag == "--time-budget") {
            args.time_budget_s = std::stod(next());
        } else if (flag == "--cpu-max-gflop") {
            args.cpu_max_gflop = std::stod(next());
        } else if (flag == "--gpu-warmup") {
            args.gpu_warmup_s = std::max(0.0, std::stod(next()));
        } else if (flag == "--out") {
            args.out_path = next();
        } else if (flag == "--max-batch") {
            size_t cap = static_cast<size_t>(std::stoul(next()));
            args.batch_sizes.erase(
                std::remove_if(args.batch_sizes.begin(), args.batch_sizes.end(),
                               [cap](size_t b) { return b > cap; }),
                args.batch_sizes.end());
        } else {
            throw std::runtime_error("unknown argument: " + flag + " (see --help)");
        }
    }
    return args;
}

double flops_for_layers(const std::vector<size_t>& widths, size_t B) {
    double flops = 0.0;
    for (size_t i = 0; i + 1 < widths.size(); ++i)
        flops += 2.0 * static_cast<double>(B) * widths[i] * widths[i + 1];
    return flops;
}

// Idealised (lower-bound) memory traffic: X, W, b, Y each read/written once
// per layer. Kept independent of which kernel runs it, so arithmetic
// intensity is a property of the shape, not of the kernel's actual traffic.
// The ReLU pass (read + write of Y) is left out; it is small next to the GEMM.
// Measured DRAM traffic per kernel comes from Nsight Compute (scripts/profile_kernels.sh).
double bytes_for_layers(const std::vector<size_t>& widths, size_t B) {
    double bytes = 0.0;
    for (size_t i = 0; i + 1 < widths.size(); ++i) {
        size_t in_dim = widths[i], out_dim = widths[i + 1];
        double elems = static_cast<double>(B) * in_dim
                     + static_cast<double>(out_dim) * in_dim
                     + static_cast<double>(out_dim)
                     + static_cast<double>(B) * out_dim;
        bytes += elems * sizeof(float);
    }
    return bytes;
}

// FP32 lanes per SM by compute capability (CUDA C Programming Guide,
// "Arithmetic Instructions" throughput table). 0 = unknown architecture.
int fp32_cores_per_sm(int major, int minor) {
    switch (major) {
        case 3: return 192;                       // Kepler
        case 5: return 128;                       // Maxwell
        case 6: return minor == 0 ? 64 : 128;     // Pascal (P100 / consumer)
        case 7: return 64;                        // Volta, Turing (T4)
        case 8: return minor == 0 ? 64 : 128;     // Ampere A100 / GA10x, Ada
        case 9: return 128;                       // Hopper
        default: return major >= 10 ? 128 : 0;    // Blackwell and later
    }
}

void write_device_info(const std::string& path) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return;

    // Clock rates via attributes: the cudaDeviceProp clock fields are
    // deprecated in CUDA 12 and removed in CUDA 13.
    int sm_clock_khz = 0, mem_clock_khz = 0, bus_width_bits = 0;
    cudaDeviceGetAttribute(&sm_clock_khz,   cudaDevAttrClockRate,             device);
    cudaDeviceGetAttribute(&mem_clock_khz,  cudaDevAttrMemoryClockRate,       device);
    cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth,  device);

    // DDR: two transfers per memory clock.
    const double peak_bw_gbs = 2.0 * (mem_clock_khz * 1e3) * (bus_width_bits / 8.0) / 1e9;

    // FMA = 2 FLOPs per lane per cycle, at the maximum (boost) SM clock.
    const int cores = fp32_cores_per_sm(prop.major, prop.minor);
    const double peak_gflops = 2.0 * prop.multiProcessorCount * cores * (sm_clock_khz * 1e3) / 1e9;

    std::ofstream out(path);
    out << "name," << prop.name << "\n";
    out << "compute_capability," << prop.major << "." << prop.minor << "\n";
    out << "sm_count," << prop.multiProcessorCount << "\n";
    out << "fp32_cores_per_sm," << cores << "\n";
    out << "sm_clock_khz," << sm_clock_khz << "\n";
    out << "max_threads_per_sm," << prop.maxThreadsPerMultiProcessor << "\n";
    out << "max_shared_mem_per_block_bytes," << prop.sharedMemPerBlock << "\n";
    out << "shared_mem_per_sm_bytes," << prop.sharedMemPerMultiprocessor << "\n";
    out << "l2_cache_bytes," << prop.l2CacheSize << "\n";
    out << "memory_clock_khz," << mem_clock_khz << "\n";
    out << "memory_bus_width_bits," << bus_width_bits << "\n";
    out << "peak_memory_bandwidth_gbs," << peak_bw_gbs << "\n";
    out << "peak_fp32_gflops," << peak_gflops << "\n";
}

KernelLaunchInfo occupancy_for(Kernel kernel, int B, int in_dim, int out_dim) {
    switch (kernel) {
        case Kernel::GPU_NAIVE: return Backend::GPUNaive::query_occupancy(B, in_dim, out_dim);
        case Kernel::GPU_TILED: return Backend::GPUTiled::query_occupancy(B, in_dim, out_dim);
        case Kernel::CPU_NAIVE: return KernelLaunchInfo{};
    }
    return KernelLaunchInfo{};
}

void cuda_ok(cudaError_t err, const char* ctx) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
}

// Runs forward passes of one d x d layer for `seconds`, so the GPU leaves its
// idle clock before anything is timed. Not recorded.
void warm_up_gpu(Kernel kernel, size_t width, size_t B, double seconds) {
    MLP mlp(std::vector<size_t>{width, width}, kernel);
    mlp.reserve(B);
    Tensor x = Tensor::randn({B, width}, 0.f, 1.f, /*seed=*/7, device_for(kernel));
    const auto t0 = std::chrono::steady_clock::now();
    do {
        mlp.forward_prealloc(x);
        cuda_ok(cudaDeviceSynchronize(), "GPU warm-up");
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds);
}

// Times one forward pass, in milliseconds.
double time_one_ms(MLP& mlp, const Tensor& x, bool on_gpu,
                   cudaEvent_t start, cudaEvent_t stop) {
    if (on_gpu) {
        cuda_ok(cudaEventRecord(start), "cudaEventRecord");
        mlp.forward_prealloc(x);
        cuda_ok(cudaEventRecord(stop), "cudaEventRecord");
        cuda_ok(cudaEventSynchronize(stop), "cudaEventSynchronize");
        cuda_ok(cudaGetLastError(), "forward");
        float ms = 0.f;
        cuda_ok(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        return static_cast<double>(ms);
    }
    auto t0 = std::chrono::steady_clock::now();
    mlp.forward_prealloc(x);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Returns one sample (ms) per timed repeat, following the time-budget rule above.
std::vector<double> measure(MLP& mlp, const Tensor& x, bool on_gpu, const Args& args) {
    cudaEvent_t start = nullptr, stop = nullptr;
    if (on_gpu) {
        cuda_ok(cudaEventCreate(&start), "cudaEventCreate");
        cuda_ok(cudaEventCreate(&stop),  "cudaEventCreate");
    }

    const double budget_ms = args.time_budget_s * 1000.0;
    const double probe_ms  = time_one_ms(mlp, x, on_gpu, start, stop);

    std::vector<double> samples;
    if (probe_ms >= budget_ms) {
        // Too slow for repeats: the probe is the measurement. At this size a
        // cold first pass costs a negligible fraction of the total.
        samples.push_back(probe_ms);
    } else {
        for (int i = 1; i < args.warmup; ++i)   // the probe was the first warm-up
            time_one_ms(mlp, x, on_gpu, start, stop);
        // Cap before the int cast: a pass below the timer resolution reads as 0 ms.
        const double fit = probe_ms > 0.0 ? budget_ms / probe_ms : args.repeats;
        const int n = static_cast<int>(std::clamp(fit, 1.0, static_cast<double>(args.repeats)));
        for (int i = 0; i < n; ++i)
            samples.push_back(time_one_ms(mlp, x, on_gpu, start, stop));
    }

    if (on_gpu) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    return samples;
}

struct Stats { double mean, min, std; };

Stats summarize(const std::vector<double>& v) {
    const double n    = static_cast<double>(v.size());
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double sq = 0.0;
    for (double s : v) sq += (s - mean) * (s - mean);
    const double std = v.size() > 1 ? std::sqrt(sq / (n - 1.0)) : 0.0;
    return {mean, *std::min_element(v.begin(), v.end()), std};
}

} // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    const auto out_dir = std::filesystem::path(args.out_path).parent_path();
    if (!out_dir.empty()) std::filesystem::create_directories(out_dir);
    write_device_info((out_dir / "device_info.csv").string());

    std::ofstream csv(args.out_path);
    csv << "kernel,batch_size,width,depth,repeats,time_ms,time_ms_min,time_ms_std,"
           "throughput_samples_per_sec,gflops,bytes_moved,arithmetic_intensity,"
           "effective_bandwidth_gbs,occupancy_pct,shared_mem_bytes_per_block\n";

    try {
        for (Kernel kernel : args.kernels) {
            const bool on_gpu = device_for(kernel) == Device::CUDA;

            if (on_gpu && args.gpu_warmup_s > 0 && !args.batch_sizes.empty()) {
                const size_t w = *std::max_element(args.widths.begin(), args.widths.end());
                const size_t b = std::min<size_t>(
                    1024, *std::max_element(args.batch_sizes.begin(), args.batch_sizes.end()));
                std::cout << "warming up the GPU with " << kernel_name(kernel) << " for "
                          << args.gpu_warmup_s << " s\n";
                warm_up_gpu(kernel, w, b, args.gpu_warmup_s);
            }

            for (size_t width : args.widths) {
                KernelLaunchInfo launch_info = occupancy_for(
                    kernel, /*B=*/1, static_cast<int>(width), static_cast<int>(width));

                for (size_t depth : args.depths) {
                    std::vector<size_t> layer_widths(depth + 1, width);
                    MLP mlp(layer_widths, kernel);

                    for (size_t B : args.batch_sizes) {
                        const double flops = flops_for_layers(layer_widths, B);
                        const double bytes = bytes_for_layers(layer_widths, B);

                        if (!on_gpu && args.cpu_max_gflop > 0 && flops / 1e9 > args.cpu_max_gflop) {
                            std::cout << kernel_name(kernel) << " B=" << B << " d=" << width
                                      << " depth=" << depth << " -> skipped ("
                                      << flops / 1e9 << " GFLOP > --cpu-max-gflop)\n";
                            continue;
                        }

                        Tensor x = Tensor::randn({B, width}, 0.f, 1.f, /*seed=*/123,
                                                 device_for(kernel));
                        mlp.reserve(B);

                        const std::vector<double> samples = measure(mlp, x, on_gpu, args);
                        const Stats st = summarize(samples);

                        const double seconds         = st.mean / 1000.0;
                        const double throughput      = static_cast<double>(B) / seconds;
                        const double gflops          = flops / seconds / 1e9;
                        const double arith_intensity = flops / bytes;
                        const double bandwidth_gbs   = bytes / seconds / 1e9;
                        const double occupancy_pct   = launch_info.occupancy * 100.0;

                        csv << kernel_name(kernel) << ',' << B << ',' << width << ','
                            << depth << ',' << samples.size() << ','
                            << st.mean << ',' << st.min << ',' << st.std << ','
                            << throughput << ',' << gflops << ',' << bytes << ','
                            << arith_intensity << ',' << bandwidth_gbs << ','
                            << occupancy_pct << ',' << launch_info.shared_mem_bytes_per_block
                            << '\n';
                        csv.flush();   // keep partial results if a long sweep is interrupted

                        std::cout << kernel_name(kernel) << " B=" << B << " d=" << width
                                  << " depth=" << depth << " -> " << st.mean << " ms (n="
                                  << samples.size() << ", min " << st.min << "), "
                                  << throughput << " samples/s, " << gflops << " GFLOP/s, "
                                  << bandwidth_gbs << " GB/s, AI=" << arith_intensity
                                  << " FLOP/B, occ=" << occupancy_pct << "%\n";
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    std::cout << "wrote " << args.out_path << "\n";
    return 0;
}
