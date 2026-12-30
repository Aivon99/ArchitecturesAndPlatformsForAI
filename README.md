# GPU-Accelerated Batched Inference for Multilayer Perceptrons

Batched MLP inference written from scratch at the kernel level, with no ML framework.
Each layer computes **Y = X·Wᵀ + b** followed by ReLU (none after the last layer).
The same workload runs on three backends:

| Backend | Where | Strategy |
|---|---|---|
| `cpu_naive` | [src/backend/cpu_backend.cpp](src/backend/cpu_backend.cpp) | Sequential triple loop, row-major. Reference for all speedups. |
| `gpu_naive` | [src/backend/gpu_naive_backend.cu](src/backend/gpu_naive_backend.cu) | One thread per output element, every operand read from global memory. |
| `gpu_tiled` | [src/backend/gpu_tiled_backend.cu](src/backend/gpu_tiled_backend.cu) | 16×16 shared-memory tiles of X and Wᵀ, loaded cooperatively by the block. |

The project proposal is in [docs/PropostaAPAI.pdf](docs/PropostaAPAI.pdf).

## Layout

```
include/core, src/core   Tensor (host/device memory), Linear, ReLU, MLP
include/backend, src/backend   the three GEMM/ReLU implementations
benchmark/main.cpp       sweep over kernel x width x depth x batch size -> CSV
tests/test_correctness.cpp   all backends must agree; buffered forward == allocating forward
tests/run_experiments.sh build + test + sweep + analysis in one go
scripts/profile_kernels.sh   Nsight Compute metrics for each GPU kernel/configuration
scripts/analyze.py       speedup tables, summary.md and figures from the CSVs
colab.ipynb              runs everything on a Colab GPU
```

## Build and run

Needs CMake ≥ 3.24, a CUDA toolkit and a C++17 compiler; the analysis needs Python 3 with pandas and matplotlib.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure      # correctness
./build/benchmark --out results/benchmark.csv   # full sweep
bash scripts/profile_kernels.sh                 # optional: Nsight Compute metrics
python3 scripts/analyze.py --results results    # tables + figures
```

`tests/run_experiments.sh` does build, test, sweep and analysis in one command.
On Colab, open `colab.ipynb`, select a GPU runtime and run all cells.

### Benchmark options

Lists are comma-separated; `./build/benchmark --help` prints this list.

| Flag | Default | Meaning |
|---|---|---|
| `--kernel` | all three | `cpu_naive`, `gpu_naive`, `gpu_tiled` |
| `--batch` | `1,8,64,256,1024,4096` | batch sizes B |
| `--width` | `128,512,2048` | layer width d (all layers d→d) |
| `--depth` | `1,2,4,8,16` | number of Linear layers |
| `--max-batch` | none | drop batch sizes above this value |
| `--repeats` | 10 | maximum timed repeats per configuration |
| `--warmup` | 3 | warm-up passes |
| `--time-budget` | 2 | target timed seconds per configuration |
| `--cpu-max-gflop` | no cap | skip CPU configurations above this many GFLOP per pass |
| `--gpu-warmup` | 2 | seconds of GPU work before each GPU kernel's sweep (0 = off) |
| `--out` | `results/benchmark.csv` | output CSV; `device_info.csv` is written next to it |

## Methodology

- **What is timed.** Only the forward pass. `MLP::reserve(B)` allocates every activation
  buffer before timing, ReLU runs in place, and inputs and weights already live on the
  device, so host↔device copies and `cudaMalloc` are excluded. GPU time is measured with
  CUDA events around each forward pass; CPU time with `std::chrono::steady_clock`.
- **Repeats.** A first (probe) pass measures the cost of one forward. The number of timed
  repeats is then limited to fit `--time-budget`. A configuration whose single pass exceeds
  the budget is measured once (the probe). This keeps the full sweep, CPU included, to
  roughly one pass per configuration. Each row reports mean, minimum and standard
  deviation over its repeats, and the repeat count.
- **GPU warm-up.** Before each GPU kernel's sweep the benchmark runs GEMMs for
  `--gpu-warmup` seconds (not recorded), so the GPU has left its idle clock. Without it the
  first GPU configurations after the CPU sweep ran up to 2.5× slower and were noisy.
- **Inputs.** Synthetic: X ~ N(0, 1), W with He initialisation, b = 0, fixed seeds.
- **Correctness.** `test_correctness` compares both GPU kernels against the CPU on several
  shapes, including dimensions that are not multiples of the tile size.

### Reported metrics (benchmark.csv)

| Column | Definition |
|---|---|
| `time_ms`, `time_ms_min`, `time_ms_std` | per forward pass, over `repeats` samples |
| `throughput_samples_per_sec` | B / mean time |
| `gflops` | 2·B·Σ(d_in·d_out) / mean time |
| `bytes_moved` | ideal traffic: X, W, b read and Y written once per layer (4-byte floats) |
| `arithmetic_intensity` | FLOPs / `bytes_moved`, a property of the shape, not of the kernel |
| `effective_bandwidth_gbs` | `bytes_moved` / mean time |
| `occupancy_pct` | theoretical occupancy from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` |
| `shared_mem_bytes_per_block` | static shared memory of the GEMM kernel |

`device_info.csv` records the GPU, its peak DRAM bandwidth (memory clock × bus width × 2)
and its peak FP32 throughput (SMs × FP32 lanes per SM × 2 × boost clock), the two roofs
of the roofline.

### Profiling (scripts/profile_kernels.sh)

Nsight Compute profiles one GEMM launch per kernel, width and batch size (depth 1) and
collects duration, DRAM bytes read/written, achieved and theoretical occupancy,
shared-memory load wavefronts, executed FFMA instructions, SM/DRAM throughput as % of
peak, registers per thread and the SM clock. When the installed `ncu` knows them it also
collects shared-memory bank conflicts, LSU/FMA pipe and issue-slot utilisation, L1/L2
throughput and the main warp-stall reasons. The ideal-traffic model above ignores caches
and re-reads; the measured DRAM bytes show how far each kernel's real traffic is from it
(`dram_over_ideal` in `ncu_summary.csv`).

- **Clocks.** `ncu` locks the GPU to its base clock by default, which on a T4 makes kernels
  about 2× slower than in the benchmark. The script profiles with `--clock-control none`
  (`CLOCK_CONTROL=base` to change it); `analyze.py` scales the measured roofline's compute
  roof to the SM clock recorded during profiling.
- **FLOPs.** Measured GFLOP/s and arithmetic intensity use the useful FLOPs, 2·B·d². The
  executed FFMA count also includes padding work (the tiled kernel always computes whole
  16×16 tiles, so at B = 1 it executes 16× the useful FLOPs); the ratio is reported as
  `executed_over_useful`.

### Analysis outputs (scripts/analyze.py)

- `speedup.csv`: each GPU row with its CPU reference time, speedup over the CPU and
  tiled-over-naive speedup. CPU configurations skipped with `--cpu-max-gflop` are
  extrapolated linearly in B × depth and marked `extrapolated`.
- `ncu_summary.csv`: the profiling metrics plus derived measured arithmetic intensity
  and bandwidth.
- `summary.md`: the main tables in Markdown.
- `figures/`: `throughput_vs_batch.png`, `speedup_vs_batch.png`, `time_vs_depth.png`,
  `roofline.png` (ideal traffic) and `roofline_measured.png` (Nsight Compute traffic).

## Notes

- The proposal names C for the CPU baseline. It is written in C++ (plain loops over raw
  `float*`, no library calls), compiled with `-O3 -march=native`. Without `-ffast-math`
  the compiler does not vectorise the floating-point reduction, so this stays a scalar
  sequential baseline.
- Host↔device transfer time is excluded on purpose: the study compares compute kernels,
  and in a serving setting weights stay resident on the GPU.
