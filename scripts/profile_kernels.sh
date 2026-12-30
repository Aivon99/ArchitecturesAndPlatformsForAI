#!/usr/bin/env bash
# Profiles the two GPU GEMM kernels with Nsight Compute (ncu) and writes one
# CSV per configuration to results/ncu/. scripts/analyze.py turns these into
# results/ncu_summary.csv and a measured-traffic roofline.
#
# Measured per kernel launch (depth 1, so exactly one GEMM per forward):
#   - duration, DRAM bytes read/written      -> real arithmetic intensity and bandwidth
#   - achieved vs theoretical occupancy
#   - shared-memory load wavefronts           -> shared-memory use of the tiled kernel
#   - FFMA instruction count                  -> executed FLOPs
#   - SM and DRAM throughput, % of peak
#
# Needs the benchmark built first (cmake ... && cmake --build build).
# Override the sweep with env vars, e.g.  WIDTHS="2048" BATCHES="1024 4096" scripts/profile_kernels.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/results/ncu}"
KERNELS="${KERNELS:-gpu_naive gpu_tiled}"
WIDTHS="${WIDTHS:-128 512 2048}"
BATCHES="${BATCHES:-1 64 1024 4096}"

NCU="${NCU:-$(command -v ncu || true)}"
[ -n "$NCU" ] || NCU=/usr/local/cuda/bin/ncu
if [ ! -x "$NCU" ]; then
    echo "error: ncu (Nsight Compute) not found; set NCU=/path/to/ncu" >&2
    exit 1
fi

BENCH_BIN="$BUILD_DIR/benchmark"
[ -x "$BENCH_BIN" ] || BENCH_BIN="$BUILD_DIR/Release/benchmark"
if [ ! -x "$BENCH_BIN" ]; then
    echo "error: benchmark binary not found under $BUILD_DIR; build the project first" >&2
    exit 1
fi

METRIC_LIST=(
    gpu__time_duration.sum
    dram__bytes_read.sum
    dram__bytes_write.sum
    dram__throughput.avg.pct_of_peak_sustained_elapsed
    sm__throughput.avg.pct_of_peak_sustained_elapsed
    sm__warps_active.avg.pct_of_peak_sustained_active
    sm__maximum_warps_per_active_cycle_pct
    smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
    launch__shared_mem_per_block_static
    launch__registers_per_thread
)
METRICS=$(IFS=,; echo "${METRIC_LIST[*]}")

mkdir -p "$OUT_DIR/tmp"
"$NCU" --version | head -n 2

for kernel in $KERNELS; do
    for width in $WIDTHS; do
        for batch in $BATCHES; do
            log="$OUT_DIR/${kernel}_d${width}_B${batch}.csv"
            echo "profiling $kernel d=$width B=$batch -> $log"
            # The benchmark runs a probe forward and one timed forward
            # (--warmup 0 --repeats 1). Skip the first GEMM launch so the
            # profiled one runs with warm instruction caches.
            "$NCU" --csv --print-units base \
                   --metrics "$METRICS" \
                   --kernel-name regex:k_gemm \
                   --launch-skip 1 --launch-count 1 \
                   --log-file "$log" \
                   "$BENCH_BIN" --kernel "$kernel" --width "$width" --batch "$batch" \
                                --depth 1 --warmup 0 --repeats 1 \
                                --out "$OUT_DIR/tmp/benchmark.csv" > /dev/null
        done
    done
done

rm -rf "$OUT_DIR/tmp"
echo "wrote $OUT_DIR"
