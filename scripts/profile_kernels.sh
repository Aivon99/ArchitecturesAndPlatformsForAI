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
#   - SM clock during the launch              -> the compute roof the launch could reach
#   - optional bottleneck metrics: shared-memory bank conflicts, LSU / FMA pipe
#     use, issue-slot use, L1 and L2 throughput, main warp-stall reasons. Each is
#     kept only if this ncu version knows it, so one unknown name cannot make
#     the whole run fail.
#
# Clocks: ncu locks the GPU to its base clock by default (--clock-control base),
# which makes kernels ~2x slower than in the benchmark on a T4. This script
# profiles with unlocked clocks (CLOCK_CONTROL=none) so durations are comparable
# with benchmark.csv; set CLOCK_CONTROL=base for clock-independent counters.
# Either way the SM clock is recorded and analyze.py scales the compute roof to it.
#
# The benchmark's GPU warm-up is turned off here (--gpu-warmup 0): its GEMM
# launches would otherwise be the ones --launch-skip/--launch-count select.
#
# Needs the benchmark built first (cmake ... && cmake --build build).
# Override the sweep with env vars, e.g.  WIDTHS="2048" BATCHES="1024 4096" scripts/profile_kernels.sh
# (also KERNELS, NCU, BUILD_DIR, OUT_DIR, CLOCK_CONTROL).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/results/ncu}"
KERNELS="${KERNELS:-gpu_naive gpu_tiled}"
WIDTHS="${WIDTHS:-128 512 2048}"
BATCHES="${BATCHES:-1 64 1024 4096}"
CLOCK_CONTROL="${CLOCK_CONTROL:-none}"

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

# Collected only if `ncu --query-metrics` lists their base name on this GPU.
OPTIONAL_METRICS=(
    sm__cycles_elapsed.avg.per_second
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
    smsp__inst_executed_op_shared_ld.sum
    sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active
    sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active
    smsp__issue_active.avg.pct_of_peak_sustained_active
    l1tex__throughput.avg.pct_of_peak_sustained_active
    lts__throughput.avg.pct_of_peak_sustained_elapsed
    smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio
    smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio
    smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
    smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio
)

AVAILABLE=$("$NCU" --query-metrics 2>/dev/null | awk '{print $1}' || true)
if [ -z "$AVAILABLE" ]; then
    echo "warning: 'ncu --query-metrics' failed; skipping the optional metrics" >&2
else
    for m in "${OPTIONAL_METRICS[@]}"; do
        if grep -qx "${m%%.*}" <<< "$AVAILABLE"; then
            METRIC_LIST+=("$m")
        else
            echo "note: $m not available with this ncu/GPU, skipped" >&2
        fi
    done
fi
METRICS=$(IFS=,; echo "${METRIC_LIST[*]}")

mkdir -p "$OUT_DIR/tmp"
"$NCU" --version | head -n 2
echo "clock control: $CLOCK_CONTROL; $(( ${#METRIC_LIST[@]} )) metrics"

for kernel in $KERNELS; do
    for width in $WIDTHS; do
        for batch in $BATCHES; do
            log="$OUT_DIR/${kernel}_d${width}_B${batch}.csv"
            echo "profiling $kernel d=$width B=$batch -> $log"
            # The benchmark runs a probe forward and one timed forward
            # (--warmup 0 --repeats 1). Skip the first GEMM launch so the
            # profiled one runs with warm instruction caches.
            "$NCU" --csv --print-units base \
                   --clock-control "$CLOCK_CONTROL" \
                   --metrics "$METRICS" \
                   --kernel-name regex:k_gemm \
                   --launch-skip 1 --launch-count 1 \
                   --log-file "$log" \
                   "$BENCH_BIN" --kernel "$kernel" --width "$width" --batch "$batch" \
                                --depth 1 --warmup 0 --repeats 1 --gpu-warmup 0 \
                                --out "$OUT_DIR/tmp/benchmark.csv" > /dev/null
        done
    done
done

rm -rf "$OUT_DIR/tmp"
echo "wrote $OUT_DIR"
