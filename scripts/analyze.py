#!/usr/bin/env python3
"""Turns the benchmark and profiling output into tables and figures for the report.

Inputs (in --results, default results/):
  benchmark.csv      from ./build/benchmark
  device_info.csv    written next to it by the benchmark (peak bandwidth / FLOP/s)
  ncu/*.csv          optional, from scripts/profile_kernels.sh

Outputs:
  speedup.csv        every GPU row with its CPU reference time and speedups
  ncu_summary.csv    measured DRAM traffic, occupancy, shared memory (if ncu/ exists)
  summary.md         the main tables in Markdown, ready to paste into the report
  figures/*.png      throughput, speedup, depth scaling, roofline(s)

CPU reference times: when the CPU run skipped a configuration (--cpu-max-gflop),
its time is extrapolated from the CPU run with the most work at the same width,
assuming time proportional to batch size x depth (true for the naive CPU GEMM,
whose cost per sample and per layer does not depend on the batch). Such rows
are marked cpu_time_source = extrapolated and drawn with hollow markers.

Nsight Compute numbers: performance and measured arithmetic intensity use the
useful FLOPs of the layer (2*B*d*d), not the executed FFMA count, which also
counts work on padding rows/columns (the tiled kernel always computes whole
16x16 tiles, so at B=1 it executes 16x the useful FLOPs). The ratio is reported
separately as executed_over_useful. The measured roofline's compute roof is
scaled to the SM clock ncu recorded, so a run with locked (base) clocks is drawn
against the roof it could actually reach.

Usage: python scripts/analyze.py [--results results] [--depth 4] [--batch 1024]
"""
import argparse
import io
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KERNELS = ["cpu_naive", "gpu_naive", "gpu_tiled"]
GPU_KERNELS = ["gpu_naive", "gpu_tiled"]
LABEL = {"cpu_naive": "CPU naive", "gpu_naive": "GPU naive", "gpu_tiled": "GPU tiled"}
# Fixed categorical slots 1-3: colour follows the kernel in every figure.
COLOR = {"cpu_naive": "#257de0", "gpu_naive": "#f47230", "gpu_tiled": "#00b894"}
WIDTH_MARKER = {128: "o", 512: "s", 2048: "^"}
TEXT, TEXT_2, GRID, ROOF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"


# --------------------------------------------------------------------------- style

def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.which": "major", "grid.color": GRID, "grid.linewidth": 0.7,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 6,
    })


def plot_series(ax, x, y, kernel, hollow=None, marker="o", label=None):
    """2px line + markers with a white ring; hollow markers where `hollow` is True."""
    x, y = np.asarray(x), np.asarray(y)
    color = COLOR[kernel]
    ax.plot(x, y, color=color, linewidth=2, zorder=2, label=label)
    hollow = np.zeros(len(x), bool) if hollow is None else np.asarray(hollow, bool)
    for filled in (True, False):
        m = ~hollow if filled else hollow
        if m.any():
            ax.scatter(x[m], y[m], s=40, marker=marker, zorder=3, linewidths=1.5,
                       facecolor=color if filled else "white",
                       edgecolor="white" if filled else color)


def label_line_ends(ax, items, min_gap_px=13):
    """Direct-label series at their right end, nudging labels apart vertically.
    items: list of (x, y, text). Labels use the text colour, not the series colour."""
    if not items:
        return
    # Nudge in display space, then convert back to data coordinates so the
    # placement survives a different DPI at savefig time.
    ax.figure.canvas.draw()
    to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
    pts = sorted(((to_px((x, y))[1], x, y, t) for x, y, t in items), key=lambda p: p[0])
    placed = []
    for py, x, y, t in pts:
        if placed and py - placed[-1] < min_gap_px:
            py = placed[-1] + min_gap_px
        placed.append(py)
        x_px = to_px((x, y))[0]
        _, y_label = to_data((x_px, py))
        ax.annotate(t, xy=(x, y_label), xytext=(7, 0), textcoords="offset points",
                    color=TEXT, fontsize=9, va="center", annotation_clip=False)


def log2_batch_axis(ax, batches):
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])
    ax.minorticks_off()


# --------------------------------------------------------------------------- data

def load_device_info(path):
    info = {}
    if not os.path.exists(path):
        return info
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            key, _, value = line.strip().partition(",")
            if not key:
                continue
            try:
                info[key] = float(value)
            except ValueError:
                info[key] = value
    return info


def pick(values, preferred):
    values = sorted(set(int(v) for v in values))
    if preferred is not None and preferred in values:
        return preferred
    return values[len(values) // 2]


def compute_speedup(df):
    cpu = df[df.kernel == "cpu_naive"]
    measured = {(r.batch_size, r.width, r.depth): r.time_ms for r in cpu.itertuples()}
    # ms per (sample x layer), from the CPU run with the most work at each width.
    rate = {}
    for w, g in cpu.groupby("width"):
        top = g.loc[(g.batch_size * g.depth).idxmax()]
        rate[w] = top.time_ms / (top.batch_size * top.depth)

    gpu = df[df.kernel.isin(GPU_KERNELS)]
    naive_time = {(r.batch_size, r.width, r.depth): r.time_ms
                  for r in gpu[gpu.kernel == "gpu_naive"].itertuples()}
    rows = []
    for r in gpu.itertuples():
        key = (r.batch_size, r.width, r.depth)
        if key in measured:
            cpu_ms, source = measured[key], "measured"
        elif r.width in rate:
            cpu_ms, source = rate[r.width] * r.batch_size * r.depth, "extrapolated"
        else:
            cpu_ms, source = np.nan, "missing"
        rows.append({
            "kernel": r.kernel, "batch_size": r.batch_size, "width": r.width, "depth": r.depth,
            "time_ms": r.time_ms, "cpu_time_ms": cpu_ms, "cpu_time_source": source,
            "speedup_vs_cpu": cpu_ms / r.time_ms,
            "speedup_vs_gpu_naive": naive_time.get(key, np.nan) / r.time_ms,
        })
    return pd.DataFrame(rows)


def parse_ncu_file(path):
    """Returns {metric_name: float} for the single profiled launch in an ncu --csv log."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
    if start is None:
        return None
    table = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str)

    def num(s):
        try:
            return float(str(s).replace(",", ""))
        except ValueError:
            return np.nan

    if "Metric Name" in table.columns:            # "details" layout: one row per metric
        return {r["Metric Name"]: num(r["Metric Value"]) for _, r in table.iterrows()}
    # "raw" layout: one column per metric, possibly a units row first
    last = table.iloc[-1]
    return {c: num(last[c]) for c in table.columns if "__" in c}


def load_ncu(ncu_dir, peak_bw_gbs):
    if not os.path.isdir(ncu_dir):
        return None
    rows = []
    for name in sorted(os.listdir(ncu_dir)):
        m = re.fullmatch(r"(gpu_naive|gpu_tiled)_d(\d+)_B(\d+)\.csv", name)
        if not m:
            continue
        metrics = parse_ncu_file(os.path.join(ncu_dir, name))
        if not metrics:
            print(f"warning: no ncu metrics in {name} (profiling failed?)", file=sys.stderr)
            continue
        kernel, d, B = m.group(1), int(m.group(2)), int(m.group(3))
        g = metrics.get
        dur_s = g("gpu__time_duration.sum", np.nan) * 1e-9
        dram = g("dram__bytes_read.sum", np.nan) + g("dram__bytes_write.sum", np.nan)
        ffma = g("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", np.nan)
        useful = 2.0 * B * d * d
        executed = 2.0 * ffma if ffma == ffma and ffma > 0 else np.nan
        ideal = 4.0 * (B * d + d * d + d + B * d)
        rows.append({
            "kernel": kernel, "width": d, "batch_size": B,
            "duration_us": dur_s * 1e6,
            "sm_clock_mhz": g("sm__cycles_elapsed.avg.per_second", np.nan) / 1e6,
            "dram_bytes": dram, "ideal_bytes": ideal, "dram_over_ideal": dram / ideal,
            "flops_useful": useful,
            "flops_executed": executed,
            "executed_over_useful": executed / useful,
            "gflops": useful / dur_s / 1e9,
            "arithmetic_intensity_dram": useful / dram,
            "dram_bandwidth_gbs": dram / dur_s / 1e9,
            "dram_pct_of_peak": g("dram__throughput.avg.pct_of_peak_sustained_elapsed", np.nan),
            "sm_pct_of_peak": g("sm__throughput.avg.pct_of_peak_sustained_elapsed", np.nan),
            "achieved_occupancy_pct": g("sm__warps_active.avg.pct_of_peak_sustained_active", np.nan),
            "theoretical_occupancy_pct": g("sm__maximum_warps_per_active_cycle_pct", np.nan),
            "shared_ld_wavefronts": g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", np.nan),
            "static_smem_bytes": g("launch__shared_mem_per_block_static", np.nan),
            "registers_per_thread": g("launch__registers_per_thread", np.nan),
            # optional metrics (NaN when the profiler run did not collect them)
            "shared_ld_bank_conflicts": g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", np.nan),
            "shared_ld_instructions": g("smsp__inst_executed_op_shared_ld.sum", np.nan),
            "lsu_pipe_pct": g("sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active", np.nan),
            "fma_pipe_pct": g("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active", np.nan),
            "issue_active_pct": g("smsp__issue_active.avg.pct_of_peak_sustained_active", np.nan),
            "l1tex_pct_of_peak": g("l1tex__throughput.avg.pct_of_peak_sustained_active", np.nan),
            "l2_pct_of_peak": g("lts__throughput.avg.pct_of_peak_sustained_elapsed", np.nan),
            "stall_mio_throttle": g("smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio", np.nan),
            "stall_short_scoreboard": g("smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio", np.nan),
            "stall_long_scoreboard": g("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio", np.nan),
            "stall_lg_throttle": g("smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio", np.nan),
        })
    if not rows:
        return None
    out = pd.DataFrame(rows).sort_values(["width", "batch_size", "kernel"]).reset_index(drop=True)
    out = out.dropna(axis=1, how="all")   # drop optional metrics that were not collected
    if peak_bw_gbs:
        out["dram_bandwidth_pct_of_spec"] = 100.0 * out.dram_bandwidth_gbs / peak_bw_gbs
    return out


# --------------------------------------------------------------------------- figures

def facet_axes(widths, sharey=True):
    fig, axes = plt.subplots(1, len(widths), figsize=(4.4 * len(widths), 3.8), gridspec_kw={"wspace": 0.38},
                             sharey=sharey, squeeze=False)
    return fig, axes[0]


def fig_throughput(df, depth, out):
    sel = df[df.depth == depth]
    widths = sorted(sel.width.unique())
    batches = sorted(sel.batch_size.unique())
    fig, axes = facet_axes(widths)
    for ax, w in zip(axes, widths):
        ends = []
        for k in KERNELS:
            s = sel[(sel.kernel == k) & (sel.width == w)].sort_values("batch_size")
            if s.empty:
                continue
            plot_series(ax, s.batch_size, s.throughput_samples_per_sec, k, label=LABEL[k])
            ends.append((s.batch_size.iloc[-1], s.throughput_samples_per_sec.iloc[-1], LABEL[k]))
        ax.set_yscale("log")
        log2_batch_axis(ax, batches)
        ax.set_title(f"width d = {w}")
        ax.set_xlabel("batch size B")
        label_line_ends(ax, ends)
    axes[0].set_ylabel("throughput (samples / s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(f"Throughput vs batch size ({depth} Linear layer{'s' if depth > 1 else ''})",
                 y=1.12, fontsize=12)
    fig.savefig(out)
    plt.close(fig)


def fig_speedup(sp, depth, out):
    sel = sp[(sp.depth == depth) & sp.speedup_vs_cpu.notna()]
    if sel.empty:
        return False
    widths = sorted(sel.width.unique())
    batches = sorted(sel.batch_size.unique())
    fig, axes = facet_axes(widths)
    for ax, w in zip(axes, widths):
        ax.axhline(1.0, color=ROOF, linewidth=1, linestyle="--", zorder=1)
        ends = []
        for k in GPU_KERNELS:
            s = sel[(sel.kernel == k) & (sel.width == w)].sort_values("batch_size")
            if s.empty:
                continue
            plot_series(ax, s.batch_size, s.speedup_vs_cpu, k,
                        hollow=s.cpu_time_source == "extrapolated", label=LABEL[k])
            ends.append((s.batch_size.iloc[-1], s.speedup_vs_cpu.iloc[-1], LABEL[k]))
        ax.set_yscale("log")
        log2_batch_axis(ax, batches)
        ax.set_title(f"width d = {w}")
        ax.set_xlabel("batch size B")
        label_line_ends(ax, ends)
    axes[0].set_ylabel("speedup over CPU naive (×)")
    axes[0].text(0.02, 0.02, "dashed: CPU baseline (1×)", transform=axes[0].transAxes,
                 color=TEXT_2, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    note = "  (hollow markers: CPU time extrapolated)" if (sel.cpu_time_source == "extrapolated").any() else ""
    fig.suptitle(f"Speedup over the CPU baseline ({depth} Linear layer{'s' if depth > 1 else ''}){note}",
                 y=1.12, fontsize=12)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_depth(df, batch, out):
    sel = df[df.batch_size == batch]
    if sel.depth.nunique() < 2:
        return False
    widths = sorted(sel.width.unique())
    depths = sorted(sel.depth.unique())
    fig, axes = facet_axes(widths, sharey=False)
    for ax, w in zip(axes, widths):
        ends = []
        for k in KERNELS:
            s = sel[(sel.kernel == k) & (sel.width == w)].sort_values("depth")
            if s.empty:
                continue
            plot_series(ax, s.depth, s.time_ms, k, label=LABEL[k])
            ends.append((s.depth.iloc[-1], s.time_ms.iloc[-1], LABEL[k]))
        ax.set_yscale("log")
        ax.set_xscale("log", base=2)
        ax.set_xticks(depths)
        ax.set_xticklabels([str(d) for d in depths])
        ax.minorticks_off()
        ax.set_title(f"width d = {w}")
        ax.set_xlabel("depth (Linear layers)")
        label_line_ends(ax, ends)
    axes[0].set_ylabel("time per forward pass (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(f"Forward-pass time vs depth (B = {batch})", y=1.12, fontsize=12)
    fig.savefig(out)
    plt.close(fig)
    return True


def draw_roofs(ax, peak_bw_gbs, peak_gflops, x_lo, x_hi):
    ridge = peak_gflops / peak_bw_gbs
    x_lo, x_hi = min(x_lo, ridge / 8), max(x_hi, ridge * 4)
    xs = np.logspace(np.log10(x_lo), np.log10(x_hi), 200)
    ax.plot(xs, np.minimum(peak_bw_gbs * xs, peak_gflops), color=ROOF, linewidth=2, zorder=1)
    ax.text(x_lo * 1.15, peak_bw_gbs * x_lo * 1.15 * 1.4,
            f"DRAM {peak_bw_gbs:.0f} GB/s", color=TEXT_2, fontsize=8)
    ax.text(x_hi / 1.1, peak_gflops * 1.12, f"FP32 peak {peak_gflops / 1000:.1f} TFLOP/s",
            color=TEXT_2, fontsize=8, ha="right")
    ax.axvline(ridge, color=GRID, linewidth=1, zorder=0)
    ax.text(ridge * 1.1, peak_gflops / 1.25, f"ridge {ridge:.1f} FLOP/B", color=TEXT_2,
            fontsize=8, va="top")
    ax.set_xlim(x_lo, x_hi)


def roofline_legends(ax, kernels, widths):
    from matplotlib.lines import Line2D
    k_handles = [Line2D([], [], color=COLOR[k], marker="o", linestyle="", markersize=7,
                        markeredgecolor="white", label=LABEL[k]) for k in kernels]
    w_handles = [Line2D([], [], color=TEXT_2, marker=WIDTH_MARKER.get(w, "o"), linestyle="",
                        markersize=7, label=f"d = {w}") for w in widths]
    leg = ax.legend(handles=k_handles, loc="upper left", title="kernel", title_fontsize=9)
    ax.add_artist(leg)
    ax.legend(handles=w_handles, loc="lower right", title="width", title_fontsize=9)


def fig_roofline(points, x_col, y_col, device, title, out, size_by_batch=True, peak_gflops=None):
    """points: DataFrame with kernel, width, batch_size, x_col, y_col.
    peak_gflops overrides the device's compute roof (e.g. scaled to a measured clock)."""
    bw = device.get("peak_memory_bandwidth_gbs")
    peak = peak_gflops if peak_gflops else device.get("peak_fp32_gflops")
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xscale("log")
    ax.set_yscale("log")
    if bw and peak:
        draw_roofs(ax, bw, peak, points[x_col].min() / 1.5, points[x_col].max() * 1.5)
    batches = sorted(points.batch_size.unique())
    sizes = {b: 28 + 70 * i / max(1, len(batches) - 1) for i, b in enumerate(batches)}
    for k in GPU_KERNELS:
        for w in sorted(points.width.unique()):
            s = points[(points.kernel == k) & (points.width == w)].sort_values("batch_size")
            if s.empty:
                continue
            ax.plot(s[x_col], s[y_col], color=COLOR[k], linewidth=1, alpha=0.5, zorder=2)
            ax.scatter(s[x_col], s[y_col], color=COLOR[k], marker=WIDTH_MARKER.get(w, "o"),
                       s=[sizes[b] for b in s.batch_size] if size_by_batch else 40,
                       edgecolor="white", linewidths=1.2, zorder=3)
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("performance (GFLOP / s)")
    ax.set_title(title)
    roofline_legends(ax, [k for k in GPU_KERNELS if (points.kernel == k).any()],
                     sorted(points.width.unique()))
    ax.text(0.99, -0.17, f"marker size grows with batch size ({batches[0]} to {batches[-1]})",
            transform=ax.transAxes, ha="right", color=TEXT_2, fontsize=8)
    if not (bw and peak):
        ax.text(0.5, 0.5, "device_info.csv missing: no roofs drawn", transform=ax.transAxes,
                ha="center", color=TEXT_2)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- tables

def md_table(df, floatfmt=".3g"):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def write_summary(path, df, sp, ncu, depth, device):
    lines = ["# Benchmark summary", ""]
    if device:
        lines += [f"Device: {device.get('name', '?')} (CC {device.get('compute_capability', '?')}), "
                  f"peak DRAM {device.get('peak_memory_bandwidth_gbs', float('nan')):.0f} GB/s, "
                  f"peak FP32 {device.get('peak_fp32_gflops', float('nan')):.0f} GFLOP/s "
                  "(theoretical, boost clock).", ""]

    sel = df[df.depth == depth]
    piv = sel.pivot_table(index=["width", "batch_size"], columns="kernel",
                          values="throughput_samples_per_sec").reset_index()
    lines += [f"## Throughput (samples/s), depth {depth}", "", md_table(piv), ""]

    piv = sel.pivot_table(index=["width", "batch_size"], columns="kernel", values="gflops").reset_index()
    lines += [f"## Performance (GFLOP/s), depth {depth}", "", md_table(piv), ""]

    piv = sel[sel.kernel != "cpu_naive"].pivot_table(
        index=["width", "batch_size"], columns="kernel", values="effective_bandwidth_gbs").reset_index()
    if not piv.empty:
        lines += [f"## Effective bandwidth (GB/s, ideal traffic / time), depth {depth}", "",
                  md_table(piv), ""]

    if sp is not None and not sp.empty:
        s = sp[sp.depth == depth]
        piv = s.pivot_table(index=["width", "batch_size"], columns="kernel",
                            values="speedup_vs_cpu").reset_index()
        tiled = s[s.kernel == "gpu_tiled"][["width", "batch_size", "speedup_vs_gpu_naive"]]
        piv = piv.merge(tiled.rename(columns={"speedup_vs_gpu_naive": "tiled_over_naive"}),
                        on=["width", "batch_size"], how="left")
        lines += [f"## Speedup over CPU naive (×), depth {depth}", "", md_table(piv), ""]
        if (s.cpu_time_source == "extrapolated").any():
            lines += ["Some CPU times are extrapolated (see speedup.csv, cpu_time_source).", ""]

    occ = df[df.kernel != "cpu_naive"].groupby(["kernel", "width"])[
        ["occupancy_pct", "shared_mem_bytes_per_block"]].first().reset_index()
    if not occ.empty:
        lines += ["## Theoretical occupancy (occupancy API)", "", md_table(occ), ""]

    if ncu is not None:
        cols = ["kernel", "width", "batch_size", "duration_us", "sm_clock_mhz", "gflops",
                "executed_over_useful", "dram_over_ideal", "arithmetic_intensity_dram",
                "dram_bandwidth_gbs", "dram_pct_of_peak", "sm_pct_of_peak",
                "achieved_occupancy_pct", "theoretical_occupancy_pct"]
        lines += ["## Nsight Compute (one GEMM launch, depth 1)", "",
                  "gflops and arithmetic_intensity_dram use useful FLOPs (2·B·d²); "
                  "executed_over_useful = executed FFMA FLOPs / useful FLOPs (padding work).", "",
                  md_table(ncu[[c for c in cols if c in ncu.columns]]), ""]
        cols = ["kernel", "width", "batch_size", "issue_active_pct", "fma_pipe_pct", "lsu_pipe_pct",
                "l1tex_pct_of_peak", "l2_pct_of_peak", "shared_ld_wavefronts",
                "shared_ld_bank_conflicts", "stall_mio_throttle", "stall_short_scoreboard",
                "stall_long_scoreboard", "stall_lg_throttle"]
        present = [c for c in cols if c in ncu.columns]
        if len(present) > 3:
            lines += ["## Nsight Compute: where the time goes", "",
                      "Pipe/issue/cache columns are % of peak; stall columns are the average number "
                      "of warps stalled for that reason per issued instruction (higher = bigger "
                      "bottleneck).", "", md_table(ncu[present]), ""]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--depth", type=int, default=4, help="depth used in the per-depth figures/tables")
    ap.add_argument("--batch", type=int, default=1024, help="batch size used in the depth figure")
    args = ap.parse_args()

    bench_path = os.path.join(args.results, "benchmark.csv")
    if not os.path.exists(bench_path):
        sys.exit(f"error: {bench_path} not found; run the benchmark first")
    df = pd.read_csv(bench_path)
    device = load_device_info(os.path.join(args.results, "device_info.csv"))
    fig_dir = os.path.join(args.results, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    setup_style()

    depth = pick(df.depth, args.depth)
    batch = pick(df.batch_size, args.batch)
    written = []

    fig_throughput(df, depth, os.path.join(fig_dir, "throughput_vs_batch.png"))
    written.append("throughput_vs_batch.png")

    sp = None
    if (df.kernel == "cpu_naive").any() and df.kernel.isin(GPU_KERNELS).any():
        sp = compute_speedup(df)
        sp.to_csv(os.path.join(args.results, "speedup.csv"), index=False)
        if fig_speedup(sp, depth, os.path.join(fig_dir, "speedup_vs_batch.png")):
            written.append("speedup_vs_batch.png")

    if fig_depth(df, batch, os.path.join(fig_dir, "time_vs_depth.png")):
        written.append("time_vs_depth.png")

    gpu = df[(df.kernel.isin(GPU_KERNELS)) & (df.depth == depth)]
    if not gpu.empty:
        fig_roofline(gpu, "arithmetic_intensity", "gflops", device,
                     f"Roofline, ideal traffic (depth {depth})",
                     os.path.join(fig_dir, "roofline.png"))
        written.append("roofline.png")

    ncu = load_ncu(os.path.join(args.results, "ncu"), device.get("peak_memory_bandwidth_gbs"))
    if ncu is not None:
        ncu.to_csv(os.path.join(args.results, "ncu_summary.csv"), index=False)
        peak, title = device.get("peak_fp32_gflops"), "Roofline, measured DRAM traffic (Nsight Compute, one layer)"
        boost_khz = device.get("sm_clock_khz")
        if "sm_clock_mhz" in ncu.columns and peak and boost_khz:
            clock_mhz = float(ncu.sm_clock_mhz.median())
            peak = peak * clock_mhz * 1e3 / boost_khz
            title += f"\ncompute roof at the profiled SM clock, {clock_mhz:.0f} MHz (boost {boost_khz / 1e3:.0f} MHz)"
            print(f"ncu SM clock: median {clock_mhz:.0f} MHz, range "
                  f"{ncu.sm_clock_mhz.min():.0f}-{ncu.sm_clock_mhz.max():.0f} MHz")
        fig_roofline(ncu, "arithmetic_intensity_dram", "gflops", device, title,
                     os.path.join(fig_dir, "roofline_measured.png"), peak_gflops=peak)
        written.append("roofline_measured.png")

    write_summary(os.path.join(args.results, "summary.md"), df, sp, ncu, depth, device)

    print(f"depth used for per-depth figures: {depth}; batch used for depth figure: {batch}")
    print("wrote", os.path.join(args.results, "summary.md"))
    for name in written:
        print("wrote", os.path.join(fig_dir, name))
    if not device and any(n.startswith("roofline") for n in written):
        print("warning: device_info.csv missing, rooflines drawn without roofs", file=sys.stderr)


if __name__ == "__main__":
    main()
