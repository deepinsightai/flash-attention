"""Plots and summary tables for the A100 (Lambda) session.

    python -m scripts.plot_a100 <session>/extracted/bench --out results/a100-lambda

Reads results_primary (PyTorch baselines vs CUDA references), results_rq2 (Triton kernels vs CUDA
flash-attn and the Triton tutorial kernel) and results_rq2_fa1venv (CUDA FlashAttention-1), and writes:

    fig1_primary_runtime.png      runtime vs N, all primary methods
    fig2_primary_memory.png       peak memory vs N
    fig3_primary_flash_speedup.png  how much faster flash_attn is than each baseline (crossovers)
    fig4_primary_accuracy.png     relative error vs the FP64 reference
    fig5_rq2_runtime.png          Triton family vs CUDA flash-attn, runtime
    fig6_rq2_ratio.png            Triton time / CUDA flash_attn time (the backward gap)
    fig7_rq2_memory.png           peak memory, Triton family vs flash_attn
    tables/*.csv                  the medians the figures are drawn from

Lines are medians over 10 repeats; the band is the interquartile range. x marks the first N that ran out of memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GPU_DIR = "nvidia-a100-sxm4-40gb-40gb"
PASSES = ("forward", "forward_backward")
MASKS = ("noncausal", "causal")

STYLE = {  # method -> (label, colour, linestyle, marker)
    "naive": ("naive (PyTorch)", "tab:blue", "-", "o"),
    "sdpa_math": ("SDPA math", "tab:cyan", ":", "o"),
    "rabe_staats": ("Rabe-Staats (PyTorch)", "tab:orange", "-", "o"),
    "performer": ("Performer", "tab:pink", "-", "^"),
    "linformer": ("Linformer", "tab:gray", "-", "v"),
    "sdpa_efficient": ("SDPA mem-efficient", "tab:olive", "--", "s"),
    "sdpa_flash": ("SDPA flash", "tab:green", "--", "s"),
    "flash_attn": ("flash-attn 2.8 (CUDA FA2)", "tab:red", "-", "D"),
    "flash_attn_v1": ("flash-attn 1.x (CUDA FA1)", "tab:purple", "-", "D"),
    "triton_naive": ("Triton naive", "tab:blue", "-", "o"),
    "triton_rabe_staats": ("Triton Rabe-Staats", "tab:orange", "-", "o"),
    "triton_fa1": ("Triton FA1", "tab:green", "--", "s"),
    "triton_fa2": ("Triton FA2", "tab:brown", "--", "s"),
    "tutorial_fa2": ("Triton tutorial FA2", "tab:gray", ":", "x"),
}


def load(d: Path, name: str):
    base = d / name / GPU_DIR
    runs = pd.read_csv(base / "runs.csv")
    oom = pd.read_csv(base / "oom.csv") if (base / "oom.csv").exists() else pd.DataFrame(columns=["method", "pass_type", "mask", "N"])
    return runs, oom


def _grid(runs, oom, metric, ylabel, title, path, methods, ylog=True, ref=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            for m in methods:
                d = runs[(runs.method == m) & (runs.pass_type == pt) & (runs["mask"] == mk)]
                if d.empty:
                    continue
                label, color, ls, marker = STYLE[m]
                g = d.groupby("N")[metric]
                med = g.median()
                ax.plot(med.index, med.values, ls, color=color, marker=marker, ms=4, lw=1.6, label=label)
                ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values, color=color, alpha=0.12, linewidth=0)
                o = oom[(oom.method == m) & (oom.pass_type == pt) & (oom["mask"] == mk)]
                if len(o):
                    ax.plot([o.N.min()], [med.values[-1]], "x", color=color, ms=9, mew=2)
            ax.set_xscale("log", base=2)
            if ylog:
                ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N")
            ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def _cfg(runs, prec=None):
    r = runs if prec is None else runs[runs.precision == prec]
    return (f"{r.gpu.iloc[0]}, {'/'.join(sorted(r.precision.unique()))}, batch {r.batch_size.iloc[0]}, "
            f"{r.heads.iloc[0]} heads, d={r.head_dim.iloc[0]}")


def primary_figs(runs, oom, out: Path):
    methods = ["naive", "sdpa_math", "rabe_staats", "performer", "linformer", "sdpa_efficient", "sdpa_flash", "flash_attn"]
    cfg = _cfg(runs)
    _grid(runs, oom, "runtime_ms", "runtime (ms)", f"Primary study: runtime\n{cfg}   (x = out of memory)",
          out / "fig1_primary_runtime.png", methods)
    _grid(runs, oom, "peak_memory_mb", "peak memory above inputs (MB)", f"Primary study: peak memory\n{cfg}   (x = out of memory)",
          out / "fig2_primary_memory.png", methods)

    # speedup of the CUDA FlashAttention-2 over each baseline: >1 means flash-attn is faster
    med = runs.groupby(["method", "pass_type", "mask", "N"]).runtime_ms.median().unstack("method")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            sub = med.xs((pt, mk), level=("pass_type", "mask"))
            for m in ("naive", "rabe_staats", "performer", "linformer", "sdpa_efficient"):
                if m in sub and "flash_attn" in sub:
                    ratio = (sub[m] / sub["flash_attn"]).dropna()
                    if len(ratio):
                        label, color, ls, marker = STYLE[m]
                        ax.plot(ratio.index, ratio.values, ls, color=color, marker=marker, ms=4, label=label)
            ax.axhline(1.0, color="k", lw=1)
            ax.text(0.99, 0.03, "below 1: baseline is faster", transform=ax.transAxes, ha="right", fontsize=7.5)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N")
            ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel("baseline time / flash-attn time")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"How much faster CUDA FlashAttention-2 is than each baseline\n{cfg}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig3_primary_flash_speedup.png", dpi=150)
    plt.close(fig)
    print("wrote", out / "fig3_primary_flash_speedup.png")

    # accuracy against the FP64 reference (only measured where the reference fits)
    e = runs[runs.numerical_error.notna() & (runs.pass_type == "forward")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, mk in zip(axes, MASKS):
        for m in methods:
            d = e[(e.method == m) & (e["mask"] == mk)]
            if d.empty:
                continue
            label, color, ls, marker = STYLE[m]
            med_e = d.groupby("N").numerical_error.median()
            ax.plot(med_e.index, med_e.values, ls, color=color, marker=marker, ms=5, label=label)
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(mk)
        ax.set_xlabel("sequence length N")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("relative Frobenius error vs FP64 reference")
    axes[0].legend(fontsize=7.5)
    fig.suptitle(f"Forward accuracy (random Gaussian q, k, v; error of 1 = no better than outputting zero)\n{cfg}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig4_primary_accuracy.png", dpi=150)
    plt.close(fig)
    print("wrote", out / "fig4_primary_accuracy.png")


def rq2_figs(runs, oom, out: Path, prec="BF16"):
    r = runs[runs.precision == prec]
    methods = ["triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2", "flash_attn_v1", "flash_attn"]
    cfg = _cfg(r)
    _grid(r, oom, "runtime_ms", "runtime (ms)", f"Triton kernels vs CUDA flash-attn: runtime\n{cfg}   (x = out of memory)",
          out / "fig5_rq2_runtime.png", methods)
    _grid(r, oom, "peak_memory_mb", "peak memory above inputs (MB)", f"Triton kernels vs CUDA flash-attn: peak memory\n{cfg}   (x = out of memory)",
          out / "fig7_rq2_memory.png", methods)

    med = r.groupby(["method", "pass_type", "mask", "N"]).runtime_ms.median().unstack("method")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            sub = med.xs((pt, mk), level=("pass_type", "mask"))
            for m in ("triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2", "flash_attn_v1"):
                if m in sub and "flash_attn" in sub:
                    ratio = (sub[m] / sub["flash_attn"]).dropna()
                    if len(ratio):
                        label, color, ls, marker = STYLE[m]
                        ax.plot(ratio.index, ratio.values, ls, color=color, marker=marker, ms=4, label=label)
            ax.axhline(1.0, color="k", lw=1)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N")
            ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel("time / CUDA flash-attn 2 time")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Runtime relative to CUDA FlashAttention-2 (1 = parity, higher = slower)\n{cfg}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig6_rq2_ratio.png", dpi=150)
    plt.close(fig)
    print("wrote", out / "fig6_rq2_ratio.png")


def tables(p_runs, r_runs, out: Path):
    t = out / "tables"
    t.mkdir(parents=True, exist_ok=True)
    for name, runs in (("primary", p_runs), ("rq2", r_runs)):
        g = runs.groupby(["precision", "method", "mask", "pass_type", "N"])
        s = g.agg(runtime_ms_median=("runtime_ms", "median"), runtime_ms_q1=("runtime_ms", lambda x: x.quantile(.25)),
                  runtime_ms_q3=("runtime_ms", lambda x: x.quantile(.75)), peak_memory_mb=("peak_memory_mb", "median"),
                  rel_error=("numerical_error", "median"), repeats=("repeat", "nunique")).reset_index()
        s.to_csv(t / f"{name}_medians.csv", index=False)
    print("wrote", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="folder holding results_primary, results_rq2, results_rq2_fa1venv")
    ap.add_argument("--out", type=Path, default=Path("results/a100-lambda"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p_runs, p_oom = load(args.data, "results_primary")
    r_runs, r_oom = load(args.data, "results_rq2")
    f_runs, _ = load(args.data, "results_rq2_fa1venv")
    r_all = pd.concat([r_runs, f_runs], ignore_index=True)
    primary_figs(p_runs, p_oom, args.out)
    rq2_figs(r_all, r_oom, args.out)
    tables(p_runs, r_all, args.out)


if __name__ == "__main__":
    main()
