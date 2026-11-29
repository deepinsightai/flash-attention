"""Plot Triton baselines against the PyTorch baselines from a sweep's runs.csv.

    python -m scripts.plot_triton_vs_pytorch results/<dir>/<gpu-slug> [--out DIR]

Writes runtime.png and memory.png: one panel per (pass type, mask), median over repeats with the
IQR as a band, solid = PyTorch, dashed = Triton. Configurations that ran out of memory (oom.csv)
are marked with an x at the first failing N on the x axis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAIRS = {  # colour -> (label, pytorch method, triton method)
    "tab:blue": ("naive", "naive", "triton_naive"),
    "tab:orange": ("Rabe-Staats", "rabe_staats", "triton_rabe_staats"),
}
PASSES = ("forward", "forward_backward")
MASKS = ("noncausal", "causal")


def _panel(ax, runs, oom, metric, pass_type, mask):
    for color, (label, torch_m, triton_m) in PAIRS.items():
        for method, style, impl in ((torch_m, "-", "PyTorch"), (triton_m, "--", "Triton")):
            d = runs[(runs.method == method) & (runs.pass_type == pass_type) & (runs["mask"] == mask)]
            if d.empty:
                continue
            g = d.groupby("N")[metric]
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            marker = "o" if impl == "PyTorch" else "s"
            ax.plot(med.index, med.values, style, color=color, marker=marker, ms=4, label=f"{label} ({impl})")
            ax.fill_between(med.index, q1.values, q3.values, color=color, alpha=0.15, linewidth=0)
            o = oom[(oom.method == method) & (oom.pass_type == pass_type) & (oom["mask"] == mask)] if len(oom) else oom
            if len(o):
                ax.plot([o.N.min()], [med.values[-1]], "x", color=color, ms=9, mew=2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(f"{pass_type.replace('_', ' + ')}, {mask}", fontsize=10)
    ax.set_xlabel("sequence length N")
    ax.grid(True, which="both", alpha=0.3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gpu_dir", type=Path, help="directory containing runs.csv (and oom.csv)")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    runs = pd.read_csv(args.gpu_dir / "runs.csv")
    oom_path = args.gpu_dir / "oom.csv"
    oom = pd.read_csv(oom_path) if oom_path.exists() else pd.DataFrame(columns=["method", "pass_type", "mask", "N"])
    out = args.out or args.gpu_dir
    out.mkdir(parents=True, exist_ok=True)
    gpu = runs.gpu.iloc[0]
    cfg = f"{gpu}, {runs.precision.iloc[0]}, batch {runs.batch_size.iloc[0]}, {runs.heads.iloc[0]} heads, d={runs.head_dim.iloc[0]}"

    for metric, ylabel, fname in (("runtime_ms", "runtime (ms)", "runtime.png"),
                                  ("peak_memory_mb", "peak memory above inputs (MB)", "memory.png")):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
        for i, pt in enumerate(PASSES):
            for j, mk in enumerate(MASKS):
                _panel(axes[i, j], runs, oom, metric, pt, mk)
                if j == 0:
                    axes[i, j].set_ylabel(ylabel)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Triton vs PyTorch baselines: {ylabel.split(' (')[0]}\n{cfg}   (x = out of memory)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
        print("wrote", out / fname)

    # speedup table: PyTorch / Triton median runtime, for the report
    med = runs.groupby(["method", "pass_type", "mask", "N"]).runtime_ms.median().unstack("method")
    rows = []
    for _, (label, torch_m, triton_m) in PAIRS.items():
        if torch_m in med and triton_m in med:
            r = (med[torch_m] / med[triton_m]).dropna().rename("speedup").reset_index()
            r.insert(0, "baseline", label)
            rows.append(r)
    pd.concat(rows).to_csv(out / "triton_speedup_over_pytorch.csv", index=False)
    print("wrote", out / "triton_speedup_over_pytorch.csv")


if __name__ == "__main__":
    main()