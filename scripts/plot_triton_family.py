"""Triton baselines vs Triton FlashAttention variants, with Nsight Compute DRAM traffic.

    python -m scripts.plot_triton_family results/triton_family/<gpu-slug> [--ncu /tmp/prof/ncu_summary_4096.txt]

Writes runtime.png, memory.png, speedup_vs_naive.csv and (with --ncu) dram_traffic.png.
All methods are Triton, so differences come from the algorithm and kernel schedule, not the toolchain.
The --ncu file is the stdout of scripts/ncu_dram.sh (the TOTAL lines are parsed).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STYLE = {  # method -> (label, colour, linestyle)
    "triton_naive": ("naive", "tab:blue", "-"),
    "triton_rabe_staats": ("Rabe-Staats", "tab:orange", "-"),
    "triton_fa1": ("FA1", "tab:green", "--"),
    "triton_fa2": ("FA2", "tab:red", "--"),
    "triton_fa3": ("FA3 (pipelined order)", "tab:purple", "--"),
    "triton_fa4": ("FA4 (sw exp2, lazy rescale)", "tab:brown", "--"),
}
PASSES = ("forward", "forward_backward")
MASKS = ("noncausal", "causal")


def _grid(runs, oom, metric, ylabel, title, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            for m, (label, color, ls) in STYLE.items():
                d = runs[(runs.method == m) & (runs.pass_type == pt) & (runs["mask"] == mk)]
                if d.empty:
                    continue
                g = d.groupby("N")[metric]
                med = g.median()
                ax.plot(med.index, med.values, ls, color=color, marker="o", ms=3.5, label=label)
                ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values,
                                color=color, alpha=0.12, linewidth=0)
                o = oom[(oom.method == m) & (oom.pass_type == pt) & (oom["mask"] == mk)]
                if len(o):
                    ax.plot([o.N.min()], [med.values[-1]], "x", color=color, ms=9, mew=2)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N")
            ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8)
    cfg = f"{runs.gpu.iloc[0]}, {runs.precision.iloc[0]}, batch {runs.batch_size.iloc[0]}, {runs.heads.iloc[0]} heads, d={runs.head_dim.iloc[0]}"
    fig.suptitle(f"{title}\n{cfg}   (x = out of memory)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def _dram(ncu_path: Path, out: Path):
    rows = []
    for line in ncu_path.read_text().splitlines():
        m = re.match(r"TOTAL (\S+) (\S+) N=(\d+)\s+read_MB ([\d.]+)\s+write_MB ([\d.]+)\s+gpu_time_us ([\d.]+)", line)
        if m:
            rows.append(dict(method=m[1], mode=m[2], N=int(m[3]), read=float(m[4]), write=float(m[5]), us=float(m[6])))
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mode, title in ((axes[0], "fwd", "forward"), (axes[1], "bwd", "forward + backward")):
        d = df[df["mode"] == mode].set_index("method").reindex([m for m in STYLE if m in set(df[df["mode"] == mode].method)])
        x = list(range(len(d)))
        w = 0.38
        ax.bar([i - w / 2 for i in x], d.read, w, color="tab:blue", label="HBM read")
        ax.bar([i + w / 2 for i in x], d.write, w, color="tab:orange", label="HBM write")
        for xi, (r, wr) in enumerate(zip(d.read, d.write)):
            ax.text(xi - w / 2, r, f"{r:,.0f}", ha="center", va="bottom", fontsize=7)
            ax.text(xi + w / 2, wr, f"{wr:,.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([STYLE[m][0].split(" (")[0] for m in d.index], rotation=20)
        ax.set_ylim(0.5, None)
        ax.set_yscale("log")
        ax.set_ylabel("DRAM traffic per call (MB, log)")
        ax.set_title(title)
        ax.grid(True, axis="y", which="both", alpha=0.3)
    axes[0].legend()
    n = int(df.N.iloc[0])
    fig.suptitle(f"Nsight Compute: HBM bytes moved by one causal call, N={n}, 8 heads, d=128, bf16, RTX 5080\n"
                 "(writes that stay in the 64 MB L2 are not counted, so small outputs read low)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "dram_traffic.png", dpi=150)
    plt.close(fig)
    df.to_csv(out / "dram_traffic.csv", index=False)
    print("wrote", out / "dram_traffic.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gpu_dir", type=Path)
    p.add_argument("--ncu", type=Path, default=None)
    args = p.parse_args()
    runs = pd.read_csv(args.gpu_dir / "runs.csv")
    oom_p = args.gpu_dir / "oom.csv"
    oom = pd.read_csv(oom_p) if oom_p.exists() else pd.DataFrame(columns=["method", "pass_type", "mask", "N"])
    _grid(runs, oom, "runtime_ms", "runtime (ms)", "Triton baselines vs Triton FlashAttention: runtime", args.gpu_dir / "runtime.png")
    _grid(runs, oom, "peak_memory_mb", "peak memory above inputs (MB)", "Triton baselines vs Triton FlashAttention: memory",
          args.gpu_dir / "memory.png")
    med = runs.groupby(["method", "pass_type", "mask", "N"]).runtime_ms.median().unstack("method")
    sp = pd.concat({f"{m}": (med["triton_naive"] / med[m]) for m in STYLE if m in med and m != "triton_naive"}, axis=1)
    sp.round(2).reset_index().to_csv(args.gpu_dir / "speedup_vs_naive.csv", index=False)
    print("wrote", args.gpu_dir / "speedup_vs_naive.csv")
    if args.ncu:
        _dram(args.ncu, args.gpu_dir)


if __name__ == "__main__":
    main()