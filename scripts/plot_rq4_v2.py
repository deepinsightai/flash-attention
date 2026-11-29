"""RQ4 figure, version 2: adds FA1 (official and Triton), SDPA variants, Performer and Linformer.

    python -m scripts.plot_rq4_v2 --out figures/a100-2026-11-14/rq4_scaling_and_masking_v2.png

Panels (a) to (d) use the primary shape (batch 1, 8 heads, d=128). Panels (e) and (f) use the RQ2 shape
(batch 1, 128 heads, d=128) because FA1 was only measured there, and only forward. Performer's causal
forward+backward uses the fixed (torch.split) implementation; every other Performer number is from the
original run, which the bug did not affect (non-causal and forward-only never used the slicing loop with autograd).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.plot_a100 import STYLE

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "a100-lambda" / "tables"
FIXED = ROOT.parent / "a100-session-2026-11-14" / "extracted_final" / "bench" / "results_primary_performer_split" / "nvidia-a100-sxm4-40gb-40gb" / "runs.csv"
PEAK, H, D = 312e12, 8, 128

STYLE = dict(STYLE)
STYLE["flash_attn_v1"] = ("official FA1 (CUDA)", "tab:purple", "-", "D")
STYLE["triton_fa1"] = ("Triton FA1", "tab:green", "--", "s")
STYLE["triton_fa2"] = ("Triton FA2", "tab:brown", "--", "s")


def load():
    p = pd.read_csv(TABLES / "primary_medians.csv")
    q = pd.read_csv(TABLES / "rq2_medians.csv")
    q = q[q.precision == "BF16"]
    fx = pd.read_csv(FIXED).groupby(["N"]).runtime_ms.median()
    p = p.copy()
    sel = (p.method == "performer") & (p["mask"] == "causal") & (p.pass_type == "forward_backward")
    p.loc[sel, "runtime_ms_median"] = p.loc[sel, "N"].map(fx).values
    return p, q


def t(df, m, mk, pt, N):
    d = df[(df.method == m) & (df["mask"] == mk) & (df.pass_type == pt) & (df.N == N)]
    return d.runtime_ms_median.iloc[0] if len(d) else np.nan


def ratio_panel(ax, p, mk, title):
    Ns = sorted(p.N.unique())
    for m in ["naive", "sdpa_math", "rabe_staats", "sdpa_efficient", "performer", "linformer"]:
        if m == "linformer" and mk == "causal":
            continue
        r = [t(p, m, mk, "forward_backward", N) / t(p, "flash_attn", mk, "forward_backward", N) for N in Ns]
        ok = np.isfinite(r)
        label, color, ls, marker = STYLE[m]
        ax.plot(np.array(Ns)[ok], np.array(r)[ok], ls, color=color, marker=marker, ms=4, label=label)
    ax.axhline(1, color="k", lw=1)
    ax.axhspan(0.01, 1, color="0.92", zorder=0)
    ax.text(0.98, 0.04, "shaded: baseline faster than FA2", transform=ax.transAxes, ha="right", fontsize=7.5)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(0.012, 150)
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("sequence length N"); ax.grid(True, which="both", alpha=0.3)
    ax.set_ylabel("baseline time / FA2 time (fwd + bwd)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "figures" / "a100-2026-11-14" / "rq4_scaling_and_masking_v2.png")
    a = ap.parse_args()
    p, q = load()
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.2))

    ratio_panel(axes[0, 0], p, "noncausal", "(a) Non-causal: advantage over exact baselines grows,\nover approximate ones it shrinks and reverses")
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    ratio_panel(axes[0, 1], p, "causal", "(b) Causal (Performer = fixed code): the 9x over naive is\nlargely a baseline artifact; vs SDPA mem-efficient it stays ~2.5x")

    ax = axes[0, 2]
    Ns = sorted(p.N.unique())
    for m in ["flash_attn", "sdpa_flash", "sdpa_efficient", "naive", "sdpa_math", "rabe_staats"]:
        pct = [3.5 * 4 * N * N * D * H / (t(p, m, "noncausal", "forward_backward", N) / 1e3) / PEAK * 100 for N in Ns]
        ok = np.isfinite(pct); label, color, ls, marker = STYLE[m]
        ax.plot(np.array(Ns)[ok], np.array(pct)[ok], ls, color=color, marker=marker, ms=4, label=label, lw=2.6 if m == "flash_attn" else 1.4)
    ax.set_xscale("log", base=2); ax.set_ylim(0, 75); ax.set_title("(c) Why: FA2 reaches 61 to 65% of peak, the other exact methods 2 to 26%\n(non-causal fwd + bwd, useful FLOPs / time)", fontsize=9.5)
    ax.set_xlabel("sequence length N"); ax.set_ylabel("% of A100 bf16 peak (312 TFLOP/s)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1, 0]
    ms = ["flash_attn", "sdpa_efficient", "rabe_staats", "sdpa_math", "naive", "performer"]
    N = 16384
    vals = [t(p, m, "causal", "forward_backward", N) / t(p, m, "noncausal", "forward_backward", N) for m in ms]
    cols = [STYLE[m][1] for m in ms]
    bars = ax.bar(range(len(ms)), vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, color="g", ls=":", lw=1.2, label="ideal mask-aware kernel (0.5)")
    ax.axhline(1.0, color="k", lw=1, label="mask gives no saving (1.0)"); ax.legend(fontsize=8, loc="upper left")
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([STYLE[m][0].replace(" (PyTorch)", "").replace(" (CUDA FA2)", "").replace("flash-attn 2.8", "FA2") for m in ms], rotation=25, fontsize=8)
    ax.set_ylabel("causal time / non-causal time"); ax.set_title(f"(d) How each method treats the mask, N={N//1024}K fwd + bwd, 8 heads.\nFA2 skips half the work; naive pays extra", fontsize=9.5)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 1]
    for m, ref in (("flash_attn_v1", "flash_attn"), ("triton_fa1", "flash_attn"), ("triton_fa2", "flash_attn")):
        for mk, ls in (("noncausal", "-"), ("causal", ":")):
            Nq = sorted(q.N.unique())
            r = [t(q, m, mk, "forward", N) / t(q, ref, mk, "forward", N) for N in Nq]
            ok = np.isfinite(r); label, color, _, marker = STYLE[m]
            ax.plot(np.array(Nq)[ok], np.array(r)[ok], ls, color=color, marker=marker, ms=4, label=f"{label} ({mk})")
    ax.axhline(1, color="k", lw=1)
    ax.set_ylim(0.9, 8.5)
    ax.set_xscale("log", base=2); ax.set_xlabel("sequence length N"); ax.set_ylabel("time / official FA2 time (forward)")
    ax.set_title("(e) FA2's advantage over FA1: grows to ~3.4x by 4K, then saturates;\nsame for both masks. 128 heads, forward only", fontsize=9.5)
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.2, loc="upper left", ncol=2)

    ax = axes[1, 2]
    fam = ["flash_attn_v1", "triton_fa1", "triton_fa2", "flash_attn"]
    xs = np.arange(len(fam)); w = 0.38
    for i, N in enumerate((4096, 16384)):
        v = [t(q, m, "causal", "forward", N) / t(q, m, "noncausal", "forward", N) for m in fam]
        bars = ax.bar(xs + (i - 0.5) * w, v, w, label=f"N={N//1024}K", color=("0.65" if i == 0 else "0.35"))
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, color="g", ls=":", lw=1.2)
    ax.set_xticks(xs); ax.set_xticklabels([STYLE[m][0].replace("flash-attn 2.8 (CUDA FA2)", "official FA2") for m in fam], rotation=20, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("causal time / non-causal time (forward)")
    ax.set_title("(f) Every fused FA kernel skips ~half the work when causal:\nblock-skipping comes from tiling, not from the FA version (128 heads)", fontsize=9.5)
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("RQ4 (v2): Does the advantage grow with N, and does it differ between causal and non-causal masking?", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.005, "A100-SXM4-40GB, bf16, d=128, 10 repeats (medians). Panels (a) to (d): batch 1, 8 heads. Panels (e), (f): batch 1, 128 heads, forward only (FA1 backward not measured). "
             "Performer causal fwd + bwd: fixed implementation. Linformer has no causal mode.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96)); a.out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=130); print("wrote", a.out)


if __name__ == "__main__":
    main()
