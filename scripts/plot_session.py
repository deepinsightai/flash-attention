"""Figures from a consolidated session folder (rq1_S1, rq2_h128, accuracy, rq3_pareto).

# AI-assisted: whole script.

    python -m scripts.plot_session --session data/raw/a100-session-2026-11-28/session_a100 --out figures/a100-2026-11-28

One message per figure, labeled axes, median with IQR band. Descriptive only: these are single-session,
single-GPU measurements (10 repeats).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from study import analysis  # noqa: E402

STYLE = {
    "naive": ("tab:red", "o"), "sdpa_math": ("tab:orange", "s"), "rabe_staats": ("tab:brown", "v"),
    "sdpa_efficient": ("tab:olive", "^"), "sdpa_flash": ("tab:green", "D"), "flash_attn": ("black", "o"),
    "flash_attn_v1": ("tab:gray", "x"), "sdpa_cudnn": ("tab:cyan", "P"), "performer": ("tab:purple", "<"),
    "linformer": ("tab:pink", ">"),
}
LABEL = {"flash_attn": "FlashAttention-2 (official)", "flash_attn_v1": "FlashAttention-1 (official)", "naive": "PyTorch naive",
         "rabe_staats": "Rabe-Staats (PyTorch)", "sdpa_math": "SDPA math", "sdpa_efficient": "SDPA mem-efficient",
         "sdpa_flash": "SDPA flash", "sdpa_cudnn": "SDPA cuDNN", "performer": "Performer", "linformer": "Linformer"}


def fig_runtime_memory(s: pd.DataFrame, out: Path, gpu: str):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for j, mask in enumerate(["noncausal", "causal"]):
        d = s[(s["mask"] == mask) & (s.pass_type == "forward_backward")]
        for m, g in d.groupby("method"):
            g = g.sort_values("N")
            c, mk = STYLE.get(m, ("k", "o"))
            ax[0, j].plot(g.N, g["median"], color=c, marker=mk, ms=4, lw=1.4, label=LABEL.get(m, m))
            ax[0, j].fill_between(g.N, g.q1, g.q3, color=c, alpha=0.2)
            ax[1, j].plot(g.N, g.peak_memory_mb, color=c, marker=mk, ms=4, lw=1.4)
        ax[0, j].set_title(f"{mask.replace('non', 'non-')} attention, forward + backward")
        ax[0, j].set_ylabel("runtime (ms), median and IQR")
        ax[1, j].set_ylabel("peak extra memory (MB)")
        ax[1, j].set_xlabel("sequence length N")
        for r in (0, 1):
            ax[r, j].set_xscale("log", base=2)
            ax[r, j].set_yscale("log")
            ax[r, j].grid(alpha=0.3, which="both", lw=0.4)
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"S1 (B=1, H=8, d=128, BF16) on {gpu}: FlashAttention-2 and SDPA flash are the fastest exact methods from 4K and use O(N) memory",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_runtime_memory_S1.png", dpi=170)
    plt.close(fig)


def fig_rq2(r: pd.DataFrame, out: Path):
    pairs = [("Naive", "triton_naive", "naive"), ("Rabe-Staats", "triton_rabe_staats", "rabe_staats"),
             ("FA1", "triton_fa1", "flash_attn_v1"), ("FA2", "triton_fa2", "flash_attn")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k, (pt, title) in enumerate([("forward", "forward"), ("forward_backward", "forward + backward")]):
        d = r[(r["mask"] == "noncausal") & (r.N == 8192) & (r.pass_type == pt)].groupby("method").runtime_ms.median()
        x = np.arange(len(pairs))
        tri = [d.get(a, np.nan) for _, a, _ in pairs]
        off = [d.get(b, np.nan) for _, _, b in pairs]
        ax[k].bar(x - 0.2, tri, 0.4, label="Triton (ours, one stack)", color="tab:blue")
        ax[k].bar(x + 0.2, off, 0.4, label="PyTorch / official CUDA", color="tab:orange")
        for xi, (t, o) in enumerate(zip(tri, off)):
            for xx, v in ((xi - 0.2, t), (xi + 0.2, o)):
                if np.isnan(v):
                    ax[k].text(xx, 0.03, "out of memory", ha="center", fontsize=7, rotation=90, transform=ax[k].get_xaxis_transform())
                else:
                    ax[k].text(xx, v * 1.08, f"{v:.0f}", ha="center", fontsize=7)
        ax[k].set_xticks(x, [p[0] for p in pairs])
        ax[k].set_yscale("log")
        ax[k].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax[k].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[k].set_ylabel("runtime (ms), median")
        ax[k].set_title(f"{title}, N = 8192, non-causal, 128 heads")
        ax[k].grid(alpha=0.3, axis="y", lw=0.4)
    ax[0].legend(fontsize=8)
    fig.suptitle("RQ2: within the Triton stack IO-awareness gives 2.5x (naive to FA2); the implementation stack changes the same algorithm by up to 5x",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig2_io_vs_engineering.png", dpi=170)
    plt.close(fig)


def fig_accuracy(a: pd.DataFrame, out: Path):
    d = a[(a["mask"] == "noncausal") & (a.N == 1024) & (a.label.isin(["flash_attn", "naive", "rabe_staats", "performer_m621", "linformer_k256"]))]
    p = d.pivot_table(index="dist", columns="label", values="rel_fro")
    order = ["normal_1", "normal_0.5", "lowrank_16", "smooth", "gpt2_layer0", "gpt2_layer5", "gpt2_layer11"]
    p = p.loc[[o for o in order if o in p.index]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.16
    for i, c in enumerate(["flash_attn", "naive", "rabe_staats", "performer_m621", "linformer_k256"]):
        ax.bar(np.arange(len(p)) + (i - 2) * w, p[c], w, label={"performer_m621": "Performer (m=621)", "linformer_k256": "Linformer (k=256)",
                                                                  "flash_attn": "FlashAttention-2", "naive": "PyTorch naive",
                                                                  "rabe_staats": "Rabe-Staats"}[c])
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.text(len(p) - 0.5, 1.15, "error = 100% of the signal", ha="right", fontsize=8)
    ax.set_xticks(np.arange(len(p)), p.index, rotation=20)
    ax.set_yscale("log")
    ax.set_ylabel("relative Frobenius error vs FP64")
    ax.set_title("RQ3, N = 1024: FA2 sits at the BF16 floor (0.002), naive and Rabe-Staats reach 0.003 to 0.015; Performer (0.6 to 5.8) and Linformer (2.7 to 10.7) are off by 60% or more of the signal on every input, including real GPT-2 activations",
                 fontsize=9)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, axis="y", lw=0.4)
    fig.tight_layout()
    fig.savefig(out / "fig3_accuracy_by_input.png", dpi=170)
    plt.close(fig)


def fig_pareto(p: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for k, n in enumerate(sorted(p.N.unique())[:2]):
        for scale, mk in ((0.25, "o"), (1.0, "s")):
            d = p[(p.N == n) & (p.input_scale == scale)]
            for m, c in (("performer", "tab:purple"), ("linformer", "tab:pink")):
                g = d[d.method == m].sort_values("runtime_ms_median")
                ax[k].plot(g.runtime_ms_median, g.rel_fro, color=c, marker=mk, ms=5, lw=1, alpha=0.9,
                           label=f"{m}, q/k std {scale}")
            e = d[d.method.isin(["flash_attn", "sdpa_flash"])]
            ax[k].scatter(e.runtime_ms_median, e.rel_fro, color="black", marker="*", s=90, zorder=5,
                          label="exact (FA2 / SDPA flash)" if scale == 0.25 else None)
        ax[k].set_xscale("log")
        ax[k].set_yscale("log")
        ax[k].set_xlabel("forward runtime (ms), median")
        ax[k].set_title(f"N = {n}, 8 heads, d = 128")
        ax[k].grid(alpha=0.3, which="both", lw=0.4)
    ax[0].set_ylabel("relative error vs FP64")
    ax[0].legend(fontsize=7)
    fig.suptitle("RQ3: at N = 4096 exact attention (stars) is faster and far more accurate than every Performer setting; at N = 16384 only Performer with m = 64 matches its time, at 17% error", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig4_error_vs_time_pareto.png", dpi=170)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    ses, out = Path(a.session), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s1 = analysis.load([str(ses / "rq1_S1")])
    gpu = s1.gpu.iloc[0].replace(" 40GB", "")
    fig_runtime_memory(analysis.summarize(s1), out, gpu)
    fig_rq2(analysis.load([str(ses / "rq2_h128")]), out)
    fig_accuracy(pd.read_csv(glob.glob(str(ses / "accuracy" / "*" / "accuracy.csv"))[0]), out)
    fig_pareto(pd.read_csv(glob.glob(str(ses / "rq3_pareto" / "*" / "pareto.csv"))[0]), out)
    print("wrote", *sorted(x.name for x in out.glob("*.png")))


if __name__ == "__main__":
    main()
