"""The final paper's two figures: one panel per research question (RQ1-RQ7), A100 and H100 data only.

# AI-assisted: whole script. Reads the CSVs written by the other paper_figures*.py scripts and the session folders.

    python -m scripts.paper_figures_final

Figure A (four panels): RQ1 runtime with memory exponent and throughput in the legend, RQ2 tiling against engineering, RQ3 error against time,
RQ4 speedup against N. Figure B (three panels): RQ5 lineage throughput, RQ6 benefit over what PyTorch ships, sparsity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.paper_figures import COL, LABEL, MK, flops, stage  # noqa: E402
from scripts.paper_figures_extra import h100_stage  # noqa: E402
from study import analysis  # noqa: E402

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 5, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.4})


def leg(a, fs=4.5, ncol=2, title=None):
    """Compact legend below the panel (outside the data area); the gap is fixed in inches so it does not depend on the figure height."""
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -LEG_GAP_IN / AXH[0]), fontsize=fs, handlelength=1.3, borderaxespad=0.0,
             labelspacing=0.2, ncol=ncol, columnspacing=0.7, handletextpad=0.4, title=title, title_fontsize=4.3)


FIG_H = [2.9]
AXH = [1.7]
BOT_IN, TOP_IN, LEG_GAP_IN = 0.86, 0.22, 0.36


def set_layout(fig):
    """Fixed inches for the legend/xlabel block below and the title above; the plotting area gets the rest."""
    h = FIG_H[0]
    fig.subplots_adjust(bottom=BOT_IN / h, top=1 - TOP_IN / h)
    AXH[0] = h - BOT_IN - TOP_IN


def xt(a, ks=(9, 11, 13, 15)):
    a.set_xscale("log", base=2)
    a.set_xticks([2**k for k in ks])
    a.set_xticklabels([f"$2^{{{k}}}$" for k in ks])


def fig_a(root, tab, out):
    AXH[0] = FIG_H[0] - BOT_IN - TOP_IN
    fig, ax = plt.subplots(1, 4, figsize=(7.1, FIG_H[0]))
    # RQ1: runtime, with memory exponent and % of peak in the legend
    s = analysis.summarize(stage(root, "rq1_S1"))
    sl = pd.read_csv(tab / "rq1_slopes_throughput.csv").set_index("method")
    g = s[(s["mask"] == "noncausal") & (s.pass_type == "forward_backward")]
    tag = {"flash_attn": "FA-2", "sdpa_efficient": "mem-eff.", "naive": "naive", "rabe_staats": "Rabe-Staats", "performer": "Performer", "linformer": "Linformer"}
    for m in ("flash_attn", "sdpa_efficient", "naive", "rabe_staats", "performer", "linformer"):
        h = g[g.method == m].sort_values("N")
        if m in sl.index:
            me = sl.loc[m, "mem_slope"]
            lab = f"{tag[m]}: N^{me:.2f}, {sl.loc[m, 'tflops_at_16K'] / 312 * 100:.0f}%"
        else:
            q = h[h.N >= 4096]
            me = np.polyfit(np.log(q.N.astype(float)), np.log(q.peak_memory_mb), 1)[0]
            lab = f"{tag[m]}: N^{me:.2f}"
        ax[0].plot(h.N, h["median"], color=COL[m], marker=MK[m], ms=2.5, lw=1, label=lab)
        ax[0].fill_between(h.N, h.q1, h.q3, color=COL[m], alpha=0.25, lw=0)
    ax[0].set_yscale("log")
    xt(ax[0])
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("forward+backward time (ms)")
    ax[0].set_title("RQ1: speed, memory, throughput", fontsize=7)
    leg(ax[0], title="method: memory exponent, % of peak")
    # RQ2: tiling vs engineering at N=4096 (128 heads and 8 heads), dots with 95% bootstrap intervals over the repeats
    rng = np.random.default_rng(0)
    d128, d8 = stage(root, "rq2_h128"), stage(root, "rq2_h8")

    def vals(d, m, pt):
        q = d[(d.method == m) & (d["mask"] == "noncausal") & (d.N == 4096) & (d.pass_type == pt)]
        return q.runtime_ms.to_numpy()
    passes = ["forward", "backward", "forward_backward"]
    x = np.arange(3)
    rows = {"tiling_128": [], "engineering_128": [], "tiling_8": []}
    for p_ in passes:
        rows["tiling_128"].append(analysis._boot_ratio(vals(d128, "triton_naive", p_), vals(d128, "triton_fa2", p_), rng))
        rows["engineering_128"].append(analysis._boot_ratio(vals(d128, "triton_fa2", p_), vals(d128, "flash_attn", p_), rng))
        rows["tiling_8"].append(analysis._boot_ratio(vals(d8, "triton_naive", p_), vals(d8, "triton_fa2", p_), rng))
    for key, off, c, mk, lab, fc in (("tiling_128", -0.18, "tab:blue", "o", "tiling, 128 heads", "tab:blue"), ("engineering_128", 0.0, "tab:gray", "s", "engineering, 128 heads", "tab:gray"),
                                     ("tiling_8", 0.18, "tab:red", "o", "tiling, 8 heads", "none")):
        v = np.array(rows[key])
        ax[1].errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=c, mfc=fc, ms=4.5, lw=0.8, capsize=1.5, zorder=3, label=lab)
    ax[1].axhline(1, color="k", lw=0.7)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["fwd", "bwd", "f+b"])
    ax[1].set_ylabel("ratio (x), N=4096, non-causal")
    ax[1].set_ylim(0.6, 3.0)
    ax[1].set_title("RQ2: tiling vs engineering", fontsize=7)
    leg(ax[1], ncol=1)
    out_rows = [dict(pass_type=p_, **{f"{k}_{n}": rows[k][i][j] for k in rows for j, n in enumerate(("ratio", "ci_lo", "ci_hi"))}) for i, p_ in enumerate(passes)]
    pd.DataFrame(out_rows).to_csv(tab / "final_rq2_panel.csv", index=False)    # RQ3: error against forward time at N=16384
    p = pd.read_csv(tab / "rq3_pareto.csv")
    for sc, ls in ((1.0, "-"), (0.25, "--")):
        q = p[(p.N == 16384) & (p.input_scale == sc)]
        for m, c, mk in (("performer", "tab:purple", "*"), ("linformer", "tab:pink", ">")):
            h = q[q.method == m].sort_values("value")
            ax[2].plot(h.runtime_ms_median, h.rel_fro, ls, color=c, marker=mk, ms=3, lw=0.9, label=f"{m.capitalize()}, std {sc}")
            ax[2].errorbar(h.runtime_ms_median, h.rel_fro, xerr=[h.runtime_ms_median - h.runtime_ms_min, h.runtime_ms_max - h.runtime_ms_median], fmt="none", ecolor=c, elinewidth=0.5, capsize=0)
    f = p[(p.N == 16384) & (p.method == "flash_attn") & (p.input_scale == 1.0)]
    ax[2].errorbar(f.runtime_ms_median, f.rel_fro, xerr=[f.runtime_ms_median - f.runtime_ms_min, f.runtime_ms_max - f.runtime_ms_median], fmt="o", color="black", ms=4.5, elinewidth=0.6, capsize=1.5, zorder=4, label="FA-2 (exact)")
    ax[2].axhline(1, color="gray", lw=0.6, ls=":")
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("forward time (ms), N=16384")
    ax[2].set_ylabel("relative error vs FP64")
    ax[2].set_title("RQ3: error against time", fontsize=7)
    leg(ax[2])
    # RQ4: speedup against N, both baselines and masks
    d = stage(root, "rq1_S1")
    for base, ls, nm in (("naive", "-", "naive"), ("sdpa_efficient", "--", "mem-eff.")):
        t = analysis.speedups(d[d.method.isin([base, "flash_attn"])], baseline=base)
        t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward")]
        for mask, c in (("noncausal", "tab:blue"), ("causal", "tab:red")):
            h = t[t["mask"] == mask].sort_values("N")
            ax[3].plot(h.N, h.speedup, ls, color=c, marker="o", ms=2.5, lw=1, label=f"{nm}, {mask.replace('non', 'non-')}")
            ax[3].fill_between(h.N, h.ci_lo, h.ci_hi, color=c, alpha=0.15, lw=0)
    ax[3].axhline(1, color="k", lw=0.7)
    ax[3].set_yscale("log")
    xt(ax[3], (9, 11, 13, 15))
    ax[3].set_xlabel("sequence length N")
    ax[3].set_ylabel("FlashAttention-2 faster by (x)")
    ax[3].set_title("RQ4: speedup vs N", fontsize=7)
    leg(ax[3], title="FA-2 faster than:")
    fig.tight_layout(pad=0.35)
    set_layout(fig)
    fig.savefig(out / "fig_final_A.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_b(root, h, tab, out):
    AXH[0] = FIG_H[0] - BOT_IN - TOP_IN
    fig, ax = plt.subplots(1, 3, figsize=(7.1, FIG_H[0]))
    # RQ5: forward throughput of each version on its GPU; band = IQR of the repeats converted to TFLOP/s
    SA = analysis.summarize(stage(root, "rq1_S1"))
    SH = analysis.summarize(h100_stage(h, "lineage_S1"))
    rows = []
    for s_, m, lab, c, mk in ((SA, "flash_attn_v1", "FA1 on A100", "tab:blue", "x"), (SA, "flash_attn", "FA2 on A100", "tab:blue", "o"),
                              (SH, "flash_attn", "FA2 on H100", "tab:red", "o"), (SH, "flash_attn_v3", "FA3 on H100", "tab:red", "D")):
        q = s_[(s_.method == m) & (s_["mask"] == "noncausal") & (s_.pass_type == "forward")].sort_values("N")
        fl = np.array([flops("forward", 1, 8, n, 128, "noncausal") for n in q.N]) / 1e12
        ax[0].plot(q.N, fl / (q["median"] * 1e-3), color=c, marker=mk, ms=3, lw=1, label=lab)
        ax[0].fill_between(q.N, fl / (q.q3 * 1e-3), fl / (q.q1 * 1e-3), color=c, alpha=0.25, lw=0)
        rows += [dict(version=lab, N=n, tflops=a, tflops_iqr_lo=b, tflops_iqr_hi=cc)
                 for n, a, b, cc in zip(q.N, fl / (q["median"] * 1e-3), fl / (q.q3 * 1e-3), fl / (q.q1 * 1e-3))]
    pd.DataFrame(rows).to_csv(tab / "final_rq5_panel.csv", index=False)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("forward TFLOP/s (non-causal)")
    ax[0].set_title("RQ5: each version on its GPU", fontsize=7)
    leg(ax[0])
    # RQ6: standalone kernel vs what PyTorch ships (backend time / standalone time)
    A = stage(root, "rq1_S1")
    H = h100_stage(h, "lineage_S1")
    rows = []
    for gpu, d, best, ls, mk in (("A100", A, "flash_attn", "-", "o"), ("H100", H, "flash_attn_v3", "--", "s")):
        for m, nm in (("sdpa_flash", "SDPA flash"), ("sdpa_cudnn", "cuDNN SDPA"), ("sdpa_efficient", "mem-efficient")):
            if gpu == "H100" and m == "sdpa_efficient":
                continue
            q = analysis.speedups(d[d.method.isin([m, best])], baseline=m)
            q = q[(q.method == best) & (q.pass_type == "forward_backward") & (q["mask"] == "noncausal")].sort_values("N")
            ax[1].plot(q.N, q.speedup, ls, color=COL[m], marker=mk, ms=2.5, lw=1, mfc=COL[m] if gpu == "A100" else "none", label=f"{nm} / {'FA2' if gpu == 'A100' else 'FA3'} ({gpu})")
            ax[1].fill_between(q.N, q.ci_lo, q.ci_hi, color=COL[m], alpha=0.15, lw=0)
            rows.append(q.assign(gpu=gpu, backend=m))
    pd.concat(rows).to_csv(tab / "final_rq6_panel.csv", index=False)
    ax[1].axhline(1, color="k", lw=0.7)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("PyTorch backend / standalone time")
    ax[1].set_title("RQ6: standalone kernel benefit", fontsize=7)
    leg(ax[1])
    # RQ7 (sparsity): speedup against the fraction of attention blocks actually computed; bars = 95% bootstrap interval (window, fused) and min-max over 5 seeds (dense dropout)
    sd = Path(root) / "session_a100" / "sparsity"
    raw = pd.read_csv(sd / "gpu_arms_raw.csv")
    rng = np.random.default_rng(0)
    base = {n: g.runtime_ms.to_numpy() for n, g in raw[raw.arm == "full"].groupby("N")}
    rows = []
    for (arm, n, win, pp), g in raw[raw.arm != "full"].groupby(["arm", "N", "window", "dropout_p"], dropna=False):
        r, lo, hi = analysis._boot_ratio(base[n], g.runtime_ms.to_numpy(), rng)
        rows.append(dict(arm=arm, N=n, window=win, dropout_p=pp, fraction=g.fraction_computed.iloc[0], speedup=r, ci_lo=lo, ci_hi=hi))
    R = pd.DataFrame(rows)
    R.to_csv(tab / "final_rq7_panel.csv", index=False)
    for n, c in ((4096, "tab:green"), (16384, "tab:orange"), (65536, "tab:red")):
        q = R[(R.arm == "window") & (R.N == n)]
        ax[2].errorbar(q.fraction, q.speedup, yerr=[q.speedup - q.ci_lo, q.ci_hi - q.speedup], fmt="o", color=c, ms=4, elinewidth=0.7, capsize=1.5, zorder=3, label=f"window, N={n}")
    fu = R[R.arm == "fused_dropout"]
    ax[2].errorbar(np.full(len(fu), 1.12), fu.speedup, yerr=[fu.speedup - fu.ci_lo, fu.ci_hi - fu.speedup], fmt="x", color="tab:gray", ms=4, elinewidth=0.6, capsize=0, label="fused dropout")
    seeds = pd.read_csv(sd / "dropout_seed_results.csv")
    seeds = seeds[seeds.dropout > 0].groupby(["length", "dropout"]).speedup.agg(["median", "min", "max"]).reset_index()
    ax[2].errorbar(np.full(len(seeds), 0.88), seeds["median"], yerr=[seeds["median"] - seeds["min"], seeds["max"] - seeds["median"]], fmt="s", mfc="none", color="tab:blue", ms=3, elinewidth=0.5, capsize=0, label="dense dropout (min-max)")
    xs = np.logspace(-2.2, 0, 20)
    ax[2].plot(xs, 1 / xs, color="k", lw=0.7, ls=":", label="ideal 1/fraction")
    ax[2].axhline(1, color="k", lw=0.7)
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("fraction of blocks computed")
    ax[2].set_ylabel("speedup over the dense run")
    ax[2].set_title("RQ7: zeroing vs skipping", fontsize=7)
    leg(ax[2])
    fig.tight_layout(pad=0.35)
    set_layout(fig)
    fig.savefig(out / "fig_final_B.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/a100-session-2026-11-28")
    ap.add_argument("--h100", default="data/raw/h100-session-2026-11-29")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tables", default="results_tables")
    ap.add_argument("--height", type=float, default=2.9)
    a = ap.parse_args()
    FIG_H[0] = a.height
    root, h, out, tab = Path(a.root), Path(a.h100), Path(a.out) / "figures", Path(a.tables)
    fig_a(root, tab, out)
    fig_b(root, h, tab, out)
    print("ok")


if __name__ == "__main__":
    main()












