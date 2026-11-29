"""Remaining paper figures: RQ1 grid/shapes/max N, RQ2 traffic and ratios, RQ3 crossover, RQ4 mask and work, RQ5 (H100 lineage).

# AI-assisted: whole script. Uses the helpers of scripts/paper_figures.py.

    python -m scripts.paper_figures_extra --root data/raw/a100-session-2026-11-28 --h100 data/raw/h100-session-2026-11-29 --out paper --tables results_tables

Rules kept: ratios are computed inside one stage on one GPU. Numbers from different GPUs are plotted side by side
(absolute TFLOP/s) and never divided. No log-scale bars: dot plots and lines only.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.paper_figures import BANK, COL, LABEL, MK, flops, stage  # noqa: E402
from study import analysis  # noqa: E402

EXACT = ["flash_attn", "sdpa_flash", "sdpa_cudnn", "sdpa_efficient", "flash_attn_v1", "naive", "sdpa_math", "rabe_staats"]
SHAPES = {"S1": ("rq1_S1", "B=1,H=8,d=128", (1, 8, 128)), "S2": ("rq1_S2", "B=1,H=8,d=64", (1, 8, 64)),
          "S3": ("rq1_S3", "B=8,H=32,d=128", (8, 32, 128)), "S4": ("rq1_S4", "B=64,H=16,d=64", (64, 16, 64))}


def h100_stage(h: Path, name: str) -> pd.DataFrame:
    f = glob.glob(str(h / "session_h100" / name / "*" / "runs.csv"))[0]
    return analysis.normalize(pd.read_csv(f))


def xticks(a):
    a.set_xscale("log", base=2)
    a.set_xticks([2**k for k in (9, 11, 13, 15)])
    a.set_xticklabels([f"$2^{{{k}}}$" for k in (9, 11, 13, 15)])


# ---------------------------------------------------------------------------------------------------- RQ1 pass grid
def rq1_passes(root, out, tab):
    s = analysis.summarize(stage(root, "rq1_S1"))
    show = ["flash_attn", "sdpa_cudnn", "sdpa_efficient", "flash_attn_v1", "naive", "rabe_staats"]
    fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.3), sharex=True)
    for i, mask in enumerate(["noncausal", "causal"]):
        for j, pt in enumerate(["forward", "backward", "forward_backward"]):
            a = ax[i, j]
            g = s[(s["mask"] == mask) & (s.pass_type == pt)]
            for m in show:
                h = g[g.method == m].sort_values("N")
                a.plot(h.N, h["median"], color=COL[m], marker=MK[m], ms=2.5, lw=0.9, label=LABEL[m])
                a.fill_between(h.N, h.q1, h.q3, color=COL[m], alpha=0.25, lw=0)
            a.set_yscale("log")
            xticks(a)
            a.set_title(f"{mask.replace('non', 'non-')}, {pt.replace('_', ' + ')}")
            if j == 0:
                a.set_ylabel("runtime (ms)")
            if i == 1:
                a.set_xlabel("sequence length N")
    ax[0, 0].legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq1_passes.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ RQ1 shapes + max N
def rq1_shapes(root, out, tab):
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
    rows = []
    for a, k in zip(ax[:2], ("S3", "S4")):
        d = analysis.summarize(stage(root, SHAPES[k][0]))
        g = d[(d["mask"] == "noncausal") & (d.pass_type == "forward_backward")]
        for m in ["flash_attn", "sdpa_cudnn", "sdpa_efficient", "flash_attn_v1", "naive", "rabe_staats", "performer", "linformer"]:
            h = g[g.method == m].sort_values("N")
            a.plot(h.N, h["median"], color=COL[m], marker=MK[m], ms=2.5, lw=0.9, label=LABEL[m])
            a.fill_between(h.N, h.q1, h.q3, color=COL[m], alpha=0.25, lw=0)
        a.set_yscale("log")
        xticks(a)
        a.set_xlabel("sequence length N")
        a.set_title(f"({'ab'[('S3', 'S4').index(k)]}) {k}: {SHAPES[k][1]}")
    ax[0].set_ylabel("forward + backward runtime (ms)")
    ax[0].legend(frameon=False, fontsize=5, loc="upper left")
    # (c) largest N completed, dot plot per method and shape (no bars)
    y = {m: i for i, m in enumerate(["flash_attn", "sdpa_flash", "sdpa_cudnn", "sdpa_efficient", "flash_attn_v1", "rabe_staats", "linformer",
                                     "performer", "naive", "sdpa_math"][::-1])}
    for k, c, off in (("S1", "tab:blue", -0.27), ("S2", "tab:green", -0.09), ("S3", "tab:orange", 0.09), ("S4", "tab:red", 0.27)):
        d = stage(root, SHAPES[k][0])
        d = d[(d.pass_type == "forward_backward") & (d["mask"] == "noncausal")]
        mx = d.groupby("method").N.max()
        for m, v in mx.items():
            if m in y:
                ax[2].scatter(v, y[m] + off, color=c, s=9, label=k if m == "flash_attn" else None)
            rows.append(dict(shape=k, method=m, max_N_completed_fwd_bwd_noncausal=int(v)))
    ax[2].set_xscale("log", base=2)
    ax[2].set_yticks(list(y.values()))
    ax[2].set_yticklabels([LABEL[m] for m in y], fontsize=5.5)
    ax[2].set_xlabel("largest N completed")
    ax[2].set_title("(c) largest N on 40 GB")
    ax[2].legend(frameon=False, fontsize=5.5, loc="center left", ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq1_shapes.pdf")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(tab / "rq1_max_N_by_shape.csv", index=False)


# --------------------------------------------------------------------------------------------------------------- RQ2
def rq2_extra(root, out, tab):
    nc = pd.read_csv(root / "nsight" / "results_ncu" / "ncu_summary.csv")
    r = analysis.summarize(stage(root, "rq2_h128"))
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    # (a) bandwidth vs SM throughput (Nsight, N=8192, non-causal)
    mcol = {"triton_naive": "tab:blue", "triton_rabe_staats": "tab:purple", "triton_fa1": "tab:red", "flash_attn_v1": "tab:pink",
            "triton_fa2": "tab:green", "flash_attn": "black"}
    lab = {"triton_naive": "Triton naive", "triton_rabe_staats": "Triton Rabe-S.", "triton_fa1": "Triton FA1", "flash_attn_v1": "official FA1",
           "triton_fa2": "Triton FA2", "flash_attn": "official FA2"}
    n8 = nc[(nc.N == 8192) & (nc["mask"] == "noncausal")]
    for _, q in n8.iterrows():
        if q.method in mcol:
            ax[0].scatter(q.dram_bw_pct_of_peak, q.sm_throughput_pct, color=mcol[q.method], marker="o" if q["pass"] == "fwd" else "s", s=22, zorder=3)
    for m in mcol:
        q = n8[(n8.method == m) & (n8["pass"] == "fwd")]
        if len(q):
            ax[0].annotate(lab[m], (q.dram_bw_pct_of_peak.iloc[0], q.sm_throughput_pct.iloc[0]), xytext=(3, 3), textcoords="offset points", fontsize=5.5)
    ax[0].set_xlabel("HBM bandwidth used (% of peak)")
    ax[0].set_ylabel("SM throughput (% of peak)")
    ax[0].set_title("(a) circle: forward, square: fwd+bwd")
    ax[0].set_xlim(-2, 100)
    ax[0].set_ylim(0, 100)
    # (b) HBM traffic at two N, dot plot, forward (Nsight)
    y = {m: i for i, m in enumerate(["triton_naive", "triton_rabe_staats", "flash_attn_v1", "triton_fa1", "triton_fa2", "flash_attn"][::-1])}
    for n, c in ((2048, "tab:gray"), (8192, "tab:red")):
        q = nc[(nc.N == n) & (nc["mask"] == "noncausal") & (nc["pass"] == "fwd")]
        for _, w in q.iterrows():
            if w.method in y:
                ax[1].scatter(w.dram_total_MB / 1e3, y[w.method], color=c, s=14, label=f"N={n}" if w.method == "flash_attn" else None)
    ax[1].set_xscale("log")
    ax[1].set_yticks(list(y.values()))
    ax[1].set_yticklabels([lab[m] for m in y], fontsize=6)
    ax[1].set_xlabel("HBM traffic per forward call (GB)")
    ax[1].set_title("(b) traffic at two N (Nsight)")
    ax[1].legend(frameon=False, fontsize=6, loc="lower right")
    # (c) tiling and engineering ratios across N
    rr = pd.read_csv(tab / "rq2_ratios_all.csv")
    for (mask, pt), ls in ((("noncausal", "forward"), "-"), (("noncausal", "forward_backward"), "--")):
        g = rr[(rr["mask"] == mask) & (rr.pass_type == pt)].sort_values("N")
        ax[2].plot(g.N, g.IO, ls, color="tab:blue", marker="o", ms=3, label=f"tiling, {pt.replace('_', '+')}")
        ax[2].plot(g.N, g.engineering, ls, color="tab:gray", marker="s", ms=3, label=f"engineering, {pt.replace('_', '+')}")
    ax[2].axhline(1, color="k", lw=0.6)
    ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("ratio (slower / faster kernel)")
    ax[2].set_title("(c) tiling vs engineering")
    ax[2].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq2_extra.pdf")
    plt.close(fig)
    # FA1 -> FA2 panel data (Triton and official), same stage
    rows = []
    for mask in ("noncausal", "causal"):
        for pt in ("forward", "forward_backward"):
            v = r[(r["mask"] == mask) & (r.pass_type == pt)].pivot_table(index="N", columns="method", values="median")
            rows.append(pd.DataFrame({"mask": mask, "pass_type": pt, "N": v.index, "triton_fa1_over_fa2": v.triton_fa1 / v.triton_fa2,
                                      "official_fa1_over_fa2": v.flash_attn_v1 / v.flash_attn}))
    pd.concat(rows).to_csv(tab / "rq2_fa1_to_fa2.csv", index=False)


# --------------------------------------------------------------------------------------------------------------- RQ3
def rq3_crossover(root, out, tab):
    d = stage(root, "rq1_S1")
    s = analysis.summarize(d)
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
    for a, mask in zip(ax[:2], ("noncausal", "causal")):
        g = s[(s["mask"] == mask) & (s.pass_type == "forward_backward")]
        for m in ("flash_attn", "performer", "linformer", "naive"):
            h = g[g.method == m].sort_values("N")
            if len(h):
                a.plot(h.N, h["median"], color=COL[m], marker=MK[m], ms=3, lw=1, label=LABEL[m])
                a.fill_between(h.N, h.q1, h.q3, color=COL[m], alpha=0.25, lw=0)
        a.set_yscale("log")
        xticks(a)
        a.set_xlabel("sequence length N")
        a.set_title(f"({'ab'[('noncausal', 'causal').index(mask)]}) {mask.replace('non', 'non-')}, forward + backward")
    ax[0].set_ylabel("runtime (ms)")
    ax[0].legend(frameon=False, fontsize=5.5, loc="upper left")
    sp = pd.read_csv(tab / "rq3_FA2_speedup_over_approx_S1.csv")
    sp = sp[sp.pass_type == "forward_backward"]
    for approx, mask, ls, c in (("performer", "noncausal", "-", "tab:purple"), ("performer", "causal", "--", "tab:purple"),
                                ("linformer", "noncausal", "-", "tab:pink")):
        h = sp[(sp.approx == approx) & (sp["mask"] == mask)].sort_values("N")
        ax[2].plot(h.N, h.speedup, ls, color=c, marker="o", ms=3, lw=1, label=f"{approx}, {mask.replace('non', 'non-')}")
        ax[2].fill_between(h.N, h.ci_lo, h.ci_hi, color=c, alpha=0.2, lw=0)
    ax[2].axhline(1, color="k", lw=0.7)
    ax[2].set_yscale("log")
    xticks(ax[2])
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("FA2 faster by (x)")
    ax[2].set_title("(c) crossover (below 1: approx. wins)", fontsize=7.5)
    ax[2].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq3_crossover.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------- RQ4
def rq4_extra(root, out, tab):
    S1 = analysis.summarize(stage(root, "rq1_S1"))
    q = S1[(S1.N == 16384) & (S1.pass_type == "forward_backward")].pivot_table(index="method", columns="mask", values="median")
    q["ratio"] = q.causal / q.noncausal
    q = q.dropna()
    order = q.sort_values("ratio").index.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1, 1.1]})
    for i, m in enumerate(order):
        ax[0].scatter(q.loc[m, "ratio"], i, color=COL[m], marker=MK[m], s=22, zorder=3)
    ax[0].axvline(1, color="k", lw=0.7)
    ax[0].axvline(0.5, color="gray", lw=0.7, ls=":")
    ax[0].set_yticks(range(len(order)))
    ax[0].set_yticklabels([LABEL[m] for m in order], fontsize=6)
    ax[0].set_xscale("log")
    ax[0].set_xticks([0.5, 1, 2, 4])
    ax[0].set_xticklabels(["0.5", "1", "2", "4"])
    ax[0].set_xlabel("causal time / non-causal time (S1, N=16K, fwd+bwd)")
    ax[0].set_title("(a) who benefits from the mask (dotted: 0.5)")
    # (b) speedup over mem-efficient against total work B*H*N
    sp = pd.read_csv(tab / "rq4_speedups.csv")
    sp = sp[(sp.baseline == "sdpa_efficient") & (sp["mask"] == "noncausal") & (sp.pass_type == "forward_backward")]
    for k, c in (("S1", "tab:blue"), ("S2", "tab:green"), ("S3", "tab:orange"), ("S4", "tab:red")):
        B, H, _ = SHAPES[k][2]
        h = sp[sp["shape"] == k].sort_values("N")
        ax[1].plot(B * H * h.N, h.speedup, color=c, marker="o", ms=3, lw=1, label=f"{k}: {SHAPES[k][1]}")
    ax[1].axhline(1, color="gray", lw=0.6, ls=":")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("total work: batch x heads x N")
    ax[1].set_ylabel("FA2 over mem-efficient (x)")
    ax[1].set_title("(b) speedup against batch x heads x N")
    ax[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq4_extra.pdf")
    plt.close(fig)
    q.reset_index().to_csv(tab / "rq4_causal_ratio_table.csv", index=False)


# --------------------------------------------------------------------------------------------------------------- RQ5
def rq5(root, h, out, tab):
    H = h100_stage(h, "lineage_S1")
    sH = analysis.summarize(H)
    sA = analysis.summarize(stage(root, "rq1_S1"))
    sH.to_csv(tab / "rq5_H100_S1_summary.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.45))
    # (a) H100 runtime, fwd+bwd, non-causal
    g = sH[(sH["mask"] == "noncausal") & (sH.pass_type == "forward_backward")]
    names = {"flash_attn_v3": ("FlashAttention-3", "tab:red", "o"), "flash_attn": ("FlashAttention-2", "black", "o"),
             "sdpa_cudnn": ("SDPA cuDNN", "tab:cyan", "P"), "sdpa_flash": ("SDPA flash", "tab:green", "D"), "naive": ("PyTorch naive", "tab:red", "s")}
    for m, (lab, c, mk) in names.items():
        c = "tab:orange" if m == "naive" else c
        hh = g[g.method == m].sort_values("N")
        ax[0].plot(hh.N, hh["median"], color=c, marker=mk, ms=3, lw=1, label=lab, zorder=5 if m == "flash_attn" else 2)
        ax[0].fill_between(hh.N, hh.q1, hh.q3, color=c, alpha=0.25, lw=0)
    ax[0].set_yscale("log")
    xticks(ax[0])
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("runtime (ms)")
    ax[0].set_title("(a) H100 PCIe, non-causal fwd+bwd")
    ax[0].legend(frameon=False, fontsize=5.5, loc="upper left")
    # (b) FA3 over FA2 speedup, both masks and passes
    sp = analysis.speedups(H[H.method.isin(["flash_attn", "flash_attn_v3"])], baseline="flash_attn")
    sp = sp[sp.method == "flash_attn_v3"]
    sp.to_csv(tab / "rq5_FA3_over_FA2_H100.csv", index=False)
    for (mask, pt), c, ls in ((("noncausal", "forward"), "tab:blue", "-"), (("causal", "forward"), "tab:blue", "--"),
                              (("noncausal", "forward_backward"), "tab:red", "-"), (("causal", "forward_backward"), "tab:red", "--")):
        hh = sp[(sp["mask"] == mask) & (sp.pass_type == pt)].sort_values("N")
        ax[1].plot(hh.N, hh.speedup, ls, color=c, marker="o", ms=2.5, lw=1, label=f"{mask.replace('non', 'non-')}, {pt.replace('_', '+')}")
        ax[1].fill_between(hh.N, hh.ci_lo, hh.ci_hi, color=c, alpha=0.15, lw=0)
    ax[1].axhline(1, color="k", lw=0.7)
    xticks(ax[1])
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("FA3 faster than FA2 by (x)")
    ax[1].set_title("(b) FA3 over FA2, same H100")
    ax[1].legend(frameon=False, fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    # (c) lineage: absolute TFLOP/s, forward non-causal, on each GPU (never divided across GPUs)
    def tf(s, m, gpu_h):
        t = s[(s.method == m) & (s["mask"] == "noncausal") & (s.pass_type == "forward")].sort_values("N")
        return t.N, [flops("forward", 1, 8, n, 128, "noncausal") / (x * 1e-3) / 1e12 for n, x in zip(t.N, t["median"])]
    rows = []
    for s, m, lab, c, mk, ls in ((sA, "flash_attn_v1", "FA1 (A100)", "tab:blue", "x", "-"), (sA, "flash_attn", "FA2 (A100)", "tab:blue", "o", "-"),
                                 (sH, "flash_attn", "FA2 (H100)", "tab:red", "o", "--"), (sH, "flash_attn_v3", "FA3 (H100)", "tab:red", "D", "--")):
        n, y = tf(s, m, None)
        ax[2].plot(n, y, ls, color=c, marker=mk, ms=3, lw=1, label=lab)
        rows += [dict(version=lab, N=a, tflops=b) for a, b in zip(n, y)]
    pd.DataFrame(rows).to_csv(tab / "rq5_lineage_tflops_forward.csv", index=False)
    xticks(ax[2])
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("forward TFLOP/s (non-causal)")
    ax[2].set_title("(c) lineage, one line per GPU")
    ax[2].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq5.pdf")
    plt.close(fig)

    # Figure 5b: Triton stack on H100 against A100, accuracy, and run-to-run spread (throttling evidence)
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
    tH = analysis.summarize(h100_stage(h, "lineage_triton"))
    tA = analysis.summarize(stage(root, "rq2_h128"))
    rows = []
    for gpu, s in (("A100", tA), ("H100", tH)):
        for pt in ("forward", "backward", "forward_backward"):
            v = s[(s["mask"] == "noncausal") & (s.N == 4096) & (s.pass_type == pt)].set_index("method")["median"]
            rows.append(dict(gpu=gpu, pass_type=pt, N=4096, tiling=v.triton_naive / v.triton_fa2, engineering=v.triton_fa2 / v.flash_attn,
                             fa3_over_triton_fa2=(v.flash_attn_v3 / v.triton_fa2) if "flash_attn_v3" in v else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(tab / "rq5_triton_ratios_A100_vs_H100.csv", index=False)
    x = np.arange(3)
    for k, (col, ttl) in enumerate((("tiling", "Triton naive / Triton FA2"), ("engineering", "Triton FA2 / official FA2"))):
        for gpu, c, off in (("A100", "tab:blue", -0.08), ("H100", "tab:red", 0.08)):
            ax[0].scatter(x + off + k * 3.6, R[R.gpu == gpu][col], color=c, s=20, marker="o" if k == 0 else "s", label=f"{ttl}, {gpu}" if True else None)
    ax[0].axhline(1, color="k", lw=0.7)
    ax[0].set_xticks(list(x) + list(x + 3.6))
    ax[0].set_xticklabels(["fwd", "bwd", "f+b"] * 2, fontsize=6)
    ax[0].set_ylabel("ratio (x)")
    ax[0].set_title("(a) same-stack ratios, N=4096, 128 heads", fontsize=7.5)
    ax[0].text(1, ax[0].get_ylim()[1] * 0.93, "tiling", ha="center", fontsize=6)
    ax[0].text(4.6, ax[0].get_ylim()[1] * 0.93, "engineering", ha="center", fontsize=6)
    ax[0].legend(handles=[plt.Line2D([], [], color="tab:blue", marker="o", ls="", label="A100"), plt.Line2D([], [], color="tab:red", marker="o", ls="", label="H100")],
                 frameon=False, fontsize=6)
    # (b) accuracy at large N on H100
    big = pd.read_csv(glob.glob(str(h / "session_h100" / "accuracy_large" / "*" / "runs.csv"))[0])
    e = big.groupby(["method", "N"]).numerical_error.median().reset_index()
    e.to_csv(tab / "rq5_H100_error_large_N.csv", index=False)
    for m, (lab, c, mk) in {"flash_attn_v3": ("FA3", "tab:red", "D"), "flash_attn": ("FA2", "black", "o"), "sdpa_flash": ("SDPA flash", "tab:green", "^")}.items():
        hh = e[e.method == m].sort_values("N")
        ax[1].plot(hh.N, hh.numerical_error, color=c, marker=mk, ms=3, lw=1, label=lab)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-3, 1e-2)
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("relative error vs FP64 (H100)")
    ax[1].set_title("(b) accuracy on H100")
    ax[1].legend(frameon=False, fontsize=6)
    # (c) relative IQR of repeats: FA2 on both GPUs (throttling evidence)
    for s, gpu, c in ((sA, "A100", "tab:blue"), (sH, "H100", "tab:red")):
        for m, mk, lab in (("flash_attn", "o", "FA2"), ("flash_attn_v3", "D", "FA3")):
            hh = s[(s.method == m) & (s["mask"] == "noncausal") & (s.pass_type == "forward_backward")].sort_values("N")
            if len(hh):
                ax[2].plot(hh.N, hh.iqr / hh["median"] * 100, color=c, marker=mk, ms=3, lw=1, ls="-" if m == "flash_attn" else "--", label=f"{lab} ({gpu})")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("IQR / median of 10 repeats (%)")
    ax[2].set_title("(c) repeat spread, fwd+bwd", fontsize=7.5)
    ax[2].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq5_extra.pdf")
    plt.close(fig)
    # audit of the H100 stages
    rows = []
    for st in ("lineage_S1", "lineage_S2", "lineage_triton"):
        d = h100_stage(h, st)
        reps = d.groupby(analysis.SERIES_COLS + ["N"], dropna=False).repeat.nunique()
        rows.append(dict(stage=st, rows=len(d), methods=d.method.nunique(), min_repeats=int(reps.min()), audit="; ".join(analysis.audit(d)) or "pass",
                         commit=";".join(d.git_commit.unique()), torch=";".join(d.torch_version.unique()), gpu=";".join(d.gpu.unique())))
    pd.DataFrame(rows).to_csv(tab / "audit_h100.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/a100-session-2026-11-28")
    ap.add_argument("--h100", default="data/raw/h100-session-2026-11-29")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tables", default="results_tables")
    a = ap.parse_args()
    root, h, out, tab = Path(a.root), Path(a.h100), Path(a.out) / "figures", Path(a.tables)
    out.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    for f in (rq1_passes, rq1_shapes, rq2_extra, rq3_crossover, rq4_extra):
        print("running", f.__name__)
        f(root, out, tab)
    print("running rq5")
    rq5(root, h, out, tab)


if __name__ == "__main__":
    main()

