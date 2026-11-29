"""Paper figures and tables for the experimental section (RQ1 to RQ4 and the sparsity/validation questions).

# AI-assisted: whole script.

    python -m scripts.paper_figures --root data/raw/a100-session-2026-11-28 --out paper --tables results_tables

Every number quoted in paper/sections/experimental.tex is written to a CSV in --tables by this script.
All ratios are computed inside one stage (one folder, one GPU session state). Nothing divides numbers from
different stages (see docs/HANDOFF_WRITEUP_AGENT.md, section 4.3: timing drift).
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

from study import analysis  # noqa: E402

GPU_PEAK_TFLOPS = 312.0  # A100 BF16 dense tensor-core peak (NVIDIA A100 datasheet)
LABEL = {"flash_attn": "FlashAttention-2", "flash_attn_v1": "FlashAttention-1 (official)", "naive": "PyTorch naive",
         "rabe_staats": "Rabe-Staats", "sdpa_math": "SDPA math", "sdpa_efficient": "SDPA mem-efficient",
         "sdpa_flash": "SDPA flash", "sdpa_cudnn": "SDPA cuDNN", "performer": "Performer", "linformer": "Linformer",
         "triton_naive": "Triton naive", "triton_rabe_staats": "Triton Rabe-Staats", "triton_fa1": "Triton FA1",
         "triton_fa2": "Triton FA2"}
COL = {"flash_attn": "black", "sdpa_flash": "tab:green", "sdpa_cudnn": "tab:cyan", "sdpa_efficient": "tab:olive",
       "flash_attn_v1": "tab:gray", "naive": "tab:red", "sdpa_math": "tab:orange", "rabe_staats": "tab:brown",
       "performer": "tab:purple", "linformer": "tab:pink"}
MK = {"flash_attn": "o", "sdpa_flash": "D", "sdpa_cudnn": "P", "sdpa_efficient": "^", "flash_attn_v1": "x", "naive": "s",
      "sdpa_math": "v", "rabe_staats": "<", "performer": "*", "linformer": ">"}
BANK = "nvidia-a100-sxm4-40gb-40gb"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "axes.grid": True,
                     "grid.alpha": 0.3, "grid.linewidth": 0.4, "figure.dpi": 150})


def stage(root: Path, name: str) -> pd.DataFrame:
    f = glob.glob(str(root / "session_a100" / name / BANK / "runs.csv"))[0]
    return analysis.normalize(pd.read_csv(f))


def flops(row_pass: str, B, H, N, d, mask) -> float:
    """FlashAttention-2 paper convention: forward 4*B*H*N^2*d, backward 2.5x forward, causal halves."""
    fwd = 4.0 * B * H * N * N * d
    tot = {"forward": fwd, "backward": 2.5 * fwd, "forward_backward": 3.5 * fwd}[row_pass]
    return tot * (0.5 if mask == "causal" else 1.0)


def fit(x, y, lo=4096):
    """OLS slope of log y on log x for x >= lo, with standard error."""
    m = np.asarray(x) >= lo
    lx, ly = np.log(np.asarray(x, float)[m]), np.log(np.asarray(y, float)[m])
    if len(lx) < 3:
        return np.nan, np.nan, int(m.sum())
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    se = np.sqrt((res[0] / (len(lx) - 2)) / ((lx - lx.mean()) ** 2).sum()) if len(res) else np.nan
    return coef[0], se, int(m.sum())


def axfmt(a, xlog=True):
    if xlog:
        a.set_xscale("log", base=2)
    a.set_yscale("log")


# ----------------------------------------------------------------------------------------------------------------- RQ1
def rq1(root: Path, out: Path, tab: Path):
    d = stage(root, "rq1_S1")
    s = analysis.summarize(d)
    s.to_csv(tab / "rq1_S1_summary.csv", index=False)
    pt, mask = "forward_backward", "noncausal"
    exact = ["flash_attn", "sdpa_flash", "sdpa_cudnn", "sdpa_efficient", "flash_attn_v1", "naive", "sdpa_math", "rabe_staats"]
    g = s[(s["mask"] == mask) & (s.pass_type == pt)]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.2))
    rows = []
    for m in exact:
        h = g[g.method == m].sort_values("N")
        c, mk = COL[m], MK[m]
        ax[0].plot(h.N, h["median"], color=c, marker=mk, ms=3, lw=1, label=LABEL[m])
        ax[0].fill_between(h.N, h.q1, h.q3, color=c, alpha=0.25, lw=0)
        ax[1].plot(h.N, h.peak_memory_mb, color=c, marker=mk, ms=3, lw=1)
        tf = [flops(pt, 1, 8, n, 128, mask) / (t * 1e-3) / 1e12 for n, t in zip(h.N, h["median"])]
        ax[2].plot(h.N, np.array(tf) / GPU_PEAK_TFLOPS * 100, color=c, marker=mk, ms=3, lw=1)
        sl_t, se_t, n_t = fit(h.N, h["median"])
        sl_m, se_m, n_m = fit(h.N, h.peak_memory_mb)
        rows.append(dict(method=m, mask=mask, pass_type=pt, time_slope=sl_t, time_se=se_t, mem_slope=sl_m, mem_se=se_m,
                         n_points=n_m, fit_range="N>=4096", max_N=int(h.N.max()),
                         peak_tflops=max(tf), peak_pct_of_312=max(tf) / GPU_PEAK_TFLOPS * 100,
                         tflops_at_16K=dict(zip(h.N, tf)).get(16384, np.nan)))
    pd.DataFrame(rows).to_csv(tab / "rq1_slopes_throughput.csv", index=False)
    for a in ax[:2]:
        axfmt(a)
    ax[2].set_xscale("log", base=2)
    ax[0].set_ylabel("runtime (ms)")
    ax[0].set_title("(a) runtime, median and IQR")
    ax[1].set_ylabel("peak extra memory (MB)")
    ax[1].set_title("(b) peak memory")
    ax[2].set_ylabel("% of A100 BF16 peak (312 TFLOP/s)")
    ax[2].set_title("(c) throughput")
    for a in ax:
        a.set_xlabel("sequence length N")
        a.set_xticks([2**k for k in (9, 11, 13, 15)])
        a.set_xticklabels([f"$2^{{{k}}}$" for k in (9, 11, 13, 15)])
    ax[0].legend(loc="upper left", ncol=1, frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq1.pdf")
    plt.close(fig)
    # speedup of FA2 over each exact method, both masks, all passes, with bootstrap intervals
    sp = analysis.speedups(d, baseline="naive")
    sp.to_csv(tab / "rq1_S1_speedup_over_naive.csv", index=False)
    allsp = []
    for b in ["naive", "sdpa_math", "rabe_staats", "sdpa_efficient", "flash_attn_v1", "sdpa_cudnn", "sdpa_flash", "performer", "linformer"]:
        t = analysis.speedups(d[d.method.isin([b, "flash_attn"])], baseline=b)
        allsp.append(t[t.method == "flash_attn"])
    pd.concat(allsp).rename(columns={"speedup": "speedup_of_FA2_over_baseline"}).to_csv(tab / "rq1_S1_FA2_speedups.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------- RQ2
def rq2(root: Path, out: Path, tab: Path):
    d = stage(root, "rq2_h128")
    s = analysis.summarize(d)
    s.to_csv(tab / "rq2_h128_summary.csv", index=False)
    N = 8192
    pairs = [("naive", "triton_naive", "naive"), ("Rabe-Staats", "triton_rabe_staats", "rabe_staats"),
             ("FA1", "triton_fa1", "flash_attn_v1"), ("FA2", "triton_fa2", "flash_attn")]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    dec = []
    for k, pt in enumerate(["forward", "forward_backward"]):
        sub = s[(s["mask"] == "noncausal") & (s.N == N) & (s.pass_type == pt)].set_index("method")["median"]
        x = np.arange(len(pairs))
        tri = [sub.get(b, np.nan) for _, b, _ in pairs]
        off = [sub.get(c, np.nan) for _, _, c in pairs]
        # dot plot, not bars: log-scale bars from a nonzero baseline mislead. One connector per algorithm.
        for xi, (t, o) in enumerate(zip(tri, off)):
            if np.isfinite(t) and np.isfinite(o):
                ax[k].plot([xi, xi], [t, o], color="gray", lw=0.8, zorder=1)
                ax[k].text(xi + 0.08, np.sqrt(t * o), f"{max(t, o) / min(t, o):.2f}x", fontsize=6, va="center")
            else:
                ax[k].text(xi, 0.04, "out of\nmemory", ha="center", fontsize=5.5, transform=ax[k].get_xaxis_transform())
        ax[k].scatter(x, tri, color="tab:blue", s=22, zorder=3, label="Triton (one stack, ours)")
        ax[k].scatter(x, off, color="tab:orange", marker="s", s=22, zorder=3, label="PyTorch / official CUDA")
        ax[k].set_yscale("log")
        ax[k].set_xticks(x)
        ax[k].set_xticklabels(["naive", "Rabe-\nStaats", "FA1", "FA2"])
        ax[k].set_xlim(-0.5, 4.0)
        ax[k].margins(y=0.15)
        ax[k].set_ylabel("runtime (ms), N=8192")
        ax[k].set_title(f"({'ab'[k]}) {pt.replace('_', ' + ')}, non-causal")
        sdt = lambda m: sub.get(m, np.nan)  # noqa: E731
        io = sdt("triton_naive") / sdt("triton_fa2")
        eng = sdt("triton_fa2") / sdt("flash_attn")
        tot = sdt("naive") / sdt("flash_attn")
        dec.append(dict(pass_type=pt, N=N, heads=128, triton_naive_ms=sdt("triton_naive"), triton_fa2_ms=sdt("triton_fa2"),
                        pytorch_naive_ms=sdt("naive"), official_fa2_ms=sdt("flash_attn"),
                        IO_factor_triton_naive_over_triton_fa2=io, engineering_factor_triton_fa2_over_official_fa2=eng,
                        combined_pytorch_naive_over_official_fa2=tot,
                        log_share_IO=np.log(io) / np.log(io * eng) if np.isfinite(io * eng) else np.nan))
    ax[0].legend(loc="upper left", frameon=False, fontsize=5.5)
    pd.DataFrame(dec).to_csv(tab / "rq2_decomposition.csv", index=False)
    # Nsight bytes against time
    nc = pd.read_csv(root / "nsight" / "results_ncu" / "ncu_summary.csv")
    nc.to_csv(tab / "rq2_nsight_bytes.csv", index=False)
    n8 = nc[(nc.N == 8192) & (nc["mask"] == "noncausal") & (nc["pass"] == "fwd")].set_index("method")
    order = ["triton_naive", "triton_rabe_staats", "triton_fa1", "flash_attn_v1", "triton_fa2", "flash_attn"]
    for m in order:
        r = n8.loc[m]
        t = s[(s.method == m) & (s["mask"] == "noncausal") & (s.N == N) & (s.pass_type == "forward")]["median"].iloc[0]
        ax[2].scatter(r.dram_total_MB / 1e3, t, s=22, color="tab:blue" if m.startswith("triton") else "tab:orange",
                      marker="o" if m.startswith("triton") else "s", zorder=3)
        ax[2].annotate(LABEL[m].replace("FlashAttention-2", "official FA2").replace("FlashAttention-1 (official)", "official FA1"),
                       (r.dram_total_MB / 1e3, t), xytext=(-34, -9) if m == "triton_naive" else (3, 3), textcoords="offset points", fontsize=6)
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("HBM traffic per forward call (GB, Nsight)")
    ax[2].set_ylabel("runtime (ms), N=8192")
    ax[2].set_title("(c) traffic against time (forward)")
    ax[2].set_xlim(0.6, 400)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq2.pdf")
    plt.close(fig)
    # same-stack ratios at every N and both masks, for the table
    rows = []
    for (mask, pt, n), g in s.groupby(["mask", "pass_type", "N"]):
        v = g.set_index("method")["median"]
        if {"triton_naive", "triton_fa2", "flash_attn", "naive"} <= set(v.index):
            rows.append(dict(mask=mask, pass_type=pt, N=n, IO=v.triton_naive / v.triton_fa2, engineering=v.triton_fa2 / v.flash_attn,
                             combined=v.naive / v.flash_attn))
    pd.DataFrame(rows).to_csv(tab / "rq2_ratios_all.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------- RQ3
def rq3(root: Path, out: Path, tab: Path):
    p = pd.read_csv(root / "session_a100" / "rq3_pareto" / BANK / "pareto.csv")
    p.to_csv(tab / "rq3_pareto.csv", index=False)
    acc = pd.read_csv(root / "session_a100" / "accuracy" / BANK / "accuracy.csv")
    big = pd.read_csv(root / "session_a100" / "accuracy_large" / BANK / "runs.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.25))
    N = 16384
    for scale, ls, a in ((1.0, "-", ax[0]), (0.25, "--", ax[0])):
        q = p[(p.N == N) & (p.input_scale == scale)]
        for m, c, lab in (("performer", "tab:purple", "Performer (m)"), ("linformer", "tab:pink", "Linformer (k)")):
            h = q[q.method == m].sort_values("value")
            a.plot(h.runtime_ms_median, h.rel_fro, ls, color=c, marker=MK[m] if m != "performer" else "*", ms=4, lw=0.9,
                   label=f"{lab}, input std {scale}")
        f = q[q.method == "flash_attn"]
        a.scatter(f.runtime_ms_median, f.rel_fro, color="black", marker="o", s=26, zorder=4,
                  label="FlashAttention-2" if scale == 1.0 else None)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(f"forward runtime (ms), N={N}")
    ax[0].set_ylabel("relative error vs FP64")
    ax[0].set_title("(a) error against time")
    ax[0].axhline(1.0, color="gray", lw=0.6, ls=":")
    ax[0].legend(frameon=False, loc="lower left", fontsize=5.5)
    # (b) error against N
    A = acc[(acc["mask"] == "noncausal") & (acc.dist == "normal_1")]
    a = ax[1]
    sm = A.groupby(["method", "N"]).rel_fro.median().reset_index()
    lg = big.groupby(["method", "N"]).numerical_error.median().reset_index().rename(columns={"numerical_error": "rel_fro"})
    both = pd.concat([sm, lg])
    for m in ["flash_attn", "sdpa_flash", "naive", "rabe_staats", "performer", "linformer"]:
        h = both[both.method == m].sort_values("N")
        if len(h):
            a.plot(h.N, h.rel_fro, color=COL.get(m, "k"), marker=MK.get(m, "o"), ms=3, lw=1, label=LABEL[m])
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xlabel("sequence length N")
    a.set_ylabel("relative error vs FP64")
    a.set_title("(b) error against N (std 1.0)")
    a.legend(frameon=False, fontsize=5.5, loc="center right")
    both.to_csv(tab / "rq3_error_vs_N.csv", index=False)
    # (c) error by input type at N=4096
    C = acc[(acc["mask"] == "noncausal") & (acc.N == 1024) & acc.method.isin(["flash_attn", "naive", "rabe_staats", "performer", "linformer"])]
    piv = C.pivot_table(index="dist", columns="method", values="rel_fro")
    piv.to_csv(tab / "rq3_error_by_input_N1024.csv")
    order = ["normal_1", "normal_0.5", "lowrank_16", "smooth", "gpt2_layer0", "gpt2_layer5", "gpt2_layer11"]
    piv = piv.reindex(order)
    x = np.arange(len(order))
    for i, m in enumerate(["flash_attn", "naive", "rabe_staats", "performer", "linformer"]):
        ax[2].plot(x, piv[m], marker=MK[m], ms=3, lw=0, color=COL[m], label=LABEL[m])
    ax[2].set_yscale("log")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(["N(0,1)", "N(0,.5)", "low-rank", "smooth", "GPT-2 L0", "GPT-2 L5", "GPT-2 L11"], rotation=60, ha="right", fontsize=6)
    ax[2].set_ylabel("relative error vs FP64")
    ax[2].set_title("(c) error by input, N=1024")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq3.pdf")
    plt.close(fig)
    # crossover: Performer / FA2 runtime ratio, S1 forward + backward
    d = stage(root, "rq1_S1")
    sp = []
    for b in ("performer", "linformer"):
        t = analysis.speedups(d[d.method.isin([b, "flash_attn"])], baseline=b)
        sp.append(t[(t.method == "flash_attn")].assign(approx=b))
    pd.concat(sp).to_csv(tab / "rq3_FA2_speedup_over_approx_S1.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------- RQ4
def rq4(root: Path, out: Path, tab: Path):
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.15))
    allrows = []
    S1 = stage(root, "rq1_S1")
    for (b, a, title) in (("naive", ax[0], "(a) FA2 over PyTorch naive"), ("sdpa_efficient", ax[1], "(b) FA2 over SDPA mem-efficient")):
        t = analysis.speedups(S1[S1.method.isin([b, "flash_attn"])], baseline=b)
        t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward")]
        allrows.append(t.assign(shape="S1"))
        for mask, c in (("noncausal", "tab:blue"), ("causal", "tab:red")):
            h = t[t["mask"] == mask].sort_values("N")
            a.plot(h.N, h.speedup, color=c, marker="o", ms=3, lw=1, label=mask.replace("non", "non-"))
            a.fill_between(h.N, h.ci_lo, h.ci_hi, color=c, alpha=0.2, lw=0)
        a.set_xscale("log", base=2)
        a.axhline(1, color="gray", lw=0.6, ls=":")
        a.set_title(title)
        a.set_xlabel("sequence length N")
        a.set_ylabel("speedup (x), forward + backward")
    ax[0].set_yscale("log")
    ax[0].legend(frameon=False)
    shapes = {"S1": ("rq1_S1", "B=1,H=8,d=128"), "S2": ("rq1_S2", "B=1,H=8,d=64"), "S3": ("rq1_S3", "B=8,H=32,d=128"),
              "S4": ("rq1_S4", "B=64,H=16,d=64")}
    for (k, (name, lab)), c in zip(shapes.items(), ("tab:blue", "tab:green", "tab:orange", "tab:red")):
        d = stage(root, name)
        t = analysis.speedups(d[d.method.isin(["sdpa_efficient", "flash_attn"])], baseline="sdpa_efficient")
        t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward") & (t["mask"] == "noncausal")].sort_values("N")
        allrows.append(t.assign(shape=k))
        ax[2].plot(t.N, t.speedup, color=c, marker="o", ms=3, lw=1, label=f"{k}: {lab}")
        ax[2].fill_between(t.N, t.ci_lo, t.ci_hi, color=c, alpha=0.2, lw=0)
    ax[2].set_xscale("log", base=2)
    ax[2].axhline(1, color="gray", lw=0.6, ls=":")
    ax[2].set_title("(c) four shapes (non-causal)")
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("speedup (x), non-causal")
    ax[2].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq4.pdf")
    plt.close(fig)
    pd.concat(allrows).to_csv(tab / "rq4_speedups.csv", index=False)
    # causal / non-causal time ratio per method at N=16K, S1, fwd+bwd
    s = analysis.summarize(S1)
    q = s[(s.N == 16384) & (s.pass_type == "forward_backward")].pivot_table(index="method", columns="mask", values="median")
    q["causal_over_noncausal"] = q.causal / q.noncausal
    q.to_csv(tab / "rq4_causal_ratio_S1_N16K.csv")
    # all shapes: slopes of FA2 and naive
    rows = []
    for k, (name, lab) in shapes.items():
        ss = analysis.summarize(stage(root, name))
        sl = analysis.slopes(ss, 4096)
        sl["shape"] = k
        rows.append(sl)
    pd.concat(rows).to_csv(tab / "rq4_slopes_all_shapes.csv", index=False)


# ------------------------------------------------------------------------------------------- sparsity (a teammate's question)
def sparsity(root: Path, out: Path, tab: Path):
    sd = root / "session_a100" / "sparsity"
    seed = pd.read_csv(sd / "dropout_seed_results.csv")
    summ = pd.read_csv(sd / "dropout_summary.csv")
    summ.to_csv(tab / "sparsity_dropout_summary.csv", index=False)
    arms = pd.read_csv(sd / "gpu_arms_raw.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.15))
    for n, c in zip(sorted(summ.length.unique()), ("tab:blue", "tab:green", "tab:orange", "tab:red")):
        h = summ[summ.length == n].sort_values("dropout")
        ax[0].plot(h.dropout, h.speedup, marker="o", ms=3, color=c, lw=1, label=f"N={n}")
    ax[0].axhline(1, color="gray", lw=0.6, ls=":")
    ax[0].set_xlabel("dropout probability p")
    ax[0].set_ylabel("speedup over p=0 (paired by seed)")
    ax[0].set_title("(a) zeroed weights, dense kernel")
    ax[0].legend(frameon=False, ncol=2)
    ax[0].set_ylim(0.5, 1.15)
    base = arms[arms.arm == "full"].groupby("N").runtime_ms.median()
    med = arms.groupby(["arm", "N", "window", "dropout_p", "fraction_computed"], dropna=False).runtime_ms.agg(
        median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)).reset_index()
    med["speedup_over_full"] = med.N.map(base) / med["median"]
    med.to_csv(tab / "sparsity_gpu_arms.csv", index=False)
    w = med[med.arm == "window"]
    for wd, c in ((256.0, "tab:purple"), (1024.0, "tab:brown")):
        h = w[w.window == wd].sort_values("N")
        ax[1].plot(h.N, h.speedup_over_full, marker="o", ms=3, color=c, label=f"window {int(wd)} (each side)")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].axhline(1, color="gray", lw=0.6, ls=":")
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("speedup over full attention")
    ax[1].set_title("(b) skipped blocks (FA2 window)")
    ax[1].legend(frameon=False)
    # (c) speedup against fraction of blocks computed, window arm, vs fused dropout (fraction computed = 1)
    for n, c in zip((4096, 16384, 65536), ("tab:green", "tab:orange", "tab:red")):
        h = w[w.N == n]
        ax[2].scatter(h.fraction_computed, h.speedup_over_full, color=c, marker="o", s=18, label=f"window, N={n}")
        f = med[(med.arm == "fused_dropout") & (med.N == n)]
        ax[2].scatter(f.fraction_computed, f.speedup_over_full, color=c, marker="x", s=18, label=f"fused dropout, N={n}")
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].axhline(1, color="gray", lw=0.6, ls=":")
    ax[2].set_xlabel("fraction of blocks computed")
    ax[2].set_ylabel("speedup over full attention")
    ax[2].set_title("(c) speedup vs blocks computed")
    ax[2].legend(frameon=False, fontsize=5, ncol=1)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_sparsity.pdf")
    plt.close(fig)
    # paired seed spread for the dropout arm
    g = seed.groupby(["length", "dropout"]).speedup.agg(["median", "min", "max"]).reset_index()
    g.to_csv(tab / "sparsity_dropout_seed_spread.csv", index=False)


# ------------------------------------------------------------------------------------------------------- drift / audit
def audit(root: Path, tab: Path):
    rows = []
    for st in ("rq1_S1", "rq1_S2", "rq1_S3", "rq1_S4", "rq2_h128", "rq2_h8"):
        d = stage(root, st)
        reps = d.groupby(analysis.SERIES_COLS + ["N"], dropna=False).repeat.nunique()
        rows.append(dict(stage=st, rows=len(d), methods=d.method.nunique(), min_repeats=int(reps.min()),
                         min_sizes=int(d.groupby(analysis.SERIES_COLS, dropna=False).N.nunique().min()),
                         audit="; ".join(analysis.audit(d)) or "pass", gpus=d.gpu.nunique(), commits=";".join(d.git_commit.unique())))
    pd.DataFrame(rows).to_csv(tab / "audit.csv", index=False)
    r = stage(root, "repro_check")
    s1 = analysis.summarize(stage(root, "rq1_S1"))
    rs = analysis.summarize(r)
    k = ["method", "mask", "pass_type", "N"]
    m = rs.merge(s1[k + ["median"]], on=k, suffixes=("_repeat", "_S1"))
    m["repeat_over_S1"] = m.median_repeat / m.median_S1
    m[k + ["median_S1", "median_repeat", "repeat_over_S1"]].to_csv(tab / "drift_repro_check.csv", index=False)


def latex_tables(root: Path, out: Path, tab: Path):
    """Writes the two LaTeX tables of the experimental section from the CSVs above (no hand-typed numbers)."""
    (out.parent / "tables").mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(tab / "rq1_S1_FA2_speedups.csv")
    sm = pd.read_csv(tab / "rq1_S1_summary.csv")
    sl = pd.read_csv(tab / "rq1_slopes_throughput.csv").set_index("method")
    N, pt = 16384, "forward_backward"
    order = ["flash_attn", "sdpa_flash", "sdpa_cudnn", "sdpa_efficient", "flash_attn_v1", "naive", "sdpa_math", "rabe_staats",
             "performer", "linformer"]
    nm = {**LABEL, "flash_attn": "FlashAttention-2 (official)"}
    L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"Method & ms & FA2 faster by (non-causal) & (causal) & \% peak & mem.\ exp. \\", r"\midrule"]
    for m in order:
        r = sm[(sm.method == m) & (sm.N == N) & (sm.pass_type == pt) & (sm["mask"] == "noncausal")]
        ms = f"{r['median'].iloc[0]:.1f}" if len(r) else "--"

        def cell(mask):
            if m == "flash_attn":
                return "1"
            q = sp[(sp.baseline == m) & (sp.N == N) & (sp.pass_type == pt) & (sp["mask"] == mask)]
            if not len(q):
                return "--"
            q = q.iloc[0]
            return f"{q.speedup_of_FA2_over_baseline:.2f} [{q.ci_lo:.2f}, {q.ci_hi:.2f}]"
        pk = f"{sl.loc[m, 'tflops_at_16K'] / GPU_PEAK_TFLOPS * 100:.0f}" if m in sl.index else "--"
        me = f"{sl.loc[m, 'mem_slope']:.2f}" if m in sl.index else "--"
        if m in ("performer", "linformer"):
            q = sm[(sm.method == m) & (sm.pass_type == pt) & (sm["mask"] == "noncausal")]
            lx, ly = np.log(q[q.N >= 4096].N.astype(float)), np.log(q[q.N >= 4096].peak_memory_mb)
            me = f"{np.polyfit(lx, ly, 1)[0]:.2f}"
        L.append(f"{nm[m]} & {ms} & {cell('noncausal')} & {cell('causal')} & {pk} & {me} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out.parent / "tables" / "rq1_table.tex").write_text("\n".join(L) + "\n", encoding="utf8")
    r2 = pd.read_csv(tab / "rq2_ratios_all.csv")
    r2 = r2[r2.N == 4096]
    L = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
         r"Mask & Pass & I/O-aware tiling & engineering & both \\", r"\midrule"]
    for mk in ("noncausal", "causal"):
        for p_ in ("forward", "backward", "forward_backward"):
            q = r2[(r2["mask"] == mk) & (r2.pass_type == p_)].iloc[0]
            L.append(f"{mk.replace('non', 'non-')} & {p_.replace('_', ' + ')} & {q.IO:.2f} & {q.engineering:.2f} & {q.combined:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out.parent / "tables" / "rq2_table.tex").write_text("\n".join(L) + "\n", encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/a100-session-2026-11-28")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tables", default="results_tables")
    a = ap.parse_args()
    root, out, tab = Path(a.root), Path(a.out) / "figures", Path(a.tables)
    out.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    for f in (audit, rq1, rq2, rq3, rq4, sparsity, latex_tables):
        print("running", f.__name__)
        f(root, out, tab) if f is not audit else f(root, tab)


if __name__ == "__main__":
    main()






